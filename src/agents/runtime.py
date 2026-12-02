"""Sequential spawned worker with hard per-component timeouts and retry records."""
from __future__ import annotations

import json
import logging
import multiprocessing
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Any, Callable

from pydantic import BaseModel

from src.data.paths import MODELS_DIR

DEFAULT_TIMEOUTS_S = {
    "monitoring": 5.0,
    "failure_prediction": 20.0,
    "rul_prediction": 20.0,
    "failure_explanation": 30.0,
    "bearing_scoring": 30.0,
    "knowledge_retrieval": 60.0,
    "recommendation": 5.0,
}
DEFAULT_MAX_ATTEMPTS = 2
_LOGGER = logging.getLogger("src.agents.runtime")


def configure_agent_logging() -> None:
    agent_logger = logging.getLogger("src.agents")
    if not agent_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        agent_logger.addHandler(handler)
    agent_logger.setLevel(logging.INFO)
    agent_logger.propagate = False


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    result: dict[str, Any] | None
    attempts: int
    duration_ms: float
    error_type: str | None = None
    error_message: str | None = None


def _component_dispatch(component: str, payload: dict[str, Any]) -> BaseModel:
    if component == "monitoring":
        from src.agents.contracts import WorkflowRequest
        from src.agents.monitoring import monitor_request

        return monitor_request(WorkflowRequest.model_validate(payload))

    if component == "failure_prediction":
        from src.agents.contracts import FailureInput
        from src.agents.prediction import predict_failure
        from src.prediction.failure_model import FailureModel

        sample = FailureInput.model_validate(payload["sample"])
        model = _worker_service(
            "failure_model",
            lambda: FailureModel.load(MODELS_DIR / "failure_lightgbm.joblib"),
        )
        return predict_failure(sample, model)

    if component == "rul_prediction":
        from src.agents.contracts import RulInput
        from src.agents.prediction import predict_rul
        from src.prediction.rul_model import RulModel

        history = RulInput.model_validate(payload["history"])
        model = _worker_service(
            "rul_model",
            lambda: RulModel.load(MODELS_DIR / "rul_lightgbm_fd001.joblib"),
        )
        return predict_rul(history, model)

    if component == "failure_explanation":
        from src.agents.contracts import FailureInput
        from src.agents.diagnosis import explain_failure
        from src.explainability.shap_explainer import FailureExplainer
        from src.prediction.failure_model import FailureModel

        sample = FailureInput.model_validate(payload["sample"])
        model = _worker_service(
            "failure_model",
            lambda: FailureModel.load(MODELS_DIR / "failure_lightgbm.joblib"),
        )
        explainer = _worker_service(
            "failure_explainer", lambda: FailureExplainer(model)
        )
        return explain_failure(sample, explainer)

    if component == "bearing_scoring":
        from src.agents.contracts import BearingInput
        from src.agents.diagnosis import score_bearing

        sample = BearingInput.model_validate(payload["sample"])
        return score_bearing(
            sample,
            initial_streaks=payload.get("initial_streaks"),
        )

    if component == "knowledge_retrieval":
        from src.agents.knowledge import retrieve_evidence
        from src.rag.answer import EvidenceAnswerer

        answerer = _worker_service("evidence_answerer", EvidenceAnswerer)
        return retrieve_evidence(payload["query"], answerer)

    if component == "recommendation":
        from src.agents.contracts import RecommendationInput
        from src.agents.recommendation import assemble_recommendation

        recommendation = RecommendationInput.model_validate(payload)
        return assemble_recommendation(
            provenances=recommendation.provenances,
            failure_prediction=recommendation.failure_prediction,
            rul_prediction=recommendation.rul_prediction,
            failure_explanation=recommendation.failure_explanation,
            bearing_health=recommendation.bearing_health,
            evidence=recommendation.evidence,
        )

    raise ValueError(f"Unknown workflow component: {component}")


_WORKER_SERVICES: dict[str, Any] = {}


def _worker_service(name: str, factory: Callable[[], Any]) -> Any:
    if name not in _WORKER_SERVICES:
        _WORKER_SERVICES[name] = factory()
    return _WORKER_SERVICES[name]


def _worker_main(connection: Connection, dispatch: Callable[..., BaseModel]) -> None:
    configure_agent_logging()
    while True:
        message = connection.recv()
        if message is None:
            return
        component, payload = message
        try:
            result = dispatch(component, payload)
            if not isinstance(result, BaseModel):
                raise TypeError("component must return a Pydantic model")
            connection.send({"ok": True, "result": result.model_dump(mode="json")})
        except Exception as exc:
            _LOGGER.error(
                json.dumps({
                    "event": "component_exception",
                    "component": component,
                    "error_type": type(exc).__name__,
                })
            )
            retryable = isinstance(exc, (TimeoutError, ConnectionError))
            connection.send({
                "ok": False,
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:300],
                "retryable": retryable,
            })


class ComponentRunner:
    """Runs one component at a time in a restartable, spawned process."""

    def __init__(
        self,
        *,
        timeouts_s: dict[str, float] | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        dispatch: Callable[..., BaseModel] = _component_dispatch,
    ) -> None:
        configure_agent_logging()
        self.timeouts_s = dict(DEFAULT_TIMEOUTS_S)
        if timeouts_s:
            self.timeouts_s.update(timeouts_s)
        if any(value <= 0 for value in self.timeouts_s.values()):
            raise ValueError("component timeouts must be positive")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least one")
        self.max_attempts = max_attempts
        self._dispatch = dispatch
        self._process: multiprocessing.Process | None = None
        self._connection: Connection | None = None
        self._context = multiprocessing.get_context("spawn")

    def _start_worker(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        self.close()
        parent, child = self._context.Pipe()
        process = self._context.Process(
            target=_worker_main,
            args=(child, self._dispatch),
            daemon=True,
        )
        process.start()
        child.close()
        self._process = process
        self._connection = parent

    def _stop_worker(self, terminate: bool) -> None:
        process = self._process
        connection = self._connection
        self._process = None
        self._connection = None
        if connection is not None:
            if not terminate:
                try:
                    connection.send(None)
                except (BrokenPipeError, OSError):
                    terminate = True
            connection.close()
        if process is not None:
            if terminate and process.is_alive():
                process.terminate()
                process.join(timeout=0.1)
            elif not terminate:
                process.join(timeout=1.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=0.5)

    def execute(
        self,
        component: str,
        payload: dict[str, Any],
        *,
        run_id: str,
    ) -> ExecutionResult:
        timeout_s = self.timeouts_s.get(component)
        if timeout_s is None:
            raise ValueError(f"No timeout configured for component {component!r}")

        started = time.perf_counter()
        last_error_type: str | None = None
        last_error_message: str | None = None
        for attempt in range(1, self.max_attempts + 1):
            attempt_started = time.perf_counter()
            status = "failed"
            try:
                self._start_worker()
                if self._connection is None:
                    raise RuntimeError("component worker did not start")
                self._connection.send((component, payload))
                remaining_s = timeout_s - (time.perf_counter() - attempt_started)
                if remaining_s <= 0 or not self._connection.poll(remaining_s):
                    self._stop_worker(terminate=True)
                    status = "timed_out"
                    last_error_type = "TimeoutError"
                    last_error_message = f"Exceeded {timeout_s:.3f}s component timeout."
                else:
                    reply = self._connection.recv()
                    if reply["ok"]:
                        duration = (time.perf_counter() - started) * 1000
                        self._log_attempt(
                            run_id, component, attempt, "success",
                            (time.perf_counter() - attempt_started) * 1000,
                        )
                        return ExecutionResult(
                            status="success",
                            result=reply["result"],
                            attempts=attempt,
                            duration_ms=duration,
                        )
                    last_error_type = reply["error_type"]
                    last_error_message = reply["error_message"]
                    status = "failed"
                    if reply["retryable"]:
                        status = "retryable_error"
            except (EOFError, BrokenPipeError, OSError) as exc:
                self._stop_worker(terminate=True)
                status = "worker_crashed"
                last_error_type = type(exc).__name__
                last_error_message = "Component worker exited before returning a result."

            elapsed_attempt = (time.perf_counter() - attempt_started) * 1000
            self._log_attempt(run_id, component, attempt, status, elapsed_attempt,
                              last_error_type)
            may_retry = status in {"timed_out", "worker_crashed", "retryable_error"}
            if not may_retry or attempt == self.max_attempts:
                final_status = "timed_out" if status == "timed_out" else "failed"
                return ExecutionResult(
                    status=final_status,
                    result=None,
                    attempts=attempt,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    error_type=last_error_type,
                    error_message=last_error_message,
                )

        raise RuntimeError("component runner exited without a result")

    def _log_attempt(
        self,
        run_id: str,
        component: str,
        attempt: int,
        status: str,
        duration_ms: float,
        error_type: str | None = None,
    ) -> None:
        _LOGGER.info(json.dumps({
            "event": "component_attempt",
            "run_id": run_id,
            "component": component,
            "attempt": attempt,
            "status": status,
            "duration_ms": round(duration_ms, 3),
            "error_type": error_type,
        }))

    def close(self) -> None:
        self._stop_worker(terminate=False)

    def __enter__(self) -> "ComponentRunner":
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        _ = (_exc_type, _exc_value, _traceback)
        self.close()
