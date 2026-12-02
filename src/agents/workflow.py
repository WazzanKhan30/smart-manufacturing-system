"""Deterministic sequential workflow for the existing decision-support models."""
from __future__ import annotations

import json
import logging
import time
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.agents.contracts import (
    BearingHealthOutput,
    ComponentRun,
    EvidenceOutput,
    FailureExplanation,
    FailurePrediction,
    MonitoringReport,
    RecommendationInput,
    RecommendationOutput,
    RulPrediction,
    WorkflowOutput,
    WorkflowRequest,
)
from src.agents.runtime import (
    ComponentRunner,
    ExecutionResult,
    configure_agent_logging,
)

_LOGGER = logging.getLogger("src.agents")
_Model = TypeVar("_Model", bound=BaseModel)


class Workflow:
    def __init__(self, runner: ComponentRunner | None = None) -> None:
        configure_agent_logging()
        self.runner = runner or ComponentRunner()
        self._bearing_streaks: dict[str, list[int]] = {}

    def reset_stream_state(self, stream_id: str) -> None:
        self._bearing_streaks.pop(stream_id, None)

    def run(self, request: WorkflowRequest | dict) -> WorkflowOutput:
        started = time.perf_counter()
        request = (
            request if isinstance(request, WorkflowRequest)
            else WorkflowRequest.model_validate(request)
        )
        components: list[ComponentRun] = []
        monitoring, monitor_run = self._invoke(
            "monitoring", request.model_dump(mode="json"), MonitoringReport, request.run_id
        )
        components.append(monitor_run)

        failure_prediction: FailurePrediction | None = None
        rul_prediction: RulPrediction | None = None
        failure_explanation: FailureExplanation | None = None
        bearing_health: BearingHealthOutput | None = None
        evidence: EvidenceOutput | None = None

        if monitoring is None:
            components.extend(self._blocked_components(request))
        else:
            failure_prediction, run = self._run_failure_prediction(request, monitoring)
            components.append(run)
            rul_prediction, run = self._run_rul_prediction(request, monitoring)
            components.append(run)
            failure_explanation, run = self._run_failure_explanation(
                request, monitoring, failure_prediction
            )
            components.append(run)
            bearing_health, run = self._run_bearing_scoring(request, monitoring)
            components.append(run)
            evidence, run = self._run_knowledge(request, monitoring)
            components.append(run)

        recommendation_input = RecommendationInput(
            provenances=[
                item.provenance for item in
                (request.failure, request.rul, request.bearing)
                if item is not None
            ],
            failure_prediction=failure_prediction,
            rul_prediction=rul_prediction,
            failure_explanation=failure_explanation,
            bearing_health=bearing_health,
            evidence=evidence,
        )
        recommendation, recommendation_run = self._invoke(
            "recommendation",
            recommendation_input.model_dump(mode="json"),
            RecommendationOutput,
            request.run_id,
        )
        components.append(recommendation_run)

        statuses = {item.status for item in components}
        if "failed" in statuses or "timed_out" in statuses or "invalid" in statuses:
            status = "incomplete"
        else:
            status = "completed"
        if monitoring is None and recommendation is None:
            status = "failed"

        return WorkflowOutput(
            run_id=request.run_id,
            status=status,
            monitoring=monitoring,
            failure_prediction=failure_prediction,
            rul_prediction=rul_prediction,
            failure_explanation=failure_explanation,
            bearing_health=bearing_health,
            evidence=evidence,
            recommendation=recommendation,
            components=components,
            total_duration_ms=(time.perf_counter() - started) * 1000,
        )

    def _invoke(
        self,
        component: str,
        payload: dict,
        result_type: type[_Model],
        run_id: str,
    ) -> tuple[_Model | None, ComponentRun]:
        execution: ExecutionResult = self.runner.execute(
            component, payload, run_id=run_id
        )
        if execution.status != "success":
            return None, ComponentRun(
                component=component,
                status=execution.status,
                attempts=execution.attempts,
                duration_ms=execution.duration_ms,
                error_type=execution.error_type,
                error_message=execution.error_message,
            )
        try:
            result = result_type.model_validate(execution.result)
        except ValidationError as exc:
            message = "Component returned an invalid typed result."
            _LOGGER.error(json.dumps({
                "event": "component_output_validation_failed",
                "run_id": run_id,
                "component": component,
                "error_type": type(exc).__name__,
            }))
            return None, ComponentRun(
                component=component,
                status="failed",
                attempts=execution.attempts,
                duration_ms=execution.duration_ms,
                error_type=type(exc).__name__,
                error_message=message,
            )
        return result, ComponentRun(
            component=component,
            status="success",
            attempts=execution.attempts,
            duration_ms=execution.duration_ms,
        )

    def _not_run(
        self, component: str, status: str, message: str, run_id: str
    ) -> ComponentRun:
        _LOGGER.info(json.dumps({
            "event": "component_attempt",
            "run_id": run_id,
            "component": component,
            "attempt": 0,
            "status": status,
            "duration_ms": 0.0,
            "reason": message,
        }))
        return ComponentRun(
            component=component,
            status=status,
            error_message=message,
        )

    def _run_failure_prediction(
        self, request: WorkflowRequest, monitoring: MonitoringReport
    ) -> tuple[FailurePrediction | None, ComponentRun]:
        if request.failure is None:
            return None, self._not_run(
                "failure_prediction", "skipped", "No AI4I input supplied.",
                request.run_id,
            )
        if monitoring.branch_status["failure"] != "valid":
            return None, self._not_run(
                "failure_prediction", "invalid", "Monitoring rejected the AI4I input.",
                request.run_id,
            )
        return self._invoke(
            "failure_prediction",
            {"sample": request.failure.model_dump(mode="json")},
            FailurePrediction,
            request.run_id,
        )

    def _run_rul_prediction(
        self, request: WorkflowRequest, monitoring: MonitoringReport
    ) -> tuple[RulPrediction | None, ComponentRun]:
        if request.rul is None:
            return None, self._not_run(
                "rul_prediction", "skipped", "No engine history supplied.",
                request.run_id,
            )
        if monitoring.branch_status["rul"] != "valid":
            return None, self._not_run(
                "rul_prediction", "invalid", "Monitoring rejected the RUL history.",
                request.run_id,
            )
        return self._invoke(
            "rul_prediction",
            {"history": request.rul.model_dump(mode="json")},
            RulPrediction,
            request.run_id,
        )

    def _run_failure_explanation(
        self,
        request: WorkflowRequest,
        monitoring: MonitoringReport,
        prediction: FailurePrediction | None,
    ) -> tuple[FailureExplanation | None, ComponentRun]:
        if request.failure is None:
            return None, self._not_run(
                "failure_explanation", "skipped", "No AI4I input supplied.",
                request.run_id,
            )
        if monitoring.branch_status["failure"] != "valid" or prediction is None:
            return None, self._not_run(
                "failure_explanation",
                "invalid",
                "A valid AI4I input and successful failure prediction are required.",
                request.run_id,
            )
        return self._invoke(
            "failure_explanation",
            {"sample": request.failure.model_dump(mode="json")},
            FailureExplanation,
            request.run_id,
        )

    def _run_bearing_scoring(
        self, request: WorkflowRequest, monitoring: MonitoringReport
    ) -> tuple[BearingHealthOutput | None, ComponentRun]:
        if request.bearing is None:
            return None, self._not_run(
                "bearing_scoring", "skipped", "No bearing snapshot supplied.",
                request.run_id,
            )
        if monitoring.branch_status["bearing"] != "valid":
            return None, self._not_run(
                "bearing_scoring", "invalid", "Monitoring rejected the bearing snapshot.",
                request.run_id,
            )
        result, run = self._invoke(
            "bearing_scoring",
            {
                "sample": request.bearing.model_dump(mode="json"),
                "initial_streaks": self._bearing_streaks.get(
                    request.bearing.stream_id, [0, 0, 0, 0]
                ),
            },
            BearingHealthOutput,
            request.run_id,
        )
        if result is not None:
            self._bearing_streaks[request.bearing.stream_id] = result.streaks
        return result, run

    def _run_knowledge(
        self, request: WorkflowRequest, monitoring: MonitoringReport
    ) -> tuple[EvidenceOutput | None, ComponentRun]:
        if request.question is None:
            return None, self._not_run(
                "knowledge_retrieval", "skipped", "No retrieval question supplied.",
                request.run_id,
            )
        if monitoring.branch_status["knowledge"] != "valid":
            return None, self._not_run(
                "knowledge_retrieval", "invalid", "Monitoring rejected the question.",
                request.run_id,
            )
        return self._invoke(
            "knowledge_retrieval",
            {"query": request.question},
            EvidenceOutput,
            request.run_id,
        )

    def _blocked_components(self, request: WorkflowRequest) -> list[ComponentRun]:
        blocked: list[ComponentRun] = []
        for component, supplied in (
            ("failure_prediction", request.failure),
            ("rul_prediction", request.rul),
            ("failure_explanation", request.failure),
            ("bearing_scoring", request.bearing),
            ("knowledge_retrieval", request.question),
        ):
            blocked.append(self._not_run(
                component,
                "invalid" if supplied is not None else "skipped",
                "Monitoring did not complete successfully.",
                request.run_id,
            ))
        return blocked

    def close(self) -> None:
        self.runner.close()

    def __enter__(self) -> "Workflow":
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        _ = (_exc_type, _exc_value, _traceback)
        self.close()
