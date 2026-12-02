from __future__ import annotations

import time
import unittest

from pydantic import BaseModel

from src.agents.runtime import ComponentRunner


class TestReply(BaseModel):
    value: str


_RETRY_COUNT = 0


def test_dispatch(component: str, payload: dict) -> TestReply:
    if component == "slow":
        time.sleep(payload["seconds"])
    if component == "error":
        raise ValueError("invalid test payload")
    if component == "retry":
        global _RETRY_COUNT
        _RETRY_COUNT += 1
        if _RETRY_COUNT == 1:
            raise TimeoutError("temporary test failure")
    return TestReply(value=component)


class ComponentRunnerTests(unittest.TestCase):
    def test_timeout_terminates_worker_and_next_call_restarts_it(self) -> None:
        runner = ComponentRunner(
            timeouts_s={"fast": 10.0, "slow": 0.1},
            max_attempts=1,
            dispatch=test_dispatch,
        )
        try:
            first = runner.execute("fast", {}, run_id="run-1")
            timed_out = runner.execute(
                "slow", {"seconds": 2.0}, run_id="run-1"
            )
            after_restart = runner.execute("fast", {}, run_id="run-2")
        finally:
            runner.close()

        self.assertEqual(first.status, "success")
        self.assertEqual(timed_out.status, "timed_out")
        self.assertEqual(timed_out.attempts, 1)
        self.assertLess(timed_out.duration_ms, 800.0)
        self.assertEqual(after_restart.status, "success")

    def test_component_exception_is_returned_without_retry(self) -> None:
        runner = ComponentRunner(
            timeouts_s={"error": 10.0},
            max_attempts=2,
            dispatch=test_dispatch,
        )
        try:
            result = runner.execute("error", {}, run_id="run-1")
        finally:
            runner.close()

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_type, "ValueError")
        self.assertEqual(result.attempts, 1)

    def test_retryable_error_is_retried_once(self) -> None:
        global _RETRY_COUNT
        _RETRY_COUNT = 0
        runner = ComponentRunner(
            timeouts_s={"retry": 10.0},
            max_attempts=2,
            dispatch=test_dispatch,
        )
        try:
            result = runner.execute("retry", {}, run_id="run-retry")
        finally:
            runner.close()

        self.assertEqual(result.status, "success")
        self.assertEqual(result.attempts, 2)


if __name__ == "__main__":
    unittest.main()
