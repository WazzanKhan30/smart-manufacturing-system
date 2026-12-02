from __future__ import annotations

import unittest

from src.agents.contracts import (
    ComponentRun,
    EvidenceOutput,
    LatencyReport,
    MonitoringReport,
    RecommendationInput,
    WorkflowOutput,
    WorkflowRequest,
)
from src.agents.metrics import LatencyCollector
from src.agents.monitoring import monitor_request
from src.agents.recommendation import assemble_recommendation
from src.agents.runtime import ExecutionResult
from src.agents.workflow import Workflow


class FakeRunner:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.run_ids: list[str] = []

    def execute(self, component: str, payload: dict, *, run_id: str) -> ExecutionResult:
        self.calls.append(component)
        self.run_ids.append(run_id)
        if component == "monitoring":
            result = monitor_request(WorkflowRequest.model_validate(payload))
        elif component == "knowledge_retrieval":
            result = EvidenceOutput(
                status="not_found",
                top_chunk_score=0.1,
                unknown_terms=[],
                evidence=[],
                warnings=["No similar passage was found."],
            )
        elif component == "recommendation":
            item = RecommendationInput.model_validate(payload)
            result = assemble_recommendation(
                provenances=item.provenances,
                failure_prediction=item.failure_prediction,
                rul_prediction=item.rul_prediction,
                failure_explanation=item.failure_explanation,
                bearing_health=item.bearing_health,
                evidence=item.evidence,
            )
        else:
            raise AssertionError(f"Unexpected component call: {component}")
        return ExecutionResult(
            status="success",
            result=result.model_dump(mode="json"),
            attempts=1,
            duration_ms=2.0,
        )

    def close(self) -> None:
        pass


class WorkflowAndMetricsTests(unittest.TestCase):
    def test_query_only_workflow_keeps_missing_models_skipped(self) -> None:
        runner = FakeRunner()
        workflow = Workflow(runner=runner)
        try:
            result = workflow.run(WorkflowRequest(question="bearing tones"))
        finally:
            workflow.close()

        self.assertEqual(runner.calls, [
            "monitoring", "knowledge_retrieval", "recommendation"
        ])
        self.assertEqual(result.status, "completed")
        self.assertIsNone(result.failure_prediction)
        self.assertEqual(result.evidence.status, "not_found")
        self.assertEqual(result.recommendation.status, "insufficient_inputs")
        self.assertTrue(all(
            item.status == "skipped"
            for item in result.components
            if item.component in {"failure_prediction", "rul_prediction",
                                  "failure_explanation", "bearing_scoring"}
        ))

    def test_latency_report_uses_actual_sample_counts(self) -> None:
        collector = LatencyCollector(warmup_runs=5, measured_runs=3)
        for duration in (1.0, 2.0, 3.0):
            collector.record(WorkflowOutput(
                run_id="run",
                status="completed",
                monitoring=MonitoringReport(
                    branch_status={"knowledge": "valid"},
                    checks=[],
                    warnings=[],
                ),
                failure_prediction=None,
                rul_prediction=None,
                failure_explanation=None,
                bearing_health=None,
                evidence=None,
                recommendation=None,
                components=[ComponentRun(
                    component="monitoring",
                    status="success",
                    attempts=1,
                    duration_ms=duration,
                )],
                total_duration_ms=duration * 2,
            ))

        report: LatencyReport = collector.report()
        summaries = {item.component: item for item in report.summaries}

        self.assertEqual(report.measured_runs, 3)
        self.assertEqual(summaries["monitoring"].sample_count, 3)
        self.assertEqual(summaries["monitoring"].median_ms, 2.0)
        self.assertEqual(summaries["workflow"].sample_count, 3)
        self.assertAlmostEqual(summaries["workflow"].p95_ms, 5.8)


if __name__ == "__main__":
    unittest.main()
