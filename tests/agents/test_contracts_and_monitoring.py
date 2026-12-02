from __future__ import annotations

import unittest

from pydantic import ValidationError

from src.agents.contracts import (
    DataOrigin,
    FailureInput,
    Provenance,
    RulInput,
    WorkflowRequest,
)
from src.agents.monitoring import monitor_request
from src.data.cmapss import ALL_COLUMNS


def failure_input(origin: DataOrigin = DataOrigin.AI4I_SYNTHETIC) -> FailureInput:
    return FailureInput(
        provenance=Provenance(origin=origin),
        record_id="sample-1",
        machine_type="M",
        air_temperature_k=300.0,
        process_temperature_k=310.0,
        rotational_speed_rpm=1500.0,
        torque_nm=40.0,
        tool_wear_min=100.0,
    )


class ContractsAndMonitoringTests(unittest.TestCase):
    def test_provenance_marks_only_ims_as_real_lab_data(self) -> None:
        synthetic = Provenance(origin=DataOrigin.AI4I_SYNTHETIC)
        lab = Provenance(origin=DataOrigin.IMS_TEST2_LAB)

        self.assertTrue(synthetic.simulated)
        self.assertFalse(lab.simulated)
        self.assertNotIn("simulated", synthetic.model_dump())

    def test_rejects_mismatched_data_origin(self) -> None:
        with self.assertRaises(ValidationError):
            WorkflowRequest(failure=failure_input(DataOrigin.IMS_TEST2_LAB))

    def test_strips_retrieval_question(self) -> None:
        request = WorkflowRequest(question="  bearing tones  ")

        self.assertEqual(request.question, "bearing tones")
        report = monitor_request(request)
        self.assertEqual(report.branch_status["knowledge"], "valid")
        self.assertEqual(report.branch_status["failure"], "skipped")

    def test_rejects_blank_question(self) -> None:
        with self.assertRaises(ValidationError):
            WorkflowRequest(question="   ")

    def test_monitoring_rejects_history_with_missing_columns(self) -> None:
        record = {column: 1 for column in ALL_COLUMNS if column != "s_1"}
        request = WorkflowRequest(rul=RulInput(
            provenance=Provenance(origin=DataOrigin.CMAPSS_SIMULATED),
            engine_id="engine-1",
            records=[record],
        ))

        report = monitor_request(request)

        self.assertEqual(report.branch_status["rul"], "invalid")
        self.assertIn("s_1", report.checks[1].message)

    def test_monitoring_rejects_out_of_order_rul_cycles(self) -> None:
        first = {column: 1 for column in ALL_COLUMNS}
        second = dict(first)
        first["cycle"] = 2
        second["cycle"] = 1
        request = WorkflowRequest(rul=RulInput(
            provenance=Provenance(origin=DataOrigin.CMAPSS_SIMULATED),
            engine_id="engine-1",
            records=[first, second],
        ))

        report = monitor_request(request)

        self.assertEqual(report.branch_status["rul"], "invalid")
        self.assertIn("strictly increasing", report.checks[1].message)


if __name__ == "__main__":
    unittest.main()
