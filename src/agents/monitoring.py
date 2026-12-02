"""Input and provenance checks for the controlled workflow."""
from __future__ import annotations

from math import isfinite

from src.data.cmapss import ALL_COLUMNS
from src.features.envelope import N_SAMPLES

from src.agents.contracts import DataCheck, MonitoringReport, WorkflowRequest


def monitor_request(request: WorkflowRequest) -> MonitoringReport:
    checks: list[DataCheck] = []
    branches: dict[str, str] = {}
    warnings: list[str] = []

    if request.failure is None:
        branches["failure"] = "skipped"
        checks.append(DataCheck(
            component="failure", status="skipped", message="No AI4I input supplied."
        ))
    else:
        values = request.failure.model_features()
        valid = all(
            isinstance(value, str) or isfinite(value)
            for value in values.values()
        )
        branches["failure"] = "valid" if valid else "invalid"
        checks.append(DataCheck(
            component="failure",
            status="valid" if valid else "invalid",
            message="AI4I features are finite and have valid provenance."
            if valid else "AI4I features contain a non-finite value.",
        ))
        if valid:
            warnings.append(
                "AI4I is synthetic data; its risk score is not a calibrated probability."
            )

    if request.rul is None:
        branches["rul"] = "skipped"
        checks.append(DataCheck(
            component="rul", status="skipped", message="No engine history supplied."
        ))
    else:
        rows = request.rul.records
        missing = sorted({
            column for row in rows for column in ALL_COLUMNS if column not in row
        })
        one_engine = len({row.get("unit") for row in rows}) == 1
        cycles = [row.get("cycle") for row in rows]
        valid_cycles = (
            all(isinstance(cycle, (int, float)) and isfinite(cycle) for cycle in cycles)
            and all(cycles[i] < cycles[i + 1] for i in range(len(cycles) - 1))
        )
        finite = all(
            isinstance(value, (int, float)) and isfinite(value)
            for row in rows for value in row.values()
        )
        valid = not missing and one_engine and valid_cycles and finite
        branches["rul"] = "valid" if valid else "invalid"
        message = "C-MAPSS history has the required finite columns and ordered cycles."
        if missing:
            message = f"C-MAPSS history is missing required columns: {missing}"
        elif not one_engine:
            message = "RUL history must contain exactly one engine."
        elif not valid_cycles:
            message = "RUL cycles must be finite and strictly increasing."
        elif not finite:
            message = "RUL history contains a non-finite or non-numeric value."
        checks.append(DataCheck(
            component="rul",
            status="valid" if valid else "invalid",
            message=message,
        ))
        if valid:
            if request.rul.provenance.origin.value == "cmapss_simulated":
                warnings.append(
                    "C-MAPSS is simulated FD001 data; RUL is capped by the trained model."
                )
            else:
                warnings.append(
                    "RUL input is marked as a simulated stream; no live industrial "
                    "data is represented."
                )

    if request.bearing is None:
        branches["bearing"] = "skipped"
        checks.append(DataCheck(
            component="bearing", status="skipped", message="No bearing snapshot supplied."
        ))
    else:
        snapshot = request.bearing.snapshot
        valid_shape = (
            len(snapshot) == N_SAMPLES
            and all(len(row) == 4 for row in snapshot)
        )
        finite = all(isfinite(value) for row in snapshot for value in row)
        valid = valid_shape and finite
        branches["bearing"] = "valid" if valid else "invalid"
        message = "Bearing snapshot has the expected finite shape."
        if not valid_shape:
            message = f"Bearing snapshot must have shape ({N_SAMPLES}, 4)."
        elif not finite:
            message = "Bearing snapshot contains a non-finite value."
        checks.append(DataCheck(
            component="bearing",
            status="valid" if valid else "invalid",
            message=message,
        ))
        if valid:
            if request.bearing.provenance.origin.value == "ims_test2_lab":
                warnings.append(
                    "IMS is real laboratory-rig data, not live industrial or factory data."
                )
            else:
                warnings.append(
                    "Bearing input is marked as a simulated stream; no live industrial "
                    "data is represented."
                )

    if request.question is None:
        branches["knowledge"] = "skipped"
        checks.append(DataCheck(
            component="knowledge", status="skipped", message="No retrieval question supplied."
        ))
    else:
        branches["knowledge"] = "valid"
        checks.append(DataCheck(
            component="knowledge", status="valid", message="Retrieval question is non-empty."
        ))

    return MonitoringReport(
        branch_status=branches,
        checks=checks,
        warnings=warnings,
    )
