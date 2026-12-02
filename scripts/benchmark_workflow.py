"""Measure warm workflow latency on the locally available project datasets.

Run from the project root:
    .\\.venv\\Scripts\\python.exe scripts\\benchmark_workflow.py
"""
from __future__ import annotations

import json
import multiprocessing
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.contracts import (
    BearingInput,
    DataOrigin,
    FailureInput,
    Provenance,
    RulInput,
    WorkflowRequest,
)
from src.agents.metrics import LatencyCollector
from src.agents.workflow import Workflow
from src.data.cmapss import ALL_COLUMNS, load_train
from src.data.ims import list_snapshots, load_snapshot
from src.data.loader import load_ai4i

WARMUP_RUNS = 5
MEASURED_RUNS = 30
QUESTION = "How can the unqualified machining of the spring end face be prevented?"
STREAM_ID = "ims-test2-latency-benchmark"


def build_request() -> WorkflowRequest:
    ai4i = load_ai4i().iloc[0]
    ai4i_input = FailureInput(
        provenance=Provenance(
            origin=DataOrigin.AI4I_SYNTHETIC,
            record_id=str(ai4i["UDI"]),
        ),
        record_id=str(ai4i["UDI"]),
        machine_type=str(ai4i["Type"]),
        air_temperature_k=float(ai4i["Air temperature [K]"]),
        process_temperature_k=float(ai4i["Process temperature [K]"]),
        rotational_speed_rpm=float(ai4i["Rotational speed [rpm]"]),
        torque_nm=float(ai4i["Torque [Nm]"]),
        tool_wear_min=float(ai4i["Tool wear [min]"]),
    )

    trajectories = load_train("FD001")
    history = trajectories.loc[trajectories["unit"] == 1, ALL_COLUMNS].head(60)
    if len(history) < 30:
        raise ValueError("FD001 engine 1 has fewer than 30 history cycles.")
    rul_input = RulInput(
        provenance=Provenance(
            origin=DataOrigin.CMAPSS_SIMULATED,
            record_id="FD001-engine-1",
        ),
        engine_id="FD001-engine-1",
        records=history.to_dict(orient="records"),
    )

    snapshot_paths = list_snapshots()
    if not snapshot_paths:
        raise FileNotFoundError("No IMS test-2 snapshots were found.")
    bearing_input = BearingInput(
        provenance=Provenance(
            origin=DataOrigin.IMS_TEST2_LAB,
            record_id=snapshot_paths[0].name,
        ),
        stream_id=STREAM_ID,
        snapshot=load_snapshot(snapshot_paths[0]).tolist(),
    )
    return WorkflowRequest(
        failure=ai4i_input,
        rul=rul_input,
        bearing=bearing_input,
        question=QUESTION,
    )


def main() -> int:
    request = build_request()
    collector = LatencyCollector(
        warmup_runs=WARMUP_RUNS,
        measured_runs=MEASURED_RUNS,
    )
    with Workflow() as workflow:
        def run_once():
            workflow.reset_stream_state(STREAM_ID)
            return workflow.run(request.model_copy(update={"run_id": str(uuid4())}))

        cold_start = run_once()
        if cold_start.status != "completed":
            raise RuntimeError(
                f"Cold-start workflow was {cold_start.status}; "
                f"component statuses: {[c.status for c in cold_start.components]}"
            )
        for _ in range(WARMUP_RUNS):
            output = run_once()
            if output.status != "completed":
                raise RuntimeError("A warm-up workflow did not complete successfully.")
        for _ in range(MEASURED_RUNS):
            output = run_once()
            if output.status != "completed":
                raise RuntimeError("A measured workflow did not complete successfully.")
            collector.record(output)

    report = collector.report()
    print(f"Cold-start workflow: {cold_start.total_duration_ms:.3f} ms (1 run)")
    print(f"Warm-up runs excluded: {WARMUP_RUNS}")
    print(f"Measured workflow runs: {MEASURED_RUNS}")
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
