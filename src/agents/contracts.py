"""Typed contracts shared by the controlled maintenance workflow."""
from __future__ import annotations

from enum import Enum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class DataOrigin(str, Enum):
    AI4I_SYNTHETIC = "ai4i_synthetic"
    CMAPSS_SIMULATED = "cmapss_simulated"
    IMS_TEST2_LAB = "ims_test2_lab"
    SIMULATED_STREAM = "simulated_stream"

    @property
    def is_simulated(self) -> bool:
        return self is not DataOrigin.IMS_TEST2_LAB


class Provenance(Contract):
    origin: DataOrigin
    record_id: str | None = None

    @property
    def simulated(self) -> bool:
        return self.origin.is_simulated


class FailureInput(Contract):
    provenance: Provenance
    record_id: str
    machine_type: Literal["L", "M", "H"]
    air_temperature_k: float
    process_temperature_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float

    def model_features(self) -> dict[str, str | float]:
        return {
            "Type": self.machine_type,
            "Air temperature [K]": self.air_temperature_k,
            "Process temperature [K]": self.process_temperature_k,
            "Rotational speed [rpm]": self.rotational_speed_rpm,
            "Torque [Nm]": self.torque_nm,
            "Tool wear [min]": self.tool_wear_min,
        }


class RulInput(Contract):
    provenance: Provenance
    engine_id: str
    records: list[dict[str, int | float]] = Field(min_length=1)


class BearingInput(Contract):
    provenance: Provenance
    stream_id: str
    snapshot: list[list[float]] = Field(min_length=1)


class WorkflowRequest(Contract):
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    failure: FailureInput | None = None
    rul: RulInput | None = None
    bearing: BearingInput | None = None
    question: str | None = Field(default=None, max_length=2000)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value

    @model_validator(mode="after")
    def validate_origins_and_content(self) -> "WorkflowRequest":
        if not any((self.failure, self.rul, self.bearing, self.question)):
            raise ValueError("at least one component input or question is required")
        if self.failure and self.failure.provenance.origin not in {
            DataOrigin.AI4I_SYNTHETIC, DataOrigin.SIMULATED_STREAM
        }:
            raise ValueError("failure input requires AI4I or simulated-stream provenance")
        if self.rul and self.rul.provenance.origin not in {
            DataOrigin.CMAPSS_SIMULATED, DataOrigin.SIMULATED_STREAM
        }:
            raise ValueError("RUL input requires C-MAPSS or simulated-stream provenance")
        if self.bearing and self.bearing.provenance.origin not in {
            DataOrigin.IMS_TEST2_LAB, DataOrigin.SIMULATED_STREAM
        }:
            raise ValueError("bearing input requires IMS-lab or simulated-stream provenance")
        return self


class DataCheck(Contract):
    component: str
    status: Literal["valid", "invalid", "skipped"]
    message: str


class MonitoringReport(Contract):
    branch_status: dict[str, Literal["valid", "invalid", "skipped"]]
    checks: list[DataCheck]
    warnings: list[str]


ComponentStatus = Literal["success", "skipped", "invalid", "failed", "timed_out"]


class ComponentRun(Contract):
    component: str
    status: ComponentStatus
    attempts: int = 0
    duration_ms: float = 0.0
    error_type: str | None = None
    error_message: str | None = None


class FailurePrediction(Contract):
    risk_score: float
    alert: bool
    threshold: float
    score_kind: Literal["risk_score"] = "risk_score"


class RulPrediction(Contract):
    predicted_rul_cycles: float
    at_cap: bool
    history_cycles: int
    short_history_warning: bool
    cap_cycles: int
    data_origin: DataOrigin


class ShapContribution(Contract):
    feature: str
    shap: float
    direction: str
    value: str | float | int | None


class FailureExplanation(Contract):
    base_value: float
    raw_margin: float
    risk_score: float
    top_contributions: list[ShapContribution]
    caveat: str = "Model reliance, not physical causation."


class BearingSummary(Contract):
    bearing: int
    ratios: dict[str, float]
    flagged: bool
    status: Literal["normal", "watch", "alarm"]
    streak: int


class BearingHealthOutput(Contract):
    bearings: list[BearingSummary]
    limits: str
    streaks: list[int]
    data_origin: DataOrigin


class EvidenceItem(Contract):
    sentence: str
    sentence_score: float
    source_id: str
    pdf_page: int
    chunk_id: str
    passage: str
    citation: str
    doi: str
    licence: str
    scope: str


class EvidenceOutput(Contract):
    status: Literal["closest_passages", "not_found"]
    top_chunk_score: float
    unknown_terms: list[str]
    evidence: list[EvidenceItem]
    warnings: list[str]


class RecommendationOutput(Contract):
    status: Literal["assembled", "insufficient_inputs"]
    statements: list[str]
    citations: list[str]
    provenance_labels: list[str]
    requires_human_approval: Literal[True] = True
    evidence_warning: str = "closest evidence, verify before acting"


class RecommendationInput(Contract):
    provenances: list[Provenance]
    failure_prediction: FailurePrediction | None = None
    rul_prediction: RulPrediction | None = None
    failure_explanation: FailureExplanation | None = None
    bearing_health: BearingHealthOutput | None = None
    evidence: EvidenceOutput | None = None


class WorkflowOutput(Contract):
    run_id: str
    status: Literal["completed", "incomplete", "failed"]
    monitoring: MonitoringReport | None
    failure_prediction: FailurePrediction | None
    rul_prediction: RulPrediction | None
    failure_explanation: FailureExplanation | None
    bearing_health: BearingHealthOutput | None
    evidence: EvidenceOutput | None
    recommendation: RecommendationOutput | None
    components: list[ComponentRun]
    total_duration_ms: float


class LatencySummary(Contract):
    component: str
    sample_count: int
    median_ms: float
    p95_ms: float
    skipped_count: int = 0


class LatencyReport(Contract):
    warmup_runs: int
    measured_runs: int
    summaries: list[LatencySummary]
