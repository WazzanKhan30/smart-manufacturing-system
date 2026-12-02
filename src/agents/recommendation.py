"""Fixed-wording decision-support summary; this module has no language model."""
from __future__ import annotations

from src.agents.contracts import (
    BearingHealthOutput,
    DataOrigin,
    EvidenceOutput,
    FailureExplanation,
    FailurePrediction,
    Provenance,
    RecommendationOutput,
    RulPrediction,
)


def _origin_label(provenance: Provenance) -> str:
    labels = {
        DataOrigin.AI4I_SYNTHETIC: "SIMULATED DATA - AI4I synthetic dataset",
        DataOrigin.CMAPSS_SIMULATED: "SIMULATED DATA - NASA C-MAPSS turbofan data",
        DataOrigin.IMS_TEST2_LAB: "REAL LAB-RIG DATA - IMS test 2; not factory data",
        DataOrigin.SIMULATED_STREAM: "SIMULATED STREAM - not live industrial data",
    }
    return labels[provenance.origin]


def assemble_recommendation(
    *,
    provenances: list[Provenance],
    failure_prediction: FailurePrediction | None,
    rul_prediction: RulPrediction | None,
    failure_explanation: FailureExplanation | None,
    bearing_health: BearingHealthOutput | None,
    evidence: EvidenceOutput | None,
) -> RecommendationOutput:
    labels = list(dict.fromkeys(_origin_label(item) for item in provenances))
    statements: list[str] = []
    citations: list[str] = []

    if failure_prediction is not None:
        alert_text = "alert" if failure_prediction.alert else "no alert"
        statements.append(
            f"AI4I failure model: risk score {failure_prediction.risk_score:.3f}; "
            f"{alert_text} at threshold {failure_prediction.threshold:.3f}. "
            "This is not a calibrated probability."
        )
    if rul_prediction is not None:
        cap_text = " The prediction is at the model cap." if rul_prediction.at_cap else ""
        short_text = (
            " History is shorter than the model's 30-cycle reliability guideline."
            if rul_prediction.short_history_warning else ""
        )
        statements.append(
            f"C-MAPSS RUL model: {rul_prediction.predicted_rul_cycles:.1f} cycles; "
            f"cap {rul_prediction.cap_cycles} cycles.{cap_text}{short_text}"
        )
    if failure_explanation is not None:
        contributions = "; ".join(
            f"{item.feature} {item.direction} ({item.shap:+.3f})"
            for item in failure_explanation.top_contributions
        )
        statements.append(
            f"SHAP model contributions (not physical causes): {contributions or 'none'}."
        )
    if bearing_health is not None:
        summaries = "; ".join(
            f"bearing {item.bearing}: {item.status}, streak {item.streak}"
            for item in bearing_health.bearings
        )
        statements.append(f"Bearing scorer: {summaries}. {bearing_health.limits}")
    if evidence is not None:
        for item in evidence.evidence:
            citation = (
                f"{item.citation} (DOI {item.doi}; {item.licence}), "
                f"PDF p. {item.pdf_page}"
            )
            if citation not in citations:
                citations.append(citation)
        if evidence.evidence:
            statements.append(
                f"Retrieved {len(evidence.evidence)} closest passage(s); they may not "
                "answer the question."
            )
            statements.append("closest evidence, verify before acting")
            statements.extend(evidence.warnings)
        else:
            statements.append("No passage was returned as evidence for this question.")

    has_model_output = any((
        failure_prediction,
        rul_prediction,
        failure_explanation,
        bearing_health,
    ))
    has_cited_evidence = evidence is not None and bool(evidence.evidence)
    status = (
        "assembled" if has_model_output and has_cited_evidence
        else "insufficient_inputs"
    )
    if not has_model_output:
        statements.append(
            "No model output is available; no maintenance recommendation is generated."
        )
    elif evidence is None or not evidence.evidence:
        statements.append(
            "Cited evidence is incomplete; no maintenance recommendation is generated."
        )
    statements.append(
        "This is a decision-support summary only; a qualified person must approve "
        "any consequential maintenance decision."
    )

    return RecommendationOutput(
        status=status,
        statements=statements,
        citations=citations,
        provenance_labels=labels,
    )
