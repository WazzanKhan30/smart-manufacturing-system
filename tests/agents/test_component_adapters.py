from __future__ import annotations

import unittest

import pandas as pd

from src.agents.contracts import (
    DataOrigin,
    EvidenceItem,
    EvidenceOutput,
    FailureInput,
    FailurePrediction,
    Provenance,
    RulInput,
)
from src.agents.prediction import predict_failure, predict_rul
from src.agents.recommendation import assemble_recommendation
from src.prediction.bearing_health import BearingHealthScorer


class FakeFailureModel:
    threshold = 0.725

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        assert "Type" in frame.columns
        return pd.DataFrame({"risk_score": [0.8], "alert": [1]})


class FakeRulModel:
    cap = 125

    def predict_history(self, frame: pd.DataFrame) -> dict:
        assert len(frame) == 30
        return {
            "predicted_rul_cycles": 42.0,
            "at_cap": False,
            "history_cycles": 30,
            "short_history_warning": False,
        }


class ComponentAdapterTests(unittest.TestCase):
    def test_prediction_adapters_preserve_model_semantics(self) -> None:
        sample = FailureInput(
            provenance=Provenance(origin=DataOrigin.AI4I_SYNTHETIC),
            record_id="sample-1",
            machine_type="M",
            air_temperature_k=300,
            process_temperature_k=310,
            rotational_speed_rpm=1500,
            torque_nm=40,
            tool_wear_min=100,
        )
        failure = predict_failure(sample, FakeFailureModel())
        history = RulInput(
            provenance=Provenance(origin=DataOrigin.CMAPSS_SIMULATED),
            engine_id="engine-1",
            records=[{"cycle": cycle} for cycle in range(30)],
        )
        rul = predict_rul(history, FakeRulModel())

        self.assertEqual(failure.risk_score, 0.8)
        self.assertEqual(failure.score_kind, "risk_score")
        self.assertTrue(failure.alert)
        self.assertEqual(rul.predicted_rul_cycles, 42.0)
        self.assertEqual(rul.cap_cycles, 125)
        self.assertEqual(rul.data_origin, DataOrigin.CMAPSS_SIMULATED)

    def test_bearing_scorer_state_can_be_checkpointed_and_restored(self) -> None:
        scorer = BearingHealthScorer()
        scorer.restore_streaks([1, 2, 3, 4])
        checkpoint = scorer.snapshot_streaks()
        scorer.reset()
        scorer.restore_streaks(checkpoint)

        self.assertEqual(scorer.snapshot_streaks(), [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            scorer.restore_streaks([1, -1, 3, 4])

    def test_recommendation_keeps_evidence_and_human_approval_explicit(self) -> None:
        evidence = EvidenceOutput(
            status="closest_passages",
            top_chunk_score=0.6,
            unknown_terms=[],
            evidence=[EvidenceItem(
                sentence="A representative evidence sentence from this source.",
                sentence_score=0.6,
                source_id="paper",
                pdf_page=3,
                chunk_id="chunk-1",
                passage="A representative evidence sentence from this source.",
                citation="Author, title, journal",
                doi="10.0000/example",
                licence="CC BY 4.0",
                scope="general",
            )],
            warnings=["Read this passage before relying on it."],
        )
        recommendation = assemble_recommendation(
            provenances=[Provenance(origin=DataOrigin.AI4I_SYNTHETIC)],
            failure_prediction=FailurePrediction(
                risk_score=0.8, alert=True, threshold=0.725
            ),
            rul_prediction=None,
            failure_explanation=None,
            bearing_health=None,
            evidence=evidence,
        )

        self.assertTrue(recommendation.requires_human_approval)
        self.assertEqual(recommendation.status, "assembled")
        self.assertIn("closest evidence, verify before acting", recommendation.statements)
        self.assertTrue(any("SIMULATED DATA" in label
                            for label in recommendation.provenance_labels))
        self.assertIn("10.0000/example", recommendation.citations[0])


if __name__ == "__main__":
    unittest.main()
