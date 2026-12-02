"""Per-component and end-to-end latency aggregation."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from src.agents.contracts import LatencyReport, LatencySummary, WorkflowOutput


class LatencyCollector:
    def __init__(self, *, warmup_runs: int, measured_runs: int) -> None:
        if warmup_runs < 0:
            raise ValueError("warmup_runs cannot be negative")
        if measured_runs < 1:
            raise ValueError("measured_runs must be positive")
        self.warmup_runs = warmup_runs
        self.measured_runs = measured_runs
        self._totals: list[float] = []
        self._samples: dict[str, list[float]] = defaultdict(list)
        self._skipped: dict[str, int] = defaultdict(int)

    def record(self, output: WorkflowOutput) -> None:
        if len(self._totals) >= self.measured_runs:
            raise ValueError("more workflow runs recorded than configured")
        self._totals.append(output.total_duration_ms)
        self._samples["workflow"].append(output.total_duration_ms)
        for component in output.components:
            if component.attempts > 0:
                self._samples[component.component].append(component.duration_ms)
            else:
                self._skipped[component.component] += 1

    def report(self) -> LatencyReport:
        if len(self._totals) != self.measured_runs:
            raise ValueError(
                f"expected {self.measured_runs} measured runs, got {len(self._totals)}"
            )
        summaries = []
        for name, values in sorted(self._samples.items()):
            summaries.append(LatencySummary(
                component=name,
                sample_count=len(values),
                median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)),
                skipped_count=self._skipped[name],
            ))
        for name, skipped_count in sorted(self._skipped.items()):
            if name not in self._samples:
                summaries.append(LatencySummary(
                    component=name,
                    sample_count=0,
                    median_ms=0.0,
                    p95_ms=0.0,
                    skipped_count=skipped_count,
                ))
        return LatencyReport(
            warmup_runs=self.warmup_runs,
            measured_runs=self.measured_runs,
            summaries=summaries,
        )
