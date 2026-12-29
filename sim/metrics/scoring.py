from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.core.models import SimLog
from sim.metrics.engagement import _pair_metrics


@dataclass(frozen=True)
class ScoreSummary:
    min_separation_km: float
    controller_overruns: dict[str, int]
    mean_runtime_ms: dict[str, float]
    p95_runtime_ms: dict[str, float]
    jitter_ms: dict[str, float]


def compute_scores(log: SimLog) -> ScoreSummary:
    object_ids = sorted(log.truth_by_object.keys())

    min_sep, _ = _pair_metrics(log, object_ids)

    overruns = {}
    mean_runtime = {}
    p95_runtime = {}
    jitter = {}
    for oid in object_ids:
        # The first log row is the initial state and is excluded from runtime
        # statistics. A zero-duration or otherwise single-row run therefore
        # has no measured controller samples; return finite zero metrics
        # instead of asking NumPy for statistics on an empty array.
        runtime = np.asarray(log.controller_runtime_ms_by_object[oid], dtype=float).reshape(-1)
        skipped = np.asarray(log.controller_skipped_by_object[oid], dtype=bool).reshape(-1)
        rt = runtime[1:] if runtime.size > 1 else np.empty(0, dtype=float)
        # A controller may leave an invalid timing sample when a run is
        # interrupted or a timing source is unavailable.  Keep the score
        # finite and let the remaining measured samples determine the
        # summary instead of propagating NaN/inf through every statistic.
        rt = rt[np.isfinite(rt)]
        skip = skipped[1:] if skipped.size > 1 else np.empty(0, dtype=bool)
        overruns[oid] = int(np.sum(skip))
        if rt.size == 0:
            mean_runtime[oid] = 0.0
            p95_runtime[oid] = 0.0
            jitter[oid] = 0.0
        else:
            mean_runtime[oid] = float(np.mean(rt))
            p95_runtime[oid] = float(np.percentile(rt, 95.0))
            jitter[oid] = float(np.std(rt))

    return ScoreSummary(
        min_separation_km=min_sep,
        controller_overruns=overruns,
        mean_runtime_ms=mean_runtime,
        p95_runtime_ms=p95_runtime,
        jitter_ms=jitter,
    )
