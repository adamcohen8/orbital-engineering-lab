"""Optional sub-hour catalog screen with a separate explicit extrapolation bound."""

from __future__ import annotations

from itertools import groupby

import numpy as np

from sim.analysis.conjunction_geometry import StateHistory, refine_time_of_closest_approach
from sim.data_io.time import at, format_time

from .catalog_pair import MODES, states

STEP = 30


def _indices(rows, grid, mode, bound):
    """Vectorized equivalent of catalog_pair.select on sorted usable epochs."""
    if not rows:
        return np.full(len(grid), -1)
    epochs = np.array([r["time_s"] for r in rows])
    prev = epochs.searchsorted(grid, side="right") - 1
    after = epochs.searchsorted(grid)
    if mode == "nearest":
        before = np.maximum(prev, 0)
        following = np.minimum(after, len(rows) - 1)
        idx = np.where(np.abs(grid - epochs[before]) <= np.abs(epochs[following] - grid), before, following)
    else:
        idx = prev if mode == "prior" else after
    age = np.abs(grid - epochs[np.clip(idx, 0, len(rows) - 1)])
    return np.where((idx < 0) | (idx >= len(rows)) | (age > bound), -1, idx)


def _screen(rows, grid, mode, bound, anchor, review_age):
    choices = zip(*[_indices(group, grid, mode, bound) for group in rows], strict=True)
    best = None
    count = 0
    # No interpolation across a fit switch, an unsupported interval or the study boundary.
    for (i, j), block in groupby(enumerate(choices), key=lambda x: x[1]):
        if min(i, j) < 0:
            continue
        times = grid[[k for k, _ in block]]
        count += len(times)
        fits = (rows[0][i], rows[1][j])
        x, y = [states(r, times) for r in fits]
        k = int(np.argmin(np.linalg.norm(x[:, :3] - y[:, :3], axis=1)))
        t = float(times[k])
        interior = 0 < k < len(times) - 1
        if interior:
            span = slice(k - 1, k + 2)
            tracks = [StateHistory.from_arrays(times[span], s[span]) for s in (x, y)]
            t = refine_time_of_closest_approach(*tracks, numeric_backend="python")["time_s"]
        # Evaluate OGP at the proposal itself, retaining TEME throughout.
        delta = states(fits[0], [t])[0] - states(fits[1], [t])[0]
        if np.linalg.norm(delta[:3]) > np.linalg.norm(x[k, :3] - y[k, :3]):
            t, delta = float(times[k]), x[k] - y[k]
        distance = float(np.linalg.norm(delta[:3]))
        if best is None or distance < best["range_km"]:
            ages = [t - r["time_s"] for r in fits]
            best = dict(
                time_s=t,
                utc=format_time(at(anchor, t)),
                range_km=distance,
                speed_km_s=float(np.linalg.norm(delta[3:])),
                age_s=ages,
                beyond_review_age=max(map(abs, ages)) > review_age,
                edge=not interior,
            )
    return dict(supported=count, candidate=best)


def screen(rows, start, end, bound, anchor, review_age):
    grid = np.arange(start, end, STEP, dtype=float)
    grid = grid[grid < end]
    return dict(
        step_s=STEP,
        requested=len(grid),
        max_age_s=bound,
        **{m: _screen(rows, grid, m, bound, anchor, review_age) for m in MODES},
        limits="Sampled search with local refinement only. Edge candidates and gaps may hide closer passes. Beyond-age extrapolations are sensitivity tests only. No physical miss distance or probability.",
    )
