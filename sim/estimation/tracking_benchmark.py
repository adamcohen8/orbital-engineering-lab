"""Pair physical orbit-determination results without interpolation or unit inference.

The input contract is intentionally strict. A numerical comparison is meaningful
only after the caller reconciles time systems, state origins, observables, and
units. Agreement between software packages does not establish flight accuracy.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import numpy as np
from scipy.linalg import eigvalsh

# Cartesian arrays use km and seconds throughout, including covariance blocks.
_SHAPES = {
    "acceleration_km_s2": (3,),
    "state_km_km_s": (6,),
    "estimate_km_km_s": (6,),
    "range_km": (),
    "doppler_hz": (),
    "phase_cycles": (),
    "sequential_range_ru": (),
    "covariance_km_km_s": (6, 6),
}
_REQUIRED = frozenset({"producer", "version", "origin", "axes", "time_scale", "epoch", "case", "samples"})
_OPTIONAL = frozenset({"runtime_s", "platform", "source_sha256"})


def _number_array(values, label):
    x = np.asarray(values)
    if x.dtype.kind not in "ifu" or not x.size or not np.isfinite(x).all():
        raise ValueError(f"Expected finite numeric {label}")
    return np.asarray(x, dtype=float)


def _read(packet):
    if not isinstance(packet, Mapping) or set(packet) - _REQUIRED - _OPTIONAL or _REQUIRED - set(packet):
        raise ValueError("Missing or unknown benchmark metadata")
    for key in _REQUIRED - {"samples"}:
        if not isinstance(packet[key], str) or not packet[key].strip():
            raise ValueError(f"Expected a nonempty benchmark {key}")
    if "source_sha256" in packet:
        digest = packet["source_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
            raise ValueError("Invalid benchmark source_sha256")
    if "runtime_s" in packet or "platform" in packet:
        t = _number_array(packet.get("runtime_s"), "runtime")
        if t.ndim or t <= 0 or not isinstance(packet.get("platform"), str) or not packet["platform"].strip():
            raise ValueError("Benchmark timing requires positive runtime_s and platform")
    rows = packet["samples"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Benchmark samples must be a nonempty list")
    keyed = {}
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {"kind", "epoch_s", "channel", "value"}:
            raise ValueError("Expected kind, epoch_s, channel and value on every benchmark sample")
        kind, channel = row["kind"], row["channel"]
        if not isinstance(kind, str) or kind not in _SHAPES:
            raise ValueError("Unsupported benchmark quantity or units")
        if not isinstance(channel, str) or not channel.strip():
            raise ValueError("Expected a nonempty signal, component or arc channel")
        t = _number_array(row["epoch_s"], "epoch offset")
        value = _number_array(row["value"], kind)
        if t.ndim or value.shape != _SHAPES[kind]:
            raise ValueError(f"Invalid benchmark epoch or shape for {kind}")
        key = (kind, channel, float(t))
        if key in keyed:
            raise ValueError(f"Duplicate benchmark sample {key}")
        if kind == "covariance_km_km_s":
            if not np.allclose(value, value.T, rtol=1e-12, atol=0.0):
                raise ValueError("Expected symmetric state covariance")
            try:
                np.linalg.cholesky(value)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Expected positive definite state covariance") from exc
        keyed[key] = value
    return keyed


def _identity(packet, samples):
    info = {k: v for k, v in packet.items() if k != "samples"}
    data = [(key, a.tolist()) for key, a in sorted(samples.items())]
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    return {**info, "samples_sha256": hashlib.sha256(encoded).hexdigest()}


def _metrics(values):
    absolute = np.abs(values)
    return {
        "rms": float(np.sqrt(np.mean(np.square(values)))),
        "median_absolute": float(np.median(absolute)),
        "p95_absolute": float(np.percentile(absolute, 95)),
        "max_absolute": float(np.max(absolute)),
    }


def compare_tracking_benchmarks(candidate: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, Any]:
    """Compare fully paired sample sets in a common physical convention.

    The case names a pre-agreed input and model contract. Channel identifies
    the force component, state arc, or signal path and count convention.
    Epoch offsets are SI seconds relative to the named epoch and scale.
    For covariance, generalized eigenvalues give extrema of the variance
    ratio over *all* state directions, keeping km and km/s distinct. This
    compares shapes and scales without assuming independent estimate errors.
    """
    left, right = _read(candidate), _read(reference)
    for key in ("case", "origin", "axes", "time_scale", "epoch"):
        if candidate[key] != reference[key]:
            raise ValueError(f"Benchmark {key} mismatch")
    if left.keys() != right.keys():
        raise ValueError("Benchmark sample identities differ, reconcile epochs, units and channels")
    groups = []
    for kind, channel in sorted({key[:2] for key in left}):
        keys = sorted(key for key in left if key[:2] == (kind, channel))
        a, b = (np.stack([d[key] for key in keys]) for d in (left, right))
        if kind == "covariance_km_km_s":
            ratios = np.stack([eigvalsh(x, y) for x, y in zip(a, b)])
            metrics = {"min_variance_ratio": float(ratios.min()), "max_variance_ratio": float(ratios.max())}
        elif kind in {"state_km_km_s", "estimate_km_km_s"}:
            delta = a - b
            metrics = {
                "position_km": _metrics(np.linalg.norm(delta[:, :3], axis=1)),
                "velocity_km_s": _metrics(np.linalg.norm(delta[:, 3:], axis=1)),
            }
        elif kind == "acceleration_km_s2":
            metrics = _metrics(np.linalg.norm(a - b, axis=1))
        else:
            metrics = {**_metrics(a - b), "signed_mean": float(np.mean(a - b))}
        groups.append(dict(kind=kind, channel=channel, count=len(keys), metrics=metrics))
    result = {
        "schema": "oel.tracking_benchmark.v1",
        "candidate": _identity(candidate, left),
        "reference": _identity(reference, right),
        "comparisons": groups,
        "scope": "paired_numerical_differences",
    }
    json.dumps(result, allow_nan=False)
    return result
