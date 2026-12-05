"""Strict field readers for spacecraft resource specifications."""

import math

import numpy as np


def _mapping(value, path, allowed):
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a mapping")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"{path}: unknown fields {sorted(unknown, key=repr)}")
    return dict(value)


def _number(data, key, path, default=None, *, low=0.0, high=None, positive=False):
    value = data.get(key, default)
    message = f"{path}.{key} must be a finite number"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(message)
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(value):
        raise ValueError(message)
    if value < low or (positive and value <= low) or (high is not None and value > high):
        raise ValueError(f"{path}.{key} outside allowed range")
    data[key] = value
    return value


def _normal_body(value, path):
    message = f"{path} must be a finite nonzero 3-vector"
    try:
        normal = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if normal.shape != (3,) or not np.all(np.isfinite(normal)) or not np.any(normal):
        raise ValueError(message)
    scaled = normal / np.max(np.abs(normal))
    return (scaled / np.linalg.norm(scaled)).tolist()
