"""Geometric checks for a fixed pinhole and an asymmetric emissive triad."""

import numpy as np

from sim.ril.camera import PERIOD_NS, Capture, features, project


def check(camera):
    cases = [
        (0.0, 0.0, 0.5, 0.0),
        (0.17, 0.09, 0.7, 0.0),
        (-0.17, -0.09, 0.7, 0.0),
        (0.06, -0.065, 0.55, np.pi / 2),
        (-0.03, 0.07, 0.6, -np.pi / 2),
        (0.02, -0.02, 0.64, np.pi),
        (0.31, 0.0, 0.5, 0.0),
        (0.0, 0.0, -0.5, 0.0),
        (0.0, 0.0, 0.5, 0.0),
    ]
    errors = []
    failed = []
    for i, (x, y, z, angle) in enumerate(cases):
        m = np.eye(4)
        c, s = np.cos(angle), np.sin(angle)
        m[:3, :3] = [[c, s, 0], [s, -c, 0], [0, 0, -1]]
        m[:3, 3] = x, y, z
        capture = Capture("fixture", "1", i, i * PERIOD_NS)
        if camera.request(capture, m, occluded=i == 8) != "pending":
            raise RuntimeError("Fixture submission failed")
        status, rgb, _ = camera.receive()
        if status != "valid":
            raise RuntimeError(status)
        centers = features(rgb)
        if i < 6 and centers is not None:
            errors.extend(np.linalg.norm(project(m) - centers, axis=1).tolist())
        elif i < 6 or rgb.any():
            failed.append(i)
    rms = float(np.sqrt(np.mean(np.square(errors)))) if errors else None
    result = dict(
        cases=len(cases), points=len(errors), visibility_errors=failed, rms_px=rms, max_px=max(errors, default=None)
    )
    if failed or rms > 0.45 or max(errors) > 0.8:
        raise RuntimeError(f"Projection failed {result}")
    return result
