"""Replay Vallado et al., AIAA 2006-6753, from the optional validation package.

https://celestrak.org/publications/AIAA/2006-6753/
Read the printed TEME vectors directly, independently of the library's runtime.
"""

from importlib.resources import files

import numpy as np
import pytest

from sim.dynamics.orbit.ogp import ogp_propagate_teme_batch_reference, ogp_propagate_teme_batch_rust
from sim.dynamics.orbit.tle import parse_tle_lines

api = pytest.importorskip("sgp4.api")

# Equivalent failure descriptions in native and Python OGP dispatchers.
_ERROR_MARKERS = {
    1: ("before adding third-body perturbations", "propagated orbit became invalid"),
    3: ("after adding third-body perturbations", "error code 3"),
    4: ("semi-latus rectum is negative", "error code 4"),
    6: ("error code 6",),
}


def _archive():
    source = files("sgp4")
    lines = iter(source.joinpath("SGP4-VER.TLE").read_text(encoding="ascii").splitlines())
    pairs = [(line, next(lines)) for line in lines if line.startswith("1 ")]
    # Preserve block order. Satellite 20413 has two different test schedules.
    blocks = []
    for row in source.joinpath("tcppver.out").read_text(encoding="ascii").splitlines():
        fields = row.split()
        if fields[1] == "xx":
            blocks.append((int(fields[0]), []))
        else:
            blocks[-1][1].append([float(x) for x in fields[:7]])
    assert len(pairs) == len(blocks) == 33
    for (line1, extended), (number, rows) in zip(pairs, blocks, strict=True):
        assert int(line1[2:7]) == number
        _, end, step = map(float, extended[69:].split())
        yield line1, extended[:69], end, step, np.array(rows)


@pytest.mark.parametrize("propagate", [ogp_propagate_teme_batch_rust, ogp_propagate_teme_batch_reference])
def test_vallado_archived_teme_states_and_first_errors(propagate):
    matched = 0
    errors = []
    for line1, line2, end, step, rows in _archive():
        # The deliberately invalid 3333x records retain stale checksums.
        element = parse_tle_lines(line1, line2)
        if element.norad_number == "33334":
            # At this failed epoch the historical output repeats the previous
            # satellite's last vector. It must never count as a valid state.
            assert rows.shape == (1, 7) and rows[0, 0] == 0
            rows = rows[:0]
        offsets = rows[:, 0].tolist()
        n = len(offsets)
        code = 0
        if not offsets or offsets[-1] < end:
            # The printed ephemeris stops just before the first invalid row.
            failed = offsets[-1] + step if offsets else 0.0
            code, _, _ = api.Satrec.twoline2rv(line1, line2, api.WGS72).sgp4_tsince(failed)
            errors.append((element.norad_number, code))
            offsets.append(failed)

        batch = propagate([element], offsets)
        np.testing.assert_array_equal(batch.success[0], np.arange(len(offsets)) < n, err_msg=line1)
        np.testing.assert_array_equal(batch.position_teme_km[0, n:], 0.0)
        np.testing.assert_array_equal(batch.velocity_teme_km_s[0, n:], 0.0)
        if code:
            message = batch.errors[0, n]
            assert any(marker in message for marker in _ERROR_MARKERS[code]), message
        # Published precision is 1e-8 km and 1e-9 km/s. Allow 1 mm for
        # accumulated phase roundoff on the separate 3.5-year stress arc.
        position_atol = 1e-6 if end > 1_000_000 else 2e-8
        np.testing.assert_allclose(
            batch.position_teme_km[0, :n], rows[:, 1:4], rtol=0, atol=position_atol, err_msg=line1
        )
        np.testing.assert_allclose(batch.velocity_teme_km_s[0, :n], rows[:, 4:7], rtol=0, atol=2e-9, err_msg=line1)
        matched += n

    assert matched == 666
    assert errors == [("22312", 1), ("28350", 1), ("28872", 6), ("29141", 6), ("33333", 4), ("33334", 3), ("20413", 6)]
