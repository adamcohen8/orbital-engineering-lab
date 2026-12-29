import unittest

import numpy as np

from sim.utils.ground_track import (
    _split_ground_track_dateline,
    ground_track_from_eci_history,
    split_ground_track_dateline,
)


class GroundTrackTests(unittest.TestCase):
    def test_ground_track_shapes_and_ranges(self):
        t = np.array([0.0, 10.0, 20.0], dtype=float)
        r = np.array(
            [
                [7000.0, 0.0, 0.0],
                [0.0, 7000.0, 0.0],
                [-7000.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        lat, lon, alt = ground_track_from_eci_history(r_eci_hist_km=r, t_s=t, jd_utc_start=2451545.0)
        self.assertEqual(lat.shape, (3,))
        self.assertEqual(lon.shape, (3,))
        self.assertEqual(alt.shape, (3,))
        self.assertTrue(np.all(lat <= 90.0) and np.all(lat >= -90.0))
        self.assertTrue(np.all(lon <= 180.0) and np.all(lon >= -180.0))

    def test_near_polar_ground_track_resolves_both_latitudes(self):
        lat_deg = np.array([89.9999998, -89.9999998])
        lat_rad = np.deg2rad(lat_deg)
        r = 7000.0 * np.column_stack((np.cos(lat_rad), np.zeros(2), np.sin(lat_rad)))
        lat, _, _ = ground_track_from_eci_history(r, np.zeros(2), jd_utc_start=2451545.0)
        np.testing.assert_allclose(lat, lat_deg, atol=1e-12, rtol=0.0)

    def test_split_dateline_inserts_nans(self):
        lon = np.array([170.0, 179.0, -179.0, -170.0], dtype=float)
        lat = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
        lo, la = split_ground_track_dateline(lon_deg=lon, lat_deg=lat, jump_threshold_deg=180.0)
        self.assertGreater(lo.size, lon.size)
        self.assertTrue(np.isnan(lo).any())
        self.assertTrue(np.isnan(la).any())

    def test_dateline_indices_and_coordinates_are_exact(self):
        # Adjacent crossings, exact threshold, signed zero, and a gap.
        lon = np.array([179.0, -179.0, 180.0, -0.0, np.nan, -178.0, 179.0])
        lat = np.array([-0.0, 12.0, np.nan, -3.0, 4.0, 5.0, -6.0])
        lon.view(np.uint64)[4] = 0x7FF8000000000037
        lo, la, indices = _split_ground_track_dateline(lon, lat, -180.0)
        np.testing.assert_array_equal(indices, [0, 2, 4, 5, 6, 7, 9])
        self.assertEqual(indices.dtype, np.dtype(int))
        for source, rendered in ((lon, lo), (lat, la)):
            expected = np.full(10, np.nan)
            expected[[0, 2, 4, 5, 6, 7, 9]] = source
            self.assertEqual(rendered.dtype, expected.dtype)
            self.assertEqual(rendered.tobytes(), expected.tobytes())

    def test_dateline_no_crossings_and_invalid_lengths(self):
        for size in (0, 1, 3):
            lon = np.arange(size, dtype=float)
            lat = -lon
            lo, la, indices = _split_ground_track_dateline(lon, lat)
            np.testing.assert_array_equal(indices, np.arange(size))
            for source, rendered in ((lon, lo), (lat, la)):
                self.assertFalse(np.shares_memory(source, rendered))
                self.assertEqual(rendered.tobytes(), source.tobytes())
        with self.assertRaisesRegex(ValueError, "must have same length"):
            split_ground_track_dateline(lon, lat[:-1])

    def test_dateline_preserves_scalar_error_policy(self):
        lon = np.array([np.inf, np.inf, 1.0])
        with np.errstate(invalid="raise"):
            with self.assertRaisesRegex(FloatingPointError, "scalar subtract"):
                split_ground_track_dateline(lon, np.zeros(3))
        with np.errstate(invalid="ignore"):
            _, _, indices = _split_ground_track_dateline(lon, np.zeros(3))
        np.testing.assert_array_equal(indices, [0, 1, 3])


if __name__ == "__main__":
    unittest.main()
