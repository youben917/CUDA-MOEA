"""Small independent checks for the offline first front, IGD and two HV boxes."""

import itertools
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

try:
    from .evaluate import igd, reference
except ImportError:
    from evaluate import igd, reference


def exact_grid_hv(points, ref):
    """Count disjoint elementary boxes. Only suitable for tiny test cases."""
    ref = np.array(ref)
    inside = points[(points < ref).all(axis=1)].astype(np.float64)
    axes = [np.unique(np.r_[col, limit]) for col, limit in zip(inside.T, ref)]
    indices = [range(len(axis) - 1) for axis in axes]
    volume = 0.
    for index in itertools.product(*indices):
        corner = [axis[j] for j, axis in zip(index, axes)]
        if (inside <= corner).all(axis=1).any():
            volume += np.prod([axis[j + 1] - axis[j] for j, axis in zip(index, axes)])
    return volume


class MetricsTests(unittest.TestCase):
    def test_front_and_hypervolume(self):
        rng = np.random.default_rng(916)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            executable, src, out = [directory / name for name in ("front", "fitness", "unique")]
            subprocess.run(["c++", "-O2", "-std=c++17", str(Path(__file__).with_name("front.cpp")),
                            "-o", str(executable)], check=True)
            refs = [(.875, .625, .75), (1.25, 1., 1.2)]
            for n in (1, 3, 16, 30, 100):
                points = rng.integers(0, 13, (n, 3)).astype(np.float32) / 8
                points[-1] = points[0]  # duplicates and shared coordinates
                np.vstack((points.T, np.zeros(n, np.float32))).tofile(src)
                line = subprocess.check_output([executable, src, out, *map(str, sum(refs, ()))],
                                               text=True)
                count, live, unique, hv, wide = line.split()
                weak = (points[:, None, :] <= points[None, :, :]).all(axis=2)
                strict = (points[:, None, :] < points[None, :, :]).any(axis=2)
                expected = points[~(weak & strict).any(axis=0)]
                first = np.unique(expected, axis=0)
                self.assertEqual(tuple(map(int, (count, live, unique))), (n, len(expected), len(first)))
                np.testing.assert_array_equal(np.fromfile(out, np.float32).reshape(-1, 3), first)
                for measured, box in zip((hv, wide), refs):
                    self.assertAlmostEqual(float(measured), exact_grid_hv(points, box), places=11)

    def test_known_front_geometry(self):
        for problem in range(1, 8):
            pts = reference(problem, 512)
            self.assertEqual(pts.shape, (512, 3))
            self.assertTrue((pts >= 0).all())
            if problem == 1:
                np.testing.assert_allclose(pts.sum(axis=1), .5)
            elif problem <= 6:
                np.testing.assert_allclose(np.linalg.norm(pts, axis=1), 1)
                if problem >= 5:
                    np.testing.assert_array_equal(pts[:, 0], pts[:, 1])
            else:
                xy = pts[:, :2]
                self.assertTrue(((xy <= .251411836) |
                                 ((xy >= .631626531) & (xy <= .859400856))).all())
                np.testing.assert_allclose(pts[:, 2] + (xy * (1 + np.sin(3 * np.pi * xy))).sum(axis=1), 6)
            self.assertEqual(igd(pts, pts, 1), (0., 0.))

    def test_nearest_neighbor_pruning(self):
        rng = np.random.default_rng(917)
        pts = np.vstack((rng.random((7, 3)), rng.uniform(2, 20, (65536, 3)))).astype(np.float32)
        targets = reference(2, 13)
        brute = np.linalg.norm(pts[None, :, :] - targets[:, None, :], axis=2).min(axis=1)
        np.testing.assert_allclose(igd(pts, targets, 1), [brute.mean(), np.quantile(brute, .95)])


if __name__ == "__main__":
    unittest.main()
