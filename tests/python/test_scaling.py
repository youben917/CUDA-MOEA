"""Contracts for the compact DTLZ output and the composable selectors."""

from pathlib import Path
import struct
import tempfile
import unittest

import torch

import cuda_moea as cm


class ResultTests(unittest.TestCase):
    def test_file_backed_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "shape.csv").write_text("capacity,objectives,active,references\n4,3,2,3\n")
            (path / "generations.csv").write_text("generation,ms\n1,2\n2,4\n")
            snapshot = path / "fitness.f32"
            snapshot.write_bytes(struct.pack("8f", 1, 2, 3, 4, 5, 6, 0, 0))
            result = cm.DTLZResult.from_directory(path)
            self.assertEqual((result.capacity, result.reference_count, result.active_count), (4, 3, 2))
            self.assertEqual(result.mean_ms, 3)
            self.assertEqual(result.objectives.tolist(), [[1, 3, 5], [2, 4, 6]])
            self.assertEqual(result.constraints.tolist(), [0, 0])
            result.objectives[0, 0] = 99
            self.assertEqual(cm.DTLZResult.from_directory(path).objectives[0, 0].item(), 1)
            snapshot.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "byte count"):
                cm.DTLZResult.from_directory(path)

    def test_validate_before_launch(self):
        self.assertEqual(cm.CSDP().dimension, 7)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                cm.run_dtlz("NSGA3", output_dir=directory)
            for options in [{"dimension": 2}, {"population_size": 7}, {"max_generations": 0},
                            {"problem": "DTLZ8"}, {"seed": -1}, {"objectives": 0}]:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    cm.run_dtlz("RVEA", output_dir=Path(directory) / "run", **options)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
class GPUScalingTests(unittest.TestCase):
    def test_packaged_runners(self):
        with tempfile.TemporaryDirectory() as directory:
            for algorithm in ("NSGA3", "RVEA"):
                with self.subTest(algorithm=algorithm):
                    out = cm.run_dtlz(algorithm, "DTLZ2", output_dir=Path(directory) / algorithm,
                                      population_size=256, dimension=31, objectives=3,
                                      max_generations=4, print_progress=False)
                    self.assertEqual(out.capacity, 256)
                    self.assertEqual(len(out.generation_ms), 4)
                    self.assertGreater(out.mean_ms, 0)
                    self.assertEqual(out.objectives.shape, (out.active_count, 3))
                    self.assertTrue(torch.isfinite(out.objectives).all())
                    self.assertTrue((out.objectives.norm(dim=1) >= 1 - 1e-5).all())
                    self.assertFalse(out.constraints.any())

    def test_objectives_follow_decisions(self):
        for cls in (cm.NSGA3, cm.RVEA):
            for m in (2, 3, 9, 17):
                with self.subTest(algorithm=cls.__name__, m=m):
                    algo = cls(population_size=128, max_generations=3, seed=2887,
                               problem=cm.DTLZ2(dimension=m+12, objectives=m),
                               enable_warmup=False, print_progress=False)
                    result = algo.run()
                    active = result.active_count
                    self.assertTrue(0 < active <= 128)
                    x = result.variables[:active].cpu().double()
                    y = result.objectives[:active].cpu()
                    self.assertTrue(torch.isfinite(x).all())
                    self.assertFalse(result.constraints[:active].any())
                    theta = x[:, :m-1] * (torch.pi / 2)
                    g = 1 + (x[:, m-1:] - .5).square().sum(dim=1)
                    columns = []
                    for k in range(m):
                        item = g * theta[:, :m-k-1].cos().prod(dim=1)
                        if k:
                            item *= theta[:, m-k-1].sin()
                        columns.append(item)
                    expected = torch.stack(columns, dim=1)
                    torch.testing.assert_close(y.double(), expected, rtol=3e-5, atol=2e-6)
                    # Compare against a small independent pairwise CPU oracle.
                    weak = (y[:, None, :] <= y[None, :, :]).all(dim=2)
                    strict = (y[:, None, :] < y[None, :, :]).any(dim=2)
                    front = (~(weak & strict).any(dim=0)).nonzero().flatten()
                    aux = result.auxiliary_indices.cpu().flatten()
                    found = (aux == 0).nonzero().flatten() if cls is cm.NSGA3 else aux.sort().values
                    self.assertEqual(found.tolist(), front.tolist())

    def test_csdp_seven_variable_layout(self):
        # Verify that the CSDP evaluator reads the same rows the selector keeps.
        result = cm.RVEA(
            population_size=128, max_generations=3, seed=2887, problem=cm.CSDP(),
            enable_warmup=False, print_progress=False,
        ).run(copy=True)
        n = result.active_count
        self.assertGreater(n, 0)
        self.assertEqual(result.variables.shape[1], 7)
        x1, x2, x3, x4, x5, x6, x7 = result.variables[:n].cpu().double().T
        mass = (1.98 + 4.9*x1 + 6.67*x2 + 6.98*x3 + 4.01*x4
                + 1.78*x5 + .00001*x6 + 2.73*x7)
        force = 4.72 - .5*x4 - .19*x2*x3
        speed = (10.58 - .674*x1*x2 - .67275*x2 + 16.45 - .489*x3*x7 - .843*x5*x6) / 2
        expected = torch.stack([mass, force, speed], dim=1)
        torch.testing.assert_close(result.objectives[:n].cpu().double(), expected,
                                   rtol=1e-6, atol=1e-6)
        self.assertTrue(torch.isfinite(result.constraints[:n]).all())

    def test_reject_unsupported_problem_shapes(self):
        for problem in (cm.CSDP(8, 3), cm.DTLZ2(4, 5), cm.C2DTLZ2(12, 7)):
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                cm.NSGA3(population_size=32, max_generations=1, problem=problem,
                         enable_warmup=False, print_progress=False).initialize()


if __name__ == "__main__":
    unittest.main()
