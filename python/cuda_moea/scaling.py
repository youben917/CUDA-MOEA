"""Standalone DTLZ runs with file-backed active objectives and generation timings."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
import subprocess

import torch


@dataclass(frozen=True)
class DTLZResult:
    """Live rows only. Objectives and constraints are CPU views of fitness.f32."""

    directory: Path
    capacity: int
    reference_count: int
    active_count: int
    objectives: torch.Tensor
    constraints: torch.Tensor
    generation_ms: tuple[float, ...]

    @property
    def mean_ms(self) -> float:
        return math.fsum(self.generation_ms) / len(self.generation_ms)

    @classmethod
    def from_directory(cls, directory: str | Path) -> DTLZResult:
        """Read a completed --output directory without copying all rows into RAM."""
        folder = Path(directory)
        with (folder / "shape.csv").open(newline="") as file:
            shape, = csv.DictReader(file)
        n, m, active, refs = (int(shape[key]) for key in
                              ("capacity", "objectives", "active", "references"))
        if not (0 < active <= n and m > 0 and refs > 0):
            raise ValueError("Invalid DTLZ output dimensions")
        with (folder / "generations.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        times = tuple(float(row["ms"]) for row in rows)
        if (not times or not all(math.isfinite(t) and t >= 0 for t in times)
                or any(int(row["generation"]) != i for i, row in enumerate(rows, 1))):
            raise ValueError("Invalid DTLZ generation times")
        path = folder / "fitness.f32"
        size = (m + 1) * active
        if path.stat().st_size != 4 * size:
            raise ValueError("Incorrect fitness.f32 byte count")
        data = torch.from_file(str(path), shared=False, size=size, dtype=torch.float32,
                               device="cpu").view(m + 1, active)
        return cls(folder, n, refs, active, data[:m].T, data[m], times)


def run_dtlz(algorithm: str, problem: str = "DTLZ2", *, output_dir: str | Path,
             population_size: int = 16384, dimension: int = 500, objectives: int = 3,
             max_generations: int = 4001, seed: int = 2887, low_memory: bool = False,
             print_progress: bool = True) -> DTLZResult:
    """Run the packaged single-GPU optimizer in a separate process.

    Use a new output directory. The executable uses the first visible GPU,
    inheriting CUDA_VISIBLE_DEVICES. RVEA uses the exact requested capacity.
    Both runners select one-matrix replay automatically when necessary and
    supported. Set low_memory=True to request it explicitly.
    """
    name = algorithm.lower().replace("-", "")
    if name not in {"nsga3", "rvea"}:
        raise ValueError("algorithm must be NSGA3 or RVEA")
    problem = problem.upper()
    if problem not in {f"DTLZ{i}" for i in range(1, 8)}:
        raise ValueError("problem must be DTLZ1 through DTLZ7")
    for key, number in (("population_size", population_size), ("dimension", dimension),
                        ("objectives", objectives), ("max_generations", max_generations),
                        ("seed", seed)):
        if type(number) is not int or not (0 if key == "seed" else 1) <= number < 2**31:
            raise ValueError(f"Invalid {key} for a DTLZ run")
    if dimension < objectives or population_size < objectives or population_size % 2:
        raise ValueError("Use dimension >= objectives and even population_size >= objectives")
    folder = Path(output_dir)
    if folder.exists():
        raise FileExistsError(f"Please specify a new output directory: {folder}")
    runner = Path(__file__).parent / "bin" / f"cuda_{name}"
    args = [str(runner), "--problem", problem, "--N", str(population_size),
            "--M", str(objectives), "--D", str(dimension), "--seed", str(seed),
            "--N_iter", str(max_generations), "--N_prt", str(min(100, max_generations)),
            "--output", str(folder)]
    if name == "rvea":
        args.append("--exact-N")
    if low_memory:
        args.append("--low-memory")
    proc = subprocess.run(args, stdout=None if print_progress else subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True)
    if proc.returncode:
        message = proc.stderr.strip() or (proc.stdout or "").strip()
        raise RuntimeError(f"{runner.name} exited with {proc.returncode} {message}")
    result = DTLZResult.from_directory(folder)
    if (result.capacity != population_size or result.objectives.shape[1] != objectives
            or len(result.generation_ms) != max_generations):
        raise RuntimeError("The DTLZ output does not match the requested run")
    return result
