<p align="center">
  <strong>Astra above!</strong><br>
  With thanks to <strong>OPENAI</strong> and <strong>TIBO</strong>.
</p>

<p align="center">
  <img src="assets/logo-astra.png" alt="CUDA-MOEA — Ultrafast &amp; Scaling-Up Population" width="724">
</p>

# CUDA-MOEA

English | [简体中文](README.zh-CN.md)

**A million candidates in milliseconds per generation on one GPU.** On DTLZ2
with 500 decision variables, three objectives and a population capacity of
**1,048,576**, CUDA-NSGA-III averaged **6.13 ms** per generation and CUDA-RVEA
**4.11 ms** over 4,001 generations on one RTX PRO 6000 Blackwell. These
averages use seed 2887 and exclude initialization and result export.

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/python-%E2%89%A53.9-blue)
![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.1-orange)
![License](https://img.shields.io/badge/license-MIT-green)

CUDA-MOEA 1.0.0 is the first stable release. Run DTLZ1–7 with `cm.run_dtlz`
or the standalone CUDA programs. For custom problems, `cm.NSGA3` and
`cm.RVEA` combine PyTorch operators with [native CUDA problems](docs/NATIVE_PROBLEMS.md).

[Install](#installation) · [Quick start](#quick-start) · [Python API](docs/API.md) · [DTLZ benchmark protocol](tests/benchmark/scaling/README.md)

## How large populations fit on one GPU

- **NSGA-III** ranks candidates without storing a list of dominance pairs.
  Association narrows the search on structured reference grids and retains
  a general fallback for other directions.
- **RVEA** packs survivors into an active prefix. On stretched three-objective
  grids, nearby directions tighten the search bounds before the usual FP32
  score comparison and deterministic ID tie-break.
- **Large populations** use wide decision offsets, shared scratch storage
  and optional single-matrix replay. At 2²⁵ rows and 500 variables, a single
  FP32 decision matrix occupies 62.5 GiB. Replay evaluates offspring in
  batches and reconstructs selected offspring from the same random draws,
  saving a second full matrix.

## Built-in components

| Category | Components |
| --- | --- |
| Algorithms | `NSGA3`, `RVEA` (plus generic `Algorithm`, `AlgorithmBuilder`) |
| Problems | `DTLZ1`–`DTLZ7`, `ConvexDTLZ2`, `C1DTLZ1`, `C1DTLZ3`, `C2DTLZ2`, `C2ConvexDTLZ2`, `C3DTLZ1`, `C3DTLZ4`, `CSDP` |
| Mating | `TournamentMating`, `RandomMating` |
| Crossover | `SBX` |
| Mutation | `PolynomialMutation`, `NoMutation` |
| Reference directions | `DasDennisDirections`, `AdaptiveRVEADirections`, `UserDefinedDirections` |
| Environmental selection | `NSGA3EnvironmentSelector`, `RVEAEnvironmentSelector` |
| Custom strategies | `PythonProblem`, `PythonMating`, `PythonCrossover`, `PythonMutation`, `PythonReferenceDirections`, `PythonEnvironmentSelector` |

## Requirements

- Python 3.9 or later
- A CUDA-enabled build of PyTorch 2.1 or later
- CUDA Toolkit (12.8 or later is recommended)
- CMake 3.24 or later
- A host compiler compatible with the selected PyTorch/CUDA toolchain
- OpenMP
- An NVIDIA GPU supported by that toolchain

PyTorch, the CUDA Toolkit and the host compiler must be ABI-compatible.
The standalone CUDA programs can run without Python or PyTorch.

## Installation

Build 1.0.0 from this checkout. If you only need the standalone DTLZ
programs, follow the [CUDA-only build](tests/benchmark/scaling/README.md)
to skip the PyTorch dependency.

### Install from a source checkout

From the repository root, in an environment that already contains a
CUDA-enabled PyTorch installation, run:

```bash
CMAKE_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9 \
  python -m pip install . --no-build-isolation
```

Replace `89` and `8.9` with the compute capability of the target GPU. Common
values:

| `CMAKE_CUDA_ARCHITECTURES` | Representative GPUs |
| ---: | --- |
| 80 | A100 |
| 86 | RTX 30 series |
| 89 | RTX 40 series |
| 90 | H100 / H200 |
| 100 | B100 / B200 |
| 120 | RTX 50 series, RTX PRO 6000 Blackwell |

For H100 or H200, set `CMAKE_CUDA_ARCHITECTURES=90` and
`TORCH_CUDA_ARCH_LIST=9.0`. For RTX PRO 6000 Blackwell use `120` and `12.0`.
See [NVIDIA compute capabilities](https://developer.nvidia.com/cuda/gpus).

For an editable development installation, replace `install .` with
`install -e .`.

Run `python -c "import cuda_moea as cm; print(cm.__version__)"` to verify
that the installed version is `1.0.0`.

## Quick start

### Run a DTLZ experiment

Choose a new output directory. The runner uses the first visible GPU and
returns the final active objectives, constraint violations and per-generation
times.

```python
import cuda_moea as cm

run = cm.run_dtlz(
    "NSGA3", "DTLZ2", output_dir="output/nsga3-dtlz2",
    population_size=16384, dimension=500, objectives=3,
    max_generations=4001, seed=2887,
)
print(run.active_count, run.objectives.shape, run.mean_ms)
```

Switch to `"RVEA"` and a fresh directory to run the other algorithm.
The composable API below supports
custom operators and generation-by-generation control. It has different
memory requirements and RVEA defaults.

### Compose PyTorch operators

```python
import cuda_moea as cm

algorithm = cm.NSGA3(
    population_size=1024,
    max_generations=500,
    problem=cm.DTLZ2(dimension=12, objectives=3),
    device="cuda:0",
    seed=2887,
)

result = algorithm.run(copy=True)
print(result.variables.shape)    # torch.Size([1024, 12])
print(result.objectives.shape)   # torch.Size([1024, 3])
print(result.constraints.shape)  # torch.Size([1024])
```

You can also advance the algorithm one generation at a time.

```python
algorithm.initialize()
while not algorithm.finished:
    algorithm.step()
result = algorithm.result()
```

Define custom objectives in `evaluate` using PyTorch tensor operations,
including neural network inference.

```python
import torch
import cuda_moea as cm

class MyProblem(cm.PythonProblem):
    def __init__(self):
        super().__init__(dimension=32, objectives=3,
                         lower_bounds=-1.0, upper_bounds=1.0)

    def evaluate(self, x, context):
        # x: (N, 32) CUDA tensor -> objectives: (N, 3) CUDA tensor
        return torch.stack([(x ** 2).sum(dim=1),
                            ((x - 0.5) ** 2).sum(dim=1),
                            ((x + 0.5) ** 2).sum(dim=1)], dim=1)

algorithm = cm.NSGA3(
    population_size=4096,
    max_generations=500,
    problem=MyProblem(),
    device="cuda:0",
)
result = algorithm.run()
```

## Examples and documentation

| Task | Resources |
| --- | --- |
| Run built-in problems | [NSGA-III on DTLZ1](examples/nsga3_torch.py) · [RVEA on constrained CSDP](examples/rvea_torch.py) |
| Customize problems or operators | [PyTorch neural network](examples/python_example.py) · [Native CUDA problems](docs/NATIVE_PROBLEMS.md) |
| Look up parameters and defaults | [Python API](docs/API.md) |
| Reproduce the study | [Protocol and metrics](tests/benchmark/scaling/README.md) |
| Build and validate | [Development guide](docs/DEVELOPMENT.md) · [Evaluation guide](tests/evaluation/README.md) |

## Upgrading to 1.0.0

`cm.NSGA3` and `cm.RVEA` continue to support custom operators and stepping
one generation at a time. The new `cm.run_dtlz` returns a `DTLZResult` with
file-backed final objectives, constraint violations and generation timings.

- Rebuild native problem plugins with the updated SDK.
- Check older CSDP configurations for seven variables and three objectives.
- `sparse_ratio` remains available for compatibility. The implicit ranker
  needs no dominance-pair buffer.

Run the Python tests from the repository root after installation. CUDA
tests are skipped when no GPU is available.

```bash
python -m unittest discover -s tests/python -v
```

## License

CUDA-MOEA is licensed under the [MIT License](LICENSE).
