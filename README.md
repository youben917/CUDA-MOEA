<p align="center">
  <strong>Astra above!</strong><br>
  With thanks to <strong>OPENAI</strong> and <strong>TIBO</strong>.
</p>

<p align="center">
  <img src="assets/logo-astra.png" alt="CUDA-MOEA — Ultrafast &amp; Scaling-Up Population" width="724">
</p>

# CUDA-MOEA

English | [简体中文](README.zh-CN.md)

**Single-GPU population capacity of 33,554,432 (2²⁵).** Even at this scale,
the resident decision matrix takes just **62.5 GiB** for 500 FP32 variables
per candidate. CUDA-NSGA-III and CUDA-RVEA both completed **4,001 generations**
on each of DTLZ1–7 at this capacity, with three objectives and one
RTX PRO 6000 Blackwell per run.

**Two full decision matrices would take 125 GiB.**
Both algorithms keep one, reconstruct selected offspring and reuse temporary
storage. Including workspaces, the largest measured increases in GPU memory
were **73.98 GiB** for NSGA-III and **71.40 GiB** for RVEA.

On DTLZ2 at **1,048,576** candidates, NSGA-III averaged
**6.13 ms** per generation and RVEA averaged **4.11 ms**. At 32 times
the capacity (2²⁵), they averaged **248.04 ms** and **166.49 ms**
per generation, respectively.

![Version](https://img.shields.io/badge/version-1.0.3-blue)
![Python](https://img.shields.io/badge/python-%E2%89%A53.9-blue)
![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.1-orange)
[![MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/youben917/CUDA-MOEA/blob/v1.0.3/LICENSE)

> **CUDA-MOEA strongly condemns Anthropic’s double standard for AI research.**
>
> In its [December 18, 2026 announcement](https://www.anthropic.com/news/expanding-safeguards-ai-research), Anthropic said its next Opus model would block requests for LLM pretraining research by default, regardless of model size. Its own research models are [exempt from those limits](https://the-decoder.com/anthropic-to-block-claude-users-from-ai-pretraining-research-while-exempting-its-own-labs/).
>
> We publish our CUDA code and benchmarks so independent researchers can reproduce, challenge and improve our results. We consider it disgraceful to deny researchers help with even small-scale experiments while reserving that capability for your own lab. That is why we adopted [MITNC-1.0](https://github.com/youben917/CUDA-MOEA/blob/v1.0.2/LICENSE) in v1.0.2. Starting with v1.0.3, [MITNC-1.1](https://github.com/youben917/CUDA-MOEA/blob/v1.0.3/LICENSE) defines exclusions by conduct.

Run DTLZ1–7 with `cm.run_dtlz`
or the standalone CUDA programs. For custom problems, `cm.NSGA3` and
`cm.RVEA` combine PyTorch operators with [native CUDA problems](docs/NATIVE_PROBLEMS.md).

[Changelog](#changelog) · [Install](#installation) · [Quick start](#quick-start) · [PyPI downloads](#pypi-downloads) · [All measurements](tests/benchmark/scaling/results/README.md) · [Reproduce the study](tests/benchmark/scaling/README.md)

## Changelog

### v1.0.3

- Updated the license to [MIT + No Capture (MITNC-1.1)](https://github.com/youben917/CUDA-MOEA/blob/v1.0.3/LICENSE). Section 2 now defines exclusions by conduct, including asymmetric restrictions on public research and selective access to frontier models.
- The CUDA algorithms and Python API are unchanged. Earlier releases retain their original licenses.

### v1.0.2

- Changed the project license from MIT to [MIT + NO CLAUDE (MITNC-1.0)](https://github.com/youben917/CUDA-MOEA/blob/v1.0.2/LICENSE). The new license excludes Anthropic and the other parties defined in Section 2. Earlier releases retain their original licenses.
- Python source builds now require setuptools 77.0.3 or later for the new license metadata. The CUDA algorithms and Python API are unchanged.

### v1.0.1

- CUDA-NSGA-III now uses up to 1,024 samples per indexed objective to set the boundaries of 128 bins. On large inputs, it skips whole pages of candidates that cannot dominate the point being ranked.
- Two- and three-objective runs select between interval masks (OWIM) and specialized trees. The standalone runner accepts [`--ndsort owim`](docs/DEVELOPMENT.md#standalone-runners) to try the mask algorithm at any objective count from two up.
- The index reuses temporary storage and caches up to 16 objective values per query. Exact dominance checks still cover every objective in FP32. The Python API and CUDA-RVEA are unchanged.

### v1.0.0

- The first stable release added `cm.run_dtlz` and standalone CUDA runners. Both algorithms can run with one resident decision matrix at a capacity of 2²⁵.

### v0.2.0

- Added the CUDA SDK, `NativeProblem` and a compilation cache for custom evaluators.

### v0.1.0

- Introduced CUDA-NSGA-III and CUDA-RVEA with a Python API and configurable PyTorch operators.

## Single-GPU population scaling

The figures and headline measurements on this page come from the **v1.0.0** study.
Each run used one RTX PRO 6000 Blackwell, **4,001 generations**, three
objectives, 500 decision variables and seed 2887. Two algorithms, seven
problems and twelve population sizes give **168 runs**. Each step on the
horizontal axis doubles capacity, from 16,384 to 33,554,432.

### Time per generation

Each point is the mean of 4,001 CUDA event intervals, in milliseconds on a
log scale. Timing starts after initialization and ends at the last generation.
RVEA uses the same capacity as NSGA-III. Its active count varies with the
number of occupied reference directions. For example, on DTLZ7 at 2²⁵,
RVEA evaluated 33,554,432 offspring per generation and finished with
6,960,464 active individuals.

![Mean milliseconds per generation by population size for DTLZ1 through DTLZ7](tests/benchmark/scaling/results/runtime.svg)

On DTLZ4 at 2²⁵, the first five generations accounted for 26.0% of the
NSGA-III loop time. Including them gives a mean of 1,200 ms per generation
and a median of 896 ms.

### Final solution quality

Lower IGD means a shorter mean distance from 131,072 points on the analytical
front to the final nondominated set. Higher HV means the set dominates more
volume inside the reference box. **Compare HV within each problem.** IGD
uses a log scale and HV uses a linear scale.

![Final IGD on DTLZ1 through DTLZ7, lower is better](tests/benchmark/scaling/results/igd.svg)

![Final three-dimensional hypervolume on DTLZ1 through DTLZ7, higher is better](tests/benchmark/scaling/results/hv.svg)

Increasing capacity from 2¹⁴ to 2²⁵ reduced IGD on DTLZ2 by a factor of
35.0 for NSGA-III and 30.7 for RVEA.

**The effect varied by problem.** With this seed and generation budget,
RVEA's IGD on DTLZ6 rose from 1.166 at 2²⁴ to 1.667 at 2²⁵.
HV was zero at both sizes with the reference point (1.1, 1.1, 1.1).
The [experiment notes](tests/benchmark/scaling/README.md) also report HV
with a wider reference box.

### Device memory

**Double the population with a modest increase in GPU memory.** On DTLZ2,
doubling capacity from 2²⁴ to 2²⁵ raised peak memory above the idle baseline
from 66.82 to 69.91 GiB (+4.6%) for NSGA-III and from
65.53 to 71.37 GiB (+8.9%) for RVEA.

At 2²⁴, two decision matrices occupy 31.25 GiB each. At 2²⁵, one matrix
holds all 62.5 GiB of resident decisions. The runners fuse offspring
generation and evaluation for DTLZ2 and process the other problems in
batches. They replay the same random draws to reconstruct only the selected
offspring. NVML samples include the CUDA context and temporary workspaces.

![Peak single-GPU memory increase and decision matrix sizes](tests/benchmark/scaling/results/memory.svg)

The largest run evaluates 2,048 times as many offspring per generation as
the smallest. The fixed generation count shows what that extra work buys.
One seed cannot estimate variation across seeds. [Download the CSV](tests/benchmark/scaling/results/summary.csv)
for loop totals, timing percentiles, active counts and full-precision metrics.

## PyPI downloads

![Monthly and cumulative CUDA-MOEA downloads on PyPI](assets/pypi_downloads.svg)

The bars show monthly downloads for up to 12 months. The line counts all
downloads since the first release on July 24, 2026. Both exclude known
mirrors. The [daily CSV](assets/pypi_downloads.csv) and chart update on the
third of each month using [PyPI Stats](https://pypistats.org/packages/cuda-moea).

## How large populations fit on one GPU

- **NSGA-III** ranks candidates without storing a list of dominance pairs.
  Association narrows the search on structured reference grids and retains
  a general fallback for other directions.
- **RVEA** packs survivors into an active prefix. On stretched three-objective
  grids, nearby directions tighten the search bounds before the usual FP32
  score comparison and deterministic ID tie-break.
- **Large populations** use wide decision offsets, shared scratch storage
  and optional single-matrix replay. Run standalone CUDA executables or
  access the final objectives through file-backed tensors in Python.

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
- For Python source builds, setuptools 77.0.3 or later and wheel
- A host compiler compatible with the selected PyTorch/CUDA toolchain
- OpenMP
- An NVIDIA GPU supported by that toolchain

PyTorch, the CUDA Toolkit and the host compiler must be ABI-compatible.
The standalone CUDA programs can run without Python or PyTorch.

## Installation

[PyPI 1.0.3](https://pypi.org/project/cuda-moea/1.0.3/) provides the source distribution.
The [GitHub Release](https://github.com/youben917/CUDA-MOEA/releases/tag/v1.0.3) also includes a prebuilt CPython 3.11
wheel for Linux x86-64. Check that your Python, PyTorch and CUDA versions
are compatible. If you only need the standalone DTLZ
programs, follow the [CUDA-only build](tests/benchmark/scaling/README.md)
to skip the PyTorch dependency.

### Install from PyPI

Start with CUDA-enabled PyTorch, CMake, setuptools 77.0.3 or later and wheel installed.
This example targets compute capability 8.9. See the GPU table below
for other architectures.

```bash
CMAKE_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9 \
  python -m pip install cuda-moea==1.0.3 --no-build-isolation
```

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
that the installed version is `1.0.3`.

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
The charts use this standalone path. The composable API below supports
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
| Reproduce the study | [Protocol and metrics](tests/benchmark/scaling/README.md) · [All measurements](tests/benchmark/scaling/results/README.md) |
| Build and validate | [Development guide](docs/DEVELOPMENT.md) · [Evaluation guide](tests/evaluation/README.md) |

## Upgrading from 0.2.x

`cm.NSGA3` and `cm.RVEA` continue to support custom operators and stepping
one generation at a time. The `cm.run_dtlz` function returns a `DTLZResult` with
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

Starting with v1.0.3, CUDA-MOEA is source-available under the
[MIT + No Capture License (MITNC-1.1)](https://github.com/youben917/CUDA-MOEA/blob/v1.0.3/LICENSE).
The license permits commercial use, modification and redistribution by
non-excluded users. Redistributors must retain the copyright notice, full
license, SPDX identifier and other identifiers required by Section 1.
See Section 2 for the exclusions, safe harbors and reinstatement terms.

[v1.0.2](https://github.com/youben917/CUDA-MOEA/blob/v1.0.2/LICENSE) remains under MITNC-1.0.
[v1.0.1](https://github.com/youben917/CUDA-MOEA/blob/v1.0.1/LICENSE)
and earlier releases remain under MIT.
