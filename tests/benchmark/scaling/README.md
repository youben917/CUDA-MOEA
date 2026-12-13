# DTLZ1–7 population scaling on one GPU

English | [简体中文](README.zh-CN.md)

[Paired tables](results/README.md) · [CSV](results/summary.csv) ·
[Runtime](results/runtime.svg) · [IGD](results/igd.svg) · [HV](results/hv.svg) · [Memory](results/memory.svg)

The CUDA-MOEA 1.0.0 study holds the generation count fixed. It asks how
runtime, device memory and final solution quality change as population
capacity grows. The 154 measurements cover NSGA-III and RVEA, seven
unconstrained minimization problems and every power of two from 2¹⁴ to 2²⁴.
Each combination has one run. There is no averaging across seeds.

## Recreate the figures from the CSV

Run all commands from the repository root. The renderer uses the Python
standard library, checks the 154 configurations, and writes four standalone
SVG files plus the paired tables. This step needs no GPU.

```bash
bench=tests/benchmark/scaling
python "$bench/plot.py" --max-power 24 "$bench/results/summary.csv" --output "$bench/results"
```

## Build the standalone programs

Use a Linux host with CMake 3.24+, CUDA, a compatible C++17 compiler and
OpenMP. Change the compiler path and architecture to match the hardware.
The GPU regression compares the adapted RVEA grid search with exhaustive
scoring, including anisotropic scales, ties and near-axis queries. The Philox
test checks eight output layouts against direct sequence addressing. A
224-thread block forces the runtime grid-stride path on the test GPU.
The NSGA-III check ranks four layers of a curve with repeated points. It
checks every row and the full boundary front, including a case that forces
the sorter to fall back to its general index.

Use `90` for H100/H200, `89` for RTX 4090, or `120` for RTX PRO 6000
Blackwell. For one build spanning all three, pass
`-DCMAKE_CUDA_ARCHITECTURES="89;90;120"`. The reported results use only
the Blackwell device.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCUDA_MOEA_BUILD_PYTHON=OFF -DCUDA_MOEA_BUILD_RUNNERS=ON \
  -DCUDA_MOEA_BUILD_TESTS=ON
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure -R '^(adapted_association|degenerate_fronts|random_stride)$'
```

### Run one case

Choose a new output directory. The installed Python API
[`cm.run_dtlz`](../../../docs/API.md) calls the same runners. Here the RVEA
flag `--exact-N` fixes capacity even when the generated direction count is
smaller.

```bash
CUDA_VISIBLE_DEVICES=0 build/cuda_nsga3 --problem DTLZ2 --N 16384 \
  --M 3 --D 500 --N_iter 4001 --N_prt 100 --seed 2887 --output output/one-nsga3
CUDA_VISIBLE_DEVICES=0 build/cuda_rvea --problem DTLZ2 --N 16384 --exact-N \
  --M 3 --D 500 --N_iter 4001 --N_prt 100 --seed 2887 --output output/one-rvea
```

### Run and verify the full matrix

Use Linux NVML and `nvidia-smi`. For one GPU, replace `--devices 0 1` with
`--devices 0`. Make sure the largest case fits before starting a full sweep.
For a smaller check use `--powers 14 --problems 2`.
The plot command requires all 154 measurements for this range.

```bash
bench=tests/benchmark/scaling
python -m pip install -r "$bench/requirements.txt"
python "$bench/test_metrics.py" -v
c++ -O3 -std=c++17 "$bench/front.cpp" -o build/front
python "$bench/run.py" --bin-dir build --devices 0 1 --powers 14 15 16 17 18 19 20 21 22 23 24 \
  --output output/dtlz
python "$bench/evaluate.py" output/dtlz --front build/front \
  --csv output/summary.csv
python "$bench/plot.py" --max-power 24 output/summary.csv --output output/figures
```

The runner checks for other compute processes, serializes cooperative users
with a per-GPU file lock and retries a case if it observes another compute
process. Set the same `--lock-dir` for concurrent sweeps. It writes into
temporary directories and commits each complete case by renaming its
directory. Repeat the command to resume with the same binaries, library and
parameters. With `--stop-file PATH`, creating PATH stops the current jobs.
Incomplete directories are ignored. Use `--resume` on `evaluate.py` to reuse
unchanged measurements.

## Experimental settings

| Setting | Value |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB reported by NVML |
| Scheduling | Two GPUs, each running one independent single-GPU job at a time |
| Software | Rocky Linux 9.7, driver 580.126.09, CUDA 12.8.93, GCC 11.5, CMake 3.26.5, Release, sm_120 |
| Analysis | Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3 |
| Problem | M = 3, D = 500, decision bounds [0, 1], FP32 |
| Budget | 4,001 generations after initialization, seed 2887 |
| Variation | SBX distribution index 30, polynomial mutation distribution index 20, both probability multipliers 1 |
| NSGA-III | Unified implicit ranking, grid association where available |
| RVEA | Exact requested capacity, random mating, APD exponent 5, adaptation fraction 0.01, no gamma normalization |

The study uses the standalone DTLZ path. In particular, the composable
`cm.RVEA` has different APD and adaptation defaults. For RVEA, occupied
directions determine the active parent count. The CSV records the number
of reference directions and final active rows separately from capacity.
The number of offspring generated per iteration follows capacity. At a fixed
generation count, the largest run therefore has 1,024 times the offspring
evaluation budget of the smallest.

The two algorithms were built separately. RVEA uses the adapted-grid
optimization throughout. The final sm_120 build was checked against the
timed builds for matching instructions in the static and adaptive grid
specializations. The release adds random-number launchers for other GPU
widths and a general fallback. The measured device retains its original
Philox instruction sequence. SHA-256 digests in the CSV identify the executable and
shared library per algorithm, plus each run's fitness and timing files.
Compiler, build paths and machine configuration can change the digests.

## Reading the measurements

- **Runtime** uses one CUDA event boundary between successive generations
  on the execution stream. `mean_ms` averages all 4,001 intervals, including
  the first. `loop_s` is their sum in seconds. Initialization, final result
  extraction, file export and CPU metrics are excluded. Host submission
  gaps inside the loop can affect event intervals. The p05, median and p95
  columns describe variation between generations of one run.
- **Memory** is the maximum observed increase over the idle NVML device
  baseline, sampled about every 25 ms throughout the subprocess. It includes
  the CUDA context, pools and workspaces. Short-lived peaks may be missed.
  At N = 2²⁴ and D = 500 a single decision matrix takes 31.25 GiB. When
  supported, the programs switch to a single matrix and replay winners in
  strips if two matrices and workspace would exceed the memory budget.
  `replay` records the path actually used.
- **Final set** uses every active row. `front.cpp` verifies finite values
  and zero constraint violation, extracts the exact three-objective first
  front and removes duplicates. `front` counts duplicates and `unique`
  does not. The RVEA GPU front count must agree with this CPU calculation.
- **IGD** is the arithmetic mean of the Euclidean distances from 131,072
  deterministic points on the analytical Pareto front to their nearest
  final nondominated point, in the original objective units. `igd_p95` is
  the 95th percentile of those same distances. Smaller is better.
- **HV** integrates the union of axis-aligned boxes from nondominated
  points to a fixed reference point by a three-dimensional sweep. A point
  outside the reference box contributes zero. Larger is better for the same
  problem. The DTLZ6 sensitivity column `hv_wide` uses (2.2, 2.2, 2.2)
  even when the primary box yields zero. The plots always show the primary HV.

| Problem | IGD reference distribution | HV reference |
| --- | --- | --- |
| DTLZ1 | Uniform area on the nonnegative simplex with sum 0.5 | (0.55, 0.55, 0.55) |
| DTLZ2–4 | Equal-area Fibonacci sampling of the positive unit sphere octant | (1.1, 1.1, 1.1) |
| DTLZ5–6 | Even angle on the unit arc with f₁ = f₂ | (1.1, 1.1, 1.1) |
| DTLZ7 | Uniform projection onto the four disjoint patches in the (f₁, f₂) plane | (1.1, 1.1, 6.6) |

For DTLZ7, f₁ and f₂ lie in [0, 0.251411836] ∪ [0.631626531, 0.859400856].
The third coordinate is 6 − Σ fᵢ(1 + sin(3π fᵢ)) over the first two
coordinates. The reference distributions and HV boxes stay fixed across
algorithms and capacities.

## Interpreting selected results

- **Early generations on DTLZ4.** At 2²⁴, NSGA-III reported an initial
  maximum front index of 1,183,616 with every row assigned. DTLZ4 raises
  the angle inputs to the 100th power, concentrating initial objectives
  near the axes. Generation five alone took 151.39 seconds. The mean
  includes all five early generations and excludes initialization.
- **Sorting on DTLZ5 and DTLZ6.** The analytical three-objective front
  is an arc. As the population converges, many candidates can occupy the
  same grid cells. In a separate check of the 2²³ final NSGA-III parent
  sets, the densest cells held 23,602 and 22,300 rows respectively.
  Both exceeded the 8,192-row limit for the fast path. The general index
  placed all 8,388,608 rows of each set on the first front, matching a CPU
  scan. This check used final survivors only and is excluded from timings.
- **HV on DTLZ6.** At 2²⁴, RVEA retained 16,139,511 active rows.
  The shortest objective vector had length 2.1373, above the maximum
  length of 1.1√3 ≈ 1.9053 inside the reference box. This explains the
  zero HV. With the reference point extended to (2.2, 2.2, 2.2), HV was 4.09213 for the same
  RVEA set and 8.53775 for NSGA-III. IGD is independent of this choice.

## Recorded files

Each standalone run with `--output` produces `shape.csv`, `generations.csv`
and `fitness.f32`. The last file holds one contiguous FP32 row per objective
followed by one row of constraint violations. Each row has `active` elements.
The sweep adds `run.json` and `stdout.log`. The repository includes the
summary and figures. Recomputing the fronts or checking the raw-file
digests requires running the programs to generate local files.
