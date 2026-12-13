# 单卡 DTLZ1–7 种群扩展实验

[English](README.md) | 简体中文

[配对数值表](results/README.md) · [CSV](results/summary.csv) · [每代耗时](results/runtime.svg) · [IGD](results/igd.svg) · [HV](results/hv.svg) · [显存](results/memory.svg)

CUDA-MOEA 1.0.0 固定迭代代数，观察种群容量增大时的耗时、显存开销及最终解集质量。两种算法分别测试 7 个无约束最小化问题，容量从 2¹⁴ 到 2²⁴，每个整数幂次都测试。共 154 组，每组只用一个种子。

## 通过 CSV 重画图表

以下命令均从仓库根目录执行。绘图程序只依赖 Python 标准库，校验 154 组参数后生成 4 张 SVG 和配对数值表。此步骤无需 GPU。

```bash
bench=tests/benchmark/scaling
python "$bench/plot.py" --max-power 24 "$bench/results/summary.csv" --output "$bench/results"
```

## 编译独立程序

NSGA-III 测试构造四层含同值点的曲线，逐行核对分层，检查跨过录取名额的那一层是否完整保留。测试还会将大量同值点集中到一个网格中，验证通用索引的结果。

使用 Linux、CMake 3.24 或以上版本、CUDA、兼容的 C++17 编译器和 OpenMP。请按本机环境调整编译器路径及目标架构。GPU 测试将自适应网格搜索与全量穷举评分比较，覆盖轴向比例不均、同分和靠近坐标轴的情况。Philox 测试将八种输出布局与按序列位置直接生成的结果比较，使用每块 224 个线程来触发通用网格路径。

H100 与 H200 使用 `90`，RTX 4090 使用 `89`，RTX PRO 6000 Blackwell 使用 `120`。如果希望一份程序覆盖三种架构，指定 `-DCMAKE_CUDA_ARCHITECTURES="89;90;120"`。下文的实测数据均来自 Blackwell 设备。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCUDA_MOEA_BUILD_PYTHON=OFF -DCUDA_MOEA_BUILD_RUNNERS=ON \
  -DCUDA_MOEA_BUILD_TESTS=ON
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure -R '^(adapted_association|degenerate_fronts|random_stride)$'
```

### 单组运行

每次运行选择一个新目录。Python API [`cm.run_dtlz`](../../../docs/API.zh-CN.md) 也调用这两个独立程序。RVEA 的 `--exact-N` 选项固定种群容量，生成的参考方向数可以更少。

```bash
CUDA_VISIBLE_DEVICES=0 build/cuda_nsga3 --problem DTLZ2 --N 16384 \
  --M 3 --D 500 --N_iter 4001 --N_prt 100 --seed 2887 --output output/one-nsga3
CUDA_VISIBLE_DEVICES=0 build/cuda_rvea --problem DTLZ2 --N 16384 --exact-N \
  --M 3 --D 500 --N_iter 4001 --N_prt 100 --seed 2887 --output output/one-rvea
```

### 完整实验与校验

需要 Linux NVML 和 `nvidia-smi`。单卡运行时把 `--devices 0 1` 换成 `--devices 0`。开始完整实验前请确认最大一档能放入显存。小规模检查可加 `--powers 14 --problems 2`。绘图程序会检查此范围内的 154 组记录是否齐全。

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

调度器先确认设备空闲，通过每卡一把文件锁协调并行任务。若观测到其他计算进程，则丢弃本次计时并重排。不同批次并发时，请使用同一个 `--lock-dir`。每组在临时目录运行，完成校验后才将目录重命名。用同一套程序、共享库和参数重新运行即可续跑。使用 `--stop-file PATH` 时，创建该文件会中止在跑的组，未完成目录不会进入统计。给 `evaluate.py` 加 `--resume` 可复用未变动数据的计算结果。

## 实验条件

| 项目 | 参数 |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition，NVML 报告容量为 97,887 MiB |
| 调度 | 两卡并行，每组独占一张卡，每张卡同时只跑一组 |
| 环境 | Rocky Linux 9.7、驱动 580.126.09、CUDA 12.8.93、GCC 11.5、CMake 3.26.5、Release、sm_120 |
| 分析 | Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3 |
| 问题 | M = 3、D = 500、决策变量范围 [0, 1]、FP32 |
| 预算 | 初始化之后迭代 4,001 代，种子 2887 |
| 变异与交叉 | SBX 分布指数 30，多项式变异分布指数 20，两项概率系数均为 1 |
| NSGA-III | 统一的隐式非支配排序，在支持的网格上使用索引关联 |
| RVEA | 固定请求容量，随机交配，APD 指数 5，参考方向自适应更新比例 0.01，夹角未除以 gamma |

实验采用独立 DTLZ 程序。可组合的 `cm.RVEA` 使用另一组 APD 和自适应更新默认值。RVEA 的存活父代数由被占用的参考方向数决定。CSV 分列记录容量、参考方向数和最终存活个体数。每代产生的子代数量随容量增加，固定代数下最大档的子代评估预算是最小档的 1,024 倍。

两种算法分别构建，RVEA 全部采用自适应网格优化后的版本。已核对最终 sm_120 构建中静态和自适应网格分支的 GPU 指令，与对应的测速构建一致。最终版本还为其他 GPU 宽度增加了随机数分派与通用路径，测速设备使用的 Philox 指令序列保持不变。CSV 提供每种算法可执行文件和共享库的 SHA-256，以及各组的目标文件和计时文件摘要。编译器、构建路径及机器配置都可能影响摘要。

## 统计口径

- **耗时** 在执行流的代际边界记录 CUDA 事件。`mean_ms` 为包含首代在内的 4,001 个区间的平均毫秒数，`loop_s` 是这些区间的总秒数。初始化、最终结果提取、文件导出与 CPU 指标计算不计入。迭代期间主机提交任务的间隙可能影响事件区间。p05、中位数和 p95 描述一次运行内的代际波动。
- **显存** 在子进程存续期间每约 25 毫秒采样一次 NVML。报告值为观测到的设备显存最高值减去启动前空闲基线，包括 CUDA 上下文、内存池及工作区。短时峰值可能漏采。N = 2²⁴、D = 500 时，一份决策矩阵占 31.25 GiB。双缓冲及工作区超出显存预算且支持回放时，程序保留一份矩阵并分块重建入选子代。`replay` 记录实际启用情况。
- **最终解集** 使用全部存活行。`front.cpp` 检查数值有限、约束违反度为零，提取三目标第一前沿并去重。`front` 含重复项，`unique` 是去重后的数量。RVEA 的 GPU 第一前沿计数必须与 CPU 结果一致。
- **IGD** 在原始目标空间内，对解析前沿上 131,072 个确定性参考点分别求到最终非支配解集的最近欧氏距离，取算术平均，越小越好。`igd_p95` 为同一批距离的第 95 百分位。
- **HV** 通过三维扫描计算非支配解与固定参考点张成的长方体并集体积。超出参考范围的点贡献为零。同一问题内越大越好。DTLZ6 另提供参考点 (2.2, 2.2, 2.2) 下的 `hv_wide`，可查看主参考点下 HV 为零时的变化。图中统一采用主参考点。

| 问题 | IGD 参考点分布 | HV 主参考点 |
| --- | --- | --- |
| DTLZ1 | 非负坐标和为 0.5 的单纯形上等面积采样 | (0.55, 0.55, 0.55) |
| DTLZ2–4 | 单位球面正卦限等面积 Fibonacci 采样 | (1.1, 1.1, 1.1) |
| DTLZ5–6 | 满足 f₁ = f₂ 的单位圆弧上等角度采样 | (1.1, 1.1, 1.1) |
| DTLZ7 | 四片不连通前沿在 (f₁, f₂) 平面上的投影内均匀采样 | (1.1, 1.1, 6.6) |

DTLZ7 中，f₁ 与 f₂ 各自位于 [0, 0.251411836] ∪ [0.631626531, 0.859400856]。第三个坐标为 6 − Σ fᵢ(1 + sin(3π fᵢ))，对前两个坐标求和。每个问题的采样分布和 HV 参考点在所有算法与容量间保持不变。

## 解读几组特殊结果

- **DTLZ4 的前几代**　2²⁴ 时，NSGA-III 初始化检查的最大分层编号为 1,183,616，未分层行数为零。DTLZ4 通过 `x¹⁰⁰` 计算角度参数，初始目标容易集中在坐标轴附近。第 5 代用时 151.39 秒。前 5 代计入均值，初始化本身不计入。
- **DTLZ5 和 DTLZ6 的排序**　两题的三目标理想前沿是一段圆弧。收敛后，许多个体会集中到少量网格。在 2²³ 的 NSGA-III 末代父代集上单独检查时，两题的最密网格分别有 23,602 和 22,300 行，均超过快速路径的 8,192 行上限。排序改用通用索引，两个解集中的全部 8,388,608 行均处于第一层，与 CPU 扫描一致。这项检查只覆盖末代存活个体，计时未纳入图表。
- **DTLZ6 的 HV**　RVEA 在 2²⁴ 时有 16,139,511 个存活个体。其中最小的目标向量长度为 2.1373，超过参考框内的最大长度 1.1√3 ≈ 1.9053，因此没有个体能在主参考框内贡献正体积。将参考点扩大到 (2.2, 2.2, 2.2) 后，同一解集的 HV 为 4.09213，NSGA-III 为 8.53775。IGD 不使用 HV 参考点。

## 输出文件

独立程序指定 `--output` 后写入 `shape.csv`、`generations.csv` 和 `fitness.f32`。最后一个文件按目标分行连续存放 FP32 数据，末行是约束违反度，每行 `active` 个元素。批量运行时还会生成 `run.json` 与 `stdout.log`。仓库保留汇总表和图表。若需重新提取前沿或验证原始文件摘要，请运行程序生成本地文件。
