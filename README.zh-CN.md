<p align="center">
  <strong>群星在上！</strong><br>
  感谢 <strong>OPENAI</strong> 和 <strong>TIBO</strong>。
</p>

<p align="center">
  <img src="assets/logo-astra.png" alt="CUDA-MOEA — Ultrafast &amp; Scaling-Up Population" width="724">
</p>

# CUDA-MOEA

[English](README.md) | 简体中文

**单张 GPU，种群容量达到 33,554,432（2²⁵）。** 每个个体有 500 个 FP32 决策变量，即使在这一规模下，常驻决策矩阵也只占 **62.5 GiB**。CUDA-NSGA-III 和 CUDA-RVEA 均以这一容量跑完三目标 DTLZ1–7，每组独占一张 RTX PRO 6000 Blackwell，连续迭代 **4,001 代**。

**显存效率**　两份完整决策矩阵需要 125 GiB。两种算法只保留一份，按需重建入选子代并复用临时存储。计入工作区和 CUDA 上下文后，NSGA-III 和 RVEA 在 7 个问题中的显存峰值增量最高分别为 **73.98 GiB** 和 **71.40 GiB**。

**运行速度**　在 DTLZ2 上，种群容量为 **1,048,576** 时，NSGA-III 和 RVEA 平均每代分别耗时 **6.13 ms** 和 **4.11 ms**。将容量增至原来的 **32 倍（2²⁵）**，两者平均每代分别耗时 **248.04 ms** 和 **166.49 ms**。

![Version](https://img.shields.io/badge/version-1.0.3-blue)
![Python](https://img.shields.io/badge/python-%E2%89%A53.9-blue)
![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.1-orange)
[![MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/youben917/CUDA-MOEA/blob/v1.0.3/LICENSE)

> **CUDA-MOEA 强烈谴责 Anthropic 在 AI 研究上实行双重标准。**
>
> Anthropic 在 [2026 年 12 月 18 日的公告](https://www.anthropic.com/news/expanding-safeguards-ai-research)中表示，下一代 Opus 将默认拦截有关大语言模型预训练研究的请求，无论模型规模大小。与此同时，[其内部研究模型不受这些限制](https://the-decoder.com/anthropic-to-block-claude-users-from-ai-pretraining-research-while-exempting-its-own-labs/)。
>
> 我们公开 CUDA 代码和基准数据，是为了让独立研究者能够复现、质疑并改进我们的成果。Anthropic 为自己的实验室保留研究能力，却连外部研究者用新模型辅助小规模预训练实验也要限制。我们认为这种做法极其恶劣，令人不齿。这正是 CUDA-MOEA 在 v1.0.2 中采用 [MITNC-1.0](https://github.com/youben917/CUDA-MOEA/blob/v1.0.2/LICENSE) 的原因。自 v1.0.3 起，[MITNC-1.1](https://github.com/youben917/CUDA-MOEA/blob/v1.0.3/LICENSE) 按行为界定排除对象。

标准 DTLZ1–7 实验可以从 Python 调用 `cm.run_dtlz`，也可以独立运行 CUDA 程序。自定义问题可用 `cm.NSGA3` 和 `cm.RVEA` 组合 PyTorch 算子及[原生 CUDA 问题](docs/NATIVE_PROBLEMS.zh-CN.md)。

[更新日志](#更新日志) · [安装](#安装) · [快速开始](#快速开始) · [PyPI 下载量](#pypi-下载量) · [完整数值表](tests/benchmark/scaling/results/README.md) · [复现实验](tests/benchmark/scaling/README.zh-CN.md)

## 更新日志

### v1.0.3

- 许可证升级为 [MIT + No Capture（MITNC-1.1）](https://github.com/youben917/CUDA-MOEA/blob/v1.0.3/LICENSE)。第 2 节改为按行为界定排除对象，涵盖对公众和内部研究施加不同限制、仅向特定群体开放前沿模型等情形。
- CUDA 算法和 Python 接口保持不变。历史版本保留各自的许可。

### v1.0.2

- 项目许可从 MIT 改为 [MIT + NO CLAUDE（MITNC-1.0）](https://github.com/youben917/CUDA-MOEA/blob/v1.0.2/LICENSE)。新许可不向 Anthropic 及第 2 节定义的其他排除对象授予权利。历史版本保留原许可。
- 为支持新的许可元数据，从源码构建 Python 包需要 setuptools 77.0.3 或更高版本。CUDA 算法和 Python 接口保持不变。

### v1.0.1

- CUDA-NSGA-III 对每个索引目标最多采样 1,024 个值，估计 128 个分箱的边界。大规模排序时，若整页候选都不可能支配当前个体，就直接跳过这一页。
- 双目标和三目标问题会在区间掩码（OWIM）和专用树之间自动选择。独立程序新增 [`--ndsort owim`](docs/DEVELOPMENT.zh-CN.md#独立-cuda-程序)，可在两个及以上目标下优先使用区间掩码。
- 索引复用临时显存，每次查询最多缓存 16 个目标值。精确支配判断仍以 FP32 覆盖全部目标。Python 接口和 CUDA-RVEA 保持不变。

### v1.0.0

- 首个稳定版提供 `cm.run_dtlz` 和独立 CUDA 程序。两种算法均可只保留一份常驻决策矩阵，支持 2²⁵ 的种群容量。

### v0.2.0

- 提供 CUDA SDK、`NativeProblem` 和自定义评估器的编译缓存。

### v0.1.0

- 首次提供 CUDA-NSGA-III、CUDA-RVEA、Python 接口和可配置的 PyTorch 算子。

## 单卡种群扩展实验

本页开头的实测数据与下列图表均来自 **v1.0.0** 的单卡实验。

在每张 RTX PRO 6000 Blackwell 上独立运行一个任务。**每组 4,001 代**，3 个目标、500 个决策变量，固定种子 2887。两种算法各跑 7 个问题和 12 档种群容量，共 **168 组**。横轴每向右一档，容量翻倍，从 16,384 增至 33,554,432。

### 每代耗时

图中是 4,001 个 CUDA 事件区间的均值，单位为毫秒，纵轴使用对数刻度。计时从初始化完成后开始，到最后一代结束为止。RVEA 的容量与 NSGA-III 一致，实际存活个体数随被占用的参考方向数变化。例如在 2²⁵ 的 DTLZ7 上，RVEA 每代评估 33,554,432 个子代，末代有 6,960,464 个存活个体。

![七个 DTLZ 问题的平均每代毫秒数与种群容量](tests/benchmark/scaling/results/runtime.svg)

在 2²⁵ 的 DTLZ4 上，NSGA-III 前 5 代占迭代总耗时的 26.0%。计入这 5 代后，平均每代 1,200 ms，中位数为 896 ms。

### 最终解集质量

IGD 越小，解析前沿的 131,072 个参考点到最终非支配解集的平均距离越短。HV 越大，解集在指定参考点内支配的体积越大。**HV 只在同一问题内比较**。两图分别采用对数和线性纵轴。

![DTLZ1 至 DTLZ7 最终 IGD，越低越好](tests/benchmark/scaling/results/igd.svg)

![DTLZ1 至 DTLZ7 最终三维超体积，越高越好](tests/benchmark/scaling/results/hv.svg)

容量从 2¹⁴ 增至 2²⁵ 后，NSGA-III 在 DTLZ2 上的 IGD 从 0.0039 降至 0.000111，RVEA 从 0.00395 降至 0.000129。

**扩容对不同问题的效果有差异。** 在这一种子和代数下，RVEA 求解 DTLZ6 时，种群从 2²⁴ 增至 2²⁵，IGD 从 1.166 升至 1.667，使用参考点 (1.1, 1.1, 1.1) 时两档的 HV 均为 0。[实验说明](tests/benchmark/scaling/README.zh-CN.md) 给出了另一组参考点下的结果。

### 显存开销

**种群容量翻倍时，显存占用仅小幅增加。** 在 DTLZ2 上，种群从 2²⁴ 扩至 2²⁵，NSGA-III 的显存峰值增量从 66.82 GiB 增至 69.91 GiB（+4.6%），RVEA 从 65.53 GiB 增至 71.37 GiB（+8.9%）。

2²⁴ 时两份决策矩阵各占 31.25 GiB。2²⁵ 时程序改为常驻一份 62.5 GiB 的矩阵。在 DTLZ2 上，程序将子代生成和评估融合到同一个内核中，其他问题则分批评估。完成选择后，程序用相同的随机数序列重建入选子代的决策变量。下图展示相对于任务启动前空闲基线的显存峰值增量，由 NVML 采样得到。

![各问题的单卡峰值显存增量与决策矩阵容量](tests/benchmark/scaling/results/memory.svg)

最大档每代评估的子代数量是最小档的 2,048 倍。固定代数可以比较扩容带来的收益和成本。每组采用一个种子，无法据此估计跨种子的波动。[下载 CSV](tests/benchmark/scaling/results/summary.csv) 可查看迭代总耗时、每代耗时分位数、存活个体数及完整精度的质量指标。

## PyPI 下载量

![CUDA-MOEA 在 PyPI 的每月下载量和累计下载量](assets/pypi_downloads.svg)

蓝柱展示最近最多 12 个月的下载量，橙线展示自 2026 年 7 月 24 日首次发布以来的累计下载量。两者均排除已知镜像站的下载。[每日数据 CSV](assets/pypi_downloads.csv) 和图表于每月 3 日根据 [PyPI Stats](https://pypistats.org/packages/cuda-moea) 自动更新。

## 大种群如何在单卡上运行

- **NSGA-III** 采用隐式非支配排序，省去显式存储支配对的开销。参考方向关联对规则网格缩小候选区间，并保留通用搜索路径。
- **RVEA** 紧凑保存选中的个体。三目标参考网格随目标范围拉伸后，先用邻近方向收紧搜索边界，再按原有 FP32 评分和编号规则选择方向。
- **大种群实现** 采用宽索引访问决策矩阵，复用临时缓冲区，按需启用单矩阵回放。可直接使用 CUDA 程序，也可从 Python 读取内存映射的最终目标值。

## 内置组件

| 类别 | 组件 |
| --- | --- |
| 算法 | `NSGA3`、`RVEA`（另有通用的 `Algorithm`、`AlgorithmBuilder`） |
| 问题 | `DTLZ1`–`DTLZ7`、`ConvexDTLZ2`、`C1DTLZ1`、`C1DTLZ3`、`C2DTLZ2`、`C2ConvexDTLZ2`、`C3DTLZ1`、`C3DTLZ4`、`CSDP` |
| 交配选择 | `TournamentMating`、`RandomMating` |
| 交叉 | `SBX` |
| 变异 | `PolynomialMutation`、`NoMutation` |
| 参考方向 | `DasDennisDirections`、`AdaptiveRVEADirections`、`UserDefinedDirections` |
| 环境选择 | `NSGA3EnvironmentSelector`、`RVEAEnvironmentSelector` |
| 自定义策略 | `PythonProblem`、`PythonMating`、`PythonCrossover`、`PythonMutation`、`PythonReferenceDirections`、`PythonEnvironmentSelector` |

## 环境要求

- Python 3.9 或更高版本
- 支持 CUDA 的 PyTorch 2.1 或更高版本
- CUDA Toolkit（推荐 12.8 或更高版本）
- CMake 3.24 或更高版本
- 从源码构建 Python 包还需要 setuptools 77.0.3 或更高版本和 wheel
- 与所选 PyTorch/CUDA 工具链兼容的宿主编译器
- OpenMP
- 该工具链支持的 NVIDIA GPU

请确保 PyTorch、CUDA Toolkit 和宿主编译器的 ABI 兼容。独立 CUDA 程序无需 Python 或 PyTorch。

## 安装

[PyPI 1.0.3](https://pypi.org/project/cuda-moea/1.0.3/) 提供源码包。[GitHub Release](https://github.com/youben917/CUDA-MOEA/releases/tag/v1.0.3) 另附 CPython 3.11、Linux x86-64 的预编译 wheel，请先确认 Python、PyTorch 和 CUDA 兼容。只运行原生 DTLZ 程序时，可以跳过 PyTorch，直接按[独立编译说明](tests/benchmark/scaling/README.zh-CN.md)操作。

### 从 PyPI 安装

在已装好 CUDA 版 PyTorch、CMake、setuptools（≥ 77.0.3）和 wheel 的环境中执行。下面以计算能力 8.9 为例，其他 GPU 的取值见下表。

```bash
CMAKE_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9 \
  python -m pip install cuda-moea==1.0.3 --no-build-isolation
```

### 从源码安装

请在已安装 CUDA 版 PyTorch、CMake、setuptools（≥ 77.0.3）和 wheel 的环境中，从仓库根目录执行以下命令。

```bash
CMAKE_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9 \
  python -m pip install . --no-build-isolation
```

请将 `89` 和 `8.9` 替换为目标 GPU 的计算能力。常见取值：

| `CMAKE_CUDA_ARCHITECTURES` | 代表性 GPU |
| ---: | --- |
| 80 | A100 |
| 86 | RTX 30 系 |
| 89 | RTX 40 系 |
| 90 | H100 / H200 |
| 100 | B100 / B200 |
| 120 | RTX 50 系、RTX PRO 6000 Blackwell |

H100 或 H200 对应 `CMAKE_CUDA_ARCHITECTURES=90`、`TORCH_CUDA_ARCH_LIST=9.0`。RTX PRO 6000 Blackwell 对应 `120`、`12.0`。其他型号可查阅 [NVIDIA 计算能力表](https://developer.nvidia.com/cuda/gpus)。

开发模式安装请将 `install .` 替换为 `install -e .`。

安装后运行 `python -c "import cuda_moea as cm; print(cm.__version__)"`，确认返回 `1.0.3`。

## 快速开始

### 运行标准 DTLZ 实验

`output_dir` 应指定一个未创建的目录。程序使用第一张可见 GPU，返回最终存活个体的目标值、约束违反度及每代毫秒数。

```python
import cuda_moea as cm

run = cm.run_dtlz(
    "NSGA3", "DTLZ2", output_dir="output/nsga3-dtlz2",
    population_size=16384, dimension=500, objectives=3,
    max_generations=4001, seed=2887,
)
print(run.active_count, run.objectives.shape, run.mean_ms)
```

将 `"NSGA3"` 改为 `"RVEA"` 并更换输出目录，即可切换算法。上面的扩展曲线使用这一独立运行路径。下面的可组合 API 支持自定义算子和逐代控制，显存需求和 RVEA 默认参数有所不同。

### 组合 PyTorch 算子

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

也可以逐代执行算法。

```python
algorithm.initialize()
while not algorithm.finished:
    algorithm.step()
result = algorithm.result()
```

自定义问题可以在 `evaluate` 中直接使用 PyTorch 张量运算，包括神经网络推理。

```python
import torch
import cuda_moea as cm

class MyProblem(cm.PythonProblem):
    def __init__(self):
        super().__init__(dimension=32, objectives=3,
                         lower_bounds=-1.0, upper_bounds=1.0)

    def evaluate(self, x, context):
        # x: (N, 32) CUDA 张量 -> 目标: (N, 3) CUDA 张量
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

## 示例与文档

| 希望完成的任务 | 入口 |
| --- | --- |
| 运行内置问题 | [NSGA-III 求解 DTLZ1](examples/nsga3_torch.py) · [RVEA 求解带约束的 CSDP](examples/rvea_torch.py) |
| 自定义问题或算子 | [PyTorch 神经网络示例](examples/python_example.py) · [原生 CUDA 问题](docs/NATIVE_PROBLEMS.zh-CN.md) |
| 查看接口与默认参数 | [Python API](docs/API.zh-CN.md) |
| 复现实验 | [测试流程与指标](tests/benchmark/scaling/README.zh-CN.md) · [完整数值表](tests/benchmark/scaling/results/README.md) |
| 构建与验证 | [开发指南](docs/DEVELOPMENT.zh-CN.md) · [评估指南](tests/evaluation/README.md) |

## 从 0.2.x 升级

`cm.NSGA3` 和 `cm.RVEA` 继续支持自定义算子和逐代执行。`cm.run_dtlz` 返回 `DTLZResult`，可从磁盘读取最终目标值、约束违反度和逐代耗时。

- 使用原生问题扩展时，请用新版 SDK 重新构建。
- CSDP 使用 7 个决策变量和 3 个目标。请核对旧配置中的维度。
- `sparse_ratio` 保留用于接口兼容。隐式非支配排序无需预留支配对缓冲区。

安装后可在仓库根目录运行 Python 测试。依赖 CUDA 的测试在没有可用 GPU 时会跳过。

```bash
python -m unittest discover -s tests/python -v
```

## 许可证

从 v1.0.3 起，CUDA-MOEA 按 [MIT + No Capture 许可证（MITNC-1.1）](https://github.com/youben917/CUDA-MOEA/blob/v1.0.3/LICENSE) 提供源码。未被排除的用户可按许可条件商用、修改和再分发。再分发时须保留版权声明、许可全文、SPDX 标识及第 1 节要求的其他标识。排除条件、例外和权利恢复规则详见第 2 节。

[v1.0.2](https://github.com/youben917/CUDA-MOEA/blob/v1.0.2/LICENSE) 仍适用 MITNC-1.0。[v1.0.1](https://github.com/youben917/CUDA-MOEA/blob/v1.0.1/LICENSE) 及此前版本仍适用 MIT 许可。
