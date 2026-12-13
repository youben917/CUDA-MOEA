<p align="center">
  <strong>群星在上！</strong><br>
  感谢 <strong>OPENAI</strong> 和 <strong>TIBO</strong>。
</p>

<p align="center">
  <img src="assets/logo-astra.png" alt="CUDA-MOEA — Ultrafast &amp; Scaling-Up Population" width="724">
</p>

# CUDA-MOEA

[English](README.md) | 简体中文

**单卡运行百万种群，每代只需几毫秒。** 在一张 RTX PRO 6000 Blackwell 上求解 DTLZ2，种群容量为 **1,048,576**，每个个体有 500 个决策变量、3 个目标。连续运行 4,001 代，CUDA-NSGA-III 平均 **6.13 ms/代**，CUDA-RVEA 平均 **4.11 ms/代**。这里的耗时是种子 2887 的单次运行均值，不含初始化和结果导出。

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/python-%E2%89%A53.9-blue)
![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.1-orange)
![License](https://img.shields.io/badge/license-MIT-green)

CUDA-MOEA 1.0.0 是首个稳定版。标准 DTLZ1–7 实验可以从 Python 调用 `cm.run_dtlz`，也可以独立运行 CUDA 程序。自定义问题可用 `cm.NSGA3` 和 `cm.RVEA` 组合 PyTorch 算子及[原生 CUDA 问题](docs/NATIVE_PROBLEMS.zh-CN.md)。

[安装](#安装) · [快速开始](#快速开始) · [Python API](docs/API.zh-CN.md) · [DTLZ 测试方法](tests/benchmark/scaling/README.zh-CN.md)

## 大种群如何在单卡上运行

- **NSGA-III** 采用隐式非支配排序，省去显式存储支配对的开销。参考方向关联对规则网格缩小候选区间，并保留通用搜索路径。
- **RVEA** 紧凑保存选中的个体。三目标参考网格随目标范围拉伸后，先用邻近方向收紧搜索边界，再按原有 FP32 评分和编号规则选择方向。
- **大种群实现** 采用宽索引访问决策矩阵，复用临时缓冲区，按需启用单矩阵回放。当种群容量为 2²⁵、每个个体有 500 个变量时，一份 FP32 决策矩阵占 62.5 GiB。单矩阵回放分批评估子代，再用相同的随机数序列重建入选子代，省下第二份完整决策矩阵。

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
- 与所选 PyTorch/CUDA 工具链兼容的宿主编译器
- OpenMP
- 该工具链支持的 NVIDIA GPU

请确保 PyTorch、CUDA Toolkit 和宿主编译器的 ABI 兼容。独立 CUDA 程序无需 Python 或 PyTorch。

## 安装

从本仓库构建 1.0.0。只运行原生 DTLZ 程序时，可以跳过 PyTorch，直接按[独立编译说明](tests/benchmark/scaling/README.zh-CN.md)操作。

### 从源码安装

在仓库根目录、已安装 CUDA 版 PyTorch 的环境中执行：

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

安装后运行 `python -c "import cuda_moea as cm; print(cm.__version__)"`，确认返回 `1.0.0`。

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

将 `"NSGA3"` 改为 `"RVEA"` 并更换输出目录，即可切换算法。下面的可组合 API 支持自定义算子和逐代控制，显存需求和 RVEA 默认参数有所不同。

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
| 复现实验 | [测试流程与指标](tests/benchmark/scaling/README.zh-CN.md) |
| 构建与验证 | [开发指南](docs/DEVELOPMENT.zh-CN.md) · [评估指南](tests/evaluation/README.md) |

## 升级到 1.0.0

`cm.NSGA3` 和 `cm.RVEA` 继续支持自定义算子和逐代执行。`cm.run_dtlz` 返回 `DTLZResult`，可从磁盘读取最终目标值、约束违反度和逐代耗时。

- 使用原生问题扩展时，请用新版 SDK 重新构建。
- CSDP 使用 7 个决策变量和 3 个目标。请核对旧配置中的维度。
- `sparse_ratio` 保留用于接口兼容。隐式非支配排序无需预留支配对缓冲区。

安装后可在仓库根目录运行 Python 测试。依赖 CUDA 的测试在没有可用 GPU 时会跳过。

```bash
python -m unittest discover -s tests/python -v
```

## 许可证

CUDA-MOEA 基于 [MIT License](LICENSE) 开源。
