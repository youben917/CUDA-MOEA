# CUDA-MOEA 开发指南

[English](DEVELOPMENT.md) | 中文

本文说明 Python 发布仓库的本地构建、测试和报告维护流程。所有命令均从项目根目录执行。

## 源码结构

- `python/cuda_moea/`：Python 公共 API；
- `python/csrc/`：Python 扩展绑定和包私有的 CUDA 后端；
- `examples/`：可直接运行的 Python 示例；
- `tests/python/`：API、指标、Pareto front 与 benchmark 计划单元测试；
- `tests/evaluation/`：离线指标和可视化工具；
- `tests/benchmark/`：DTLZ、MoRobtrol benchmark、派生数据、图表和报告；
- `docs/API.md`：公开 API 参考。

原生后端构建共享核心和 `cuda_moea._C`。随包 SDK 支持 `IProblemEvaluator` 扩展，
精确构建标识用于拒绝不兼容的动态库。独立构建、缓存、调试和随 wheel 打包的方法见
[原生问题指南](NATIVE_PROBLEMS.zh-CN.md)。修改后端时应通过 Python API
和 `tests/python/` 验证行为。

## 开发安装

在已安装 CUDA 版 PyTorch 和 setuptools 77.0.3 或更高版本的 Python 环境中执行以下命令。

```bash
CMAKE_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9 \
  python -m pip install -e . --no-build-isolation
```

请按目标 GPU 修改 `89` 和 `8.9`。PyTorch、CUDA Toolkit 与宿主编译器必须 ABI 兼容。

## 独立 CUDA 程序

[种群扩展实验](../tests/benchmark/scaling/README.zh-CN.md)给出了无需 Python 的 CMake 编译命令、自适应网格穷举校验和 Philox 校验方法。Python 包内的 `cuda_moea/bin` 包含同一套 `cuda_nsga3` 和 `cuda_rvea` 程序，从相邻的 `../lib` 加载共享核心。SDK 更新后请重新编译自定义原生问题扩展。

CUDA-NSGA-III 默认使用 `--ndsort tree`，每次合并父代和子代时选择索引。N 表示父代种群规模。双目标下，仅当 N ≤ 8,192 且上次合并的第一前沿已填满所有保留名额时，优先使用 OWIM。三目标下，N ≤ 32,768 时优先使用 OWIM，若上次第一前沿已填满名额，上限提高到 65,536。其余双目标和三目标情况使用专用树。四个及以上目标在所有规模下都优先使用 OWIM。每次合并都会重新计算排名。

在相同参数下分别运行带和不带 `--ndsort owim` 的命令，即可比较区间掩码与默认策略。指定该选项后，两个及以上目标均优先使用区间掩码。两种模式在索引无法继续推进或工作区不足时都保留精确回退路径。

```bash
./build/cuda_nsga3 --problem DTLZ2 --M 3 --D 500 --N 65536 --N_iter 10 --ndsort owim
```

## 检查与测试

语法检查：

```bash
python -m compileall -q python examples tests
```

完整 Python 单元测试：

```bash
python -m unittest discover -s tests/python -v
```

`tests/python/test_api.py` 中需要 GPU 的用例会在 CUDA 不可用时跳过。benchmark 依赖和
正式执行流程见 [`tests/benchmark/README.zh-CN.md`](../tests/benchmark/README.zh-CN.md)，其运行时间和
硬件需求远高于单元测试，不属于常规快速检查。

## 构建发布包

构建 wheel：

```bash
CMAKE_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9 \
  python -m pip wheel . --no-build-isolation --no-deps --wheel-dir dist
```

wheel 包含 Python API、编译后的扩展、两个独立 CUDA 程序、共享核心、SDK，以及显式指定的原生问题。
源码发布包通过 `MANIFEST.in` 收录扩展源码、文档、
示例、测试、派生数据、图表和报告；构建产物、缓存与 `output/` 原始运行目录不会提交。

以与发布工作流（`.github/workflows/publish.yml`）相同的方式构建源码发布包：

```bash
python -m build --sdist
```

向注册仓库的上传仅通过该标签触发的工作流进行，请勿手动上传本地构建产物。

## 报告维护

1.0.0 的[单卡扩展实验](../tests/benchmark/scaling/README.zh-CN.md)使用独立流程。核验完整的 168 组数据后，从 `results/summary.csv` 重新生成 SVG 图和配对数值表。下文适用于历史 A–D 实验。

仓库保留用于复核报告的 CSV、图表和生成脚本。更新报告前应先阅读
[`tests/benchmark/TEST_PLAN.zh-CN.md`](../tests/benchmark/TEST_PLAN.zh-CN.md)，保持 GPU、软件版本、
seed 和测试矩阵一致。DTLZ 与 MoRobtrol 的分析入口分别是：

```bash
python tests/benchmark/DTLZ/analyze_results.py --help
python tests/benchmark/MoRobtrol/analyze_quality.py --help
```

不要手工修改派生数值来替代脚本重算。原始运行数据写入 `output/`，该目录由 Git 忽略。
