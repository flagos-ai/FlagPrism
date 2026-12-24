# FlagPrism

[English](README.md) | 简体中文

<p align="center">
  <img src="docs/assets/flagprism-architecture.png"
       alt="FlagPrism 架构"
       width="100%" />
</p>

FlagPrism 帮助开发者调试和分析不同 GPU 上的 Triton kernel。它随 [FlagTree](https://github.com/flagos-ai/FlagTree) 构建，提供两个工具：

- [Debugger](Debugger/README.md) 将中间张量值和访存地址关联到源码语句，帮助定位数值或访存错误。
- [Profiler](Profiler/README.md) 记录 kernel 活动。使用 Detail 可以从 Triton 源码找到实际执行的操作，并按执行单元或生产者、消费者等角色查看同一次采集。

## 检查安装

构建时启用了 FlagPrism 的 FlagTree wheel 已包含 Debugger 和 Profiler。在安装 FlagTree 的环境中运行以下命令，检查 Profiler 和时间线查看器是否可用：

```bash
flagtree-profiler --help
flagtree-profiler timeline-view --help
```

第二条命令的帮助中应能看到 `--views` 的 `both` 选项。如果缺少相应命令，可以安装与目标 GPU 匹配、包含本版 FlagPrism 的 FlagTree wheel，或[从源码构建](#从源码构建)。

## 查看第一个 kernel 时间线

环境中装有目标 GPU 对应的记录器后，把 `workload.py` 换成会启动 Triton kernel 的脚本。采集和导出各使用一个新目录。

```bash
flagtree-profiler -n profile-run --mode detail:level=1 workload.py
flagtree-profiler timeline-view profile-run --views both -o timeline-views
```

打开 `timeline-views/index.html`，选择一次采集，查看源码和对应的设备事件。使用 `detail:level=2` 可进一步查看所选观测点。

## 后端支持

下表列出与相应编译器和 SDK 配套的采集路径。Detail 的两个等级控制时间线粒度；Debugger 的 L1 和 L2 分别采集数值摘要和支持的完整张量。

| GPU | 普通 Profiler 的数据来源 | Profiler Detail | Debugger |
| --- | --- | --- | --- |
| NVIDIA | CUPTI | 1 / 2 | L1 / L2 |
| [昇腾](Profiler/docs/ascend.md) | Triton IR / CANN | 1 / 2 | L1 / L2（取决于 CANN lowering） |
| [海光](docs/hcu.md) | DTK ROCtracer | 1 / 2 | L1 / L2 |
| [摩尔线程](Profiler/docs/mthreads.md) | MUPTI | 1 / 2 | L1 / L2 |
| [沐曦](docs/metax.md) | MCPTI | 1 / 2 | L1 / L2 |
| [天数智芯](Profiler/docs/tianshu.md) | Triton IR / CoreX | 1 / 2 | L1 / L2 |
| [燧原 GCU300](docs/enflame.md) | TOPSPTI | 1 / 2 | L1 / L2 |
| AMD（W7900 / R9700 / MI308X） | rocprofiler-sdk | 1 / 2 | L1 / L2 |

## 从源码构建

在多数已支持的后端上，FlagTree 构建时默认包含 FlagPrism。如果安装的版本没有附带这些工具，或需要使用本地 FlagPrism 源码，可以按以下方式构建。NVIDIA 和 AMD 的通用构建需要显式设置 `TRITON_BUILD_FLAGPRISM=ON`。以 NVIDIA 为例，安装 SDK、将两个仓库并排检出后，在 FlagTree 根目录执行：

```bash
unset FLAGTREE_BACKEND
FLAGPRISM_SOURCE_DIR="$(realpath ../FlagPrism)" FLAGPRISM_BACKEND=nvidia \
  TRITON_BUILD_FLAGPRISM=ON python3 -m pip install . --no-build-isolation
```

其他后端的 SDK 和编译器要求见上表及 [Profiler 安装说明](Profiler/README.md#installation)。工具如何把编译信息与运行时记录关联起来，见[架构设计](docs/design.md)。

## 仓库结构

```text
FlagPrism/
├── Debugger/                 # 编译器 pass、运行时、解码器和 Python API
├── Profiler/                 # Profiler dialect、运行时、适配器和 Python API
├── cmake/FlagPrism.cmake     # 统一 CMake 集成策略
├── python/flagprism_build.py # FlagTree wheel 与 Python package 集成
├── test.py                   # 统一运行 Debugger 和 Profiler 的算子测试
└── docs/                     # 架构和后端适配文档
```

## 许可证

FlagPrism 使用与 [FlagTree](https://github.com/flagos-ai/FlagTree/blob/main/LICENSE)
一致的 [MIT License](LICENSE)。

## 统一测试

```bash
python3 test.py
```

Debugger 和 Profiler 共用同一批自带的 121 个 Triton 算子、输入和 CPU 正确性参考，不依赖 FlagGems，默认要求至少 100 个合并别名及原地/out 变体后的算子族。详见 [测试说明](docs/TESTING.md)。
