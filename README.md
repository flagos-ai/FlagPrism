# FlagPrism

English | [简体中文](README_CN.md)

<p align="center">
  <img src="docs/assets/flagprism-architecture.png"
       alt="FlagPrism architecture"
       width="100%" />
</p>

FlagPrism helps you debug and profile Triton kernels across GPUs. It builds with [FlagTree](https://github.com/flagos-ai/FlagTree) and provides two tools:

- The [Debugger](Debugger/README.md) links intermediate tensor values and memory addresses to source statements so you can investigate numerical or memory errors.
- The [Profiler](Profiler/README.md) records kernel activity. Detail links Triton source lines to recorded operations and lets you explore the same capture by execution unit or by pipeline role, such as producer or consumer.

## Check your installation

FlagTree wheels built with FlagPrism include both tools. In the environment where you installed FlagTree, check that the profiler and timeline viewer are available:

```bash
flagtree-profiler --help
flagtree-profiler timeline-view --help
```

The second command should list `both` among the choices for `--views`. If either command is missing, install a FlagTree wheel for your GPU that includes this version of FlagPrism, or [build from source](#build-from-source).

## Explore a kernel timeline

With the recorder for your GPU installed, replace `workload.py` with a script that launches a Triton kernel. Choose fresh directories for the capture and export.

```bash
flagtree-profiler -n profile-run --mode detail:level=1 workload.py
flagtree-profiler timeline-view profile-run --views both -o timeline-views
```

Open `timeline-views/index.html` to select a capture and inspect the device events for a source line. Use `detail:level=2` to inspect individual observation sites.

## Backend support

These collection paths require a compatible compiler and SDK. Profiler Detail levels select timeline granularity. Debugger L1 captures summaries and L2 captures full values for supported tensors.

| GPU | Ordinary profiler data source | Profiler Detail | Debugger |
| --- | --- | --- | --- |
| NVIDIA | CUPTI | 1 / 2 | L1 / L2 |
| [Ascend](Profiler/docs/ascend.md) | Triton IR / CANN | 1 / 2 | L1 / L2 (subject to CANN lowering) |
| [Hygon](docs/hcu.md) | DTK ROCtracer | 1 / 2 | L1 / L2 |
| [Moore Threads](Profiler/docs/mthreads.md) | MUPTI | 1 / 2 | L1 / L2 |
| [MetaX](docs/metax.md) | MCPTI | 1 / 2 | L1 / L2 |
| [Iluvatar](Profiler/docs/tianshu.md) | Triton IR / CoreX | 1 / 2 | L1 / L2 |
| [Enflame GCU300](docs/enflame.md) | TOPSPTI | 1 / 2 | L1 / L2 |
| AMD (W7900 / R9700 / MI308X) | rocprofiler-sdk | 1 / 2 | L1 / L2 |

## Build from source

FlagTree builds for most supported backends include FlagPrism by default. If your installation lacks the tools, or you want to use a local FlagPrism checkout, you can build from source. Generic NVIDIA and AMD builds require `TRITON_BUILD_FLAGPRISM=ON`. For NVIDIA, with the SDK installed and the two repositories side by side, run from the FlagTree root:

```bash
unset FLAGTREE_BACKEND
FLAGPRISM_SOURCE_DIR="$(realpath ../FlagPrism)" FLAGPRISM_BACKEND=nvidia \
  TRITON_BUILD_FLAGPRISM=ON python3 -m pip install . --no-build-isolation
```

See the backend guides above and the [installation guide](Profiler/README.md#installation) for other SDK and compiler requirements. The [architecture guide](docs/design.md) explains how FlagPrism connects compiled code to runtime records.

## Repository Layout

```text
FlagPrism/
├── Debugger/                 # Compiler passes, runtime, decoder, and Python API
├── Profiler/                 # Profiler dialect, runtime, adapters, and Python API
├── cmake/FlagPrism.cmake     # Unified CMake integration policy
├── python/flagprism_build.py # FlagTree wheel and package integration
├── test.py                   # Runs the shared Debugger and Profiler operator tests
└── docs/                     # Architecture and backend adaptation documents
```

## License

FlagPrism is licensed under the [MIT License](LICENSE), using the same license
as [FlagTree](https://github.com/flagos-ai/FlagTree/blob/main/LICENSE).

## Unified operator tests

```bash
python3 test.py
```

Debugger and Profiler share 121 self-contained Triton operators, inputs and CPU correctness references; FlagGems is not required. The default minimum is 100 operator families (aliases and in-place/out variants merged). See [testing](docs/TESTING.md).
