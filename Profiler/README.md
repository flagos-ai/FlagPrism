# FlagTree Profiler - A Profiler for Triton

FlagTree Profiler records GPU kernel activity for Python workloads. Use Detail
to see where a Triton kernel spends time and which source lines produced the
recorded operations.

## Capture and read a kernel timeline

Start with **level 1** to see source-linked phases. Use **level 2** to inspect
individual observation sites and any additional fields the backend records.
From a FlagTree installation with the backend's recorder, run:

```bash
flagtree-profiler --name profile-run --mode detail:level=1 workload.py
flagtree-profiler timeline-view profile-run --views both -o timeline-views
```

Choose fresh capture and export paths. To capture only part of the workload,
start and finish the session in Python:

```python
from flagtree import profiler

session = profiler.start("kernel-run", mode=profiler.mode.Detail(level=2))
try:
    run_kernel()
finally:
    profiler.finalize(session)
```

Open `timeline-views/index.html` to choose a capture and navigate between
source lines and events. Each capture scope also has two files for Perfetto:

| File | What to look for |
| --- | --- |
| `execution.pftrace` | Follow the recorded operations on each observed execution unit. |
| `pipeline.pftrace` | Follow the same observations by role, such as producer, consumer or wait. |

A wait interval has timestamps at both ends. A gap is time between
observations. Compare timestamps across execution units only when the export
identifies a shared clock. On NVIDIA, each selected thread block is captured
at its compiled size. For standalone HTML, omit `--views both`.

### Collect hardware counters

On NVIDIA, Ascend, HCU and Enflame, the CLI can collect device properties,
activity samples and available hardware counters. Select the backend
(`nvidia`, `cann`, `hcu` or `enflame`) and the device your script uses:

```bash
flagtree-profiler -b nvidia --device 0 --counters --counter-metrics coverage \
  --replay-mode independent -n run workload.py
```

The `coverage` preset reruns the script in fresh processes. Use a repeatable
workload. Open `run/report/index.html` or read `run/ai/counters.json` for each
metric's source, scope and collection status. Device samples cover the whole
card. On NVIDIA, SASS counts aggregate invocations of a function, while CUPTI
PMU counters describe individual profiled ranges. L2 hit rate uses hits and
misses from the same range and is unavailable when their sum is zero.
`run/raw/pmu/ranges.json` lists replay passes and range IDs. Launch names
require an ordered sequence of direct launches on one thread and stream.

The available metrics depend on the SDK and counter permissions. For NVIDIA,
build with the CUPTI SASS and Range Profiler headers and library. Set
`CUPTI_ROOT` for a nonstandard SDK location. On HCU and Ascend, add
`-k instrumentation` for a synchronized host interval and an IR estimate of
memory bytes. See `flagtree-profiler --help` for device, timeout and counter options.

## Installation

Build from the FlagTree checkout with the SDK for your GPU. To build a
specific FlagPrism checkout alongside FlagTree, set `FLAGPRISM_SOURCE_DIR`
to its absolute path. For example, on NVIDIA:

```bash
unset FLAGTREE_BACKEND
FLAGPRISM_BACKEND=nvidia TRITON_BUILD_FLAGPRISM=ON \
  python -m pip install . --no-build-isolation
```

This installs `flagtree.profiler` and `flagtree.debugger` in the FlagTree
wheel. For Moore Threads, set both backend variables to `mthreads`. With
a FlagTree build configured for AMD or Tianshu, select `FLAGPRISM_BACKEND=amd`
or `FLAGPRISM_BACKEND=tianshu`, respectively. The AMD build requires ROCm
and includes rocprofiler-sdk (kernel/memcpy device timing and hardware
counters) and the Detail recorder.

For NVIDIA and MetaX Detail, the FlagTree compiler must expose the optimized
LLVM hook and the launcher must validate the profiling buffer before
allocation. For other backend-specific setup, see the
[Enflame guide](../docs/enflame.md) or the [Ascend guide](docs/ascend.md).

## Usage

### Basic usage

More examples can be found in the [tutorials](tutorials) directory.

FlagTree Profiler can be used to profile *functions* and *regions* in Python code.

- The following examples demonstrate how to use FlagTree Profiler to profile a simple Python function.

```python
import flagtree.profiler as profiler

# name: The path to the profile data
# context: The method used to annotate the context of each GPU kernel. Currently, "shadow" and "python" are supported.
session_id = profiler.profile(func, name="profile_name", context="python")(args)
```

- The following examples demonstrate how to use FlagTree Profiler to profile a region in Python code.

```python
session_id = profiler.start(name="profile_name", context="python")
...
# Skip a region
profiler.deactivate(session_id)
...
# Restart profiling
profiler.activate(session_id)
...
# Write out the profile data and finalize the profiler
profiler.finalize()
```

### Scope

Unlike the *python* context that provide users with files, functions, and lines where the GPU kernels are invoked, the *shadow* context provides users with the annotated regions in the code. The following example demonstrates how to use the *shadow* context.

```python
import flagtree.profiler as profiler


session_id = profiler.start(name="profile_name", context="shadow")

with profiler.scope("test0"):
    with profiler.scope("test1"):
        foo[1,](x, y)
with profiler.scope("test2"):
    foo[1,](x, y)

...
profiler.finalize()
```

The *scope* utility also accepts flexible metrics, provided with a dictionary that maps from a string (metric name) to a value (int or float).
FlagTree Profiler will aggregate the metrics for each scope and write them to the profile data.
It is useful for users to understand the performance of the model at a high level.

```python
with profiler.scope("test0", {"bytes": 1000}):
    with profiler.scope("test1", {"bytes": 2000}):
        foo[1,](x, y)
with profiler.scope("test2", {"bytes": 3000}):
    foo[1,](x, y)
```

### Backend and mode

The profiler selects a collector from the active Triton device. Use `--backend`
on the CLI or `backend=` in Python to select one explicitly. For source-linked
timelines, select [Detail](#capture-and-read-a-kernel-timeline). For vendor
counters collected in separate runs, see [counter replay](#collect-hardware-counters).

- **`nvidia`**: The default NVIDIA backend. It uses the in-process CUPTI
  activity stream and supports the derived vendor metrics `launch_stats` (one
  kernel activity record) and `kernel_duration` (activity duration in
  microseconds). `launch_stats` also exposes CUPTI launch geometry, block
  threads, registers per thread, shared/local-memory reservations, graph and
  cluster properties when the driver supplies them. These are
  activity-derived values, not hardware counters. The `memory` metric imports
  CUPTI memcpy/memset activity bytes, direction and transfer-rate estimates;
  it is not a DRAM utilization counter. The `instruction` metric reuses the
  CUPTI PC-sampling path and exports sampled instruction/stall buckets; it is
  sampling data rather than a raw PM counter. Requesting `instruction` enables
  PC sampling automatically. NVIDIA vendor PC sampling is best effort: when
  the driver denies performance-counter access (for example CUPTI error 35),
  the base activity profile is still finalized and the reason is recorded in
  `*.vendor.json` instead of aborting the application. The hardware-counter
  metrics `occupancy`, `throughput`, `bandwidth`, and `instruction_count` use
  the CUPTI range-profiler plus NVPW/Perfworks; their values are evaluated
  per AutoRange kernel and exposed with the `*_percent` aliases where the
  selected NVIDIA metric is a percentage. `bandwidth` is DRAM throughput as a
  percentage of sustained peak, while `memory` remains the activity-derived
  byte/rate stream. Hardware-counter sessions use Kernel Replay and therefore
  take precedence over the optional PC-sampling `instruction` metric when
  both are requested; the disabled path is recorded as a degradation.
- **`cupti`**: The legacy NVIDIA collector. Select it explicitly for
  `pcsampling` (instruction sampling) or compatibility with existing traces.
  The NVIDIA vendor backend also accepts `pcsampling` as a mode token when
  combined with `vendor_metrics`.
- **`hcu`** (alias `hygon`): Native DTK ROCtracer device timing, session
  attribution, module launch/resource metrics, theoretical occupancy, and
  memory/API activities. Shared IR hooks add operation and logical byte counts.
  `--rocprof` separately captures per-dispatch hardware counters in one process
  run. See [HCU setup, limits and validation](../docs/hcu.md).
- **`roctracer`**: Collects AMD kernel activity through ROCtracer. Detail uses a separate LLVM recorder on AMD.
- **`amd`**: Native ROCm backend for Radeon/Instinct GPUs (W7900, R9700,
  MI308X), built on rocprofiler-sdk rather than ROCtracer. Captures kernel
  launch/resource metrics, theoretical occupancy, device-side memcpy/memset
  timing (with an achieved `amd.bandwidth_gb_s` derived from the device-side
  byte count and duration), and per-dispatch hardware counters
  (`hardware_counters`, selected via the `amd_hardware_counters` adapter
  option, a comma-separated list of rocprofiler-sdk counter names such as
  `SQ_WAVES,GRBM_GUI_ACTIVE`; some counters are populated only on CDNA
  architectures and report 0 on RDNA via rocprofiler-sdk's
  dispatch_counting_service). The `instruction` metric reuses rocprofiler-sdk's
  PC sampling service (preferring the STOCHASTIC method for instruction-type
  and stall-reason buckets, exported as `amd.pcsample.<bucket>`, falling back
  to HOST_TRAP's flat sample count where that's all a GPU supports) and is
  **CDNA/MI300-series only**: rocprofiler-sdk does not expose any PC sampling
  configuration on RDNA (confirmed via `rocprofv3 --list-avail` on W7900 and
  R9700), where requesting it degrades cleanly instead of collecting
  anything. `hardware_counters` and `instruction` cannot be requested
  together (rocprofiler-sdk documents PC sampling and counter collection as
  unable to share a context); `hardware_counters` takes precedence. Debugger
  L1/L2 are supported through FlagTree's HIP launcher.
- **`instrumentation`**: Available on both NVIDIA and AMD GPUs, this backend enables collection of custom metrics and advanced instrumentation.
- **`cann`**: Uses the Ascend vendor adapter and CANN runtime/import path.
- **`mthreads`**: Uses the native MUPTI callback/activity interface. The
  in-process path reports launch geometry, theoretical occupancy, static
  resource usage and theoretical peak memory bandwidth.
- **`metax`** (alias `maca`): MCPTI activity records provide device kernel
  times. The adapter can also collect supported MCPTI counter ranges. Detail
  uses the MACA LLVM recorder. See the [MetaX guide](../docs/metax.md).
- **`tianshu`**: The Triton IR hook reports operation and memory summaries.
  Detail records device timestamps. Use `--ixkn` for vendor CSV metrics.
  See the [CoreX guide](docs/tianshu.md).
- **`enflame`**: TOPSPTI records activity. GCU300 Detail uses the GCU recorder;
  TCU provides vendor counters. See the [Enflame guide](../docs/enflame.md).

#### Moore Threads / MUPTI

The verified mthreads vendor mode is:

```python
import flagtree.profiler as profiler

profiler.start(
    name="mthreads_profile",
    backend="mthreads",
    mode=("runtime_base:vendor_metrics=launch_stats,occupancy,"
          "resource_usage,peak_memory_bandwidth"),
)
# launch Triton kernels
profiler.finalize()
```

The default native path uses MUPTI launch callbacks and writes a session-local
`*.mupti.csv`, then associates those rows with FlagPrism runtime events in the
`*.vendor.json` artifact. Set `mupti_activity=1` in the mode only on MUSA
runtimes where the activity-buffer path is known to be stable; MUSA 4.3 can
retain incomplete activity buffers during shutdown. An explicit
`mupti_import_path=<csv>` remains available for import-only validation.

`occupancy` is calculated from the real MUSA occupancy API and the device's
maximum resident-thread limit. `resource_usage` includes registers and shared
memory per block and their share of the per-MP limits.
`peak_memory_bandwidth` is a device-property-derived theoretical peak; it is
not achieved bandwidth. `estimated_cycles` is available only with a stable
MUPTI activity stream or an imported export because callback duration is host
API time, not kernel execution time.

Replay-based `instruction_count`, `cycles`, `memory_bandwidth`,
`sm_utilization`, and arbitrary `hardware_counters` are currently disabled.
The retained MCU wrapper and CSV importer are not exposed through the CLI.
Requests for these metrics produce an explicit degradation reason while the
in-process metrics remain usable.

<!-- TODO(FlagPrism): Enable and validate MCU integration when a compatible
Moore Threads MCU, MUSA SDK, and driver test environment is available. -->

#### Instruction Sampling

FlagTree Profiler supports instruction sampling on NVIDIA GPUs.
You may experience ~20x end-to-end overhead when using instruction sampling, although the overhead for each individual GPU kernel is negligible.
The overhead is mostly caused by data transfer and processing on the CPU.
Additionally, the flagtree-profiler-viewer options `-i <regex> -d <depth> -t <threshold>` can be helpful for filtering out GPU kernels that are not of interest.
The following example demonstrates how to use instruction sampling:

```python
import flagtree.profiler as profiler

profiler.start(name="profile_name", context="shadow", backend="cupti_pcsampling")
```

#### Instrumentation

The instrumentation backend allows for detailed, fine-grained profiling of intra-kernel behavior, generating trace or tree views similar to those produced by coarse-grained profiling.
By default, if no `mode` is specified, FlagTree Profiler profiles kernel cycles, which may require shared memory. If there is insufficient shared memory, profiling will abort and a warning will be displayed. Future releases will introduce additional instrumentation modes.

**Host-side usage:**

```python
import flagtree.profiler as profiler

profiler.start(
    name="profile_name",
    backend="instrumentation",
    mode="<mode0>=<option0>:<mode1>=<option1>:..."
)
```

**Kernel-side usage:**

**Caution**: For DSL level instrumentation, **only Gluon** semantic is enabled by default.
Instrumenting kernels written in Triton DSL is disable because Triton's higher-level IR undergoes
aggressive compiler rewrites (loop pipelining, instruction re-ordering, IR duplication, etc.).
These transformations can invalidate naïve instrumentation and lead to misleading results.

```python
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

import flagtree.profiler.language as pl

@gluon.jit
def kernel(...):
    pl.enter_scope("scope0")
    for i in range(iters):
        gl.load(...)
    pl.exit_scope("scope0")
    with pl.scope("scope1"):
        for i in range(iters):
            gl.load(...)
```

Advanced users can instrument either the `ttir` or `ttgir` intermediate representations for even finer-grained measurement. The relevant instructions are `proton.record start` and `proton.record end`; `proton` remains the internal MLIR dialect name. This can be combined with the environment variable `TRITON_KERNEL_OVERRIDE=1` for custom kernel overrides. For detailed steps, refer to the Triton [documentation](https://github.com/triton-lang/triton?tab=readme-ov-file#tips-for-hacking) under the **Kernel Override Steps** section. We have also assembled a [tutorial](tutorials/ttgir_override) that demonstrates how to use the IR-based instrumentation.

#### Merging profiles for postmortem analysis

We could use concurrent sessions to profile the same code region using different backends, and then merge the profiles using hatchet for postmortem analysis. In the following example, the `cupti` backend obtains different metrics than the `instrumentation` backend, and thus it makes sense to merge them using `GraphFrame.add` directly. Otherwise, if there are duplicate metrics, we could customize the `merge` logic or manipulate the dataframes.

```python

import flagtree.profiler as profiler

profiler.start(name="profile_name0", context="shadow", backend="cupti")
profiler.start(name="profile_name1", context="shadow", backend="instrumentation")

...

profiler.finalize()
```

### Hook

```python
import flagtree.profiler as profiler
from typing import NamedTuple

# hook: When hook="triton", it enables profiler to invoke launch_metadata function before launching the GPU kernel
profiler.start("profile_name", hook="triton")

def metadata_fn(
    grid: tuple,
    metadata: NamedTuple,
    args: dict
):
    return {"name": "<kernel_name>", "flops8": 1.0}

@triton.jit(launch_metadata=metadata_fn)
def foo(x, y):
    tl.store(y, tl.load(x))
```

The `metadata_fn` function is called before launching the GPU kernel to provide metadata for the GPU kernel, which returns a dictionary that maps from a string (metadata name) to a value (int or float).

Currently, **only the launch hook is supported**. In the dictionary returned by the `metadata_fn` function, we can supply the following keys:

```python
name: str  # The name of the kernel
flops8: float  # The number of 8-bit floating-point operations
flops16: float  # The number of 16-bit floating-point operations
flops32: float  # The number of 32-bit floating-point operations
flops64: float  # The number of 64-bit floating-point operations
bytes: int  # The number of bytes expected to be transferred
```

### Command line

FlagTree Profiler can be used as a command-line tool to profile Python scripts and Pytest tests.
The following examples demonstrate how to use FlagTree Profiler command-line.

```bash
flagtree-profiler [options] script.py [script_args] [script_options]
flagtree-profiler [options] pytest [pytest_args] [script_options]
python -m flagtree.profiler.cli [options] script.py [script_args] [script_options]
```

When profiling in the command line mode, the `profiler.start` and `profiler.finalize` functions are automatically called before and after the script execution. Any `profiler.start` and `profiler.finalize` functions in the script are ignored. Also, in the command line mode, only a single *session* is supported. Therefore, `profiler.deactivate(session_id=1)` is invalid, while `profiler.deactivate(session_id=0)` is valid.

### Visualizing the profile data

By default, profiler profiles are in the *json* format and can be read by *Hatchet*. The following command visualizes the profile data on terminal.

```bash
pip install llnl-hatchet
flagtree-profiler-viewer -m time/s <profile.hatchet>
```

NOTE: `pip install hatchet` does not work because the API is slightly different.

If you want to dump the entire trace but not just the aggregated data, you should set the data option to `trace` when starting the profiler.

```python
import flagtree.profiler as profiler

profiler.start(name="profile_name", data="trace")
```

The dumped trace will be in the chrome trace format and can be visualized using the `chrome://tracing` tool in Chrome or the [perfetto](https://perfetto.dev) tool.

### Visualizing sorted profile data

In addition visualizing the profile data on terminal through Hatchet. A sorted list of the kernels by the first metric can be done using the --print-sorted flag with flagtree-profiler-viewer

```bash
flagtree-profiler-viewer -m time/ns,time/% <profile.hatchet> --print-sorted
```

prints the sorted kernels by the time/ns since it is the first listed.

More options can be found by running the following command.

```bash
flagtree-profiler-viewer -h
```

## Advanced features and knowledge

### Thread management

We guarantee that calls to `flagtree.profiler._native`, such as `enter_scope`, are synchronized using explicit locks.
For operations that do not trigger native calls, including callbacks to CUDA/HIP APIs, we use separate locks to protect data structures accessed concurrently by multiple threads.
For example, the `enter_op` method in `OpInterface` can be invoked by the main thread that involves triton operators, as well as by helper threads that invoke torch operators.

### `cpu_timed_scope`

`cpu_timed_scope` is a utility that wraps `scope` to measure the CPU time of a scope along with other metrics.
The following example demonstrates how to use `cpu_timed_scope`:

```python
import flagtree.profiler as profiler

with profiler.cpu_timed_scope("test"):
    foo[1,](x, y)
```

The `cpu_timed_scope` output metric is referred to as `cpu_time`, while `time` represents accelerator (e.g., GPU) time.
The key distinction between `cpu_time` and `time` lies in their inclusivity: `cpu_time` is exclusive, whereas `time` is inclusive.
This difference arises because the time spent on individual kernels represents the smallest measurable time granularity, and each kernel is mutually exclusive.
This exclusivity allows time to be accurately accumulated across parent scopes for `time`.
In contrast, `cpu_time` measures the time within a specific scope.
Since a parent scope encompasses the time spent in its child scopes, summing `cpu_time` from child scope into parent scope would result in double counting.
To visualize both the CPU and GPU time, we can use the following command:

```bash
flagtree-profiler-viewer -m time/ns,cpu_time/ns <profiler.hatchet>
```

### Metrics naming

Custom metrics should follow this format: `metric_name (unit) (type)`.
We prefer no space within the metric name.
`unit` and `type` are optional fields.

There are three types of metrics in profiler: inclusive, exclusive, and property metrics.
By default, a metric is inclusive.
The metric types are distinguished by the suffix of their names.
The following table shows the suffix for each type and its meaning:

| Suffix | Name | Meaning |
| --- | --- | --- |
| (inc) or "" | Inclusive metric | The metric is accumulated at a scope and can be propagated to the parent scope. |
| (exc) | Exclusive metric | The metric is accumulated at a scope and cannot be propagated to the parent scope. |
| (pty) | Property metric | The metric is a property of the scope and cannot be accumulated or propagated. |

### State annotation

In addition to `profiler.scope`, we can also customize the call path of each GPU operation using `profiler.state`.

`state` is different from `scope` in several ways:

1. State is not recursive; each operation can have only a single state. Inner most state will overwrite the outer most state.
2. A states is a suffix, meaning that the original call path will append a state above the name of each kernel.
3. State is compatible with both Python and shadow contexts.

The following example demonstrates a basic use of state:

```python
with profiler.scope("test"):
    with profiler.state("state0"):
        with profiler.scope("test0"):
            foo0[1,](x, y)
        with profiler.scope("test1"):
            foo1[1,](x, y)
```

The call path of `foo1` will be `test->test1->state0`.

## Known issues

- CUDA graph

`hooks` cannot be used to accurately accumulate the number of FLOPs in CUDA graph mode profiling because kernels are captured and launched separately; metrics are not accumulated when kernels are launched in graph mode. This issue can be circumvented by using `scope` to supply FLOPs.

If profiling is initiated after CUDA graph capturing, there may be minor memory leak issues.
This is because the number of kernels in a graph instance (i.e., `cuGraphExec`) is unknown, preventing the deletion of mappings between the kernel ID and the graph ID.

- Instruction sampling

If you encounter permission related problems when using instruction sampling, you can lookup this [page](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters) for help.

The overhead of instruction sampling on NVIDIA GPUs is about 20x using FlagTree Profiler because we haven't enabled continuous sampling yet.
Continuous sampling can allow for more runtime optimizations, but it makes it more challenging to attribute performance data back to the GPU kernels because: (1) it enables profiling of concurrent kernels, (2) it doesn't allow profiling of time and instruction samples simultaneously, and (3) it works best if we have a separate thread dedicated to attributing instruction samples to the GPU kernels

- Visible devices on AMD GPUs

Environment variables such as `HIP_VISIBLE_DEVICES`, and `CUDA_VISIBLE_DEVICES` are not supported on AMD GPUs. Once it's set, we cannot find a valid mapping between the device ID returned by RocTracer and the physical device ID. Instead, `ROCR_VISIBLE_DEVICES` is recommended to be used.

This limitation is specific to the legacy `roctracer` backend. The `amd`
backend (rocprofiler-sdk) derives the reported device ordinal from the same
`hipGetDevice()` call the launching thread itself made, not from
rocprofiler-sdk's agent enumeration, so it is unaffected by masking:
`HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` are
all supported, including with `resource_usage` and `theoretical_occupancy`
enabled, and report the ordinal relative to the visible set (matching
`torch.cuda.current_device()`), not the physical device ID.
