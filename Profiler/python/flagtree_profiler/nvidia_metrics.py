"""Explicit NVIDIA replays. Preserve Kineto correlations and CUPTI function/PC identities."""
import ctypes
from collections import Counter
import math
from pathlib import Path
import tempfile
from functools import partial
import json
import re
import shutil
import subprocess

from ._counter_replay import in_process
from ._device_metrics import driver_check, metric, observe, runtime_memory, triton_properties


def coverage_passes():
    return {
        name: partial(in_process, "nvidia_metrics", name)
        for name in ("kineto", "sass", "occupancy", "pmu")
    }


# Keep the native expressions with their denominators in the exported report.
_PMU_METRICS = {
    "sm__warps_active.avg.pct_of_peak_sustained_active":
    ("achieved warp occupancy", "%"),
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": ("SM throughput", "%"),
    "dram__throughput.avg.pct_of_peak_sustained_elapsed":
    ("DRAM throughput", "%"),
    "dram__bytes_read.sum": ("DRAM bytes read", "B"),
    "dram__bytes_write.sum": ("DRAM bytes written", "B"),
    "smsp__inst_executed.sum":
    ("executed warp instructions", "warp instructions"),
    "l1tex__t_sectors.sum": ("L1TEX sectors requested", "sectors"),
    "sm__pipe_alu_cycles_active.sum": ("ALU active cycles summed over SMs",
                                       "cycles"),
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed":
    ("ALU active cycles relative to elapsed peak", "%"),
    "lts__t_sectors_lookup_hit.sum": ("L2 lookup hits", "sectors"),
    "lts__t_sectors_lookup_miss.sum": ("L2 lookup misses", "sectors"),
    "lts__t_sector_hit_rate.pct": ("vendor L2 sector hit rate", "%"),
}


def pmu(device, application, directory):
    from . import _sass
    index, context, workload = _context(device, application)
    if not hasattr(_sass, "ranges"):
        raise RuntimeError("This build lacks CUPTI Range Profiler support")
    # An earlier invocation only sizes the image. All labels and values below
    # come from the same live context and replay.
    capacity = 64
    kineto_path = directory.parent / "kineto" / "readings.json"
    if kineto_path.is_file():
        earlier = json.loads(kineto_path.read_text()).get("counter_groups", [])
        capacity = max(
            capacity,
            sum(g["scope"] == "kernel" and g.get("device") == index
                for g in earlier))
    while True:
        try:
            (ordered, launches), rows, dropped, names, passes = _sass.ranges(
                index, context, list(_PMU_METRICS), capacity, workload)
            break
        except _sass.CounterResourceBusy:
            # Retry setup with a smaller image. The application hasn't started.
            if capacity == 1:
                raise
            capacity = max(1, capacity // 2)
    raw = dict(
        device=index,
        range_capacity=capacity,
        ranges_dropped=dropped,
        metric_names=names,
        kernel_replay_passes=passes,
        ordered=ordered,
        ranges=[(rid, [v if math.isfinite(v) else None for v in values])
                for rid, values in rows],
        launches=[dict(name=name, correlation=cid) for name, cid in launches])
    (directory / "ranges.json").write_text(json.dumps(raw, allow_nan=False))
    return import_pmu(raw)


def import_pmu(raw):
    rows, launches = raw["ranges"], raw["launches"]
    dropped = raw["ranges_dropped"]
    # CUPTI automatic range names are execution ordinals. Correlate them only
    # for a complete, single-thread, single-stream sequence of direct launches.
    named = (raw["ordered"] and not dropped and len(rows) == len(launches)
             and {str(i)
                  for i in range(len(launches))} == {r[0]
                                                     for r in rows})
    unsupported = set(_PMU_METRICS).difference(raw["metric_names"])
    notes = (["Unavailable CUPTI metrics: " +
              ", ".join(sorted(unsupported))] if unsupported else [])
    if dropped:
        notes.append(
            f"CUPTI dropped {dropped} ranges (capacity {raw['range_capacity']})"
        )
    if raw["ordered"] and len(launches) > len(rows):
        notes.append(
            f"Captured {len(rows)} ranges for {len(launches)} direct launches")
    if rows and not named:
        notes.append(
            "Kernel names unavailable for this replay; showing CUPTI range IDs"
        )
    groups = []
    for range_id, readings in rows:
        values = dict(zip(raw["metric_names"], readings, strict=True))
        metrics = []
        for key, value in values.items():
            label, unit = _PMU_METRICS[key]
            description = key
            if value is not None and value < 0:
                value = None
            if key == "lts__t_sector_hit_rate.pct" and value is not None and value > 100:
                description += " (vendor replay estimate exceeds 100%; see the sector counts)"
            metrics.append(metric(label, value, unit, description))
        hits = values.get("lts__t_sectors_lookup_hit.sum")
        misses = values.get("lts__t_sectors_lookup_miss.sum")
        ratio = None
        if all(v is not None and v >= 0
               for v in (hits, misses)) and hits + misses:
            ratio = 100 * hits / (hits + misses)
        metrics.append(
            metric(
                "L2 sector hit rate", ratio, "%",
                "100 × lookup hits / (lookup hits + lookup misses); "
                "requires a positive sector count"))
        group = dict(name=f"CUPTI range {range_id}",
                     device=raw["device"],
                     range_id=range_id,
                     invocations=1,
                     scope="kernel_replay",
                     source="CUPTI Range Profiler",
                     metrics=metrics)
        if named:
            group.update(launches[int(range_id)])
        groups.append(group)
    return dict(counter_groups=groups, capture_notes=notes)


def kineto(device, application, directory):
    import torch
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=True,
                 with_flops=True) as session:
        application()
        torch.cuda.synchronize(device)
    raw = directory / "kineto.json"
    session.export_chrome_trace(str(raw))
    trace = json.loads(raw.read_text())
    events = trace["traceEvents"]
    operators = {
        e["args"]["External id"]: e
        for e in events
        if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})
    }
    kernel_counts = Counter(
        e.get("args", {}).get("External id") for e in events
        if e.get("cat") == "kernel")
    groups = []
    for event in events:
        category = event.get("cat")
        if event.get("ph") != "X" or category not in ("cuda_runtime",
                                                      "cuda_driver", "kernel"):
            continue
        args = event.get("args", {})
        if category != "kernel" and "Launch" not in event["name"]:
            continue
        metrics = [metric("duration", event["dur"], "µs")]
        if category == "kernel":
            external = args.get("External id")
            parent = operators.get(external, {})
            inputs = parent.get("args", {})
            dims = inputs.get("Input Dims", [])
            if (kernel_counts[external] == 1
                    and parent.get("name") == "aten::add"
                    and inputs.get("Input type", [])[:2] == ["float", "float"]
                    and inputs.get("Concrete Inputs", [])[-1:] == ["1"]
                    and len(dims) >= 2 and dims[0] == dims[1]):
                metrics.append(
                    metric(
                        "logical FP32 additions", math.prod(dims[0]), "FLOP",
                        f"Elements of the aten::add output, Kineto External id {external}"
                    ))
            for key, unit in [("registers per thread", "registers/thread"),
                              ("shared memory", "B"),
                              ("est. achieved occupancy %", "%")]:
                if key in args:
                    metrics.append(metric(key, args[key], unit))
        groups.append(
            dict(name=event["name"],
                 source="Kineto/CUPTI",
                 scope="kernel" if category == "kernel" else "host_api",
                 capture_id=trace.get("trace_id"),
                 correlation=args.get("correlation"),
                 pid=event.get("pid"),
                 tid=event.get("tid"),
                 device=args.get("device"),
                 stream=args.get("stream"),
                 start_us=event["ts"],
                 grid=args.get("grid"),
                 block=args.get("block"),
                 metrics=metrics))
    return {"counter_groups": groups}


def derived_metrics(groups):
    # Rated FP32 peak and the measured duration must belong to the same device.
    peaks = {
        g["runtime_device"]: m["value"]
        for g in groups if g["scope"] == "official_device_specification"
        for m in g["metrics"] if m["name"] == "FP32" and m["unit"] == "TFLOP/s"
    }
    for group in groups:
        if group.get("collection_pass") != "kineto":
            continue
        values = {m["name"]: m["value"] for m in group["metrics"]}
        peak = peaks.get(group["device"])
        if peak and values.get("duration",
                               0) > 0 and "logical FP32 additions" in values:
            pct = 100 * values["logical FP32 additions"] / (
                values["duration"] * 1e6 * peak)
            group["metrics"].append(
                metric(
                    "effective FP32 utilization", pct, "%",
                    f"100 × logical FP32 additions / kernel duration / {peak:g} TFLOP/s"
                ))


def _sku_specs(index):
    import torch
    name = torch.cuda.get_device_name(index)
    if name != "NVIDIA RTX PRO 6000 Blackwell Workstation Edition":
        return []
    # Dense boost peaks for the Workstation Edition, Appendix A of the GB202 whitepaper.
    source = (
        "https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/"
        "quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf"
    )
    peaks = [("tensor FP4", 2015.2, "TFLOP/s"),
             ("tensor FP8", 1007.6, "TFLOP/s"),
             ("tensor INT8", 1007.6, "TOP/s"),
             ("tensor FP16", 503.8, "TFLOP/s"),
             ("tensor BF16", 503.8, "TFLOP/s"),
             ("tensor TF32", 251.9, "TFLOP/s"), ("FP16", 126.0, "TFLOP/s"),
             ("BF16", 126.0, "TFLOP/s"), ("FP32", 126.0, "TFLOP/s"),
             ("INT32", 126.0, "TOP/s"), ("DRAM bandwidth", 1792, "GB/s"),
             ("combined L1/shared capacity", 128, "KiB/SM")]
    refs = "https://docs.nvidia.com/nsight-compute/"
    return [
        dict(name=name,
             source=source,
             runtime_device=index,
             scope="official_device_specification",
             metrics=[metric(*entry) for entry in peaks]),
        dict(name=name,
             source=refs + "ProfilingGuide/index.html",
             scope="architecture_specification",
             metrics=[
                 metric("L1 cache line", 128, "B"),
                 metric("L2 cache line", 128, "B"),
                 metric("sector", 32, "B")
             ]),
        dict(name=name,
             source=refs + "ComputeTriage/",
             scope="architecture_specification",
             metrics=[
                 metric("shared bank width", 4, "B"),
                 metric("ideal shared bandwidth", 128, "B/SM/cycle",
                        "32 banks × 4 B, conflict-free")
             ])
    ]


def observe_device(device):
    import torch
    from . import _gpm
    cuda = ctypes.CDLL("libcuda.so.1")
    ids = {
        1: "graphics active",
        2: "SM busy",
        3: "SM occupancy",
        5: "tensor active",
        6: "DFMA tensor active",
        7: "FP16 tensor active",
        9: "integer tensor active",
        10: "DRAM bandwidth utilization"
    }

    def properties(index):
        attrs = {
            16: ("SM count", "SM"),
            12: ("registers per block", "32-bit registers"),
            82: ("registers per SM", "32-bit registers"),
            38: ("L2 capacity", "B"),
            81: ("shared memory per SM", "B"),
            97: ("opt-in shared memory per block", "B")
        }
        values = []
        for attr, (name, unit) in attrs.items():
            value = ctypes.c_int()
            rc = cuda.cuDeviceGetAttribute(ctypes.byref(value), attr, index)
            values.append(
                metric(name, None if rc else value.value, unit,
                       f"CUDA return {rc}" if rc else None))
        return [
            dict(name=torch.cuda.get_device_name(index),
                 source="cuDeviceGetAttribute",
                 scope="device_specification",
                 runtime_device=index,
                 metrics=values)
        ]

    def window(index):
        return _gpm.window("nvml", "libnvidia-ml.so.1",
                           cuda.cuDeviceGetPCIBusId, ids, 477, index)

    return observe(torch.cuda,
                   device, [
                       partial(runtime_memory, torch.cuda), properties,
                       triton_properties, _sku_specs
                   ],
                   window=window)


def _context(device, application):
    import torch
    index = torch.cuda.current_device() if device is None else device
    torch.cuda.current_stream(index)
    context = ctypes.c_void_p()
    driver_check(
        ctypes.CDLL("libcuda.so.1").cuCtxGetCurrent(ctypes.byref(context)),
        "cuCtxGetCurrent")

    def workload():
        application()
        torch.cuda.synchronize(index)

    return index, context.value, workload


def occupancy(device, application, directory):
    from . import _sass
    index, context, workload = _context(device, application)
    driver = ctypes.CDLL("libcuda.so.1")
    threads_per_sm = ctypes.c_int()
    driver_check(
        driver.cuDeviceGetAttribute(ctypes.byref(threads_per_sm), 39, index),
        "max threads per SM")
    records = _sass.launches(context, workload)
    groups = []
    query = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor
    for name, function, threads, shared, correlation in records:
        blocks = ctypes.c_int()
        rc = query(ctypes.byref(blocks), ctypes.c_void_p(function), threads,
                   ctypes.c_size_t(shared))
        value = None if rc or not threads_per_sm.value else 100 * blocks.value * threads / threads_per_sm.value
        groups.append(
            dict(
                name=name,
                source=query.__name__,
                scope="launch_configuration",
                device=index,
                correlation=correlation,
                block_threads=threads,
                dynamic_shared_bytes=shared,
                metrics=[
                    metric("active blocks per SM",
                           None if rc else blocks.value, "blocks"),
                    metric("max threads per SM", threads_per_sm.value,
                           "threads"),
                    metric(
                        "theoretical occupancy", value, "%",
                        f"SDK return {rc}" if rc else
                        "100 × active blocks per SM × block threads / max threads per SM"
                    )
                ]))
    return {"counter_groups": groups}


def sass(device, application, directory):
    from . import _sass
    index, context, workload = _context(device, application)
    with tempfile.TemporaryDirectory(dir=directory) as images:
        rows = _sass.collect(index, context, images, workload)
        (directory / "sass.json").write_text(json.dumps(rows))
        return import_sass(rows, directory, index, Path(images))


def import_sass(rows, directory, device, images):
    by_function, opcodes, notes = {}, {}, []
    disassembler = shutil.which("cuobjdump")
    for crc in {r[0] for r in rows}:
        image = images / f"{crc}.cubin"
        if not image.is_file() or not disassembler:
            notes.append(
                f"Module {crc}: exact opcodes unavailable without its cubin and cuobjdump"
            )
            continue
        # Only disassemble functions whose PCs the SDK actually counted.
        symbols = sorted({r[1] for r in rows if r[0] == crc})
        proc = subprocess.run([
            disassembler, "--dump-sass", "--function", ",".join(symbols),
            str(image)
        ],
                              capture_output=True,
                              text=True)
        (directory / f"{crc}.sass").write_text(proc.stdout + proc.stderr)
        if proc.returncode:
            notes.append(f"Module {crc}: cuobjdump exited {proc.returncode}")
            continue
        function = None
        for line in proc.stdout.splitlines():
            match = re.search(r"Function : (\S+)", line)
            if match:
                function = match[1]
            match = re.search(
                r"/\*([0-9a-fA-F]+)\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9]*)", line)
            if match and function:
                opcodes[crc, function, int(match[1], 16)] = match[2]
    for crc, name, function_id, pc, counter, value in rows:
        totals = by_function.setdefault((crc, name, function_id), {})
        totals[counter] = totals.get(counter, 0) + value
        opcode = opcodes.get((crc, name, pc))
        if counter.endswith("thread_inst_executed_pred_on") and opcode:
            key = f"{opcode} predicated thread executions"
            totals[key] = totals.get(key, 0) + value
    groups = []
    for (crc, name, ident), totals in by_function.items():
        metrics = []
        for key, value in totals.items():
            unit = "sectors" if key.endswith("sectors_mem_global") else (
                "thread instructions"
                if "thread" in key else "warp instructions")
            metrics.append(metric(key, value, unit))
            if unit == "sectors":
                metrics.append(
                    metric("global request bytes", value * 32, "B",
                           "32 B per global sector"))
        groups.append(
            dict(name=name,
                 scope="kernel_function_replay_aggregate",
                 source="CUPTI SASS Metrics",
                 device=device,
                 cubin_crc=crc,
                 function_index=ident,
                 metrics=metrics))
    return dict(counter_groups=groups, capture_notes=notes)
