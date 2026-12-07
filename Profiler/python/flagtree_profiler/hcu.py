"""Explicit DTK ROCProfiler process capture and lossless counter import.

This path runs the application once with one PMC group. It is separate from
in-process ROCtracer sessions: hardware profiling may serialize dispatches.
Counter names and device IDs retain DTK's units and HSA-agent namespace.
"""
from __future__ import annotations

import csv
import json
from decimal import Decimal
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

DEFAULT_COUNTERS = ("SQ_WAVES", "SQ_INSTS_VALU", "SQ_INSTS_SALU")


def import_rocprof_csv(path, counters):
    associations = []
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "KernelName", "gpu-id", "queue-id", "Index", "BeginNs", "EndNs",
            *counters
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"ROCProfiler CSV missing columns: {sorted(required - set(reader.fieldnames or []))}"
            )
        for row in reader:
            begin, end = int(row["BeginNs"]), int(row["EndNs"])
            if begin <= 0 or end <= begin:
                raise ValueError(
                    "ROCProfiler kernel has invalid device timestamps")
            metrics = {}
            for name in counters:
                value = Decimal(row[name])
                if not value.is_finite() or value < 0:
                    raise ValueError(
                        f"Invalid ROCProfiler counter {name}: {row[name]}")
                metrics[f"hcu.hardware.{name}"] = int(
                    value) if value == value.to_integral_value() else float(
                        value)
            hits = metrics.get("hcu.hardware.TCC_HIT_sum")
            misses = metrics.get("hcu.hardware.TCC_MISS_sum")
            if hits is not None and misses is not None:
                # DTK's L2CacheHit is a ratio. These paired dispatch counts yield percent.
                total = hits + misses
                metrics[
                    "hcu.l2_hit_percent"] = 100 * hits / total if total else None
            for field in ("grd", "wgr", "lds", "arch_vgpr", "wave_size"):
                if row.get(field, "").isdigit():
                    metrics["hcu.dispatch." + field] = int(row[field])
            metrics["hcu.device_id_namespace"] = "rocprof_hsa_agent_index"
            associations.append({
                "state": "collected",
                "source": "hcu_rocprof_hardware_counter",
                "note":
                "Per-dispatch hardware counter; raw DTK units. Profiling can serialize dispatches.",
                "runtime_event": {
                    "scope_id": 0,
                    "op_name": row["KernelName"],
                    "task_id": int(row["Index"]),
                    "correlation_id": int(row["Index"]),
                    "device_id": int(row["gpu-id"]),
                    "stream_id": int(row["queue-id"]),
                    "start_time_ns": begin,
                    "end_time_ns": end
                },
                "metrics": metrics
            })
    if not associations:
        raise ValueError("ROCProfiler produced no kernel counter records")
    return associations


def export_rocprof(name, csv_path, counters):
    associations = import_rocprof_csv(csv_path, counters)
    base = Path(name)
    vendor = {
        "schema_version": 1,
        "backend": "hcu",
        "importer": "dtk_rocprof_csv",
        "requested_metrics": [{
            "name": c,
            "required": True
        } for c in counters],
        "enabled_metrics": list(counters),
        "raw_inputs": [str(csv_path)],
        "degrade_reasons": [],
        "associations": associations
    }
    meta = {
        "schema_version":
        1,
        "backend":
        "hcu",
        "mode":
        "external_hardware_counters",
        "device_id_namespace":
        "rocprof_hsa_agent_index",
        "application_runs":
        1,
        "counter_units":
        "raw DTK metric units",
        "timing_source":
        "rocprof_device_timestamps",
        "limitations": [
            "Dispatches may be serialized by ROCProfiler",
            "Not an in-process start/stop session",
            "HSA agent indices are not HIP device ordinals"
        ]
    }
    timeline = {"displayTimeUnit": "ns", "traceEvents": []}
    children = []
    for a in associations:
        e = a["runtime_event"]
        duration = e["end_time_ns"] - e["start_time_ns"]
        timeline["traceEvents"].append({
            "ph": "X",
            "cat": "hcu_rocprof_hardware_counter",
            "name": e["op_name"],
            "pid": e["device_id"],
            "tid": e["stream_id"],
            "ts": e["start_time_ns"] / 1000,
            "dur": duration / 1000,
            "args": a["metrics"]
        })
        children.append({
            "frame": {
                "name": e["op_name"],
                "type": "function"
            },
            "metrics": {
                "time (ns)": duration,
                "count": 1,
                "device_id": e["device_id"],
                **a["metrics"]
            },
            "children": []
        })
    outputs = {
        ".vendor.json":
        vendor,
        ".meta.json":
        meta,
        ".timeline.json":
        timeline,
        ".hatchet": [{
            "frame": {
                "name": "ROOT",
                "type": "function"
            },
            "metrics": {},
            "children": children
        }, {}]
    }
    for suffix, document in outputs.items():
        Path(str(base) +
             suffix).write_text(json.dumps(document, indent=2) + "\n")
    return vendor


def _rocprof_command(cli, counters, output, child):
    config = output.with_suffix(".txt")
    config.write_text("pmc: " + " ".join(counters) + "\n")
    return [
        str(cli), "-i",
        str(config), "--timestamp", "on", "-o",
        str(output), *child
    ]


def run_rocprof(name, target_args, counters=DEFAULT_COUNTERS, executable=None):
    if not target_args:
        raise ValueError("--rocprof requires a script or pytest target")
    counters = tuple(counters)
    if not counters or any(
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\[\d+\])?", c)
            for c in counters):
        raise ValueError(
            "Counter names must be DTK metric identifiers; only one PMC group is supported"
        )
    cli = executable or shutil.which(
        "rocprof") or "/opt/dtk/rocprofiler/bin/rocprof"
    if not Path(cli).is_file():
        raise FileNotFoundError(f"ROCProfiler executable not found: {cli}")
    base = Path(name).resolve()
    base.parent.mkdir(parents=True, exist_ok=True)
    # A fresh CSV prevents a failed capture from importing stale results.
    with tempfile.TemporaryDirectory(prefix="flagtree-hcu-",
                                     dir=base.parent) as temp:
        output = Path(temp) / "counters.csv"
        child = [
            sys.executable, "-m", f"{__package__}.hcu", "--child", *target_args
        ]
        command = _rocprof_command(cli, counters, output, child)
        status_path = Path(temp) / "child-status.json"
        child_env = {
            **os.environ, "FLAGPRISM_HCU_CHILD_STATUS": str(status_path)
        }
        with Path(str(base) + ".rocprof.log").open("w") as log:
            completed = subprocess.run(command,
                                       stdout=log,
                                       stderr=subprocess.STDOUT,
                                       check=False,
                                       env=child_env)
        if completed.returncode:
            raise RuntimeError(
                f"ROCProfiler exited {completed.returncode}; see {base}.rocprof.log"
            )
        if not status_path.is_file() or json.loads(
                status_path.read_text()).get("exit_code") != 0:
            raise RuntimeError(
                f"Profiled application failed; see {base}.rocprof.log")
        # Validate before publishing any success report.
        import_rocprof_csv(output, counters)
        saved = Path(str(base) + ".rocprof.csv")
        shutil.copyfile(output, saved)
        return export_rocprof(base, saved, counters)


def _pmc_pass(counters, command, directory, env, device):
    from ._counter_replay import run_tool
    from ._device_metrics import metric
    cli = shutil.which("rocprof") or "/opt/dtk/rocprofiler/bin/rocprof"
    path = directory / "counters.csv"
    isa = "SQ_INSTS_VALU_ADD_F32" in counters
    if isa:
        env = {
            **env, "FLAGPRISM_REPLAY_MODULE": "hcu_isa",
            "FLAGPRISM_REPLAY_PROBE": "snapshot",
            "FLAGPRISM_REPLAY_REPORT": str(directory / "objects.json")
        }
    run_tool(_rocprof_command(cli, counters, path, command), directory, env)
    groups = []
    units = {
        "L1CacheHit": "ratio",
        "L2CacheHit": "ratio",
        "VALUBusy": "%",
        "SALUBusy": "%",
        "MemUnitBusy": "%",
        "FetchSize": "KB",
        "WriteSize": "KB"
    }
    for row in import_rocprof_csv(path, counters):
        event, values = row["runtime_event"], row["metrics"]
        metrics = [
            metric(name, values["hcu.hardware." + name],
                   units.get(name, "count")) for name in counters
        ]
        if "TCC_HIT_sum" in counters:
            for field, unit in [("grd", "work items"),
                                ("wgr", "work items/group"), ("lds", "B"),
                                ("arch_vgpr", "VGPRs"),
                                ("wave_size", "lanes/wave")]:
                if "hcu.dispatch." + field in values:
                    metrics.append(
                        metric(field, values["hcu.dispatch." + field], unit))
        if "hcu.l2_hit_percent" in values:
            metrics.append(
                metric(
                    "L2 hit rate", values["hcu.l2_hit_percent"], "%",
                    "100 × TCC_HIT_sum / (TCC_HIT_sum + TCC_MISS_sum); null when no requests"
                ))
        groups.append(
            dict(name=event["op_name"],
                 source="DTK rocprof",
                 scope="dispatch",
                 dispatch=event["task_id"],
                 hsa_agent=event["device_id"],
                 queue=event["stream_id"],
                 start_ns=event["start_time_ns"],
                 end_ns=event["end_time_ns"],
                 metrics=metrics))
    notes = []
    if isa:
        from .hcu_isa import annotate
        try:
            with path.open() as stream:
                notes = annotate(directory, csv.DictReader(stream), groups)
        except (OSError, ValueError, KeyError,
                subprocess.SubprocessError) as error:
            notes.append(f"ISA attribution unavailable: {error}")
        finally:
            for image in directory.glob("*.hsaco"):
                image.unlink()
    return {"counter_groups": groups, "capture_notes": notes}


def _hipprof(command, directory, env, device):
    from ._counter_replay import run_tool
    from ._device_metrics import metric
    cli = shutil.which("hipprof") or "/opt/dtk/bin/hipprof"
    run_tool([
        cli, "--hip-trace", "--output-type", "0", "-o",
        str(directory / "trace"), *command
    ], directory, env)
    groups = []
    for event in json.loads(
        (directory / "trace.json").read_text())["traceEvents"]:
        kind, name = event.get("cat"), event.get("name", "")
        if event.get("ph") != "X" or not (kind == "HIPOPS" or kind == "HIP"
                                          and "Launch" in name):
            continue
        args = event["args"]
        groups.append(
            dict(name=name,
                 source="DTK hipprof",
                 scope="host_api" if kind == "HIP" else "kernel",
                 pid=args["pid"],
                 correlation=args["index"],
                 device=args.get("devId"),
                 start_ns=int(args["BeginNs"]),
                 end_ns=int(args["EndNs"]),
                 metrics=[metric("duration", int(args["DurationNs"]), "ns")]))
    return {"counter_groups": groups}


def foreground_metrics(source, values):
    from ._device_metrics import metric
    if source != "hcu_activity":
        return None, ()
    fields = {
        "kernel_duration_ns": "ns",
        "active_blocks_per_cu": "blocks/CU",
        "threads_per_block": "threads/block",
        "max_threads_per_cu": "threads/CU",
        "registers_per_thread": "registers/thread",
        "dynamic_shared_memory_bytes": "B",
        "static_shared_memory_bytes": "B",
        "local_memory_bytes_per_thread": "B/thread",
        "theoretical_occupancy_pct": "%"
    }
    for axis in "xyz":
        fields["grid_" + axis] = "blocks"
        fields["block_" + axis] = "threads"
    return "dispatch", [
        metric(name, values["hcu." + name], unit)
        for name, unit in fields.items() if "hcu." + name in values
    ]


def coverage_passes():
    from functools import partial
    # These sets fit a single DTK PMC pass. Keep their dispatch IDs pass-local.
    sets = {
        "l2": ("TCC_HIT_sum", "TCC_MISS_sum", "L2CacheHit"),
        "dram": ("TCC_EA_RDREQ_DRAM_sum", "TCC_EA_WRREQ_DRAM_sum"),
        "vector-add": ("SQ_INSTS_VALU_ADD_F32", "SQ_WAVES_EQ_64",
                       "SQ_WAVES_LT_64", "SQ_WAVES"),
        "l1-lds": ("L1CacheHit", "SQ_INSTS_LDS"),
        "tcp": ("TCP_TOTAL_CACHE_ACCESSES_sum", ),
        "alu": ("VALUBusy", "SALUBusy"),
        "memory-unit": ("MemUnitBusy", ),
        "fetch-size": ("FetchSize", ),
        "write-size": ("WriteSize", )
    }
    return {
        "hipprof": _hipprof,
        **{
            name: partial(_pmc_pass, values)
            for name, values in sets.items()
        }
    }


def observe_device(device):
    import ctypes
    from functools import lru_cache, partial
    import torch
    from ._device_metrics import driver_check, metric, observe, runtime_memory, triton_properties
    cli = shutil.which("hy-smi") or "/opt/hyhal/bin/hy-smi"

    @lru_cache(maxsize=1)
    def bus(index):
        lib = ctypes.CDLL("libamdhip64.so")
        value = ctypes.create_string_buffer(32)
        driver_check(lib.hipDeviceGetPCIBusId(value, len(value), index),
                     "hipDeviceGetPCIBusId")
        return value.value.decode().lower()

    @lru_cache(maxsize=1)
    def management(index):
        output = subprocess.check_output([cli, "--showbus"],
                                         text=True,
                                         timeout=10)
        for number, address in re.findall(
                r"HCU\[(\d+)\].*?PCI Bus:\s*([\da-f:.]+)", output, re.I):
            if address.lower() == bus(index):
                return number
        raise ValueError(f"hy-smi did not enumerate PCI {bus(index)}")

    def caches(index):
        from collections import Counter
        address = bus(index)
        domain, pci_bus, slot = address.split(":")
        dev, fn = slot.split(".")
        location = int(pci_bus, 16) << 8 | int(dev, 16) << 3 | int(fn, 16)

        def fields(path):
            return dict(
                line.split(maxsplit=1)
                for line in path.read_text().splitlines() if " " in line)

        for node in Path("/sys/class/kfd/kfd/topology/nodes").glob("*"):
            props = fields(node / "properties")
            if int(props.get("location_id", "-1")) != location or int(
                    props.get("domain", "-1")) != int(domain, 16):
                continue
            sizes = Counter()
            for path in (node / "caches").glob("*/properties"):
                entry = fields(path)
                sizes[int(entry["level"]),
                      int(entry["type"]),
                      int(entry["size"])] += 1
            return [
                dict(name=f"L{level} cache (KFD type {kind})",
                     source="KFD topology",
                     scope="device_specification",
                     pci=address,
                     metrics=[
                         metric("size per cache", size, "KiB"),
                         metric("instances", count, "caches")
                     ]) for (level, kind, size), count in sorted(sizes.items())
            ]
        raise ValueError(f"No KFD topology node matched PCI {address}")

    def sample(index):
        number = management(index)
        output = subprocess.check_output([
            cli, "-d", number, "--showcuutil", "--showwaveutil",
            "--showhcuutil", "--showdfbw", "--bwdetail", "--count", "1"
        ],
                                         text=True,
                                         timeout=10)
        metrics = [
            metric(k, float(v), "%") for k, v in re.findall(
                r"(HCU|CU|wave) util in last second\s*:\s*([\d.]+)%", output)
        ]
        metrics.extend(
            metric("DF " + k, float(v), "MB/s")
            for k, v in re.findall(r"\b(R|W|R_W):\s*([\d.]+) MB/s", output))
        if not metrics:
            raise ValueError(
                f"hy-smi returned no activity fields for HCU {number}")
        return dict(name="HCU and Data Fabric",
                    source="hy-smi",
                    scope="device_sampling_window",
                    pci=bus(index),
                    metrics=metrics)

    return observe(
        torch.cuda, device,
        [partial(runtime_memory, torch.cuda), triton_properties, caches],
        sample)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "--child":
        raise SystemExit(
            "Use flagtree-profiler --backend hcu --rocprof script.py")
    from .flags import set_command_line
    set_command_line()
    exit_code = 0
    try:
        if Path(sys.argv[2]).name == "pytest":
            import pytest
            exit_code = pytest.main(sys.argv[3:])
            raise SystemExit(exit_code)
        import runpy
        target = Path(sys.argv[2]).resolve()
        sys.argv = [str(target), *sys.argv[3:]]
        sys.path.insert(0, str(target.parent))
        runpy.run_path(str(target), run_name="__main__")
    except SystemExit as error:
        exit_code = error.code or 0
        raise
    except BaseException:
        exit_code = 1
        raise
    finally:
        status = os.getenv("FLAGPRISM_HCU_CHILD_STATUS")
        if status:
            Path(status).write_text(json.dumps({"exit_code": exit_code}))
