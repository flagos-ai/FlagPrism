"""Internal Enflame TCU launcher and counter importer (explicit opt-in only)."""
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import re
import shutil
import subprocess

DESCRIPTIONS = {
    "SIP/BUSY":
    "SIP busy cycles including wait stalls; not useful-compute utilization.",
    "SIP/1D_EFFICIENCY":
    "1D instruction execution cycles (M-slot + V-slot) as a percentage of total cycles.",
    "SIP/2D_EFFICIENCY":
    "2D instruction execution cycles (M-slot) as a percentage of total cycles.",
    "SIP/MSF_EFFICIENCY":
    "MSF instruction execution cycles (M-slot) as a percentage of total cycles.",
    "SIP/L1_ICACHE_MISS":
    "L1 instruction-cache miss-fetch requests to SDTE; not a cache miss rate.",
    "SIP/L1_ICACHE_HW_PREFETCH":
    "L1 instruction-cache hardware prefetch requests to SDTE.",
    "SIP/L1_ICACHE_SW_PREFETCH":
    "L1 instruction-cache software prefetch requests to SDTE.",
}


def number(value):
    # Preserve integer counters exactly; averages in TCU CSV may be fractional.
    result = int(value) if re.fullmatch(r"[0-9]+", value) else float(value)
    if result < 0 or not math.isfinite(result):
        raise ValueError(f"Invalid TCU counter value: {value!r}")
    return result


def count(value):
    result = int(value)
    if result < 0:
        raise ValueError("TCU counts must be nonnegative")
    return result


def duration_us(value):
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(ns|us|µs|ms|s)", value)
    if not match:
        raise ValueError(f"Unknown TCU duration: {value!r}")
    return number(match[1]) * {
        "ns": .001,
        "us": 1,
        "µs": 1,
        "ms": 1000,
        "s": 1000000
    }[match[2]]


def import_csv(path):
    """Parse TCU 1.9.29 summary CSV without inventing launch timestamps/IDs."""
    groups, summaries = [], []
    group = metric = None
    expect_kernel = False
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        for line, fields in enumerate(csv.reader(stream), 1):
            row = [field.strip() for field in fields]
            if not row or not any(row):
                continue
            try:
                if row[:2] == ["Type", "Time(%)"]:
                    continue
                if row[:2] == ["", "Kernel Name"]:
                    expect_kernel = True
                    metric = None
                    continue
                if expect_kernel:
                    if len(row) != 3 or row[0] or not row[1]:
                        raise ValueError(
                            "Expected kernel configuration and invocation count"
                        )
                    group = dict(name=row[1],
                                 scope="kernel_config_aggregate",
                                 source="tcu_csv",
                                 invocations=count(row[2]),
                                 metrics=[])
                    groups.append(group)
                    expect_kernel = False
                elif row[0] == "GCU activities":
                    if len(row) != 8:
                        raise ValueError(
                            "Unexpected GCU activity summary columns")
                    summaries.append(
                        dict(name=row[7],
                             count=count(row[3]),
                             total_us=duration_us(row[2]),
                             mean_us=duration_us(row[4]),
                             min_us=duration_us(row[5]),
                             max_us=duration_us(row[6]),
                             source="tcu_csv"))
                elif row == [
                        "Type", "Die", "SIP", "Minimum", "Maximum", "Average",
                        "Invocations"
                ]:
                    continue
                elif row[0] == "GCU Metric":
                    if metric is None or len(row) != 7:
                        raise ValueError(
                            "Counter instance without metric header")
                    metric["instances"].append(
                        dict(instance=
                             f"Die {count(row[1])} / SIP {count(row[2])}",
                             minimum=number(row[3]),
                             maximum=number(row[4]),
                             mean=number(row[5]),
                             count=count(row[6])))
                elif not row[0] and len(row) == 4 and group is not None:
                    metric = dict(
                        name=row[1],
                        unit=row[2],
                        value=number(row[3]),
                        description=DESCRIPTIONS.get(
                            row[1],
                            "TCU-reported metric; consult the SDK for its semantics."
                        ),
                        instances=[])
                    group["metrics"].append(metric)
                else:
                    raise ValueError(
                        "Unsupported CSV record; refusing partial import")
            except (ValueError, IndexError) as error:
                raise ValueError(f"TCU CSV line {line}: {error}") from error
    if expect_kernel or not groups or any(not g["metrics"] for g in groups):
        raise ValueError("TCU CSV contains no complete kernel counter groups")
    return dict(
        schema_version=1,
        backend="enflame",
        importer="tcu_csv",
        associations=[],
        counter_groups=groups,
        kernel_summaries=summaries,
        degrade_reasons=[],
        capture_notes=[
            "TCU counters cover the launched process; activity sessions may cover a narrower region. Configuration aggregates are not joined to individual activity events. Under application replay, activities describe the final execution while counters may combine executions.",
            "TCU CSV contains configuration-level aggregates, not per-launch timestamps or correlation IDs. No timeline association is inferred.",
            "Invocation totals may include application replays. Per-metric sample counts may differ; counters from different passes are not simultaneous observations.",
            "Counter collection perturbs execution. TCU timings are instrumented measurements, not an unprofiled performance baseline.",
            "The CSV has no device identity. Die/SIP indices are tool-local and must not be interpreted as global device IDs.",
        ])


def collect(command,
            output,
            *,
            metrics="SIP/BUSY",
            replay_mode="none",
            env=None):
    """Launch once under TCU; replay requires an explicit caller option."""
    executable = shutil.which("tcu")
    if not executable:
        raise RuntimeError(
            "TCU not found; install topsprof or omit --counters")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    version = subprocess.run([executable, "--version"],
                             capture_output=True,
                             text=True,
                             check=True).stdout.strip()
    csv_path = output / "counters.csv"
    invocation = [
        executable, "--enable-metrics", metrics, "--replay-mode", replay_mode,
        "--export-csv",
        str(csv_path.resolve()), "--export",
        str((output / "counters").resolve()), *command
    ]
    with (output / "collector.log").open("w") as log:
        result = subprocess.run(invocation,
                                env=env,
                                stdout=log,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(
            f"TCU/application exited {result.returncode}; see {output / 'collector.log'}"
        )
    artifact = import_csv(csv_path)
    requested = {name.strip() for name in metrics.split(",") if name.strip()}
    for group in artifact["counter_groups"]:
        missing = requested - {metric["name"] for metric in group["metrics"]}
        if missing:
            raise ValueError(
                f"TCU omitted requested metrics {sorted(missing)} for {group['name']}"
            )
    artifact["capture"] = dict(tool="tcu",
                               version=version,
                               command=command,
                               cwd=str(Path.cwd()),
                               requested_metrics=sorted(requested),
                               replay_mode=replay_mode,
                               captured_at=datetime.now(
                                   timezone.utc).isoformat())
    return artifact


def _transfers(command, directory, env, device):
    import sqlite3
    from ._counter_replay import run_tool
    from ._device_metrics import metric
    run_tool([
        "topsprof", "--enable-activities",
        "operator,memcpy,memcpy_cdte,memcpy_sdte", "--export",
        str(directory / "export"), *command
    ], directory, env)
    groups = []
    # The device detail identifies the transfer. API-view rows have no engine bandwidth.
    query = """SELECT b.id, b.detail_index, b.correlation_id, d.device_id, d.stream_id,
                      e.name, m.name, b.src_size, b.dst_size, b.bandwidth, b.start_timestamp, b.end_timestamp
               FROM memcpy_base_origin b JOIN memcpy_detail_origin d ON b.detail_index=d.id
               JOIN enum_engine_type e ON d.engine_type=e.id JOIN enum_memory_mode m ON b.name=m.id
               WHERE b.src_size IS NOT NULL AND b.bandwidth IS NOT NULL ORDER BY b.id"""
    path = directory / "export/topsprof.vpd"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro",
                         uri=True) as conn:
        windows = list(
            conn.execute(
                "SELECT session_id, start_timestamp, end_timestamp FROM target_info_session_time"
            ))
        for row, detail, corr, dev, stream, engine, direction, source, dest, bandwidth, start, end in conn.execute(
                query):
            sessions = [
                session for session, lo, hi in windows
                if lo <= start <= end <= hi
            ]
            groups.append(
                dict(name=f"{direction} · {engine}",
                     scope="explicit_copy",
                     source="topsprof.vpd",
                     capture_id=path.name,
                     session_id=sessions[0] if len(sessions) == 1 else None,
                     start_ns=start,
                     end_ns=end,
                     record_id=row,
                     detail_index=detail,
                     correlation=corr,
                     device_id=dev,
                     stream=stream,
                     engine=engine,
                     direction=direction,
                     metrics=[
                         metric("source bytes", source, "B"),
                         metric("destination bytes", dest, "B"),
                         metric("copy throughput", bandwidth, "GB/s")
                     ]))
    return {"counter_groups": groups}


def coverage_passes():

    def counters(command, directory, env, device):
        return collect(
            command,
            directory,
            env=env,
            replay_mode="application",
            metrics=
            "SIP/BUSY,SIP/1D_EFFICIENCY,SIP/2D_EFFICIENCY,SIP/MSF_EFFICIENCY,"
            "SIP/L1_ICACHE_MISS,SIP/L1_ICACHE_HW_PREFETCH,SIP/L1_ICACHE_SW_PREFETCH"
        )

    return {"tcu": counters, "transfers": _transfers}


def observe_device(device):
    import ctypes
    from functools import partial
    import torch
    import torch_gcu  # noqa: F401 - registers torch.gcu
    from . import _gpm
    from ._device_metrics import observe, runtime_memory, triton_properties
    ids = {
        2: "SIP busy",
        3: "SIP occupancy",
        6: "special function active",
        7: "matrix active",
        9: "vector active",
        10: "DRAM bandwidth utilization"
    }

    def properties(index):
        from ._device_metrics import metric
        rt = ctypes.CDLL("libtopsrt.so")
        attrs = [(10002, "SIP count", "SIPs"), (10003, "SIC count", "SICs"),
                 (10007, "local memory per SIP", "B"),
                 (10008, "shared memory per SIC", "B"),
                 (20003, "registers per block", "32-bit registers")]
        metrics = []
        for number, name, unit in attrs:
            v = ctypes.c_int()
            rc = rt.topsDeviceGetAttribute(ctypes.byref(v), number, index)
            metrics.append(
                metric(name, None if rc else v.value, unit,
                       f"TOPS return {rc}" if rc else None))
        return [
            dict(name="TOPS device limits",
                 source="topsDeviceGetAttribute",
                 scope="device_specification",
                 runtime_device=index,
                 metrics=metrics)
        ]

    def ef_properties(index):
        from ._device_metrics import driver_check, metric
        driver = ctypes.CDLL("libefrt.so")
        dev = ctypes.c_int()
        driver_check(driver.efdrvInit(0), "efdrvInit")
        driver_check(driver.efdrvDeviceGet(ctypes.byref(dev), index),
                     "efdrvDeviceGet")
        metrics = []
        for number, key, unit in [(82, "registers per MP", "32-bit registers"),
                                  (81, "shared memory per MP", "B")]:
            value = ctypes.c_int()
            rc = driver.efdrvDeviceGetAttribute(ctypes.byref(value), number,
                                                dev)
            metrics.append(
                metric(key, None if rc else value.value, unit,
                       f"EF driver return {rc}" if rc else None))
        return [
            dict(name="EF driver limits",
                 source="efdrvDeviceGetAttribute",
                 scope="device_specification",
                 runtime_device=index,
                 metrics=metrics)
        ]

    def window(index):
        bus_id = ctypes.CDLL("libtopsrt.so").topsDeviceGetPCIBusId
        return _gpm.window("efml", "libefml.so.1", bus_id, ids, 170, index)

    return observe(torch.gcu,
                   device, [
                       partial(runtime_memory, torch.gcu), properties,
                       ef_properties, triton_properties
                   ],
                   window=window)
