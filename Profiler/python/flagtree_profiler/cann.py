"""CANN msprof replay collection and lossless per actor counter import.

PMU CSV rows describe independent replay aggregates. Their engine activities
can overlap; no conversion to exclusive timeline intervals is performed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import uuid

_MISSING = {"", "NA", "N/A", "nan", "None"}


def _unit(name):
    match = re.search(r"\(([^)]+)\)$", name)
    if match:
        return match.group(1)
    if name.endswith("_ratio") or name.endswith("_rate"):
        return "ratio"
    if "cycles" in name:
        return "cycles"
    return "count"


def _roofline_groups(path, capture_id, replay_id):
    """Read the msprof visualization record and skip unrelated binary payloads."""
    with path.open("rb") as stream:
        end = os.fstat(stream.fileno()).st_size
        while stream.tell() < end:
            header = stream.read(12)
            length = int.from_bytes(header[:8], "little")
            if header[10:] != b"ZZ" or not 0 < length <= end - stream.tell():
                raise ValueError(
                    f"Invalid visualization record at {stream.tell() - len(header)}"
                )
            if header[
                    8] != 0x0D:  # Record kind; the following byte varies across launches.
                stream.seek(length, os.SEEK_CUR)
                continue
            payload = json.loads(stream.read(length).rstrip(b"\0"))
            for group in payload["multiple_rooflines"]:
                for line in group["rooflines"]:
                    intensity, performance = line["point"]
                    compute, bandwidth = line["computility"], line["bw"]
                    if not all(
                            type(v) in (int,
                                        float) and math.isfinite(v) and v >= 0
                            for v in (intensity, performance, compute,
                                      bandwidth)):
                        raise ValueError(
                            "Invalid Roofline model or work point")

                    def percent(value, ceiling):
                        return 100 * value / ceiling if ceiling > 0 else None

                    rate = performance / intensity if intensity > 0 else None
                    metrics = [
                        ("compute upper bound", "Tops/s", compute),
                        ("bandwidth upper bound", "TB/s", bandwidth),
                        ("arithmetic intensity", "ops/B", intensity),
                        ("achieved compute", "Tops/s", performance),
                        ("achieved bandwidth", "TB/s", rate),
                        ("compute / model upper bound", "%",
                         percent(performance, compute)),
                        ("bandwidth / model upper bound", "%",
                         percent(rate, bandwidth)
                         if rate is not None else None),
                    ]
                    yield {
                        "name":
                        f"Roofline · {group['title']} · {line['bw_name']}",
                        "scope":
                        "independent_replay_kernel_model",
                        "source":
                        "cann_msprof_op",
                        "capture_id":
                        capture_id,
                        "replay_id":
                        replay_id,
                        "compute_mix":
                        line["computility_name"],
                        "source_launch_association":
                        "unassociated",
                        "metrics": [
                            dict(name=name,
                                 unit=unit,
                                 value=value,
                                 description=line["computility_name"])
                            for name, unit, value in metrics
                        ],
                    }


def import_msprof(path, *, replay_id=None):
    """Import each OPPROF directory separately, preserving actor and raw data.

    Numeric missing values stay null. Nonfinite or malformed numbers fail with
    a file/row/column diagnostic. CSV names and values are never renamed into
    inferred busy time or associated with a foreground launch.
    """
    root = Path(path).resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    files = sorted(root.rglob("*.csv")) if root.is_dir() else [root]
    groups, raw = [], []
    for file in files:
        # Multi-launch exports append the SDK capture timestamp to each CSV name.
        section = re.sub(r"_\d+$", "", file.stem)
        if section not in {
                "PipeUtilization", "ArithmeticUtilization", "Memory",
                "MemoryL0", "MemoryUB", "L2Cache", "ResourceConflictRatio",
                "OpBasicInfo"
        }:
            continue
        relative = str(file.relative_to(root)) if root.is_dir() else file.name
        raw.append({
            "path": relative,
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest()
        })
        with file.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if section == "OpBasicInfo":
                for row_index, row in enumerate(reader):
                    groups.append({
                        "name":
                        "OpBasicInfo",
                        "scope":
                        "independent_replay_metadata",
                        "source":
                        "cann_msprof_op",
                        "replay_id":
                        replay_id,
                        "capture_id":
                        str(file.parent.relative_to(root))
                        if root.is_dir() else file.parent.name,
                        "metrics": [
                            dict(name=key, unit=unit, value=float(row[key]))
                            for key, unit in (("Block Dim", "blocks"),
                                              ("Mix Block Dim", "blocks"),
                                              ("Current Freq",
                                               "MHz"), ("Rated Freq", "MHz"),
                                              ("Task Duration(us)", "µs"))
                            if row.get(key, "").strip() not in _MISSING
                        ],
                        "raw_row":
                        row,
                        "row_index":
                        row_index
                    })
                continue
            if not reader.fieldnames or not {"block_id", "sub_block_id"
                                             }.issubset(reader.fieldnames):
                raise ValueError(f"{relative}: missing actor identity columns")
            for row_index, row in enumerate(reader):
                if None in row or not row.get("block_id") or not row.get(
                        "sub_block_id"):
                    raise ValueError(
                        f"{relative}:{row_index + 2}: malformed row or missing actor"
                    )
                actor = f"{row['block_id']}:{row['sub_block_id']}"
                metrics = []
                for name, value in row.items():
                    if not name or name in {"block_id", "sub_block_id"}:
                        continue
                    value = value.strip() if isinstance(value, str) else value
                    if value in _MISSING or value is None:
                        number = None
                    else:
                        try:
                            number = float(value)
                        except ValueError as exc:
                            raise ValueError(
                                f"{relative}:{row_index + 2}:{name}: invalid number {value!r}"
                            ) from exc
                        if not math.isfinite(number):
                            raise ValueError(
                                f"{relative}:{row_index + 2}:{name}: nonfinite number"
                            )
                    metrics.append({
                        "name": name,
                        "unit": _unit(name),
                        "value": number
                    })
                groups.append({
                    "name":
                    section,
                    "scope":
                    "independent_replay_actor",
                    "source":
                    "cann_msprof_op",
                    "replay_id":
                    replay_id,
                    "capture_id":
                    str(file.parent.relative_to(root))
                    if root.is_dir() else file.parent.name,
                    "actor":
                    actor,
                    "metrics":
                    metrics,
                    "raw_row":
                    row,
                    "row_index":
                    row_index,
                    "activity_overlap":
                    "allowed",
                    "measurement_pass":
                    section,
                    "invocation_identity":
                    "not_reported_by_sdk",
                    "source_launch_association":
                    "unassociated"
                })
    notes = []
    if root.is_dir():
        for file in sorted(root.rglob("visualize_data.bin")):
            try:
                groups.extend(
                    list(
                        _roofline_groups(file,
                                         str(file.parent.relative_to(root)),
                                         replay_id)))
            except (ValueError, KeyError, TypeError, OSError) as error:
                notes.append(
                    f"{file.relative_to(root)}: Roofline unavailable: {error}")
    if not groups:
        raise ValueError(f"No supported msprof op counter CSVs under {root}")
    devices = {}
    for group in groups:
        if group['name'] != 'OpBasicInfo':
            continue
        value = group['raw_row'].get('Device Id')
        if value is None or value.strip() in _MISSING:
            continue
        if not re.fullmatch(r'\d+', value.strip()):
            raise ValueError(
                f"{group['capture_id']}: invalid SDK Device Id {value!r}")
        devices.setdefault(group['capture_id'], set()).add(int(value.strip()))
    for group in groups:
        reported = devices.get(group['capture_id'], set())
        group['actual_device_id'] = next(
            iter(reported)) if len(reported) == 1 else None
    return {
        "backend":
        "cann",
        "schema_version":
        1,
        "counter_groups":
        groups,
        "capture_notes":
        notes,
        "raw_inputs":
        raw,
        "replay_id":
        replay_id,
        "clock_alignment":
        "independent_replay",
        "actual_device_ids":
        sorted(
            {device
             for reported in devices.values()
             for device in reported})
    }


def collect_msprof(command,
                   output,
                   *,
                   metrics=("ArithmeticUtilization", "PipeUtilization"),
                   replay_mode="independent",
                   env=None,
                   kernel_name=None,
                   launch_count=1,
                   warm_up=0,
                   timeout=300,
                   expected_device_id=None):
    """Explicitly replay an argv application with msprof op and save provenance.

    Calling this function authorizes replay of the supplied application. Output
    must be new; failure receipts survive and no results are reported as success.
    """
    if replay_mode != "independent":
        raise ValueError("CANN msprof op supports only independent replay")
    if not command or isinstance(command, str):
        raise ValueError("command must be a nonempty argv sequence")
    if isinstance(metrics, str):
        metrics = tuple(value.strip() for value in metrics.split(',')
                        if value.strip())
    else:
        metrics = tuple(metrics)
    if not metrics or any(not isinstance(value, str) or not value.strip()
                          for value in metrics):
        raise ValueError('metrics must contain nonempty SDK metric names')
    if type(timeout) not in (
            int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout must be finite and positive')
    if any(
            type(value) is not int or value < minimum
            for value, minimum in ((launch_count, 1), (warm_up, 0))):
        raise ValueError(
            "launch_count must be positive and warm_up nonnegative")
    if expected_device_id is not None and (type(expected_device_id) is not int
                                           or expected_device_id < 0):
        raise ValueError(
            'expected_device_id must be a nonnegative integer or None')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    replay_id = str(uuid.uuid4())
    argv = [
        "msprof", "op", "--application=" + shlex.join(map(str, command)),
        "--output=" + str(output / "raw"),
        "--aic-metrics=" + ",".join(metrics), "--replay-mode=kernel",
        "--launch-count=" + str(launch_count), "--warm-up=" + str(warm_up)
    ]
    if kernel_name:
        argv.append("--kernel-name=" + kernel_name)
    environment = dict(os.environ)
    if env:
        environment.update(env)
    receipt = {
        "replay_id": replay_id,
        "replay_mode": "independent",
        "sdk_replay_mode": "kernel",
        "command": argv,
        "started_unix": time.time(),
        "timeout_s": timeout,
        "state": "running",
        "selected_device_id": expected_device_id,
        "actual_device_ids": None,
        "device_selection_policy":
        "Application owns device selection; expectation validates SDK output and does not switch a device.",
        "native_foreground_association": "unassociated"
    }
    receipt_path = output / "receipt.json"

    def save():
        receipt_path.write_text(json.dumps(receipt, indent=2))

    save()
    try:
        version = subprocess.run(["msprof", "--version"],
                                 env=environment,
                                 capture_output=True,
                                 text=True,
                                 timeout=30)
        receipt["tool_version"] = (version.stdout + version.stderr).strip()
        receipt['version_probe_exit_code'] = version.returncode
        receipt[
            'tool_version_status'] = 'reported' if version.returncode == 0 else 'unavailable'
        with (output / "collector.log").open("w") as log:
            process = subprocess.Popen(argv,
                                       env=environment,
                                       stdout=log,
                                       stderr=subprocess.STDOUT,
                                       start_new_session=True)
            receipt["pid"] = process.pid
            save()
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise
        receipt["exit_code"] = code
        if code:
            raise RuntimeError(
                f"msprof failed with exit {code}; see {output / 'collector.log'}"
            )
        document = import_msprof(output / "raw", replay_id=replay_id)
        receipt['actual_device_ids'] = document['actual_device_ids']
        if expected_device_id is not None and document[
                'actual_device_ids'] != [expected_device_id]:
            raise RuntimeError(
                'SDK replay actual device identity is missing or differs from expected_device_id'
            )
        document["collector"] = receipt
        receipt["state"] = "complete"
        receipt['finished_unix'] = time.time()
        (output / "counters.json").write_text(
            json.dumps(document, indent=2, allow_nan=False))
        return document
    except BaseException as exc:
        receipt["state"] = "failed"
        receipt["error"] = str(exc)
        raise
    finally:
        receipt.setdefault("finished_unix", time.time())
        save()


def coverage_passes():

    def collect(command, directory, env, device):
        # Collect all launches in a short operator workload, up to the SDK limit.
        return collect_msprof(
            command,
            directory / "msprof",
            env=env,
            metrics=
            "ArithmeticUtilization,PipeUtilization,Memory,MemoryUB,L2Cache,Roofline",
            launch_count=5000,
            expected_device_id=device)

    return {"msprof": collect}


def observe_device(device):
    import configparser
    import ctypes
    from functools import lru_cache, partial
    import torch
    import torch_npu  # noqa: F401 - registers torch.npu
    from ._device_metrics import driver_check, metric, observe, runtime_memory

    runtime = torch.npu

    def platform(index):
        name = runtime.get_device_name(index)
        root = Path(
            os.environ.get("ASCEND_HOME_PATH",
                           "/usr/local/Ascend/ascend-toolkit/latest"))
        paths = sorted(root.glob(f"*-linux/data/platform_config/{name}.ini"))
        if not paths:
            raise FileNotFoundError(f"No platform_config for {name} in {root}")
        cfg = configparser.ConfigParser(interpolation=None, strict=False)
        cfg.read(paths[0])
        fields = [("SoCInfo", "cube_core_cnt", "Cube cores"),
                  ("SoCInfo", "vector_core_cnt", "Vector cores"),
                  ("SoCInfo", "l2_size", "B"), ("AICoreSpec", "l1_size", "B"),
                  ("AICoreSpec", "ub_size", "B"),
                  ("AICoreSpec", "ubblock_size", "B")]
        return [
            dict(name=name,
                 source=str(paths[0]),
                 scope="device_specification",
                 runtime_device=index,
                 metrics=[
                     metric(key, cfg.getint(section, key), unit)
                     for section, key, unit in fields
                     if cfg.has_option(section, key)
                 ])
        ]

    @lru_cache(maxsize=1)
    def management(index):
        try:
            lib = ctypes.CDLL("libdcmi.so")
        except OSError:
            lib = ctypes.CDLL(
                "/usr/local/Ascend/driver/lib64/driver/libdcmi.so")
        driver_check(lib.dcmi_init(), "dcmi_init")
        card, subdevice = ctypes.c_int(), ctypes.c_int()
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        logical = int(visible.split(",")[index]) if visible else index
        driver_check(
            lib.dcmi_get_card_id_device_id_from_logicid(
                ctypes.byref(card), ctypes.byref(subdevice), logical),
            "dcmi_get_card_id_device_id_from_logicid")
        return lib, card.value, subdevice.value

    def hbm(index):

        class HbmInfo(ctypes.Structure):
            _fields_ = [("capacity", ctypes.c_ulonglong),
                        ("frequency", ctypes.c_uint),
                        ("used", ctypes.c_ulonglong),
                        ("temperature", ctypes.c_int),
                        ("bandwidth_utilization", ctypes.c_uint)]

        lib, card, subdevice = management(index)
        info = HbmInfo()
        driver_check(
            lib.dcmi_get_device_hbm_info(card, subdevice, ctypes.byref(info)),
            "dcmi_get_device_hbm_info")
        return [
            dict(name="HBM",
                 source="dcmi_get_device_hbm_info",
                 scope="device_specification",
                 runtime_device=index,
                 metrics=[metric("physical capacity", info.capacity, "MB")])
        ]

    def sample(index):
        lib, card, subdevice = management(index)
        metrics = []
        for key, kind in [("AI Core", 2), ("Vector Core", 12),
                          ("HBM bandwidth", 10)]:
            value = ctypes.c_uint()
            rc = lib.dcmi_get_device_utilization_rate(card, subdevice, kind,
                                                      ctypes.byref(value))
            metrics.append(
                metric(key, None if rc else value.value, "%",
                       f"DCMI return {rc}" if rc else None))
        return dict(name="DCMI activity",
                    source="dcmi_get_device_utilization_rate",
                    scope="device_sampling_window",
                    card_id=card,
                    device_id=subdevice,
                    metrics=metrics)

    return observe(
        runtime, device,
        [platform, hbm, partial(runtime_memory, runtime)], sample)


def derived_metrics(groups):
    """Join replay metadata only to the specification of its identified device."""
    from ._device_metrics import metric
    platforms = {
        g["runtime_device"]: g
        for g in groups if g.get("scope") == "device_specification"
        and g["source"].endswith(".ini")
    }
    for group in groups:
        if group["name"] != "OpBasicInfo":
            continue
        platform = platforms.get(group.get("actual_device_id"))
        if not platform:
            continue
        cores = next(
            (m["value"]
             for m in platform["metrics"] if m["name"] == "cube_core_cnt"),
            None)
        row = group["raw_row"]
        if not cores or row.get("Op Type") != "cube":
            continue
        fields = {m["name"]: m["value"] for m in group["metrics"]}
        if "Block Dim" in fields:
            group["metrics"].append(
                metric(
                    "Cube coverage upper bound",
                    100 * min(fields["Block Dim"], cores) / cores, "%",
                    "min(requested blocks, installed Cube cores) / installed Cube cores"
                ))
        freq = fields.get("Rated Freq")
        if platform["name"] == "Ascend910B4-1" and freq and freq > 0:
            for dtype, operations, unit in [("FP16", 8192, "TFLOP/s"),
                                            ("INT8", 16384, "TOP/s")]:
                group["metrics"].append(
                    metric(
                        dtype + " dense Cube model",
                        cores * freq * operations / 1e6, unit,
                        f"MindStudio MFU: {cores} Cube cores × {freq} MHz × {operations} ops/core/cycle"
                    ))
