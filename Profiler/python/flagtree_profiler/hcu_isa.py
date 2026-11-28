"""Bind ROCProfiler dispatch objects to code from the same HSA process."""
import ctypes as c
import json
import os
import re
import shutil
import subprocess

from ._device_metrics import driver_check, metric


class _Segment(c.Structure):
    # hsa_ven_amd_loader_segment_descriptor_t, loader extension v1.
    _fields_ = [("agent", c.c_uint64), ("executable", c.c_uint64),
                ("kind", c.c_uint32), ("storage", c.c_void_p),
                ("size", c.c_size_t), ("offset", c.c_size_t),
                ("address", c.c_void_p), ("length", c.c_size_t)]


def snapshot(device, application, directory):
    application()
    records = []
    try:
        lib = c.CDLL("libhsa-runtime64.so.1")
        table = (c.c_void_p * 3)()
        driver_check(
            lib.hsa_system_get_major_extension_table(0x201, 1, c.sizeof(table),
                                                     c.byref(table)),
            "AMD loader v1")
        if not table[1]:
            raise RuntimeError(
                "The loader does not expose segment descriptors")
        query = c.CFUNCTYPE(c.c_int, c.POINTER(_Segment),
                            c.POINTER(c.c_size_t))(table[1])
        count = c.c_size_t()
        driver_check(query(None, c.byref(count)), "loader segment count")
        segments = (_Segment * count.value)()
        driver_check(query(segments, c.byref(count)),
                     "loader segment descriptors")
        with open("/proc/self/mem", "rb", buffering=0) as memory:
            for segment in segments[:count.value]:
                # DTK publishes one zero-offset, memory-backed ELF segment per code object.
                if segment.kind != 2 or segment.offset or not segment.storage:
                    continue
                memory.seek(segment.storage)
                if memory.read(4) != b"\x7fELF":
                    continue
                image = directory / f"{segment.executable:x}-{segment.address:x}.hsaco"
                memory.seek(segment.storage)
                with image.open("wb") as out:
                    remaining = segment.size
                    while remaining:
                        chunk = memory.read(min(remaining, 1 << 20))
                        if not chunk:
                            raise OSError("Incomplete loader code object")
                        out.write(chunk)
                        remaining -= len(chunk)
                records.append(
                    dict(base=segment.address,
                         size=segment.length,
                         image=image.name))
    except (AttributeError, OSError, RuntimeError, ValueError) as error:
        return dict(pid=os.getpid(), segments=records, error=str(error))
    return dict(pid=os.getpid(), segments=records)


def _function(directory, segment, descriptor, kernel_name, tool):
    image = str(directory / segment["image"])
    # Require the actual ELF descriptor and its corresponding exported text symbol.
    symbols = {}
    for line in subprocess.check_output(["nm", "-DS", "--defined-only", image],
                                        text=True).splitlines():
        parts = line.split()
        if len(parts) == 4:
            addr, size, kind, name = parts
            symbols[name] = int(addr, 16), int(size, 16), kind
    name = next((n[:-3] for n, (addr, _, _) in symbols.items()
                 if addr == descriptor and n.endswith(".kd")), None)
    if name not in symbols:
        return []
    demangled = subprocess.check_output(["c++filt", name], text=True).strip()
    if kernel_name.removesuffix(" [clone .kd]").removesuffix(".kd") not in (
            name, demangled):
        return []
    start, size, kind = symbols[name]
    if kind.lower() != "t" or size <= 0:
        return []
    text = subprocess.check_output([
        tool, "-d", f"--start-address={start}", f"--stop-address={start+size}",
        image
    ],
                                   text=True)
    (directory / f'{segment["base"]:x}-{descriptor:x}.asm').write_text(text)
    instructions, address = [], start
    for line in text.splitlines():
        decoded = re.fullmatch(
            r"\s*(.+?)\s*//\s*([\da-fA-F]+):((?:\s+[\da-fA-F]{8})+)\s*", line)
        if decoded:
            if int(decoded[2], 16) != address:
                return []
            address += 4 * len(decoded[3].split())
            instructions.append(decoded[1].strip())
    return instructions if address == start + size else []


def annotate(directory, rows, groups):
    """Derive lane work only for complete waves in a decoded straight-line function."""
    meta = json.loads((directory / "objects.json").read_text())
    tool = shutil.which("llvm-objdump") or "/opt/dtk/aillvm/bin/llvm-objdump"
    cache, notes = {}, [meta["error"]] if "error" in meta else []
    for row, group in zip(rows, groups):
        obj = int(row["obj"], 16)
        segment = next((s for s in meta["segments"]
                        if s["base"] <= obj < s["base"] + s["size"]), None)
        if int(row["pid"]) != meta["pid"] or not segment:
            continue
        if obj not in cache:
            cache[obj] = _function(directory, segment, obj - segment["base"],
                                   row["KernelName"], tool)
        lines = cache[obj]
        if not lines:
            continue
        ops = [line.split()[0] for line in lines]
        group[
            "isa_evidence"] = f'{segment["base"]:x}-{obj-segment["base"]:x}.asm'
        for op in sorted(set(ops)):
            width = re.fullmatch(r"ds_(read|write)_b(32|64|96|128)", op)
            if width:
                group["metrics"].append(
                    metric(op + " lane payload",
                           int(width[2]) // 8, "B/lane",
                           "Operand width of the decoded LDS instruction"))
        if any(
                re.search(r"\bv\d+\b", line) and "_b32" in line
                for line in lines):
            group["metrics"].append(
                metric("VGPR element width", 32, "bits",
                       "32-bit VGPR operand in the ISA"))
        # Unknown instructions, control transfers and instructions that alter EXEC invalidate
        # the full-lane proof even if ROCProfiler counted full waves at launch.
        safe = all(
            re.match(
                r"(?:[vs]_(?:load|mov|add|mul|xor|and|ashr|lshl|waitcnt|barrier|endpgm)|"
                r"global_(?:load|store)|ds_(?:read|write))", op)
            and not re.search(r"\bexec(?:_lo|_hi)?\b|saveexec", line)
            for op, line in zip(ops, lines))
        waves = int(row["SQ_WAVES"])
        adds = int(row["SQ_INSTS_VALU_ADD_F32"])
        if (safe and ops[-1] == "s_endpgm" and ops.count("s_endpgm") == 1
                and waves > 0 and waves == int(row["SQ_WAVES_EQ_64"])
                and int(row["SQ_WAVES_LT_64"]) == 0
                and int(row["wave_size"]) == 64 and adds
                == waves * sum(op.startswith("v_add_f32") for op in ops)):
            group["metrics"].append(
                metric("executed FP32 additions", adds * 64, "FLOP",
                       "SQ_INSTS_VALU_ADD_F32 × 64 proven active lanes"))
    return notes
