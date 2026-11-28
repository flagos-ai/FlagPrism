"""NVML and EFML expose the same v1 GPM sample layout and per-metric status."""
import ctypes as c
from contextlib import ExitStack, contextmanager
import math
import time

from ._device_metrics import driver_check, metric


class _Reading(c.Structure):
    _fields_ = [("metric_id", c.c_uint), ("status", c.c_int),
                ("value", c.c_double), ("short_name", c.c_char_p),
                ("long_name", c.c_char_p), ("unit", c.c_char_p)]


@contextmanager
def window(prefix, library, runtime_bus_id, ids, sdk_metric_count, device):
    # Management indices may differ from the application's visible ordinals.
    address = c.create_string_buffer(32)
    driver_check(runtime_bus_id(address, len(address), device),
                 "device PCI bus ID")
    lib = c.CDLL(library)

    def call(suffix, *args):
        name = prefix + suffix
        driver_check(getattr(lib, name)(*args), name)

    class Metrics(c.Structure):
        _fields_ = [("version", c.c_uint), ("count", c.c_uint),
                    ("start", c.c_void_p), ("end", c.c_void_p),
                    ("readings", _Reading * sdk_metric_count)]

    request = Metrics(version=1, count=len(ids))
    handle = c.c_void_p()
    with ExitStack() as cleanup:
        call("Init_v2" if prefix == "nvml" else "Init")
        cleanup.callback(call, "Shutdown")
        call("DeviceGetHandleByPciBusId_v2", address, c.byref(handle))
        for field in ("start", "end"):
            token = c.c_void_p()
            call("GpmSampleAlloc", c.byref(token))
            cleanup.callback(call, "GpmSampleFree", token)
            setattr(request, field, token.value)
        for i, key in enumerate(ids):
            request.readings[i].metric_id = key
        start = time.monotonic_ns()
        call("GpmSampleGet", handle, c.c_void_p(request.start))

        def finish():
            # Include all user work even if the script takes longer to initialize
            # than the SDK's minimum sample separation.
            elapsed = (time.monotonic_ns() - start) / 1e9
            time.sleep(max(0, .15 - elapsed))
            call("GpmSampleGet", handle, c.c_void_p(request.end))
            call("GpmMetricsGet", c.byref(request))
            metrics = []
            for reading in request.readings[:len(ids)]:
                valid = not reading.status and math.isfinite(reading.value)
                entry = metric(ids[reading.metric_id],
                               reading.value if valid else None, "%")
                if not valid:
                    entry[
                        "status"] = "unsupported" if reading.status == 3 else "unavailable"
                    entry[
                        "description"] = f"{prefix} return {reading.status}, value unavailable"
                metrics.append(entry)
            return dict(name=prefix.upper() + " GPM",
                        source=prefix + "GpmMetricsGet",
                        scope="device_sampling_window",
                        runtime_device=device,
                        sample_start_monotonic_ns=start,
                        sample_end_monotonic_ns=time.monotonic_ns(),
                        pci_bus_id=address.value.decode(),
                        metrics=metrics)

        yield finish
