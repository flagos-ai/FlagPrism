"""MUSA transport for the shared stream-owned LLVM recorder."""

import ctypes as C
import os
from pathlib import Path

from .timeline_metax import MetaxTimelineTransport, _owner_device
from .timeline_nvidia_late_storage import plan_late_storage


def plan_mthreads_storage(plan, **launch):
    if plan.get("recorder_backend") != "mthreads":
        raise ValueError(
            "MUSA transport requires a Moore Threads recording plan")
    result = plan_late_storage(plan, **launch)
    result["storage_version"] = "mthreads-late-1"
    return result


class _MusaRuntime:
    """Bind the MUSA equivalent of the shared recorder's runtime operations."""

    def __init__(self, path):
        library = C.CDLL(str(path))
        pointer = C.c_void_p
        pointer_out = C.POINTER(pointer)
        integer = C.c_int
        unsigned = C.c_uint
        size = C.c_size_t
        spec = {
            "GetDevice": ("musaGetDevice", [C.POINTER(integer)]),
            "SetDevice": ("musaSetDevice", [integer]),
            "Malloc": ("musaMalloc", [pointer_out, size]),
            "Free": ("musaFree", [pointer]),
            "MallocHost": ("musaHostAlloc", [pointer_out, size, unsigned]),
            "FreeHost": ("musaFreeHost", [pointer]),
            "MemsetAsync":
            ("musaMemsetAsync", [pointer, integer, size, pointer]),
            "EventCreateWithFlags":
            ("musaEventCreateWithFlags", [pointer_out, unsigned]),
            "EventRecord": ("musaEventRecord", [pointer, pointer]),
            "EventQuery": ("musaEventQuery", [pointer]),
            "EventDestroy": ("musaEventDestroy", [pointer]),
            "MemcpyAsync":
            ("musaMemcpyAsync", [pointer, pointer, size, integer, pointer]),
            "StreamSynchronize": ("musaStreamSynchronize", [pointer]),
        }
        for alias, (symbol, types) in spec.items():
            function = getattr(library, symbol)
            function.argtypes = types
            function.restype = integer
            setattr(self, "mc" + alias, function)
        self.mcGetErrorName = library.musaGetErrorName
        self.mcGetErrorName.argtypes = [integer]
        self.mcGetErrorName.restype = C.c_char_p


class MthreadsTimelineTransport(MetaxTimelineTransport):

    def __init__(self):
        import torch
        from triton.runtime import driver

        target = driver.active.get_current_target()
        if target.backend != "musa" or ".mthreads." not in type(
                driver.active).__module__:
            raise RuntimeError(
                "Moore Threads Detail requires the active MUSA FlagTree driver"
            )
        self.torch = torch
        root = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
        self.runtime = _MusaRuntime(root / "lib/libmusart.so")

    def check(self, status, operation):
        if status:
            raise RuntimeError(
                f"MUSA {operation} failed: {status} ({self.runtime.mcGetErrorName(status)!r})"
            )

    @_owner_device
    def completion_ready(self, owner):
        status = self.runtime.mcEventQuery(owner["resource"]["event"])
        if status == 0:
            return True
        if self.runtime.mcGetErrorName(status) == b"musaErrorNotReady":
            return False
        self.check(status, "EventQuery")

    def validate_target(self, *, device, stream):
        if self.torch.musa.current_device() != device:
            raise RuntimeError("MUSA launch device changed")
        if self.torch.musa.is_current_stream_capturing():
            raise RuntimeError("Moore Threads Detail requires eager launches")
        if type(stream) is not int:
            raise ValueError("Actual MUSA launch stream required")

    def plan_storage(self, plan, **launch):
        return plan_mthreads_storage(plan, **launch)
