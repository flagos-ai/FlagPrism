"""CoreX transport for the shared stream-owned native record buffer."""

import ctypes
import os
from pathlib import Path

from .timeline_metax import MetaxTimelineTransport, _owner_device
from .timeline_nvidia_late_storage import plan_late_storage


def plan_tianshu_storage(plan, **launch):
    if plan.get("recorder_backend") != "tianshu":
        raise ValueError("CoreX transport requires a Tianshu recording plan")
    result = plan_late_storage(plan, **launch)
    result["storage_version"] = "tianshu-late-1"
    return result


class _CorexRuntime:
    """Expose the runtime operations expected by the shared SIMT lifecycle."""

    def __init__(self, library):
        self.library = library

    def __getattr__(self, operation):
        if not operation.startswith("mc"):
            raise AttributeError(operation)
        suffix = operation[2:]
        for prefix in ("ix", "cuda"):
            function = getattr(self.library, prefix + suffix, None)
            if function is not None:
                return function
        raise AttributeError(f"CoreX runtime operation unavailable: {suffix}")


class TianshuTimelineTransport(MetaxTimelineTransport):

    def __init__(self):
        import torch
        from triton.runtime import driver

        active = driver.active
        if (active.get_current_target().backend != "corex"
                or ".iluvatar." not in type(active).__module__):
            raise RuntimeError(
                "Tianshu detail requires the active Iluvatar CoreX driver")
        self.torch = torch
        root = Path(os.environ.get("COREX_ROOT", "/usr/local/corex"))
        paths = (root / "lib64/libcudart.so", root / "lib/libcudart.so")
        path = next((p for p in paths if p.is_file()), None)
        if path is None:
            raise RuntimeError(f"CoreX libcudart.so unavailable under {root}")
        self.runtime = _CorexRuntime(ctypes.CDLL(str(path)))

        pointer = ctypes.c_void_p
        pointer_out = ctypes.POINTER(pointer)
        integer = ctypes.c_int
        unsigned = ctypes.c_uint
        size = ctypes.c_size_t
        signatures = {
            "mcGetDevice": [ctypes.POINTER(integer)],
            "mcSetDevice": [integer],
            "mcMalloc": [pointer_out, size],
            "mcFree": [pointer],
            "mcMallocHost": [pointer_out, size, unsigned],
            "mcFreeHost": [pointer],
            "mcMemsetAsync": [pointer, integer, size, pointer],
            "mcEventCreateWithFlags": [pointer_out, unsigned],
            "mcEventRecord": [pointer, pointer],
            "mcEventQuery": [pointer],
            "mcEventDestroy": [pointer],
            "mcMemcpyAsync": [pointer, pointer, size, integer, pointer],
            "mcStreamSynchronize": [pointer],
        }
        # The recorder requests host allocation flags. Bind the flags-taking
        # API instead of cudaMallocHost, whose public ABI only has two arguments.
        host_alloc = getattr(self.runtime.library, "ixHostAlloc", None)
        if host_alloc is None:
            host_alloc = self.runtime.library.cudaHostAlloc
        self.runtime.mcMallocHost = host_alloc
        for name, argtypes in signatures.items():
            function = getattr(self.runtime, name)
            function.argtypes = argtypes
            function.restype = integer
        self.runtime.mcGetErrorName.argtypes = [integer]
        self.runtime.mcGetErrorName.restype = ctypes.c_char_p

    def check(self, status, operation):
        if status:
            name = self.runtime.mcGetErrorName(status)
            raise RuntimeError(
                f"CoreX {operation} failed: {status} ({name!r})")

    @_owner_device
    def completion_ready(self, owner):
        status = self.runtime.mcEventQuery(owner["resource"]["event"])
        if not status:
            return True
        name = self.runtime.mcGetErrorName(status)
        if name in (b"ixErrorNotReady", b"cudaErrorNotReady"):
            return False
        self.check(status, "CoreX event query")

    def plan_storage(self, plan, **launch):
        return plan_tianshu_storage(plan, **launch)

    def validate_target(self, *, device, stream):
        if self.torch.cuda.current_device() != device:
            raise RuntimeError("CoreX launch device changed")
        if self.torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Tianshu detail requires eager launches")
        if type(stream) is not int:
            raise ValueError("Actual CoreX launch stream required")
