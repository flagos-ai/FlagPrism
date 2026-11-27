"""DTK HIP transport using the common stream-owned native recording lifecycle."""

import ctypes
import ctypes.util
import os
from pathlib import Path
from .timeline_metax import MetaxTimelineTransport
from .timeline_nvidia_late_storage import plan_late_storage


def plan_hcu_storage(plan, **kwargs):
    if plan.get("recorder_backend") != "hcu":
        raise ValueError("HCU transport requires an HCU recording plan")
    result = plan_late_storage(plan, **kwargs)
    result["storage_version"] = "hcu-late-1"
    return result


class _HipAPI:
    """Explicit ABI aliases for the inherited runtime-neutral stream operations."""

    aliases = {"mcMallocHost": "hipHostMalloc", "mcFreeHost": "hipHostFree"}

    def __init__(self, library):
        self.library = library

    def __getattr__(self, name):
        return getattr(
            self.library,
            self.aliases.get(
                name, "hip" + name[2:] if name.startswith("mc") else name),
        )


class HcuTimelineTransport(MetaxTimelineTransport):

    def __init__(self):
        import torch
        import triton
        from triton.backends.hcu.driver import HIPDriver

        if (triton.runtime.driver.active.get_current_target().backend != "hip"
                or not isinstance(triton.runtime.driver.active, HIPDriver)):
            raise RuntimeError(
                "HCU timeline requires the actual HCU HIP driver")
        root = Path(os.environ.get("ROCM_PATH", "/opt/dtk"))
        candidates = [
            root / "lib/libamdhip64.so", root / "lib/libgalaxyhip.so"
        ]
        path = next((str(p) for p in candidates if p.exists()),
                    None) or ctypes.util.find_library("amdhip64")
        if not path:
            raise RuntimeError("DTK HIP runtime library unavailable")
        self._bind_hip_runtime(torch, path)

    def _bind_hip_runtime(self, torch, path):
        self.torch = torch
        self.runtime = _HipAPI(ctypes.CDLL(path))
        p = ctypes.c_void_p
        u = ctypes.c_uint
        z = ctypes.c_size_t
        i = ctypes.c_int
        for name, args in {
                "mcGetDevice": [ctypes.POINTER(i)],
                "mcSetDevice": [i],
                "mcMalloc": [ctypes.POINTER(p), z],
                "mcFree": [p],
                "mcMallocHost": [ctypes.POINTER(p), z, u],
                "mcFreeHost": [p],
                "mcMemsetAsync": [p, i, z, p],
                "mcEventCreateWithFlags": [ctypes.POINTER(p), u],
                "mcEventRecord": [p, p],
                "mcEventQuery": [p],
                "mcEventDestroy": [p],
                "mcMemcpyAsync": [p, p, z, i, p],
                "mcStreamSynchronize": [p],
        }.items():
            f = getattr(self.runtime, name)
            f.argtypes = args
            f.restype = i
        self.runtime.mcGetErrorName.argtypes = [i]
        self.runtime.mcGetErrorName.restype = ctypes.c_char_p

    def check(self, status, operation):
        if status:
            raise RuntimeError("HCU " + operation + " failed: " + str(status) +
                               " " + str(self.runtime.mcGetErrorName(status)))

    def plan_storage(self, plan, **kwargs):
        return plan_hcu_storage(plan, **kwargs)

    def validate_target(self, *, device, stream):
        if self.torch.cuda.current_device() != device:
            raise RuntimeError("HCU launch device changed")
        if self.torch.cuda.is_current_stream_capturing():
            raise RuntimeError("HCU timeline requires eager launches")
        if type(stream) is not int:
            raise ValueError("Actual HCU launch stream required")
