"""ROCm HIP stream transport for the native AMD Detail recorder."""

import ctypes.util
import os
from pathlib import Path

from .timeline_hcu import HcuTimelineTransport
from .timeline_metax import plan_metax_storage


def plan_amd_storage(plan, **kwargs):
    if plan.get("recorder_backend") != "amd":
        raise ValueError("ROCm transfer requires an AMD recording plan")
    layout = plan_metax_storage(plan, **kwargs)
    layout["storage_version"] = "amd-late-1"
    return layout


class AmdTimelineTransport(HcuTimelineTransport):

    def __init__(self):
        import torch
        import triton
        from triton.backends.amd.driver import HIPDriver

        active = triton.runtime.driver.active
        if active.get_current_target().backend != "hip" or not isinstance(
                active, HIPDriver):
            raise RuntimeError("AMD Detail requires the ROCm HIP driver")
        root = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
        path = root / "lib/libamdhip64.so"
        library = str(path) if path.is_file() else ctypes.util.find_library(
            "amdhip64")
        if not library:
            raise RuntimeError("ROCm HIP runtime library unavailable")
        self._bind_hip_runtime(torch, library)

    def check(self, status, operation):
        if status:
            error = self.runtime.mcGetErrorName(status)
            raise RuntimeError(
                f"ROCm {operation} failed with {status}: {error!r}")

    def plan_storage(self, plan, **kwargs):
        return plan_amd_storage(plan, **kwargs)

    def validate_target(self, *, device, stream):
        if self.torch.cuda.current_device() != device:
            raise RuntimeError("ROCm launch device changed")
        if self.torch.cuda.is_current_stream_capturing():
            raise RuntimeError("AMD Detail requires eager launches")
        if type(stream) is not int:
            raise ValueError("AMD Detail requires the actual HIP stream")
