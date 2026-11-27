"""Attach the shared Detail plan after ROCm's last LLVM optimization stage."""

import functools
import hashlib
from pathlib import Path

from .timeline_llvm import LLVMTimelineHook, _replace
from ..timeline_amd import AmdTimelineTransport, plan_amd_storage
from ..timeline_metax_compile import MetaxLLVMTransform


class AmdLLVMTransform(MetaxLLVMTransform):
    recorder_backend = "amd"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('compact_core_records', True)
        super().__init__(*args, **kwargs)


class AmdTimelineHook(LLVMTimelineHook):
    recorder_backend = "amd"
    transform_class = AmdLLVMTransform
    transport_class = AmdTimelineTransport
    tool_filename = "amd-timeline"
    timeline_cache_options = ":amd_native_timeline=1"
    _function_metadata_paths = {}
    _function_observation_metadata = {}

    def _canonicalize(self, raw, *, owner, metadata):
        from ..timeline_events_metax import canonicalize_metax_capture

        capture = canonicalize_metax_capture(
            raw,
            owner=owner,
            metadata=metadata,
            backend="amd",
            storage_planner=plan_amd_storage,
        )
        for observer in capture["observers"]:
            observer["attributes"].update({
                "amd.clock_unit":
                "device_timer_tick",
                "amd.clock_source":
                "llvm.amdgcn.s.memrealtime",
            })
        return capture

    def _timeline_fingerprint(self):
        from triton.backends.amd import compiler, driver
        from .. import timeline_amd, timeline_metax_compile

        digest = hashlib.sha256(super()._timeline_fingerprint().encode())
        for filename in (__file__, compiler.__file__, driver.__file__,
                         timeline_amd.__file__,
                         timeline_metax_compile.__file__):
            digest.update(hashlib.sha256(Path(filename).read_bytes()).digest())
        return digest.hexdigest()

    def _install_host(self, stack, mode, activation):
        from triton.backends.amd.compiler import HIPBackend
        from triton.backends.amd.driver import HIPLauncher

        self._install_llvm_stage(
            stack,
            mode,
            activation,
            lambda backend: isinstance(backend, HIPBackend),
            cache_token=mode)
        previous_launch = HIPLauncher.__call__

        @functools.wraps(previous_launch)
        def launch(launcher, grid_x, grid_y, grid_z, stream, function, *args):
            if activation["enabled"] and launcher.profile_scratch_size:
                self._before_timeline_admission(function)
                metadata = self.observation_metadata.get(function)
                if metadata is None or not metadata.get("automatic_plan"):
                    raise RuntimeError(
                        "AMD Detail launch lacks its retained recording plan")
                self.allocator.validate_launch(
                    function=function,
                    grid=(grid_x, grid_y, grid_z),
                    scratch_size=launcher.profile_scratch_size,
                    alignment=launcher.profile_scratch_align,
                    num_ctas=metadata["compiler_metadata"]["num_ctas"],
                    stream=stream,
                )
            return previous_launch(launcher, grid_x, grid_y, grid_z, stream,
                                   function, *args)

        _replace(stack, HIPLauncher, '__call__', launch)
