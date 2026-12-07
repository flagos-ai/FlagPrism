"""Add timeline probes to MUSA kernels and pass the recording buffer at launch."""

import functools
import hashlib
import math
from pathlib import Path

from .timeline import TimelineAllocator
from .timeline_llvm import LLVMTimelineHook, _replace
from ..timeline_metax_compile import MetaxLLVMTransform
from ..timeline_mthreads import MthreadsTimelineTransport, plan_mthreads_storage


class MthreadsLLVMTransform(MetaxLLVMTransform):
    recorder_backend = "mthreads"

    def __init__(self, *args, **kwargs):
        # Write each timestamp immediately so it spends less time in a register.
        kwargs.setdefault("record_batch_size", 1)
        super().__init__(*args, **kwargs)


class MthreadsTimelineAllocator(TimelineAllocator):

    def current_device(self):
        return int(
            self.hook.timeline_pool.transport.torch.musa.current_device())


class MthreadsTimelineHook(LLVMTimelineHook):
    recorder_backend = "mthreads"
    transform_class = MthreadsLLVMTransform
    transport_class = MthreadsTimelineTransport
    tool_filename = "mthreads-timeline"
    timeline_cache_options = ":mthreads_native_timeline=1"
    _function_metadata_paths = {}
    _function_observation_metadata = {}

    def _init_timeline(self):
        super()._init_timeline()
        self.allocator = MthreadsTimelineAllocator(self)

    def _canonicalize(self, raw, *, owner, metadata):
        from ..timeline_events_metax import canonicalize_metax_capture

        capture = canonicalize_metax_capture(
            raw,
            owner=owner,
            metadata=metadata,
            backend="mthreads",
            storage_planner=plan_mthreads_storage)
        for observer in capture["observers"]:
            observer["attributes"].update({
                "mthreads.clock_unit":
                "device_timer_tick",
                "mthreads.clock_source":
                "llvm.musa.memtime",
            })
        capture["notes"].append(
            "The MUSA memtime interval uses device timer ticks. Timestamp alignment "
            "across observers has not been established.")
        return capture

    def _timeline_fingerprint(self):
        from triton.backends.mthreads import compiler, driver
        from .. import timeline_mthreads

        digest = hashlib.sha256(super()._timeline_fingerprint().encode())
        for item in (__file__, compiler.__file__, driver.__file__,
                     timeline_mthreads.__file__):
            digest.update(hashlib.sha256(Path(item).read_bytes()).digest())
        return digest.hexdigest()

    install_profile_allocator = False

    def _install_host(self, stack, mode, activation):
        from triton.backends.mthreads.compiler import MUSABackend
        from triton.backends.mthreads.driver import MusaLauncher

        if getattr(MusaLauncher, "flagprism_profile_scratch_abi", None) != 2:
            raise RuntimeError(
                "MUSA Detail requires a FlagTree launcher that accepts a recording buffer for each launch (version 2)"
            )
        self._install_llvm_stage(
            stack,
            mode,
            activation,
            lambda backend: isinstance(backend, MUSABackend),
            cache_token=self._timeline_cache_key)
        previous_launch = MusaLauncher.__call__

        @functools.wraps(previous_launch)
        def launch(launcher, x, y, z, stream, function, *args, **kwargs):
            launch_args = (x, y, z, stream, function, *args)
            metadata = launcher.metadata
            if not activation["enabled"] or not getattr(
                    metadata, "flagprism_late_manifest", None):
                return previous_launch(launcher, *launch_args, **kwargs)
            grid = (x, y, z)
            size = metadata.profile_scratch_size
            alignment = metadata.profile_scratch_align
            self.allocator.validate_launch(function=function,
                                           grid=grid,
                                           scratch_size=size,
                                           alignment=alignment,
                                           num_ctas=metadata.num_ctas,
                                           stream=stream)
            pointer = self.allocator(math.prod(grid) * size, alignment, stream)
            return previous_launch(launcher,
                                   *launch_args,
                                   _flagprism_profile_scratch=pointer or 0,
                                   **kwargs)

        _replace(stack, MusaLauncher, '__call__', launch)
