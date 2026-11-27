"""Attach the shared record plan to the MUSA LLVM stage and launch ABI."""

import functools
import hashlib
import math
from pathlib import Path

from .instrumentation import InstrumentationHook
from .timeline import TimelineAllocator
from .timeline_metax import MetaxTimelineHook
from ..timeline_metax_compile import MetaxLLVMTransform
from ..timeline_mthreads import MthreadsTimelineTransport, plan_mthreads_storage


class MthreadsLLVMTransform(MetaxLLVMTransform):
    recorder_backend = "mthreads"

    def __init__(self, *args, **kwargs):
        # Publish immediately to keep timestamps live across fewer regions.
        kwargs.setdefault("record_batch_size", 1)
        super().__init__(*args, **kwargs)


class MthreadsTimelineAllocator(TimelineAllocator):

    def current_device(self):
        return int(
            self.hook.timeline_pool.transport.torch.musa.current_device())


class MthreadsTimelineHook(MetaxTimelineHook):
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

    def activate(self):
        from triton import knobs
        from triton.backends.mthreads.compiler import MUSABackend
        from triton.backends.mthreads.driver import MusaLauncher
        from triton.runtime.jit import JITFunction
        from ..flags import set_instrumentation_on

        if InstrumentationHook.active_count:
            raise RuntimeError("Another instrumentation backend is active")
        if getattr(MusaLauncher, "flagprism_profile_scratch_abi", None) != 1:
            raise RuntimeError(
                "MUSA Detail needs the FlagPrism profile scratch launcher")
        self._timeline_cache_key = self._timeline_fingerprint()
        previous_stages = knobs.runtime.add_stages_inspection_hook
        previous_mode = knobs.compilation.instrumentation_mode
        previous_run = JITFunction.run
        previous_launch = MusaLauncher.__call__
        mode = "flagprism_mthreads_timeline_v1:" + self._timeline_cache_key
        activation = {"enabled": True}

        def stages_hook(backend=None,
                        stages=None,
                        options=None,
                        language=None,
                        capability=None):
            if backend is None:
                key, digest = previous_stages(
                ) if previous_stages is not None else ("", "")
                identity = hashlib.sha256(
                    (str(digest) +
                     self._timeline_cache_key).encode()).hexdigest()
                return f"{key}:flagprism_mthreads", identity
            if previous_stages is not None:
                previous_stages(backend, stages, options, language, capability)
            if not activation["enabled"] or not isinstance(
                    backend, MUSABackend):
                return
            ordinary = stages["llir"]

            def instrument(src, metadata):
                return self._late_transform(ordinary(src, metadata), metadata)

            stages["llir"] = instrument

        @functools.wraps(previous_run)
        def run(jit, *args, **kwargs):
            if not activation["enabled"]:
                return previous_run(jit, *args, **kwargs)
            self.timeline_pool._check_thread()
            kwargs["instrumentation_mode"] = mode
            try:
                return previous_run(jit, *args, **kwargs)
            except BaseException as error:
                self._timeline_abort(error)
                raise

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
            try:
                launcher._set_profile_scratch(pointer or 0)
                return previous_launch(launcher, *launch_args, **kwargs)
            finally:
                launcher._set_profile_scratch(0)

        self._mthreads_restore = (activation, previous_stages, previous_mode,
                                  previous_run, previous_launch, stages_hook,
                                  mode, run, launch)
        self._activated = True
        InstrumentationHook.active_count += 1
        try:
            knobs.runtime.add_stages_inspection_hook = stages_hook
            knobs.compilation.instrumentation_mode = mode
            JITFunction.run = run
            MusaLauncher.__call__ = launch
            set_instrumentation_on()
        except BaseException:
            self.deactivate()
            raise

    def deactivate(self):
        from triton import knobs
        from triton.backends.mthreads.driver import MusaLauncher
        from triton.runtime.jit import JITFunction
        from ..flags import set_instrumentation_off

        if not self._activated:
            return
        activation, stages, mode, run, launch, new_stages, new_mode, new_run, new_launch = self._mthreads_restore
        activation["enabled"] = False
        self._activated = False
        if knobs.runtime.add_stages_inspection_hook is new_stages:
            knobs.runtime.add_stages_inspection_hook = stages
        if knobs.compilation.instrumentation_mode == new_mode:
            knobs.compilation.instrumentation_mode = mode
        if JITFunction.run is new_run:
            JITFunction.run = run
        if MusaLauncher.__call__ is new_launch:
            MusaLauncher.__call__ = launch
        InstrumentationHook.active_count -= 1
        set_instrumentation_off()
