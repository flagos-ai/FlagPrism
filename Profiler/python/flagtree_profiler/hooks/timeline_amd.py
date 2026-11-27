"""Attach the shared Detail plan after ROCm's last LLVM optimization stage."""

import functools
import hashlib
from pathlib import Path

from .instrumentation import InstrumentationHook
from .timeline_metax import MetaxTimelineHook
from ..timeline_amd import AmdTimelineTransport, plan_amd_storage
from ..timeline_metax_compile import MetaxLLVMTransform


class AmdLLVMTransform(MetaxLLVMTransform):
    recorder_backend = "amd"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('compact_core_records', True)
        super().__init__(*args, **kwargs)


class AmdTimelineHook(MetaxTimelineHook):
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

    def activate(self):
        from triton import knobs
        from triton.backends.amd.compiler import HIPBackend
        from triton.backends.amd.driver import HIPLauncher
        from triton.runtime import _allocation
        from triton.runtime.jit import JITFunction
        from flagtree.debugger.compiler import get_instrumentation_mode
        from ..flags import set_instrumentation_on

        if InstrumentationHook.active_count:
            raise RuntimeError("Another instrumentation backend is active")
        self._timeline_cache_key = self._timeline_fingerprint()
        self._previous_debugger_mode = get_instrumentation_mode()
        previous_stages = knobs.runtime.add_stages_inspection_hook
        previous_mode = knobs.compilation.instrumentation_mode
        previous_run = JITFunction.run
        previous_launch = HIPLauncher.__call__
        previous_allocator = _allocation._profile_allocator.get()
        mode = "flagprism_amd_timeline_v1:" + self._timeline_cache_key
        activation = {"enabled": True}

        def stages_hook(backend=None,
                        stages=None,
                        options=None,
                        language=None,
                        capability=None):
            if backend is None:
                key, prior_hash = previous_stages(
                ) if previous_stages is not None else ("", "")
                digest = hashlib.sha256(
                    (str(prior_hash) + mode).encode()).hexdigest()
                return f"{key}:flagprism_amd", digest
            if previous_stages is not None:
                previous_stages(backend, stages, options, language, capability)
            if activation["enabled"] and isinstance(backend, HIPBackend):
                lower = stages["llir"]

                def llir(source, metadata):
                    return self._late_transform(lower(source, metadata),
                                                metadata)

                stages["llir"] = llir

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

        def restore():
            from flagtree.debugger.compiler import get_instrumentation_mode, set_instrumentation_mode
            from ..flags import set_instrumentation_off

            activation["enabled"] = False
            if knobs.runtime.add_stages_inspection_hook is stages_hook:
                knobs.runtime.add_stages_inspection_hook = previous_stages
            if knobs.compilation.instrumentation_mode == mode:
                knobs.compilation.instrumentation_mode = previous_mode
            if get_instrumentation_mode() == mode:
                set_instrumentation_mode(self._previous_debugger_mode)
            if JITFunction.run is run:
                JITFunction.run = previous_run
            if HIPLauncher.__call__ is launch:
                HIPLauncher.__call__ = previous_launch
            if _allocation._profile_allocator.get() is self.allocator:
                _allocation.set_profile_allocator(previous_allocator)
            set_instrumentation_off()

        self._restore_amd = restore
        self._run_activation = activation
        knobs.compilation.instrumentation_mode = mode
        knobs.runtime.add_stages_inspection_hook = stages_hook
        JITFunction.run = run
        HIPLauncher.__call__ = launch
        _allocation.set_profile_allocator(self.allocator)
        self._activated = True
        InstrumentationHook.active_count += 1
        set_instrumentation_on()

    def deactivate(self):
        if self._activated:
            self._restore_amd()
            self._activated = False
            InstrumentationHook.active_count -= 1
