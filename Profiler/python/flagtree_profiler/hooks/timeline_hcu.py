"""HCU v2 through existing compiler-stage and launch callbacks; no SDK source edits."""

import functools
import hashlib
import json
from pathlib import Path
from .timeline_metax import MetaxTimelineHook
from .instrumentation import InstrumentationHook
from ..timeline_hcu import HcuTimelineTransport, plan_hcu_storage
from ..timeline_hcu_compile import HcuLLVMTransform


class HcuTimelineHook(MetaxTimelineHook):
    recorder_backend = "hcu"
    transform_class = HcuLLVMTransform
    transport_class = HcuTimelineTransport
    tool_filename = "hcu-timeline"
    timeline_cache_options = ":hcu_native_timeline=1"
    _function_metadata_paths = {}
    _function_observation_metadata = {}

    def _canonicalize(self, raw, *, owner, metadata):
        from ..timeline_events_metax import canonicalize_metax_capture

        return canonicalize_metax_capture(
            raw,
            owner=owner,
            metadata=metadata,
            backend="hcu",
            storage_planner=plan_hcu_storage,
        )

    def _timeline_fingerprint(self):
        from .. import (
            timeline_hcu,
            timeline_hcu_compile,
            timeline_metax_compile,
            timeline_events_metax,
        )
        from triton.backends.hcu import compiler, compiler_hcu, driver

        modules = [
            timeline_hcu,
            timeline_hcu_compile,
            timeline_metax_compile,
            timeline_events_metax,
            compiler,
            compiler_hcu,
            driver,
        ]
        return hashlib.sha256(
            json.dumps(
                dict(
                    base=super()._timeline_fingerprint(),
                    adapter=hashlib.sha256(
                        Path(__file__).read_bytes()).hexdigest(),
                    modules=[
                        hashlib.sha256(Path(
                            m.__file__).read_bytes()).hexdigest()
                        for m in modules
                    ],
                ),
                sort_keys=True,
            ).encode()).hexdigest()

    def activate(self):
        from triton import knobs
        from triton.backends.hcu.driver import HIPLauncher
        from triton.runtime.jit import JITFunction
        from triton.runtime import _allocation
        from ..flags import set_instrumentation_on

        if InstrumentationHook.active_count:
            raise RuntimeError("Another instrumentation backend is active")
        self._timeline_cache_key = self._timeline_fingerprint()
        self._previous_stages = knobs.runtime.add_stages_inspection_hook
        self._previous_instrumentation_mode = knobs.compilation.instrumentation_mode
        from flagtree.debugger.compiler import get_instrumentation_mode

        self._previous_debugger_mode = get_instrumentation_mode()
        self._previous_allocator = _allocation._profile_allocator.get()
        self._previous_run = JITFunction.run
        self._previous_launcher = HIPLauncher.__call__
        activation = {"enabled": True}
        self._run_activation = activation
        previous_stages = self._previous_stages

        def stages_hook(backend, stages, options, language, capability):
            if previous_stages is not None:
                previous_stages(backend, stages, options, language, capability)
            if not activation["enabled"] or ".hcu." not in type(
                    backend).__module__:
                return
            ordinary = stages["llir"]

            def llir(src, metadata):
                return self._late_transform(ordinary(src, metadata), metadata)

            stages["llir"] = llir

        previous_run = self._previous_run

        @functools.wraps(previous_run)
        def run(jit, *args, **kwargs):
            if not activation["enabled"]:
                return previous_run(jit, *args, **kwargs)
            self.timeline_pool._check_thread()
            kwargs["instrumentation_mode"] = ("flagprism_hcu_timeline_v1:" +
                                              self._timeline_cache_key)
            try:
                return previous_run(jit, *args, **kwargs)
            except BaseException as error:
                self._timeline_abort(error)
                raise

        previous_launcher = self._previous_launcher

        @functools.wraps(previous_launcher)
        def launch(launcher, gridX, gridY, gridZ, stream, function, *args):
            if activation["enabled"] and getattr(
                    launcher.metadata, "flagprism_late_manifest", None):
                self.allocator.validate_launch(
                    function=function,
                    grid=(gridX, gridY, gridZ),
                    scratch_size=launcher.profile_scratch_size,
                    alignment=launcher.profile_scratch_align,
                    num_ctas=launcher.metadata.num_ctas,
                    stream=stream,
                )
            return previous_launcher(launcher, gridX, gridY, gridZ, stream,
                                     function, *args)

        self._installed_stages = stages_hook
        self._installed_run = run
        self._installed_launcher = launch
        # Triton 3.6 initializes this compiler option from the public knob,
        # replacing a value supplied only through JIT kwargs.
        self._installed_instrumentation_mode = ("flagprism_hcu_timeline_v1:" +
                                                self._timeline_cache_key)
        knobs.compilation.instrumentation_mode = self._installed_instrumentation_mode
        knobs.runtime.add_stages_inspection_hook = stages_hook
        JITFunction.run = run
        HIPLauncher.__call__ = launch
        _allocation.set_profile_allocator(self.allocator)
        self._activated = True
        InstrumentationHook.active_count += 1
        set_instrumentation_on()

    def deactivate(self):
        from triton import knobs
        from triton.backends.hcu.driver import HIPLauncher
        from triton.runtime.jit import JITFunction
        from triton.runtime import _allocation
        from ..flags import set_instrumentation_off

        if self._run_activation is not None:
            self._run_activation["enabled"] = False
        if not self._activated:
            return
        if knobs.runtime.add_stages_inspection_hook is self._installed_stages:
            knobs.runtime.add_stages_inspection_hook = self._previous_stages
        if (knobs.compilation.instrumentation_mode ==
                self._installed_instrumentation_mode):
            knobs.compilation.instrumentation_mode = self._previous_instrumentation_mode
        # The parent's component callbacks mirror compile metadata into this
        # state. Restore it too, so a later ordinary launch has its old identity.
        from flagtree.debugger.compiler import (
            get_instrumentation_mode,
            set_instrumentation_mode,
        )

        if get_instrumentation_mode().startswith("flagprism_hcu_timeline_v1:"):
            set_instrumentation_mode(self._previous_debugger_mode)
        if JITFunction.run is self._installed_run:
            JITFunction.run = self._previous_run
        if HIPLauncher.__call__ is self._installed_launcher:
            HIPLauncher.__call__ = self._previous_launcher
        _allocation.set_profile_allocator(self._previous_allocator)
        self._activated = False
        InstrumentationHook.active_count -= 1
        set_instrumentation_off()
