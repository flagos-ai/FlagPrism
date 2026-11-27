"""Connect the shared detailed recorder to CoreX's LLVM and launcher hooks."""

import functools
import hashlib
from pathlib import Path

from .instrumentation import InstrumentationHook
from .timeline_metax import MetaxTimelineHook
from ..timeline_metax_compile import MetaxLLVMTransform
from ..timeline_tianshu import TianshuTimelineTransport, plan_tianshu_storage


class TianshuLLVMTransform(MetaxLLVMTransform):
    recorder_backend = "tianshu"


class TianshuTimelineHook(MetaxTimelineHook):
    recorder_backend = "tianshu"
    transform_class = TianshuLLVMTransform
    transport_class = TianshuTimelineTransport
    tool_filename = "tianshu-timeline"
    timeline_cache_options = ":tianshu_native_timeline=1"
    _function_metadata_paths = {}
    _function_observation_metadata = {}

    def _canonicalize(self, raw, *, owner, metadata):
        from ..timeline_events_metax import canonicalize_metax_capture

        capture = canonicalize_metax_capture(
            raw,
            owner=owner,
            metadata=metadata,
            backend="tianshu",
            storage_planner=plan_tianshu_storage,
        )
        for observer in capture["observers"]:
            observer["attributes"].update({
                "tianshu.clock_unit":
                "device_cycle",
                "tianshu.clock_source":
                "clock64_sl_get_time",
            })
        capture["notes"].append(
            "BI-V150 clock64 uses device cycles. Frequency and alignment across "
            "observers are unqualified, so timestamps retain raw ticks.")
        return capture

    def _timeline_fingerprint(self):
        from triton.backends.iluvatar import compiler, driver
        from .. import timeline_tianshu

        digest = hashlib.sha256(super()._timeline_fingerprint().encode())
        digest.update(Path(__file__).read_bytes())
        for module in (compiler, driver, timeline_tianshu):
            digest.update(
                hashlib.sha256(Path(module.__file__).read_bytes()).digest())
        return digest.hexdigest()

    def activate(self):
        from triton import knobs
        from triton.backends.iluvatar.compiler import CorexBackend
        from triton.backends.iluvatar.driver import CorexLauncher
        from triton.runtime import _allocation
        from triton.runtime.jit import JITFunction
        from flagtree.debugger.compiler import get_instrumentation_mode
        from ..flags import set_instrumentation_on

        if InstrumentationHook.active_count:
            raise RuntimeError("Another instrumentation backend is active")
        self._timeline_cache_key = self._timeline_fingerprint()
        self._previous_instrumentation_mode = knobs.compilation.instrumentation_mode
        self._previous_debugger_mode = get_instrumentation_mode()
        self._previous_allocator = _allocation._profile_allocator.get()
        self._previous_stages = previous_stages = knobs.runtime.add_stages_inspection_hook
        self._previous_run = previous_run = JITFunction.run
        self._previous_launcher = previous_launcher = CorexLauncher.__call__
        mode = "flagprism_tianshu_timeline_v1:" + self._timeline_cache_key

        def inspect_stages(backend, stages, options, language, capability):
            if previous_stages is not None:
                previous_stages(backend, stages, options, language, capability)
            if not self._activated or not isinstance(backend, CorexBackend):
                return
            ordinary = stages["llir"]

            def llir(src, metadata):
                return self._late_transform(ordinary(src, metadata), metadata)

            stages["llir"] = llir

        @functools.wraps(previous_run)
        def run(jit, *args, **kwargs):
            if not self._activated:
                return previous_run(jit, *args, **kwargs)
            self.timeline_pool._check_thread()
            kwargs["instrumentation_mode"] = mode
            try:
                return previous_run(jit, *args, **kwargs)
            except BaseException as error:
                self._timeline_abort(error)
                raise

        @functools.wraps(previous_launcher)
        def launch(launcher, gridX, gridY, gridZ, stream, function, *args):
            if self._activated and getattr(launcher.metadata,
                                           "flagprism_late_manifest", None):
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

        self._installed_instrumentation_mode = mode
        self._installed_stages = inspect_stages
        self._installed_run = run
        self._installed_launcher = launch
        self._activated = True
        InstrumentationHook.active_count += 1
        try:
            knobs.compilation.instrumentation_mode = mode
            knobs.runtime.add_stages_inspection_hook = inspect_stages
            JITFunction.run = run
            CorexLauncher.__call__ = launch
            _allocation.set_profile_allocator(self.allocator)
            set_instrumentation_on()
        except BaseException:
            self.deactivate()
            raise

    def deactivate(self):
        from triton import knobs
        from triton.backends.iluvatar.driver import CorexLauncher
        from triton.runtime import _allocation
        from triton.runtime.jit import JITFunction
        from flagtree.debugger.compiler import get_instrumentation_mode, set_instrumentation_mode
        from ..flags import set_instrumentation_off

        if not self._activated:
            return
        self._activated = False
        if knobs.runtime.add_stages_inspection_hook is self._installed_stages:
            knobs.runtime.add_stages_inspection_hook = self._previous_stages
        if knobs.compilation.instrumentation_mode == self._installed_instrumentation_mode:
            knobs.compilation.instrumentation_mode = self._previous_instrumentation_mode
        if get_instrumentation_mode() == self._installed_instrumentation_mode:
            set_instrumentation_mode(self._previous_debugger_mode)
        if JITFunction.run is self._installed_run:
            JITFunction.run = self._previous_run
        if CorexLauncher.__call__ is self._installed_launcher:
            CorexLauncher.__call__ = self._previous_launcher
        if _allocation._profile_allocator.get() is self.allocator:
            _allocation.set_profile_allocator(self._previous_allocator)
        InstrumentationHook.active_count -= 1
        set_instrumentation_off()
