"""HCU v2 through existing compiler-stage and launch callbacks; no SDK source edits."""

import functools
import hashlib
import json
from pathlib import Path
from .timeline_llvm import LLVMTimelineHook, _replace
from ..timeline_hcu import HcuTimelineTransport, plan_hcu_storage
from ..timeline_hcu_compile import HcuLLVMTransform


class HcuTimelineHook(LLVMTimelineHook):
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

    def _install_host(self, stack, mode, activation):
        from triton import knobs
        from triton.backends.hcu.driver import HIPLauncher
        from flagtree.debugger.compiler import get_instrumentation_mode, set_instrumentation_mode

        previous_stages = knobs.runtime.add_stages_inspection_hook
        previous_mode = knobs.compilation.instrumentation_mode
        previous_debugger_mode = get_instrumentation_mode()
        previous_launcher = HIPLauncher.__call__

        def stages_hook(backend, stages, options, language, capability):
            if previous_stages is not None:
                previous_stages(backend, stages, options, language, capability)
            if activation['enabled'] and '.hcu.' in type(backend).__module__:
                ordinary = stages['llir']

                def llir(source, metadata):
                    return self._late_transform(ordinary(source, metadata),
                                                metadata)

                stages['llir'] = llir

        @functools.wraps(previous_launcher)
        def launch(launcher, grid_x, grid_y, grid_z, stream, function, *args):
            if activation['enabled'] and getattr(
                    launcher.metadata, 'flagprism_late_manifest', None):
                self.allocator.validate_launch(
                    function=function,
                    grid=(grid_x, grid_y, grid_z),
                    scratch_size=launcher.profile_scratch_size,
                    alignment=launcher.profile_scratch_align,
                    num_ctas=launcher.metadata.num_ctas,
                    stream=stream,
                )
            return previous_launcher(launcher, grid_x, grid_y, grid_z, stream,
                                     function, *args)

        def restore_mode():
            if knobs.compilation.instrumentation_mode == mode:
                knobs.compilation.instrumentation_mode = previous_mode
            if get_instrumentation_mode() == mode:
                set_instrumentation_mode(previous_debugger_mode)

        # The host reads the public knob before applying JIT kwargs.
        knobs.compilation.instrumentation_mode = mode
        stack.callback(restore_mode)
        _replace(stack, knobs.runtime, 'add_stages_inspection_hook',
                 stages_hook)
        _replace(stack, HIPLauncher, '__call__', launch)
