"""HCU v2 through existing compiler-stage and launch callbacks; no SDK source edits."""

import hashlib
import json
from pathlib import Path
from .timeline_llvm import LLVMTimelineHook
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
        from triton.backends.hcu.driver import HIPLauncher

        self._install_llvm_stage(
            stack, mode, activation,
            lambda backend: '.hcu.' in type(backend).__module__)
        self._install_scratch_admission(stack, activation, HIPLauncher)
