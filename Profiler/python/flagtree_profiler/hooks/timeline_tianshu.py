"""Connect the shared detailed recorder to CoreX's LLVM and launcher hooks."""

import hashlib
from pathlib import Path

from .timeline_llvm import LLVMTimelineHook
from ..timeline_metax_compile import MetaxLLVMTransform
from ..timeline_tianshu import TianshuTimelineTransport, plan_tianshu_storage


class TianshuLLVMTransform(MetaxLLVMTransform):
    recorder_backend = "tianshu"


class TianshuTimelineHook(LLVMTimelineHook):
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

    def _install_host(self, stack, mode, activation):
        from triton.backends.iluvatar.compiler import CorexBackend
        from triton.backends.iluvatar.driver import CorexLauncher

        self._install_llvm_stage(
            stack, mode, activation,
            lambda backend: isinstance(backend, CorexBackend))
        self._install_scratch_admission(stack, activation, CorexLauncher)
