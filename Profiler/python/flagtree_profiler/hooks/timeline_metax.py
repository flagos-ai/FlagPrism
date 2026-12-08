"""Insert MetaX timeline probes into optimized LLVM IR."""
from .instrumentation import Instrumentation

from .timeline_llvm import LLVMTimelineHook, _replace
from ..timeline_metax import MetaxTimelineTransport
from ..timeline_metax_compile import MetaxLLVMTransform


class MetaxTimelineHook(LLVMTimelineHook):
    recorder_backend = 'metax'
    transform_class = MetaxLLVMTransform
    transport_class = MetaxTimelineTransport
    tool_filename = 'metax-timeline'
    timeline_cache_options = ':metax_native_timeline=1'
    _function_metadata_paths = {}
    _function_observation_metadata = {}

    def _install_host(self, stack, mode, activation):
        from triton.backends.metax.compiler import MACABackend

        if getattr(MACABackend, 'optimized_llvm_transform_version', None) != 1:
            raise RuntimeError(
                'MetaX Detail requires a FlagTree build that lets FlagPrism modify optimized LLVM IR (version 1)'
            )
        _replace(stack, MACABackend, 'instrumentation',
                 Instrumentation({"optimized_llvm": self._late_transform}))

    def _canonicalize(self, raw, *, owner, metadata):
        from ..timeline_events_metax import canonicalize_metax_capture
        return canonicalize_metax_capture(raw, owner=owner, metadata=metadata)
