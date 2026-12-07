"""Select the recorder and launch ABI for a Detail session."""

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class DebuggerLaunch:
    """Lower Detail to a Debugger request for the hidden-pointer launch ABI."""
    default_capacity: int

    def request(self, *, level, sites, capacity, common_request):
        from .observations import ObservationRequest

        return ObservationRequest(
            programs=None,
            program_policy='runtime_first_last',
            automatic=True,
            detail_level=level,
            include_phase_context=common_request is not None,
            common_policy_sha256=common_request['common_policy_sha256']
            if common_request else None,
            record_fields=tuple(common_request['record_fields'])
            if common_request else None,
            max_sites=sites,
            max_events_per_instance=self.default_capacity
            if capacity is None else capacity,
        )


@dataclass(frozen=True)
class DetailBackend:
    backend: str
    names: tuple[str, ...]
    factory: str
    capacity: int
    driver_module: str | None = None
    debugger_launch: DebuggerLaunch | None = None
    public_only: bool = False

    def profiler_backend(self, requested):
        if requested is None or self.public_only or self.backend == 'instrumentation':
            return self.backend
        return requested

    def create(self, *args, **kwargs):
        module, attribute = self.factory.split(':')
        return getattr(import_module(module, __package__), attribute)(*args,
                                                                      **kwargs)


_BACKENDS = (
    DetailBackend('instrumentation', ('cuda', 'nvidia', 'cupti'),
                  '.hooks.timeline_late:LateTimelineHook', 4096),
    DetailBackend('hcu', ('hip', 'hygon'),
                  '.hooks.timeline_hcu:HcuTimelineHook',
                  32768,
                  driver_module='hcu'),
    DetailBackend('metax', ('maca', ),
                  '.hooks.timeline_metax:MetaxTimelineHook', 32768),
    DetailBackend('cann', ('ascend', 'npu'),
                  '.timeline_ascend:AscendTimelineCollector',
                  16384,
                  debugger_launch=DebuggerLaunch(2048)),
    DetailBackend('enflame', ('gcu', 'tops'),
                  '.timeline_enflame:EnflameTimelineCollector',
                  16384,
                  debugger_launch=DebuggerLaunch(512)),
    DetailBackend('roctracer', ('hip', 'amd', 'rocm'),
                  '.hooks.timeline_amd:AmdTimelineHook',
                  4096,
                  driver_module='amd',
                  public_only=True),
    DetailBackend('mthreads', ('musa', ),
                  '.hooks.timeline_mthreads:MthreadsTimelineHook',
                  4096,
                  public_only=True),
    DetailBackend('tianshu', ('corex', 'iluvatar'),
                  '.hooks.timeline_tianshu:TianshuTimelineHook',
                  4096,
                  public_only=True),
)


def select_detail_backend(target, driver, requested, *, public):
    target_name = target.backend.lower()
    driver_path = type(driver).__module__.split('.')
    matches = [
        entry for entry in _BACKENDS
        if (target_name == entry.backend or target_name in entry.names) and (
            entry.driver_module is None or entry.driver_module in driver_path)
    ]
    if len(matches) != 1:
        raise ValueError(f'Detail cannot select a recorder for {target!r} '
                         f'with driver {type(driver).__module__}')
    entry, = matches
    accepted = {entry.backend, *entry.names} - {'hip'}
    if (entry.public_only and not public or requested is not None
            and str(requested).lower() not in accepted):
        raise ValueError(
            f'Automatic fine-grained profiling is unavailable for {requested!r} '
            f'on the active {entry.backend} backend ({target!r})')
    return entry
