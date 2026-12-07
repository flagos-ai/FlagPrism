"""Raw-tick display qualification for complete single-CTA captures.

A matched hardware rendezvous bounds a constant inter-warp offset. A
nonempty intersection containing zero supports plotting the observed raw
coordinates together. It is a capture-specific consistency check, with
neither a physical epoch calibration nor a conversion to nanoseconds.
"""
import hashlib
from itertools import combinations

from .timeline_capture_store import load_capture
from .timeline_events_metax import canonicalize_metax_capture
from .timeline_nvidia_late_raw import decode_late_raw
from .timeline_store import read_artifact

COLLECTIVE_AXIS = 'CTA barrier-checked shared axis · raw ticks'
COLLECTIVE_LIMIT = (
    'Raw counter readings share one origin for this CTA. Matched barrier'
    ' brackets bound compatible constant offsets. Physical clock alignment'
    ' and inter-warp overlap are uncalibrated.')
_RENDEZVOUS = {
    'hcu': 'llvm.amdgcn.s.barrier',
    'metax': 'llvm.mxc.barrier',
}


def _barrier_stream(actor, sites):
    return [(event['site_id'], event['begin_tick'], event['end_tick'])
            for event in actor['events'] if event['site_id'] in sites]


def _offset_bounds(streams, indices):
    """Return capture-local bounds only for unambiguous matched observations."""
    if not streams or not streams[0]:
        return None
    order = [site for site, _, _ in streams[0]]
    if any([site for site, _, _ in stream] != order for stream in streams):
        return None
    bounds = []
    for i, j in combinations(indices, 2):
        pairs = list(zip(streams[i], streams[j]))
        low = max(a[1] - b[2] for a, b in pairs)
        high = min(a[2] - b[1] for a, b in pairs)
        if not low <= 0 <= high:
            return None
        bounds.append(dict(actor_a=i, actor_b=j, lower=low, upper=high))
    return bounds


def collective_projections(timeline, entries, invocation):
    """Project real warp leaders and retain one evidence record per program."""
    projections, evidence = {}, {}
    for entry in entries:
        if invocation is not None and entry['invocation_id'] != invocation:
            continue
        capture = load_capture(timeline, entry['capture_file'])
        owner, metadata = capture.get('owner') or {}, capture.get(
            'metadata') or {}
        plan, layout = owner.get('plan') or {}, owner.get('layout') or {}
        backend = plan.get('recorder_backend')
        compiled = metadata.get('compiler_metadata') or {}
        width, warps = compiled.get('warp_size'), compiled.get('num_warps')
        if (backend not in _RENDEZVOUS or type(width) is not int or width <= 0
                or type(warps) is not int or not 2 <= warps <= 4
                or layout.get('num_ctas') != 1
                or plan.get('actors') != width * warps
                or capture.get('capture_status') != 'raw_complete'):
            continue
        sites = {
            site['site_id']
            for site in plan['sites']
            if site['record_semantics'] == 'observer_issue_bracket'
            and [member.get('native_operation')
                 for member in site['members']] == [_RENDEZVOUS[backend]]
        }
        if not sites:
            continue
        raw = read_artifact(timeline, capture['raw_file'])
        digest = hashlib.sha256(raw).hexdigest()
        if digest != capture.get('raw_sha256'):
            raise ValueError(
                'Collective clock input differs from the captured raw trace')
        decode = decode_late_raw(plan,
                                 raw,
                                 slots=layout['slots'],
                                 grid=layout['grid'])
        if not decode['complete']:
            continue
        indices = list(range(0, width * warps, width))
        qualified = {}
        for program in decode['programs']:
            actors = program['observers']
            if len(actors) != plan['actors'] or not all(
                    actor['arrived'] and actor['complete']
                    for actor in actors):
                break
            streams = [_barrier_stream(actor, sites) for actor in actors]
            bounds = _offset_bounds(streams, indices)
            if bounds is None:
                break
            qualified[program['program_id']] = dict(
                method='matched_cta_rendezvous_constant_offset_bounds',
                raw_sha256=digest,
                warp_size=width,
                actor_indices=indices,
                native_barrier=_RENDEZVOUS[backend],
                common_barriers=len(streams[0]),
                pairwise_offset_bounds_ticks=bounds,
                physical_epoch_verified=False,
            )
        else:
            if not qualified:
                continue
            options = dict(backend=backend, actor_indices=indices)
            if backend == 'hcu':
                from .timeline_hcu import plan_hcu_storage
                options['storage_planner'] = plan_hcu_storage
            canonical = canonicalize_metax_capture(raw,
                                                   owner=owner,
                                                   metadata=metadata,
                                                   **options)
            groups = {}
            for observer in canonical['observers']:
                logical = observer['attributes'][f'{backend}.logical_program']
                groups[tuple(
                    observer['program_coordinates'])] = qualified[logical]
            invocation_id = entry['invocation_id']
            projections[invocation_id] = canonical
            evidence[invocation_id] = groups
    return projections, evidence
