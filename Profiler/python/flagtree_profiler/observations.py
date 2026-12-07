"""Semantic requests and clock-bounded observations, independent of any SDK.

This contract does not calibrate a clock or establish an association. Producers
must supply their evidence; consumers never infer a join from kernel names or
stretch recorded intervals to a whole-launch duration.
"""
from dataclasses import dataclass
import math
from typing import Optional

SEMANTICS = frozenset({
    'issue',
    'wait_bracket',
    'completion_checkpoint',
    'source_control_interval',
    'observer_region_elapsed',
    'native_lifecycle',
    'engine_activity',
    'counter',
    'control_checkpoint',
    'operation_checkpoint',
})
ALIGNMENTS = frozenset({'unverified', 'instance_local', 'verified_shared'})


def _integer(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


@dataclass(frozen=True)
class ObservationRequest:
    """Select semantic events; occurrence is never assumed to be an iteration."""
    semantics: tuple[str, ...] = ('source_control_interval', )
    programs: Optional[tuple[int, ...]] = (0, )
    sites: Optional[tuple[int, ...]] = None
    max_events_per_instance: int = 256
    sample_every: int = 1
    automatic: bool = False
    max_sites: int = 8
    program_policy: str = 'fixed'
    max_census_cells: int = 1048576
    max_census_bytes: int = 8388608
    detail_level: int = 2
    include_phase_context: bool = False
    common_policy_sha256: Optional[str] = None
    record_fields: Optional[tuple[str, ...]] = None

    def __post_init__(self):
        if not isinstance(self.semantics, tuple) or not self.semantics:
            raise ValueError('semantics must be a nonempty tuple')
        if any(s not in SEMANTICS for s in self.semantics):
            raise ValueError('unsupported observation semantics')
        if len(set(self.semantics)) != len(self.semantics):
            raise ValueError('duplicate observation semantics')
        for name in ('programs', 'sites'):
            values = getattr(self, name)
            if values is not None:
                if not isinstance(values, tuple) or not values:
                    raise ValueError(
                        f'{name} must be a nonempty tuple or None')
                for value in values:
                    _integer(value, name)
                if len(set(values)) != len(values):
                    raise ValueError(f'duplicate {name}')
        _integer(self.max_events_per_instance,
                 'max_events_per_instance',
                 minimum=1)
        _integer(self.sample_every, 'sample_every', minimum=1)
        if type(self.automatic) is not bool:
            raise ValueError('automatic must be a boolean')
        if (self.common_policy_sha256 is None) != (self.record_fields is None):
            raise ValueError(
                'common policy identity and record fields must be supplied together'
            )
        if self.common_policy_sha256 is not None:
            identity = self.common_policy_sha256
            if (not isinstance(identity, str) or len(identity) != 64
                    or any(c not in '0123456789abcdef' for c in identity)):
                raise ValueError('common policy identity must be SHA256')
            from flagtree.debugger.observation_plan import requested_record_fields
            if self.record_fields != requested_record_fields(
                    self.detail_level):
                raise ValueError(
                    'record fields do not match the common detail policy')
            if not (self.automatic
                    and self.program_policy == 'runtime_first_last'):
                raise ValueError(
                    'common policy requires automatic runtime_first_last observations'
                )
        if type(self.include_phase_context) is not bool:
            raise ValueError('include_phase_context must be a boolean')
        if self.include_phase_context and not (self.automatic
                                               and self.program_policy
                                               == 'runtime_first_last'):
            raise ValueError(
                'phase context requires automatic runtime_first_last observations'
            )
        if type(self.detail_level) is not int or self.detail_level not in (1,
                                                                           2):
            raise ValueError('detail_level must be integer 1 or 2')
        if self.detail_level == 1 and not (self.automatic
                                           and self.program_policy
                                           == 'runtime_first_last'):
            raise ValueError(
                'overview requires automatic runtime_first_last observations')
        _integer(self.max_sites, 'max_sites', minimum=1)
        if self.max_sites > 128:
            raise ValueError('max_sites must be <= 128')
        if self.automatic and self.sites is not None:
            raise ValueError('automatic selection cannot specify manual sites')
        if self.program_policy not in ('fixed', 'all_grid_census',
                                       'runtime_first_last'):
            raise ValueError('unsupported program policy')
        _integer(self.max_census_cells, 'max_census_cells', minimum=1)
        _integer(self.max_census_bytes, 'max_census_bytes', minimum=8)
        if self.program_policy == 'runtime_first_last':
            if (self.programs is not None
                    or self.semantics != ('source_control_interval', )
                    or not self.automatic
                    or self.max_events_per_instance > 16384):
                raise ValueError(
                    'runtime_first_last requires automatic intervals, programs=None and capacity<=16384'
                )
        if self.program_policy == 'all_grid_census':
            if self.programs is not None:
                raise ValueError('all_grid_census requires programs=None')
            if self.semantics != ('counter', ):
                raise ValueError('all_grid_census requires counter semantics')
            if self.sample_every != 1:
                raise ValueError(
                    'all_grid_census cannot sample execution counts')

    def as_dict(self):
        result = {
            'semantics': list(self.semantics),
            'programs': None if self.programs is None else list(self.programs),
            'sites': None if self.sites is None else list(self.sites),
            'max_events_per_instance': self.max_events_per_instance,
            'sample_every': self.sample_every,
        }
        if self.automatic:
            result.update(automatic=True, max_sites=self.max_sites)
        if self.common_policy_sha256 is not None:
            result['common_policy_sha256'] = self.common_policy_sha256
            result['record_fields'] = list(self.record_fields)
        if self.include_phase_context:
            result['include_phase_context'] = True
        if self.detail_level != 2:
            result['detail_level'] = self.detail_level
        if (self.program_policy != 'fixed' or self.max_census_cells != 1048576
                or self.max_census_bytes != 8388608):
            result.update(program_policy=self.program_policy,
                          max_census_cells=self.max_census_cells,
                          max_census_bytes=self.max_census_bytes)
        return result

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError('observation request must be an object')
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f'unknown observation request fields: {sorted(unknown)}')
        fields = dict(value)
        for key in ('semantics', 'programs', 'sites', 'record_fields'):
            if key in fields and fields[key] is not None:
                if not isinstance(fields[key], (list, tuple)):
                    raise ValueError(f'{key} must be an array')
                fields[key] = tuple(fields[key])
        return cls(**fields)


def validate_clock(value):
    """Validate declared clock evidence without claiming physical verification."""
    if not isinstance(value, dict):
        raise ValueError('clock must be an object')
    clock = dict(value)
    for field in ('domain', 'scope'):
        if not isinstance(clock.get(field), str) or not clock[field]:
            raise ValueError(f'clock requires {field}')
    alignment = clock.get('alignment', 'unverified')
    if alignment not in ALIGNMENTS:
        raise ValueError('invalid clock alignment')
    clock['alignment'] = alignment
    period = clock.get('tick_ns')
    if period is not None and (type(period) not in (int, float)
                               or not math.isfinite(period) or period <= 0):
        raise ValueError('tick_ns must be finite and positive or null')
    if period is not None and not clock.get('conversion_evidence'):
        raise ValueError('clock conversion requires explicit evidence')
    if alignment == 'verified_shared' and not clock.get('alignment_evidence'):
        raise ValueError('shared alignment requires explicit evidence')
    if clock.get('origin_tick') is not None:
        _integer(clock['origin_tick'], 'origin_tick')
    if clock.get('wrap_bits') is not None:
        _integer(clock['wrap_bits'], 'wrap_bits', minimum=1)
        if clock['wrap_bits'] > 64:
            raise ValueError('clock width exceeds 64 bits')
    return clock


def interval_ticks(start, end, clock):
    """Do not infer a wrap from decreasing timestamps without producer evidence."""
    _integer(start, 'start_tick')
    _integer(end, 'end_tick')
    if end >= start:
        return end - start
    bits = clock.get('wrap_bits')
    if bits is None or clock.get('wrap_count') != 1:
        raise ValueError(
            'decreasing timestamps require a verified single wrap')
    limit = 1 << bits
    if start >= limit or end >= limit:
        raise ValueError('timestamp outside declared clock width')
    return limit - start + end


def observation(value):
    """Normalize one event while retaining its measurement and identity scope."""
    if not isinstance(value, dict):
        raise ValueError('observation must be an object')
    result = dict(value)
    for field in ('id', 'source', 'capture_id', 'semantic'):
        if not isinstance(result.get(field), str) or not result[field]:
            raise ValueError(f'observation requires {field}')
    if result['semantic'] not in SEMANTICS:
        raise ValueError('unsupported observation semantic')
    for field in ('program', 'site', 'occurrence', 'iteration', 'buffer_slot'):
        if result.get(field) is not None:
            _integer(result[field], field)
    if result.get('invocation_id') is not None and not isinstance(
            result['invocation_id'], str):
        raise ValueError('invocation_id must be a string or null')
    clock = validate_clock(result['clock']) if result.get('clock') else None
    result['clock'] = clock
    if result.get('start_tick') is not None or result.get(
            'end_tick') is not None:
        if clock is None:
            raise ValueError('timed observations require a clock domain')
        duration = interval_ticks(result['start_tick'], result['end_tick'],
                                  clock)
        result['duration_ticks'] = duration
        period = clock.get('tick_ns')
        result['duration_ns'] = None if period is None else duration * period
        # Relative coordinates only; this never overlays a separate native trace.
        origin = clock.get('origin_tick')
        result['relative_start_ns'] = (
            interval_ticks(origin, result['start_tick'], clock) *
            period if period is not None and origin is not None else None)
    else:
        result['duration_ticks'] = result['duration_ns'] = None
        result['relative_start_ns'] = None
    result.setdefault('association_status', 'unassociated')
    if result['association_status'] not in {
            'verified', 'unassociated', 'ambiguous'
    }:
        raise ValueError('invalid association status')
    if result['association_status'] == 'verified' and (
            not result.get('invocation_id')
            or not result.get('association_evidence')):
        raise ValueError(
            'verified associations require invocation identity and evidence')
    return result


def decode_ir_source_census(run, *, capture_id=None):
    """Decode Debugger's distinct census transport using actual launch evidence."""
    import base64
    from .source_census import decode_source_census
    census = run.get('source_census')
    if not isinstance(census, dict):
        raise ValueError('source_census must be an object')
    encoded = census.get('raw_base64', run.get('raw_base64'))
    if not isinstance(encoded, str):
        raise ValueError('source census requires retained raw_base64')
    runtime = run.get('runtime_metadata') or {}
    proof = runtime.get('profiler_association_evidence') or {}
    if not isinstance(proof, dict):
        raise ValueError('source census requires object launch evidence')
    descriptor = census.get('descriptor')
    if not isinstance(descriptor, dict):
        raise ValueError('source census requires an object descriptor')
    limits = {'max_census_cells': 1048576, 'max_census_bytes': 8388608}
    compiler_request = runtime.get('source_census_request')
    if compiler_request is not None:
        request = ObservationRequest.from_dict(compiler_request)
        if request.program_policy != 'all_grid_census':
            raise ValueError(
                'source census requires the actual census compiler request')
        for key in limits:
            limit = getattr(request, key)
            declared = descriptor.get(key)
            _integer(declared, key, minimum=8 if key.endswith('bytes') else 1)
            if declared != limit:
                raise ValueError(
                    'source census descriptor and compiler request limits disagree'
                )
            limits[key] = limit
    else:
        # Older captures did not retain the compiler request. They may tighten
        # the safe reader defaults, but cannot authorize a larger allocation.
        for key, default in limits.items():
            declared = descriptor.get(key, default)
            _integer(declared, key, minimum=8 if key.endswith('bytes') else 1)
            limits[key] = min(default, declared)
    return decode_source_census(
        base64.b64decode(encoded, validate=True),
        descriptor,
        capture_id=capture_id or runtime.get('capture_id'),
        invocation_id=runtime.get('profiler_invocation_id'),
        binary_id=proof.get('binary_id'),
        association_evidence=proof,
        source='flagtree_ir_source_census',
        max_cells=limits['max_census_cells'],
        max_bytes=limits['max_census_bytes'])


def ir_source_census_metadata(run, *, capture_id):
    """Keep descriptor and all-program loss summary beside the single raw copy."""
    if run.get('source_census') is None:
        return None
    decoded = decode_ir_source_census(run, capture_id=capture_id)
    return dict(descriptor=run['source_census']['descriptor'],
                summary=decoded['summary'],
                loss=decoded['loss'])


def from_ir_runs(runs):
    """Keep append traces and legacy snapshots distinct; never invent calibration."""
    events = []
    for run_index, run in enumerate(runs):
        if run.get('capture_status') == 'decode_failed':
            continue
        if run.get('source_census') is None:
            events.extend(
                observation(event)
                for event in run.get('semantic_observations', []))
        runtime = run.get('runtime_metadata') or {}
        capture_id = str(
            runtime.get('capture_id') or f'ir-capture-{run_index}')
        if run.get('source_census') is not None:
            decoded = decode_ir_source_census(run, capture_id=capture_id)
            events.extend(decoded['observations'])
            # A census is a distinct protocol, never a legacy timer snapshot.
            continue
        supplied_clock = runtime.get('observation_clock')
        clock = supplied_clock or {
            'domain': 'unidentified.device_counter',
            'scope': 'instance_local',
            'alignment': 'unverified',
            'tick_ns': None,
        }
        occurrences = {}
        for record_index, record in enumerate(
            (run.get('decoded') or {}).get('records') or []):
            kind = record.get('record_kind')
            if kind not in ('TIMELINE', 'DYNAMIC_TIMELINE'):
                continue
            dynamic = kind == 'DYNAMIC_TIMELINE'
            key = (record.get('logical_instance_id'), record.get('actor_id'),
                   record.get('op_id'))
            occurrence = occurrences.get(key, 0) if dynamic else None
            if dynamic:
                occurrences[key] = occurrence + 1
            event = {
                'id':
                f'{capture_id}:{"event" if dynamic else "snapshot"}:{record_index}',
                'capture_id':
                capture_id,
                'invocation_id':
                runtime.get('profiler_invocation_id'),
                'association_status':
                ('verified' if runtime.get('profiler_invocation_id')
                 and runtime.get('profiler_association_evidence') else
                 'unassociated'),
                'association_evidence':
                runtime.get('profiler_association_evidence'),
                'source':
                'flagtree_ir_dynamic' if dynamic else 'flagtree_ir_snapshot',
                'semantic':
                'source_control_interval',
                'storage':
                'selected_dynamic_append'
                if dynamic else 'static_site_snapshot',
                'program':
                record.get('logical_instance_id'),
                'site':
                record.get('op_id'),
                'actor':
                record.get('actor_id') if dynamic else None,
                'occurrence':
                occurrence,
                'sequence':
                record.get('sequence') if dynamic else None,
                'attempted_ordinal':
                record.get('attempted_ordinal') if dynamic else None,
                'start_tick':
                record.get('start_cycle'),
                'end_tick':
                record.get('end_cycle'),
                'clock':
                clock,
                'original_record':
                record,
                'limits': ([
                    'Occurrence counts retained events per site; sampling or truncation may omit executions.'
                ] if dynamic else [
                    'Repeated execution of a static site may overwrite this slot.'
                ]) + [
                    'Source control is not engine occupancy or operation completion.'
                ],
            }
            events.append(observation(event))
    return events
