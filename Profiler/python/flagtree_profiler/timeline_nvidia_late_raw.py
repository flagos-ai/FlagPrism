"""Decode bounded late-recorder bytes without assuming collective execution.

This raw layer accepts arrived-empty and divergent observer streams. It grants
no shared-memory dependency, machine-boundary, clock-unit or epoch proof.
Dependency analysis is a separate consumer with its own eligibility checks.
"""
import hashlib
import struct


class LateRawError(ValueError):
    pass


def _int(value, label, low, high):
    if type(value) is not int or not low <= value <= high:
        raise LateRawError('Invalid ' + label)
    return value


def late_record_capacity_limit(manifest):
    """The shared MetaX/HCU global ring supports a larger explicit extent."""
    return 32768 if manifest.get('recorder_backend') in ('metax',
                                                         'hcu') else 4096


def late_raw_byte_budget(manifest):
    """Bound explicit record geometry; keep automatic admission at 8 MiB."""
    if manifest.get('capacity_policy') != 'explicit-record-count':
        return 8 * 1024 * 1024
    actors = _int(manifest.get('actors'), 'actor count', 1, 1024)
    capacity = _int(manifest.get('capacity_per_program'), 'capacity', 1,
                    late_record_capacity_limit(manifest))
    physical = 2 * actors * (6 + 4 * capacity) * 8
    return min(8 * 1024 *
               1024, physical) if manifest.get('recorder_backend') in (
                   'metax', 'hcu') else physical


def compact_core_record_layout(manifest):
    """Admit only the explicit payload-free, contiguous MetaX core codec."""
    plan = manifest.get('event_plan')
    if not isinstance(plan, dict) or not isinstance(
            plan.get('record_contract'), dict):
        return False
    fields = plan['record_contract'].get('requested_fields')
    events = plan.get('events')
    return (manifest.get('record_layout_version', 1) == 2
            and manifest.get('recorder_backend') in ('metax', 'amd') and
            manifest.get('record_encoding') == 'metax-core16-delta32-escape-v1'
            and manifest.get('header_identity_version') == 1
            and manifest.get('header_encoding') == 'linear-program-v1'
            and manifest.get('actors') == 1 and type(fields) is list
            and 'available_payload' not in fields and type(events) is list
            and bool(events) and all(
                isinstance(e, dict) and e.get('payload_fields') == []
                for e in events))


def decode_late_raw(manifest, raw, *, slots, grid=None):
    """Decode exact header/record spans in program/logical-word/actor order.

    ``slots`` is the binary-bound allocator's physical-slot/logical-program map,
    never inferred from potentially corrupt records. ``raw`` excludes separately
    retained allocator guards; their integrity is checked by the runtime owner.
    """
    if not isinstance(manifest, dict) or manifest.get('schema_version') != 1:
        raise LateRawError('Unknown late manifest schema')
    if (manifest.get('word_layout') != 'program/logical_word/actor'
            or manifest.get('profile_argument_abi') != 1):
        raise LateRawError('Unknown late recording layout/argument ABI')
    header_version = manifest.get('header_identity_version', 1)
    compact_core = compact_core_record_layout(manifest)
    if type(manifest.get(
            'record_layout_version', 1)) is not int or manifest.get(
                'record_layout_version', 1) not in (1, 2) or (manifest.get(
                    'record_layout_version', 1) == 2 and not compact_core):
        raise LateRawError('Unknown or unsupported late record codec')
    if type(header_version) is not int or header_version not in (1, 2, 3):
        raise LateRawError('Unknown late header identity version')
    coordinate_header = (manifest.get('recorder_backend') == 'metax'
                         and manifest.get('detail_level') == 1
                         and manifest.get('header_identity_version') == 2
                         and manifest.get('header_encoding')
                         == 'metax-program-coordinates-v2'
                         and manifest.get('program_identity_encoding')
                         == 'coordinates-x32-y32-z32')
    shared_coordinate_header = (manifest.get('recorder_backend') == 'metax'
                                and header_version == 3
                                and manifest.get('header_encoding')
                                == 'metax-program-coordinates-shared32-v3'
                                and manifest.get('program_identity_encoding')
                                == 'coordinates-x32-y32-z32' and type(
                                    manifest.get('shared_pointer_bits')) is int
                                and manifest['shared_pointer_bits'] == 32
                                and manifest.get('shared_base_status')
                                in ('recorded', 'not_requested'))
    coordinate_header = coordinate_header or shared_coordinate_header
    if coordinate_header:
        if type(grid) not in (list, tuple) or len(grid) != 3:
            raise LateRawError(
                'Coordinate header requires the actual launch grid')
        for dimension in grid:
            _int(dimension, 'grid dimension', 1, 0xffffffff)
    if header_version in (2, 3) and not coordinate_header:
        raise LateRawError('Unsupported coordinate header contract')
    actors = _int(manifest.get('actors'), 'actor count', 1, 1024)
    capacity = _int(manifest.get('capacity_per_program'), 'capacity', 1,
                    late_record_capacity_limit(manifest))
    if manifest.get('header_words') != 6:
        raise LateRawError('Unknown late record header')
    stride = actors * (6 + 4 * capacity)
    if manifest.get('segment_words') != stride:
        raise LateRawError('Manifest stride differs from record layout')
    if type(raw) is not bytes or len(raw) > late_raw_byte_budget(manifest):
        raise LateRawError('Raw bytes exceed bounded capture budget')
    if type(slots) not in (tuple, list) or len(slots) > 2:
        raise LateRawError('Expected compact first/last slot mapping')
    normalized = []
    for index, pair in enumerate(slots):
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise LateRawError('Malformed binary-bound program slot')
        physical = _int(pair[0], 'physical slot', 0, 1)
        program = _int(pair[1], 'logical program', 0, 0xffffffff)
        if coordinate_header and program >= grid[0] * grid[1] * grid[2]:
            raise LateRawError(
                'Program identity exceeds the actual launch grid')
        if physical != index:
            raise LateRawError('Physical slots must be contiguous')
        normalized.append((physical, program))
    if len(set(p for _, p in normalized)) != len(normalized):
        raise LateRawError('Logical program identity reused')
    if normalized and (normalized[0][1] != 0 or
                       (len(normalized) == 2 and normalized[1][1] <= 0)):
        raise LateRawError('Compact runtime first/last identity differs')
    if len(raw) != stride * len(normalized) * 8:
        raise LateRawError('Raw byte length differs from admitted slots')
    inventory = manifest.get('sites')
    if type(inventory) is not list or not 1 <= len(inventory) <= 4096:
        raise LateRawError('Missing bounded site inventory')
    sites = {}
    for site in inventory:
        if type(site) is not dict:
            raise LateRawError('Malformed site inventory')
        key = _int(site.get('site_id'), 'site ID', 1, 4096)
        if key in sites or not isinstance(site.get('kind'), str):
            raise LateRawError('Duplicate or malformed site')
        semantics = site.get('record_semantics')
        if semantics not in ('observer_issue_bracket',
                             'observer_checkpoint_after'):
            raise LateRawError('Unknown site record semantics')
        if 'issue_predicate_in_payload' in site and (
                site['issue_predicate_in_payload'] is not True or compact_core
                or manifest.get('recorder_backend') not in (None, 'nvidia')
                or site['kind'] not in ('tma_copy_issue_bracket',
                                        'mbarrier_signal_issue_bracket')):
            raise LateRawError('Invalid native issue predicate encoding')
        sites[key] = site
    words = struct.unpack('<' + str(len(raw) // 8) + 'Q', raw)
    programs, complete = [], True
    for physical, program in normalized:
        observers = []
        for actor in range(actors):

            def word(row):
                return physical * stride + row * actors + actor

            header = [words[word(i)] for i in range(6)]
            count, overflow, magic, observed_program, shared_base, observed_actor = header
            if not magic:
                if any(words[word(row)] for row in range(6 + 4 * capacity)):
                    raise LateRawError(
                        'Unpublished observer contains records/header residue')
                observers.append(
                    dict(actor=actor,
                         arrived=False,
                         complete=False,
                         overflow=False,
                         events=[]))
                complete = False
                continue
            program_matches = observed_program == program
            if coordinate_header:
                expected = [
                    program % grid[0], (program // grid[0]) % grid[1],
                    program // (grid[0] * grid[1])
                ]
                z = shared_base & 0xffffffff if shared_coordinate_header else shared_base
                program_matches = [
                    observed_program & 0xffffffff, observed_program >> 32, z
                ] == expected
                shared_base = shared_base >> 32 if shared_coordinate_header else None  # legacy v2 omits the base; v3 preserves its full AS3 width
            if (magic != (0x46504c37 if compact_core else
                          0x46504c36 if shared_coordinate_header else
                          0x46504c35 if coordinate_header else 0x46504c34)
                    or count > capacity or overflow not in (0, 1)
                    or not program_matches or observed_actor != actor
                    or (shared_coordinate_header
                        and manifest['shared_base_status'] == 'not_requested'
                        and shared_base != 0)):
                raise LateRawError(
                    'Observer identity/header differs from admitted layout')
            events, prior = [], None
            for occurrence in range(count):
                row = 6 + 4 * occurrence
                site_id, begin, end, payload = [
                    words[word(row + i)] for i in range(4)
                ]
                delta = None
                if compact_core:
                    begin, tag, extension, padding = site_id, begin, end, payload
                    delta, site_id, flags = tag & 0xffffffff, (
                        tag >> 32) & 0xffff, tag >> 48
                    if flags not in (0, 1) or padding or (flags and delta) or (
                            not flags and extension):
                        raise LateRawError(
                            'Malformed compact core/escape record')
                    end = extension if flags else begin + delta
                    if end > 0xffffffffffffffff:
                        raise LateRawError(
                            'Compact core addition overflows full counter')
                    payload = 0
                site = sites.get(site_id)
                if site is None or not 0 < begin <= end or (prior is not None
                                                            and begin < prior):
                    raise LateRawError(
                        'Invalid site or nonmonotonic observer ticks')
                if site['record_semantics'] == 'observer_checkpoint_after' and begin != end:
                    raise LateRawError(
                        'Checkpoint contains fabricated duration')
                if site.get('issue_predicate_in_payload') and payload not in (
                        0, 1):
                    raise LateRawError('Native issue predicate is not boolean')
                event = dict(site_id=site_id,
                             occurrence=occurrence,
                             kind=site['kind'],
                             begin_tick=begin,
                             end_tick=end,
                             payload=payload,
                             raw_begin_offset_bytes=word(row + 1) * 8,
                             raw_end_offset_bytes=word(row + 2) * 8,
                             raw_tag_offset_bytes=word(row) * 8,
                             raw_payload_offset_bytes=word(row + 3) * 8)
                if site.get('issue_predicate_in_payload'):
                    event['issued'] = bool(payload)
                if compact_core:
                    event.update(raw_begin_offset_bytes=word(row) * 8,
                                 raw_end_offset_bytes=word(row + 2) *
                                 8 if flags else word(row + 1) * 8,
                                 raw_end_length_bytes=8 if flags else 4,
                                 raw_tag_offset_bytes=word(row + 1) * 8 + 4,
                                 raw_payload_offset_bytes=None,
                                 end_reconstruction=None
                                 if flags else 'add_u32_to_record_tick_v1',
                                 escaped=bool(flags))
                events.append(event)
                prior = end
            if any(words[word(i)]
                   for i in range(6 + 4 * count, 6 + 4 * capacity)):
                raise LateRawError(
                    'Unpublished trailing record words are nonzero')
            observers.append(
                dict(actor=actor,
                     arrived=True,
                     complete=not bool(overflow),
                     overflow=bool(overflow),
                     shared_base=shared_base,
                     header_offset_bytes=word(0) * 8,
                     events=events))
            complete = complete and not bool(overflow)
        programs.append(
            dict(physical_slot=physical,
                 program_id=program,
                 observers=observers))
    return dict(schema_version=1,
                raw_sha256=hashlib.sha256(raw).hexdigest(),
                raw_bytes=len(raw),
                complete=complete,
                programs=programs,
                clock_comparison_qualified=False,
                source_cost_qualified=False,
                hardware_busy_qualified=False)
