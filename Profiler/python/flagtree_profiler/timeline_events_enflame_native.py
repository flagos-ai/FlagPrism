"""Decode real late GCU execution records; no device, SDK or unit inference.

The protocol records local observer brackets and the actual queue/buffer words.
It does not report native engine busy or grant a shared counter epoch.
"""
from collections import defaultdict
import hashlib
import json
import struct

from .timeline_events import (stable_id, validate_raw_batch, _integer,
                              canonical_observation_semantic)

SEMANTICS = {
    1: 'issue_interval',
    2: 'wait_bracket',
    3: 'issue_interval',
    4: 'wait_bracket',
    5: 'observer_region_elapsed'
}


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def reconstruct_low32(low, begin, end):
    """Unique actual timer value inside one same-domain, sub-wrap anchor span."""
    _need(
        all(type(value) is int
            for value in (low, begin, end)) and 0 <= low < 1 << 32
        and 0 <= begin <= end < 1 << 46 and end - begin < 1 << 32,
        'Invalid or ambiguous anchored low32 clock span')
    value = begin + ((low - begin) & 0xffffffff)
    _need(value <= end, 'Low32 endpoint lies outside its real full64 anchors')
    return value


def _member_navigation(row, budget):
    """Retain real member coordinates, without dividing a fused duration."""
    membership = row.get('source_membership')
    if membership is None:
        return [], []
    _need(
        type(membership) is dict
        and type(membership.get('schema_version')) is int
        and membership['schema_version'] == 1,
        'Invalid execution source-membership schema')
    if membership.get('status') != 'original_execution_members_indexed':
        return [], []
    members = membership.get('members')
    _need(
        type(members) is list and len(members) <= 8192,
        'Execution source-member budget exceeded')
    locations, ids, indices = set(), set(), set()
    for member in members:
        budget[0] += 1
        _need(budget[0] <= 100000, 'Execution source-member budget exceeded')
        _need(type(member) is dict, 'Invalid execution source member')
        index = _integer(member.get('operation_index'), 'source member index')
        _need(index not in indices, 'Duplicate execution source member')
        indices.add(index)
        op_id = _integer(member.get('source_op_id'), 'source operation', 0,
                         0x7fffffff)
        _integer(member.get('scope_id'), 'source scope', 0, 0x7fffffff)
        if op_id:
            ids.add(op_id)
        path = member.get('file')
        if path is None:
            continue
        _need(
            type(path) is str and len(path) <= 4096,
            'Invalid execution source filename')
        line = _integer(member.get('line'), 'source line', 0, 0xffffffff)
        column = _integer(member.get('column'), 'source column', 0, 0xffffffff)
        budget[1] += len(path.encode('utf-8')) + 256
        _need(budget[1] <= 4 * 1024 * 1024,
              'Execution source-member text budget exceeded')
        if path not in ('', '-', '<unknown>') and line > 0:
            locations.add('loc(' + json.dumps(path, ensure_ascii=False) + ':' +
                          str(line) + ':' + str(column) + ')')
    return sorted(locations), sorted(ids)


def decode_execution_capture(raw, *, compiler_metadata, identity, association,
                             grid):
    """Return canonical records and raw-bound native arguments for one launch."""
    _need(
        type(raw) is bytes and 0 < len(raw) <= 8 * 1024 * 1024,
        'GCU execution raw input is empty or exceeds its budget')
    _need(
        type(identity) is dict
        and set(identity) == {'capture_id', 'invocation_id', 'binary_id'},
        'Missing actual capture identity')
    namespace = tuple(identity[key]
                      for key in ('capture_id', 'invocation_id', 'binary_id'))
    _need(all(type(value) is str and value for value in namespace),
          'Invalid capture identity')
    _need(
        type(association) is dict and association.get('evidence')
        in ('same_launch_metadata_object',
            'direct_owned_compiled_kernel_launch')
        and association.get('binary_id') == identity['binary_id'],
        'Native execution records lack their actual launch association')
    _need(
        type(grid) in (tuple, list) and len(grid) == 3,
        'Missing actual launch grid')
    total = 1
    for dim in grid:
        total *= _integer(dim, 'grid dimension', 1, 0x7fffffff)
    _need(total <= 0x7fffffff, 'GCU grid exceeds signed index range')
    layout = compiler_metadata.get('debug_record_layout')
    anchored = layout == 'gcu_execution_phase_v5'
    compact = anchored or layout == 'gcu_execution_phase_v4'
    header_size = 64 if anchored else 32
    record_size = 48 if compact else 128
    _need(
        layout in ('gcu_execution_timeline_v3', 'gcu_execution_phase_v4',
                   'gcu_execution_phase_v5'),
        'Not the late GCU execution record ABI')
    manifest = compiler_metadata.get('debug_execution_manifest')
    _need(
        type(manifest) is dict and type(manifest.get('schema_version')) is int
        and manifest['schema_version'] == 1
        and manifest.get('record_layout') == layout,
        'Missing actual late execution manifest')
    common_plan = manifest.get("observation_plan")
    if common_plan is not None:
        _need(type(common_plan) is dict, "Invalid common observation plan")
        stored = dict(common_plan)
        checksum = stored.pop("plan_sha256", None)
        _need(
            checksum == hashlib.sha256(
                json.dumps(stored,
                           sort_keys=True,
                           separators=(",", ":"),
                           allow_nan=False).encode()).hexdigest(),
            "Common observation plan checksum mismatch")
        fields = common_plan.get("record_contract",
                                 {}).get("requested_fields", [])
        _need(compact == ("available_payload" not in fields),
              "Recorder codec contradicts common requested fields")
    if compact and common_plan is None:
        _need(
            manifest.get('detail_level') == 1,
            'Compact phase ABI is restricted to overview')
    argument_version = manifest.get('buffer_arguments_version', 1)
    _need(
        type(argument_version) is int and argument_version in (1, 2),
        'Unknown native buffer argument version')
    address_encoding = manifest.get('buffer_address_encoding',
                                    'legacy_index_width_unverified')
    _need(
        address_encoding
        in ('gcu_ptr2int_i64_v1', 'legacy_index_width_unverified',
            'static_phase_membership_only'),
        'Unknown native buffer address encoding')
    capacity = _integer(manifest.get('capacity'), 'execution capacity', 1,
                        16384)
    stride = header_size + capacity * record_size
    _need(
        manifest.get('record_size') == record_size
        and manifest.get('slot_bytes') == stride
        and compiler_metadata.get('debug_record_size') == record_size
        and compiler_metadata.get('debug_dynamic_slot_bytes') == stride,
        'Compiler and execution storage disagree')
    programs = [0] if total == 1 else [0, total - 1]
    _need(
        len(raw) == stride * len(programs),
        'Wrong execution capture byte size')
    descriptions = manifest.get('sites')
    _need(
        type(descriptions) is list and 0 < len(descriptions) <= 512,
        'Invalid execution site table')
    descriptions_by_id, sites, sources, site_ids = {}, [], [], {}
    source_budget = [0, 0]
    for row in descriptions:
        _need(type(row) is dict, 'Invalid execution descriptor')
        site = _integer(row.get('id'), 'execution site', 1, 0xffffffff)
        kind = _integer(row.get('kind'), 'execution kind', 1, 5)
        _need(
            site not in descriptions_by_id
            and type(row.get('operation')) is str and row['operation']
            and type(row.get('location')) is str,
            'Aliased or incomplete execution site')
        descriptions_by_id[site] = row
        sid = stable_id((identity['binary_id'], ), 'site', str(site))
        source = stable_id((identity['binary_id'], ), 'source', str(site),
                           row['location'])
        site_ids[site] = sid
        sources.append(
            dict(id=source,
                 source_sha256=None,
                 relation='compiler_origin_navigation',
                 location=row['location'],
                 provenance='actual_SDK_execution_IR_location'))
        source_refs = [source]
        member_locations, member_ids = _member_navigation(row, source_budget)
        for location in member_locations:
            member_source = stable_id((identity['binary_id'], ), 'source',
                                      str(site), 'original-member', location)
            sources.append(
                dict(id=member_source,
                     source_sha256=None,
                     relation='compiler_origin_navigation',
                     location=location,
                     provenance='actual_original_execution_IR_member'))
            source_refs.append(member_source)
        attributes = {
            'enflame.native_primitive':
            row['operation'],
            'enflame.execution_kind':
            kind,
            'enflame.source_cost_verified':
            False,
            'enflame.engine_busy_verified':
            False,
            'enflame.detail_level':
            compiler_metadata.get('flagprism_detail_level',
                                  manifest.get('detail_level', 2)),
            'enflame.phase_class':
            row.get('phase_class', 0),
            'enflame.site_role':
            row.get('site_role', 'legacy_execution_site'),
            'enflame.context_role':
            row.get('context_role', ''),
            'enflame.static_context_parent_backend_site_ids':
            row.get('context_parent_site_ids', []),
            'enflame.context_semantics':
            'elapsed_container_members_not_individual_execution_or_exclusive_cost',
            'enflame.legacy_site_id':
            row.get('legacy_site_id', site),
            'enflame.phase_coverage':
            'elapsed_container_members'
            if row.get('phase_class') else 'individual_primitive'
        }
        common_event = row.get('common_event')
        if common_plan is not None:
            _need(
                type(common_event) is dict
                and common_event in common_plan.get('events', [])
                and common_event.get('event_id') == site,
                'Native descriptor loses common event binding')
            attributes['flagprism.common_event'] = common_event
            attributes['flagprism.plan_sha256'] = common_plan['plan_sha256']
        if member_locations:
            attributes['enflame.source_member_op_ids'] = member_ids
        sites.append(
            dict(id=sid,
                 name=row.get('phase_name') or row['operation'],
                 semantic=(canonical_observation_semantic(
                     row['common_event']['semantics'])
                           if common_plan is not None else SEMANTICS[kind]),
                 backend_site_id=str(site),
                 source_ids=source_refs,
                 attributes=attributes))
    if common_plan is None and manifest.get('detail_level', 2) == 1:
        static = manifest.get('static_execution_sites')
        _need(
            type(static) is list and 0 < len(static) <= 512,
            'Overview lacks the complete selected primitive inventory')
        members = defaultdict(list)
        seen = set()
        for primitive in static:
            _need(type(primitive) is dict, 'Invalid static execution member')
            primitive_id = _integer(primitive.get('id'),
                                    'static execution site', 1, 0xffffffff)
            parent = primitive.get('dynamic_site_id')
            _need(
                primitive_id not in seen and parent in descriptions_by_id
                and primitive.get('coverage') == 'summarized_in_phase',
                'Overview has an unbound or uncovered execution member')
            seen.add(primitive_id)
            members[parent].append(primitive_id)
        for site in sites:
            parent = int(site['backend_site_id'])
            _need(
                members[parent]
                and descriptions_by_id[parent].get('phase_class')
                in (1, 2, 3, 4, 5, 6, 7, 8),
                'Overview phase has no original execution members')
            site['attributes']['enflame.phase_member_site_ids'] = members[
                parent]
    if manifest.get('include_phase_context'):
        inventory = manifest.get('operation_inventory')
        _need(
            manifest.get('operation_inventory_status')
            == 'complete_original_function_index' and type(inventory) is list
            and 0 < len(inventory) <= 20000,
            'Context capture lacks its complete original operation inventory')
        seen_indices = set()
        for operation in inventory:
            _need(
                type(operation) is dict
                and type(operation.get('operation_index')) is int
                and operation['operation_index'] not in seen_indices
                and type(operation.get('observed_by')) is list
                and all(site in descriptions_by_id
                        for site in operation['observed_by']),
                'Invalid original operation inventory or phase membership')
            seen_indices.add(operation['operation_index'])
        if common_plan is None and manifest.get('detail_level') == 1:
            _need(
                manifest.get('unobserved_main_execution_candidates') == 0,
                'Overview leaves an actual main execution candidate unobserved'
            )
    show_extent = (anchored and common_plan is not None and common_plan.get(
        'record_contract', {}).get('enclosing_observer_extent')
                   == 'actual_counter_anchors')
    extent_site = stable_id((identity['binary_id'], ), 'site', '0')
    if show_extent:
        sites.append(
            dict(id=extent_site,
                 name='Observed program extent',
                 semantic='observer_region_elapsed',
                 backend_site_id='0',
                 source_ids=[],
                 attributes={
                     'enflame.is_observer_extent': True,
                     'enflame.extent_scope':
                     'selected_work_item_before_result_publication',
                     'enflame.source_cost_verified': False,
                     'enflame.engine_busy_verified': False
                 }))
    observers, records, events, commands, mapping = [], [], [], [], {}
    for slot, program in enumerate(programs):
        base = slot * stride
        written, actual_capacity, dropped, flags, record_size, payload, attempted, actual_program = struct.unpack_from(
            '<8I', raw, base)
        _need(
            actual_capacity == capacity
            and record_size == (48 if compact else 128) and payload == stride
            and actual_program == program and flags & ~0x30 == 0
            and flags & 0x20 and written == min(attempted, capacity)
            and dropped == attempted - written
            and bool(flags & 0x10) == (attempted == 0x7fffffff),
            'Incomplete or inconsistent execution publication')
        _need(
            not any(
                raw[base + header_size + written * record_size:base + stride]),
            'Unused execution capacity contains nonzero private bytes')
        complete = not dropped and not flags & 0x10
        coords = [
            program % grid[0], (program // grid[0]) % grid[1],
            program // (grid[0] * grid[1])
        ]
        observer_id = stable_id(namespace, 'observer', 'enflame.work_item',
                                '0', coords)
        observer = dict(
            id=observer_id,
            kind='enflame.work_item',
            local_id='0',
            program_coordinates=coords,
            physical_identity=None,
            clock_domain_id=stable_id(namespace, 'unverified-observer-domain',
                                      program, 0),
            epoch_id=stable_id(namespace, 'capture-epoch-unverified', program,
                               0),
            timer_bits=46,
            record_order='paired_endpoints',
            attempted_records=2 * attempted,
            committed_records=2 * written,
            retained_records=2 * written,
            dropped_records=2 * dropped,
            filtered_records=0,
            overwritten_records=0,
            saturated=bool(flags & 0x10),
            complete=bool(complete),
            attributes={
                'enflame.native_association': association,
                'enflame.physical_slot': slot,
                'enflame.raw_slot_base': base,
                'enflame.physical_pair_bytes': record_size,
                'enflame.physical_pairs_retained': written,
                'enflame.endpoint_count_basis':
                'two_real_field_references_per_committed_pair',
                'enflame.publication': manifest['publication']
            })
        physical_ids, physical_offsets = set(), []
        if anchored:
            a_low, a_high, z_low, z_high, a_identity, z_identity, seal_low, seal_high = struct.unpack_from(
                '<8I', raw, base + 32)
            anchor_begin, anchor_end = a_low | a_high << 32, z_low | z_high << 32
            _need((seal_low, seal_high) == (0x55543033, 0x46504743)
                  and a_identity == z_identity,
                  'Anchored segment changed physical clock or seal')
            reconstruct_low32(anchor_begin & 0xffffffff, anchor_begin,
                              anchor_end)
            physical_ids.add(a_identity)
            physical_offsets.extend((base + 48, base + 52))
            observer['attributes']['enflame.clock_reconstruction'] = dict(
                kind='low32_anchored_v1',
                begin_tick=anchor_begin,
                end_tick=anchor_end,
                begin_offset=base + 32,
                end_offset=base + 40,
                begin_identity_offset=base + 48,
                end_identity_offset=base + 52,
                endpoint_raw_bits=32,
                reconstructed_timer_bits=46)
        occurrences = defaultdict(int)
        for sequence in range(written):
            offset = base + header_size + sequence * record_size
            words = struct.unpack_from('<12I' if compact else '<32I', raw,
                                       offset)
            site, kind = words[1], words[3]
            _need(
                words[0] == 0x46504733 and words[2] == sequence
                and site in descriptions_by_id
                and kind == descriptions_by_id[site]['kind'],
                'Uncommitted, aliased or invalid execution record')
            if compact:
                _need(kind == 5 and words[10:] == (0x55543033, 0x46504743),
                      'Invalid compact phase record seal or kind')
                begin_identity, end_identity = words[8:10]
                identity_indices = (8, 9)
            else:
                _need(
                    words[24] == 0 and words[25] == program and words[26] == 3
                    and words[30:] == (0x55543033, 0x46504743) and all(
                        words[i] == 0
                        for i in ((23, 27, 28,
                                   29) if argument_version == 1 else (27, ))),
                    'Uncommitted, aliased or invalid execution record')
                begin_identity, end_identity = words[18:20]
                _need(words[8] == end_identity,
                      'Invalid duplicate physical identity')
                identity_indices = (8, 18, 19)
            if anchored:
                _need(
                    words[5] == words[7] == 0
                    and begin_identity == end_identity == a_identity,
                    'Low32 record has foreign high words or changed anchor clock identity'
                )
                begin = reconstruct_low32(words[4], anchor_begin, anchor_end)
                end = reconstruct_low32(words[6], anchor_begin, anchor_end)
            else:
                begin = words[4] | words[5] << 32
                end = words[6] | words[7] << 32
            _need(
                0 <= begin <= end < 1 << 46 and begin_identity == end_identity,
                'Execution pair changed physical clock or regressed/wrapped')
            physical_ids.add(end_identity)
            physical_offsets.extend(offset + index * 4
                                    for index in identity_indices)
            refs = []
            for phase_index, (phase, tick, field) in enumerate(
                (('entry', begin, 16), ('exit', end, 24))):
                serial = 2 * sequence + phase_index
                rid = stable_id(namespace, 'record', observer_id, serial)
                records.append(
                    dict(id=rid,
                         observer_id=observer_id,
                         site_id=site_ids[site],
                         phase=phase,
                         tick=tick,
                         sequence=serial,
                         offset=offset + field,
                         length=4 if anchored else 8))
                mapping[str(program) + '.' + str(sequence) + '.' + phase] = rid
                refs.append(rid)
            event = dict(
                id=stable_id(namespace, 'event', *refs),
                observer_id=observer_id,
                site_id=site_ids[site],
                semantic=(canonical_observation_semantic(
                    descriptions_by_id[site]['common_event']['semantics'])
                          if common_plan is not None else SEMANTICS[kind]),
                kind='interval',
                start_tick=begin,
                end_tick=end,
                occurrence=occurrences[site],
                occurrence_basis='complete_pair_order'
                if complete else 'retained_pair_order',
                iteration_id=None,
                record_ids=refs,
                missing_reason=None,
                coverage='complete_selected_pair_stream'
                if complete else 'retained_pair_prefix')
            occurrences[site] += 1
            events.append(event)
            if compact or descriptions_by_id[site].get(
                    'site_role') == 'added_phase_context' or (
                        common_plan is not None
                        and not descriptions_by_id[site]['common_event']
                        ['payload_fields']):
                commands.append(
                    dict(event_id=event['id'],
                         observer_id=observer_id,
                         sequence=sequence,
                         site_id=site_ids[site],
                         kind=5,
                         raw_offset=offset,
                         raw_length=record_size,
                         address_encoding='static_phase_membership_only',
                         queue=None,
                         destination=None,
                         source=None,
                         secondary_source=None,
                         accumulator=None))
                continue
            payload_names = ({
                field["name"]
                for field in descriptions_by_id[site]["common_event"]
                ["payload_fields"]
            } if common_plan is not None else None)
            commands.append(
                dict(event_id=event['id'],
                     observer_id=observer_id,
                     sequence=sequence,
                     site_id=site_ids[site],
                     kind=kind,
                     raw_offset=offset,
                     raw_length=record_size,
                     address_encoding=address_encoding,
                     queue=dict(base=words[10] | words[11] << 32,
                                index=words[9]) if kind in (1, 2) and
                     (payload_names is None
                      or {'queue_address', 'queue_index'} <= payload_names)
                     else None,
                     destination=dict(address=words[12] | words[13] << 32,
                                      space=words[20]) if payload_names is None
                     or "destination_address" in payload_names else None,
                     source=dict(address=words[14] | words[15] << 32,
                                 space=words[21]) if payload_names is None
                     or "source_address" in payload_names else None,
                     secondary_source=dict(address=words[16] | words[17] << 32,
                                           space=words[22])
                     if payload_names is None
                     or "secondary_source_address" in payload_names else None,
                     accumulator=dict(address=words[28] | words[29] << 32,
                                      space=words[23])
                     if argument_version == 2 and
                     (payload_names is None
                      or "third_source_address" in payload_names) else None))
        if show_extent:
            refs = []
            for phase_index, (phase, tick, offset) in enumerate(
                (('entry', anchor_begin, base + 32), ('exit', anchor_end,
                                                      base + 40))):
                serial = 2 * written + phase_index
                rid = stable_id(namespace, 'record', observer_id, serial)
                records.append(
                    dict(id=rid,
                         observer_id=observer_id,
                         site_id=extent_site,
                         phase=phase,
                         tick=tick,
                         sequence=serial,
                         offset=offset,
                         length=8))
                mapping[str(program) + '.scope.' + phase] = rid
                refs.append(rid)
            events.append(
                dict(id=stable_id(namespace, 'event', *refs),
                     observer_id=observer_id,
                     site_id=extent_site,
                     semantic='observer_region_elapsed',
                     kind='interval',
                     start_tick=anchor_begin,
                     end_tick=anchor_end,
                     occurrence=0,
                     occurrence_basis='complete_pair_order'
                     if complete else 'retained_pair_order',
                     iteration_id=None,
                     record_ids=refs,
                     missing_reason=None,
                     coverage='actual_enclosing_counter_anchors'))
            for field in ('attempted_records', 'committed_records',
                          'retained_records'):
                observer[field] += 2
            observer['attributes'][
                'enflame.endpoint_count_basis'] = 'native_pair_fields_plus_two_real_segment_anchor_fields'
        _need(
            len(physical_ids) <= 1,
            'Execution observer changed physical clock identity')
        if physical_ids:
            observer['physical_identity'] = {
                'enflame.kind': 'dtu.full_sipinfo.v1',
                'enflame.full_sipinfo': next(iter(physical_ids)),
                'enflame.evidence': 'actual_execution_record_identity_words',
                'enflame.identity_word_offsets': physical_offsets
            }
        observers.append(observer)
    evidence = defaultdict(int)
    for event in events:
        evidence[event['site_id']] += 1
    complete_stream = all(row['complete'] for row in observers)
    for site in sites:
        attributes = site['attributes']
        attributes['enflame.observed_occurrences'] = evidence[site['id']]
        attributes[
            'enflame.aggregation_scope'] = 'work_item_0_first_last_program_all_retained_occurrences'
        attributes['enflame.dynamic_evidence'] = (
            'observed_endpoints' if evidence[site['id']] else
            'no_observation_in_complete_selected_stream'
            if complete_stream else 'unobserved_in_incomplete_capture')
    batch = validate_raw_batch(
        dict(
            schema_version=2,
            identity=identity,
            raw_artifact=dict(sha256=hashlib.sha256(raw).hexdigest(),
                              bytes=len(raw)),
            clock_status='unverified',
            boundary_status='unverified',
            sources=sources,
            sites=sites,
            observers=observers,
            records=records,
            events=events,
            complete=all(row['complete'] for row in observers),
            backend_record_map={
                ('enflame.execution.v5' if anchored else 'enflame.execution.v4' if compact else 'enflame.execution.v3'):
                mapping
            },
            notes=[
                'Native brackets are observer elapsed, not engine busy or source-operation costs.',
                ('Phase members describe static execution context; dynamic addresses and tag generations were not measured.'
                 if compact else
                 'Queue and buffer words describe actual runtime arguments; this raw decoder grants no dependency/clock qualification.'
                 ),
                ('Full timer ticks are uniquely reconstructed from raw low32 endpoint words and actual same-SIP enclosing full64 anchors.'
                 if anchored else
                 'Record append order follows completed pairs; enclosing context start ticks may precede previously appended child records. No linear dependency is inferred from this order.'
                 )
            ]))
    return dict(canonical=batch, commands=commands)
