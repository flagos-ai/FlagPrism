"""A bounded thread view of complete native late raw, using the common schema.

The entire declared capture is validated before choosing displayed actors.
Other thread views are limited to actors actually present in raw. A complete
collective footprint requires complete CTA participation and native-site coverage.
This projection does not certify source cost, clock alignment or hardware busy time.
"""
from collections import defaultdict
from pathlib import Path

from .timeline_events import stable_id, validate_raw_batch
from .timeline_nvidia_late_raw import decode_late_raw


def canonicalize_late_capture(raw, *, owner, metadata, actor_indices=None):
    identity = {
        key: owner.get(key)
        for key in ('capture_id', 'invocation_id', 'binary_id')
    }
    if any(type(value) is not str or not value for value in identity.values()):
        raise ValueError('Actual late capture identity is required')
    namespace = tuple(identity[key]
                      for key in ('capture_id', 'invocation_id', 'binary_id'))
    plan, layout = owner.get('plan'), owner.get('layout')
    if (not isinstance(plan, dict) or not isinstance(layout, dict)
            or plan.get('binary_id') != identity['binary_id']
            or metadata.get('binary_id') != identity['binary_id']
            or layout.get('storage_version') != 'nvidia-late-1'
            or layout.get('raw_bytes') != len(raw)):
        raise ValueError('Late view binary/layout binding differs')
    compiled = metadata.get('compiler_metadata') or {}
    original_plan = compiled.get('flagprism_late_manifest')
    if (not isinstance(original_plan, dict) or {
            key: value
            for key, value in plan.items() if key != 'binary_id'
    } != original_plan or metadata.get('automatic_plan') != plan):
        raise ValueError(
            'Late owner plan differs from the actual compiled manifest')
    if (owner.get('submission_outcome') != 'returned'
            or owner.get('readback_integrity', {}).get('status') != 'passed'):
        raise ValueError(
            'Late canonical view requires returned submission and validated readback'
        )
    common = plan.get('event_plan')
    inventory = plan.get('observation_inventory')
    inventory_sites = {}
    if (common is None) != (inventory is None):
        raise ValueError(
            'Common event plan and native inventory must be paired')
    if common is not None:
        from flagtree.debugger.observation_plan import validate_event_plan
        validate_event_plan(inventory, common)
        inventory_sites = {row['id']: row for row in inventory['sites']}
        expected = {event['event_id']: event for event in common['events']}
        if (len(plan['sites']) != len(expected)
                or {site['site_id']
                    for site in plan['sites']} != set(expected) or any(
                        site.get('common_event') != expected[site['site_id']]
                        for site in plan['sites'])):
            raise ValueError(
                'Native recorded sites differ from the public event plan')
    from .timeline_nvidia_late_storage import plan_late_storage
    expected = plan_late_storage(plan,
                                 grid=layout.get('grid'),
                                 scratch_size=layout.get('scratch_size'),
                                 alignment=layout.get('alignment'),
                                 num_ctas=layout.get('num_ctas'))
    if [list(slot) for slot in expected['slots']
        ] != [list(slot) for slot in layout.get('slots', [])]:
        raise ValueError(
            'Late view program slots contradict actual launch geometry')
    decoded = decode_late_raw(plan, raw, slots=layout['slots'])
    from .timeline_nvidia_late_async import derive_late_async, lifecycle_roles
    dependencies = derive_late_async(decoded,
                                     plan,
                                     shared_bytes=compiled.get('shared'))
    dynamic_roles = lifecycle_roles(dependencies)
    actors = plan['actors']
    if actor_indices is None:
        actor_indices = tuple(range(min(4, actors)))
    if (type(actor_indices) not in (tuple, list)
            or not 1 <= len(actor_indices) <= actors or any(
                type(v) is not int or not 0 <= v < actors
                for v in actor_indices)
            or len(set(actor_indices)) != len(actor_indices)):
        raise ValueError(
            'Late canonical view requires distinct recorded thread indices')
    grid = layout.get('grid')
    if type(grid) not in (tuple, list) or len(grid) != 3 or any(
            type(v) is not int or v <= 0 for v in grid):
        raise ValueError('Actual nonempty launch geometry is required')
    artifact_by_path = {
        str(Path(row['path'])): row['sha256']
        for row in metadata.get('timeline_artifacts', [])
    }
    presentation = {
        'global_load_issue_bracket':
        ('Global-memory load', 'Global memory issue'),
        'global_store_issue_bracket':
        ('Global-memory store', 'Global memory issue'),
        'global_atomic_issue_bracket':
        ('Global-memory atomic', 'Global memory issue'),
        'shared_load_native_bracket':
        ('Shared-memory load', 'Shared memory issue'),
        'shared_load_issue_bracket': ('Shared matrix load',
                                      'Shared memory issue'),
        'shared_store_after': ('Shared-memory store observed',
                               'Shared memory checkpoints'),
        'copy_submit_after': ('Async copy submitted', 'Async copy submission'),
        'commit_after': ('Async group committed', 'Async copy submission'),
        'wait_bracket': ('Async wait', 'Async wait'),
        'bulk_wait_bracket': ('Async bulk wait', 'Async wait'),
        'mbarrier_wait_bracket': ('Mbarrier wait', 'Async wait'),
        'cta_wait_bracket': ('CTA barrier', 'CTA synchronization'),
        'tensor_wait_bracket': ('Tensor wait', 'Async wait'),
        'tma_copy_issue_bracket': ('TMA copy submitted',
                                   'Async copy submission'),
        'bulk_commit_issue_bracket': ('Async bulk group committed',
                                      'Async copy submission'),
        'mbarrier_signal_issue_bracket': ('Mbarrier signal or setup',
                                          'CTA synchronization'),
        'async_matrix_issue_bracket': ('Asynchronous matrix issued',
                                       'Matrix issue'),
        'tensor_transfer_issue_bracket': ('Tensor memory or commit issued',
                                          'Tensor issue'),
        'warp_sync_issue_bracket': ('Warp synchronization',
                                    'Warp synchronization'),
        'matrix_issue_bracket': ('Matrix instruction group', 'Matrix issue'),
        'compute_issue_bracket': ('Compute instruction group',
                                  'Compute issue'),
        'cta_barrier_after': ('CTA barrier passed', 'CTA checkpoints'),
        'opaque_native_issue_bracket': ('Opaque native instruction',
                                        'Unclassified native'),
        'control_checkpoint': ('Control-flow checkpoint',
                               'Control checkpoints'),
        'source_phase_issue_bracket': ('Source operation issue phase',
                                       'Source issue phases')
    }

    native_sites = {site['site_id']: site for site in plan['sites']}
    sources, sites, site_by_native = {}, [], {}
    for candidate in plan['sites']:
        native = candidate['site_id']
        site_id = stable_id((identity['binary_id'], ), 'site', str(native))
        kind = candidate['kind']
        if kind == 'cta_barrier_after':
            semantic = ('wait_bracket' if candidate['record_semantics']
                        == 'observer_issue_bracket' else
                        'completion_checkpoint')
        else:
            semantic = 'wait_bracket' if kind.endswith(
                'wait_bracket') else 'issue_interval'
        common_event = candidate.get(
            'common_event') if common is not None else None
        if common_event is not None:
            from .timeline_events import canonical_observation_semantic
            semantic = canonical_observation_semantic(
                common_event['semantics'])
        refs = []
        for member in candidate.get('members', []):
            path = str(Path(member.get('directory') or '') /
                       member['file']) if member.get('file') else None
            digest = artifact_by_path.get(path)
            location = dict(file=member.get('file'),
                            directory=member.get('directory'),
                            line=member.get('line'),
                            column=member.get('column'),
                            native_operation=member.get('native_operation'))
            source_id = stable_id((), 'source', digest, location)
            sources[source_id] = dict(
                id=source_id,
                source_sha256=digest,
                relation='compiler_origin_navigation',
                location=location,
                provenance='actual_late_compiler_member_navigation')
            if source_id not in refs:
                refs.append(source_id)
        label, group = presentation.get(
            candidate['kind'], (candidate['kind'], 'Unclassified native'))
        if candidate['record_semantics'] == 'observer_issue_bracket':
            if kind == 'shared_store_after':
                label, group = 'Shared-memory store', 'Shared memory issue'
            elif kind == 'cta_barrier_after':
                label, group = 'CTA barrier', 'CTA synchronization'
        if common_event is not None:
            label = common_event['role'].replace('_', ' ').capitalize()
            group = 'Shared observation plan'
            if candidate.get('line'):
                label += ' (line ' + str(candidate['line']) + ')'
        site = dict(id=site_id,
                    name=label + ' [site ' + str(native) + ']',
                    semantic=semantic,
                    source_ids=refs,
                    backend_site_id=str(native),
                    attributes={
                        'display.track_group': group,
                        'nvidia.late_kind': candidate['kind'],
                        'nvidia.native_members': candidate.get('members', []),
                        'nvidia.record_semantics':
                        candidate['record_semantics']
                    })
        if common_event is not None:
            site['attributes'].update({
                'flagprism.common_event':
                common_event,
                'flagprism.plan_sha256':
                common['plan_sha256'],
                'flagprism.source_members': [
                    inventory_sites[k].get('source')
                    for k in common_event['members']
                    if inventory_sites[k].get('source')
                ],
                'flagprism.observed_member_ids':
                common_event['members']
            })
        sites.append(site)
        site_by_native[native] = site
    observers, records, events, backend_map = [], [], [], {}
    for program in decoded['programs']:
        logical = program['program_id']
        if logical >= grid[0] * grid[1] * grid[2]:
            raise ValueError('Decoded late program exceeds actual launch')
        coordinates = [
            logical % grid[0], (logical // grid[0]) % grid[1],
            logical // (grid[0] * grid[1])
        ]
        for actor_index in actor_indices:
            actor = program['observers'][actor_index]
            kind, local_id = 'nvidia.recording_thread', str(actor_index)
            observer_id = stable_id(namespace, 'observer', kind, local_id,
                                    coordinates)
            complete = bool(decoded['complete'] and actor['complete'])
            sequence, occurrences = 0, defaultdict(int)
            for row in actor['events']:
                if row.get('issued') is False:
                    continue
                site = site_by_native[row['site_id']]
                instant = native_sites[row['site_id']][
                    'record_semantics'] == 'observer_checkpoint_after'
                points = [
                    ('point', row['end_tick'], row['raw_end_offset_bytes'])
                ] if instant else [('entry', row['begin_tick'],
                                    row['raw_begin_offset_bytes']),
                                   ('exit', row['end_tick'],
                                    row['raw_end_offset_bytes'])]
                refs = []
                for phase, tick, offset in points:
                    record_id = stable_id(namespace, 'record', observer_id,
                                          sequence)
                    records.append(
                        dict(id=record_id,
                             observer_id=observer_id,
                             site_id=site['id'],
                             phase=phase,
                             tick=tick,
                             sequence=sequence,
                             offset=offset,
                             length=8))
                    backend_map[stable_id(namespace, 'late-raw-endpoint',
                                          logical, actor_index,
                                          row['occurrence'],
                                          phase)] = record_id
                    refs.append(record_id)
                    sequence += 1
                occurrence = occurrences[site['id']]
                occurrences[site['id']] += 1
                coverage = {
                    'nvidia.raw_ordinal':
                    row['occurrence'],
                    'nvidia.payload':
                    row['payload'],
                    'nvidia.raw_tag_offset_bytes':
                    row['raw_tag_offset_bytes'],
                    'nvidia.raw_payload_offset_bytes':
                    row['raw_payload_offset_bytes']
                }
                if common is not None and not site['attributes'][
                        'flagprism.common_event']['payload_fields']:
                    coverage.pop('nvidia.payload')
                    coverage['nvidia.payload_status'] = (
                        'unavailable_for_event' if 'available_payload'
                        in common['record_contract']['requested_fields'] else
                        'not_requested')
                if common is not None and site['attributes'][
                        'flagprism.common_event']['payload_fields']:
                    coverage['nvidia.payload_status'] = 'recorded'
                if row.get('issued') is True:
                    coverage.pop('nvidia.payload', None)
                    coverage['nvidia.issue_predicate'] = 'true'
                role = dynamic_roles.get((logical, row['occurrence']))
                if role:
                    coverage['nvidia.dynamic_dependencies'] = role
                events.append(
                    dict(id=stable_id(namespace, 'event', *refs),
                         observer_id=observer_id,
                         site_id=site['id'],
                         semantic=site['semantic'],
                         kind='instant' if instant else 'interval',
                         start_tick=row['end_tick']
                         if instant else row['begin_tick'],
                         end_tick=None if instant else row['end_tick'],
                         occurrence=occurrence,
                         occurrence_basis='complete_boundary_order'
                         if complete else 'retained_boundary_order',
                         iteration_id=None,
                         record_ids=refs,
                         missing_reason=None,
                         coverage=coverage))
            observers.append(
                dict(id=observer_id,
                     kind=kind,
                     local_id=local_id,
                     program_coordinates=coordinates,
                     clock_domain_id=stable_id(namespace,
                                               'unverified-observer-domain',
                                               logical, actor_index),
                     epoch_id=stable_id(namespace, 'capture-epoch-unverified',
                                        logical, actor_index),
                     timer_bits=64,
                     complete=complete,
                     overwritten_records=0,
                     saturated=actor['overflow'],
                     written_records=sequence,
                     retained_records=sequence,
                     physical_identity=None,
                     attributes={
                         'nvidia.logical_program':
                         logical,
                         'nvidia.thread_flat_index':
                         actor_index,
                         'nvidia.capture_actor_count':
                         actors,
                         'nvidia.block_actor_count':
                         (plan['block_dimensions'][0] *
                          plan['block_dimensions'][1] *
                          plan['block_dimensions'][2]),
                         'nvidia.dependency_footprint_complete':
                         plan['dependency_footprint_complete'],
                         'nvidia.payload_requested':
                         (None if common is None else 'available_payload'
                          in common['record_contract']['requested_fields']),
                         'nvidia.capture_complete':
                         decoded['complete'],
                         'nvidia.view_actor_indices':
                         list(actor_indices),
                         'nvidia.arrived':
                         actor['arrived'],
                         'nvidia.overflow':
                         actor['overflow']
                     }))
    return validate_raw_batch(
        dict(
            schema_version=1,
            identity=identity,
            raw_artifact=dict(sha256=decoded['raw_sha256'], bytes=len(raw)),
            clock_status='unverified',
            boundary_status='unverified',
            sources=list(sources.values()),
            sites=sites,
            observers=observers,
            records=records,
            events=events,
            backend_record_map={'nvidia.late_rows.v1': backend_map},
            complete=decoded['complete'],
            notes=[
                'Canonical view contains explicitly selected actual thread indices '
                + str(list(actor_indices)) + ' out of ' + str(actors) +
                ' recorded threads per selected program.',
                'Raw validation covers all recorded actors and retains their loss diagnostics.',
                ('Recorder selected all actual CTA threads; per-actor arrival and losses determine runtime completeness.'
                 if plan.get('dependency_footprint_complete') is True else
                 'Threads outside the recorded actors were not captured; a complete CTA footprint is unavailable.'
                 ),
                'Checkpoint duplicate begin words are the same captured read; only the actual end-word slot is referenced.',
                'Source members provide navigation; occurrence is retained native observation order, not a proven loop iteration.',
                'Clock units/alignment, final boundaries, source cost and hardware busy remain unqualified.'
            ]))
