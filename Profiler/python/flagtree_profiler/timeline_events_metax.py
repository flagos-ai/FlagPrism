"""A bounded thread view of complete native late raw, using the common schema.

The entire capture is validated before choosing displayed actors. Full raw and
collective footprints remain available; this projection does not reduce device
instrumentation or certify source cost, clock alignment or hardware busy time.
"""
from collections import defaultdict
from pathlib import Path

from .timeline_events import stable_id, validate_raw_batch, canonical_observation_semantic
from .timeline_nvidia_late_raw import decode_late_raw


def canonicalize_metax_capture(raw,
                               *,
                               owner,
                               metadata,
                               actor_indices=None,
                               backend="metax",
                               storage_planner=None):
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
            or layout.get('storage_version') != backend + '-late-1'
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
    if plan.get('recorder_backend') != backend:
        raise ValueError('Native capture backend differs from its recorder')
    if storage_planner is None:
        from .timeline_metax import plan_metax_storage as storage_planner
    plan_late_storage = storage_planner
    expected = plan_late_storage(plan,
                                 grid=layout.get('grid'),
                                 scratch_size=layout.get('scratch_size'),
                                 alignment=layout.get('alignment'),
                                 num_ctas=layout.get('num_ctas'))
    if [list(slot) for slot in expected['slots']
        ] != [list(slot) for slot in layout.get('slots', [])]:
        raise ValueError(
            'Late view program slots contradict actual launch geometry')
    decoded = decode_late_raw(plan,
                              raw,
                              slots=layout['slots'],
                              grid=layout['grid'])
    dynamic_roles = {}
    actors = plan['actors']
    if actor_indices is None:
        actor_indices = tuple(range(min(4, actors)))
    if (type(actor_indices) not in (tuple, list)
            or not 1 <= len(actor_indices) <= 4 or any(
                type(v) is not int or not 0 <= v < actors
                for v in actor_indices)
            or len(set(actor_indices)) != len(actor_indices)):
        raise ValueError(
            'Late canonical view requires one to four distinct actual thread indices'
        )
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
        'warp_sync_issue_bracket': ('Warp synchronization',
                                    'Warp synchronization'),
        'matrix_issue_bracket': ('Matrix instruction group', 'Matrix issue'),
        'compute_issue_bracket': ('Compute instruction group',
                                  'Compute issue'),
        'cta_barrier_after': ('CTA barrier passed', 'CTA checkpoints'),
        'opaque_native_issue_bracket': ('Opaque native instruction',
                                        'Unclassified native'),
        'control_checkpoint': ('Control-flow checkpoint',
                               'Control checkpoints')
    }

    native_sites = {site['site_id']: site for site in plan['sites']}
    inventory_sites = {
        site['id']: site
        for site in (plan.get('observation_inventory') or {}).get('sites', [])
    }
    sources, sites, site_by_native = {}, [], {}
    for candidate in plan['sites']:
        native = candidate['site_id']
        site_id = stable_id((identity['binary_id'], ), 'site', str(native))
        semantic = ('wait_bracket' if candidate['kind'] == 'wait_bracket' else
                    'completion_checkpoint' if candidate['kind']
                    == 'cta_barrier_after' else 'issue_interval')
        common_event = candidate.get('common_event')
        if common_event is not None:
            semantic = canonical_observation_semantic(
                common_event['semantics'])
        elif plan.get('detail_level', 2) == 1:
            semantic = 'observer_checkpoint'
        refs = []
        recovered_refs = []
        for member in candidate.get('members', []):
            path = str(Path(member.get('directory') or '') /
                       member['file']) if member.get('file') else None
            digest = artifact_by_path.get(path)
            location = dict(file=member.get('file'),
                            directory=member.get('directory'),
                            line=member.get('line'),
                            column=member.get('column'),
                            native_operation=member.get('native_operation'))
            recovered = backend == 'amd' and member.get(
                'source_location_basis') == (
                    'agreed_ssa_inline_ancestor_file_wrapper_equivalence')
            provenance = ('agreed_ssa_inline_ancestor_navigation' if recovered
                          else 'actual_late_compiler_member_navigation')
            source_id = (stable_id((), 'source', digest, location, provenance)
                         if recovered else stable_id(
                             (), 'source', digest, location))
            if recovered and source_id not in recovered_refs:
                recovered_refs.append(source_id)
            sources[source_id] = dict(id=source_id,
                                      source_sha256=digest,
                                      relation='compiler_origin_navigation',
                                      location=location,
                                      provenance=provenance)
            if source_id not in refs:
                refs.append(source_id)
        # Native leaf locations can point into an inlined library reduction.
        # Preserve the compiler's actual callers as navigation, without turning
        # a callsite into another timed region or attributing exclusive cost.
        inline_refs = []
        for member_id in (common_event or {}).get('members', []):
            source = inventory_sites[member_id].get('source') or {}
            for frame in source.get('inline_chain', []):
                path = Path(frame['file'])
                digest = artifact_by_path.get(str(path))
                location = dict(file=path.name,
                                directory=str(path.parent),
                                line=frame['line'],
                                column=frame.get('column', 0))
                source_id = stable_id((), 'source', digest, location)
                sources[source_id] = dict(
                    id=source_id,
                    source_sha256=digest,
                    relation='compiler_origin_navigation',
                    location=location,
                    provenance='actual_late_compiler_inline_callsite_navigation'
                )
                if source_id not in refs:
                    refs.append(source_id)
                if source_id not in inline_refs:
                    inline_refs.append(source_id)
        label, group = presentation.get(
            candidate['kind'], (candidate['kind'], 'Unclassified native'))
        if common_event is not None:
            label = common_event['role'].replace('_', ' ').capitalize()
            group = 'Shared observation plan'
            if candidate.get('line'):
                label += ' (line ' + str(candidate['line']) + ')'
        elif plan.get('detail_level', 2) == 1:
            label = candidate.get('phase_name') or 'Source computation phase'
            # Use readable role names from the same compiler inventory.
            for key, (title, _) in presentation.items():
                label = label.replace(key, title)
            label += ' checkpoint'
            group = 'Source computation phases'
            if candidate.get('line'):
                label += ' (line ' + str(candidate['line']) + ')'
        site = dict(
            id=site_id,
            name=label + ' [site ' + str(native) + ']',
            semantic=semantic,
            source_ids=refs,
            backend_site_id=str(native),
            attributes={
                'display.track_group':
                group,
                'flagprism.common_event':
                common_event,
                f'{backend}.late_kind':
                candidate['kind'],
                f'{backend}.detail_level':
                plan.get('detail_level'),
                'flagprism.selection_identity':
                plan.get('selection_identity'),
                f'{backend}.phase_id':
                candidate.get('phase_id', native),
                f'{backend}.phase_policy':
                plan.get('phase_policy'),
                f'{backend}.source_location_status':
                'available' if candidate.get('file') and candidate.get('line')
                else 'unavailable_in_ordinary_llvm',
                f'{backend}.deferred_publication':
                candidate.get('deferred_publication', False),
                f'{backend}.duration_semantics':
                candidate.get('duration_semantics'),
                f'{backend}.source_execution_inventory': [
                    row for row in plan.get('source_execution_inventory', [])
                    if row.get('phase_id') == native
                ],
                f'{backend}.native_members':
                candidate.get('members', []),
                f'{backend}.phase_observation_semantics':
                candidate.get('duration_semantics'),
                f'{backend}.record_semantics':
                candidate['record_semantics']
            })
        if inline_refs:
            site['attributes'][
                f'{backend}.inline_callsite_source_ids'] = inline_refs
        if recovered_refs:
            site['attributes'][
                f'{backend}.source_location_status'] = 'recovered_from_agreed_ssa_witnesses'
            site['attributes'][
                f'{backend}.ssa_recovered_source_ids'] = recovered_refs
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
            kind, local_id = f'{backend}.recording_thread', str(actor_index)
            observer_id = stable_id(namespace, 'observer', kind, local_id,
                                    coordinates)
            complete = bool(decoded['complete'] and actor['complete'])
            sequence, occurrences = 0, defaultdict(int)
            for row in actor['events']:
                site = site_by_native[row['site_id']]
                instant = native_sites[row['site_id']][
                    'record_semantics'] == 'observer_checkpoint_after'
                points = [
                    ('point', row['end_tick'], row['raw_begin_offset_bytes']
                     if row.get('end_reconstruction') else
                     row['raw_end_offset_bytes'])
                ] if instant else [('entry', row['begin_tick'],
                                    row['raw_begin_offset_bytes']),
                                   ('exit', row['end_tick'],
                                    row['raw_end_offset_bytes'])]
                refs = []
                for phase, tick, offset in points:
                    record_id = stable_id(namespace, 'record', observer_id,
                                          sequence)
                    record = dict(id=record_id,
                                  observer_id=observer_id,
                                  site_id=site['id'],
                                  phase=phase,
                                  tick=tick,
                                  sequence=sequence,
                                  offset=offset,
                                  length=row.get('raw_end_length_bytes', 8)
                                  if phase == 'exit' else 8)
                    if phase == 'exit' and row.get('end_reconstruction'):
                        record['reconstruction'] = dict(
                            kind=row['end_reconstruction'],
                            base_record_id=refs[0])
                    records.append(record)
                    backend_map[stable_id(namespace, 'late-raw-endpoint',
                                          logical, actor_index,
                                          row['occurrence'],
                                          phase)] = record_id
                    refs.append(record_id)
                    sequence += 1
                occurrence = occurrences[site['id']]
                occurrences[site['id']] += 1
                coverage = {
                    f'{backend}.raw_ordinal':
                    row['occurrence'],
                    f'{backend}.payload':
                    row['payload'],
                    f'{backend}.raw_tag_offset_bytes':
                    row['raw_tag_offset_bytes'],
                    f'{backend}.raw_payload_offset_bytes':
                    row['raw_payload_offset_bytes']
                }
                common_event = native_sites[row['site_id']].get('common_event')
                if common_event is not None and not common_event[
                        'payload_fields']:
                    coverage.pop(f'{backend}.payload')
                    coverage[
                        'flagprism.optional_payload'] = 'not_requested_or_collected'
                role = dynamic_roles.get((logical, row['occurrence']))
                if role:
                    coverage[f'{backend}.dynamic_dependencies'] = role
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
                         f'{backend}.logical_program':
                         logical,
                         f'{backend}.program_identity_encoding':
                         plan.get('program_identity_encoding',
                                  'linear-program-u64'),
                         f'{backend}.shared_base_status':
                         plan.get('shared_base_status', 'recorded'),
                         f'{backend}.thread_flat_index':
                         actor_index,
                         f'{backend}.capture_actor_count':
                         actors,
                         f'{backend}.capture_complete':
                         decoded['complete'],
                         f'{backend}.view_actor_indices':
                         list(actor_indices),
                         f'{backend}.arrived':
                         actor['arrived'],
                         f'{backend}.overflow':
                         actor['overflow'],
                         f'{backend}.phase_coverage': [
                             dict(phase_id=native,
                                  observed_executions=sum(
                                      row['site_id'] == native
                                      for row in actor['events']),
                                  status='observed' if any(
                                      row['site_id'] == native
                                      for row in actor['events']) else
                                  'buffer_loss_possible' if actor['overflow']
                                  else 'unobserved_no_branch_execution_proof')
                             for native in native_sites
                         ],
                         f'{backend}.static_instruction_count':
                         len(plan.get('source_execution_inventory', [])),
                         f'{backend}.unobserved_structure': [
                             row for row in plan.get(
                                 'source_execution_inventory', [])
                             if row.get('coverage') == 'unobserved_structure'
                         ]
                     }))
    batch = dict(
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
        backend_record_map={f'{backend}.late_rows.v1': backend_map},
        complete=decoded['complete'],
        notes=[
            'Canonical view contains explicitly selected actual thread indices '
            + str(list(actor_indices)) + ' out of ' + str(actors) +
            ' recorded threads per selected program.',
            'Full raw was validated before projection and remains available for other thread views/collective footprints.',
            'Display selection does not reduce instrumentation work or hide loss outside the displayed actors.',
            ('Compact checkpoints reference their direct begin64 word, containing the single captured read.'
             if plan.get('record_layout_version') == 2 else
             'Checkpoint duplicate begin words are the same captured read; only the actual end-word slot is referenced.'
             ),
            'Source members provide navigation; occurrence is retained native observation order, not a proven loop iteration.',
            'Clock units/alignment, final boundaries, source cost and hardware busy remain unqualified.'
        ])
    if plan.get('record_layout_version') == 2:
        from .timeline_events import validate_reconstructed_ticks
        batch.update(schema_version=3, observer_accounting='written_v1')
        batch['notes'].append(
            'Core16 interval ends use an actual raw u32 delta plus their directly recorded u64 entry tick; '
            'escape ends retain their full raw u64. Each derived record declares its exact reconstruction. '
            'Points directly reference the captured full u64 begin word, with no synthetic duration.'
        )
        return validate_reconstructed_ticks(batch, raw)
    return validate_raw_batch(batch)
