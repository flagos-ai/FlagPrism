"""Export two presentations of the same observed invocation."""

from collections import defaultdict
from html import escape
import json
from pathlib import Path
import tempfile

from .timeline_collective_clock import (
    COLLECTIVE_AXIS,
    COLLECTIVE_LIMIT,
    collective_projections,
)
from .timeline_perfetto_explore import (
    _actor_name,
    _encode,
    _scopes,
    _shared_candidates,
    _warp_projections,
)
from .timeline_store import read_artifact, sha256
from .timeline_viewer import _event_evidence_digest, viewer_data, write_view_data

ASCEND_AXIS = 'AIC/AIV zero-aligned display · local ticks'
ASCEND_LIMIT = (
    'Each Ascend observer starts at its own zero. This display aligns relative '
    'starts only. Cross-core physical clocks and overlap are uncalibrated.')
ROLES = ('Producer', 'Consumer', 'Wait', 'Other')
PRODUCER = {'copy_submit', 'memory_read', 'global_load', 'prefetch'}
CONSUMER = {'matrix', 'compute', 'memory_write', 'global_store'}
METAX_BARRIERS = {'llvm.mxc.barrier', 'llvm.mxc.barrier.shared'}


def _tma_transfer(event):
    if event.get('native_kind') != 'tma_copy_issue_bracket':
        return None
    for operation in event['operations']:
        if ('.global.shared::' in operation or operation.startswith(
            ('llvm.nvvm.cp.async.bulk.tensor.s2g.',
             'llvm.nvvm.cp.async.bulk.shared.cta.to.global'))):
            return 'output'
        if (any(f'.shared::{scope}.global.' in operation
                for scope in ('cta', 'cluster')) or operation.startswith(
                    ('llvm.nvvm.cp.async.bulk.tensor.g2s.',
                     'llvm.nvvm.cp.async.bulk.global.to.shared.'))):
            return 'input'
    return None


def _event_role(event):
    semantic, native_kind = event['semantic'], event.get('native_kind') or ''
    if semantic == 'wait_bracket':
        evidence = 'Paired native wait probes' if event.get(
            'kind') == 'interval' else 'Native wait observation'
        return 'Wait', evidence
    if native_kind.startswith(('shared_load', 'shared_matrix_load')):
        return 'Consumer', 'Observed read from shared storage'
    if native_kind.startswith('shared_store'):
        return 'Producer', 'Observed write to shared storage'
    if _tma_transfer(event) == 'output':
        return 'Consumer', 'Observed asynchronous result store submission'
    role = event.get('role')
    if role in PRODUCER or native_kind.startswith(
        ('global_load', 'copy_submit', 'commit_after', 'tma_copy',
         'bulk_commit')):
        return 'Producer', 'Observed input load or asynchronous copy submission'
    if role in CONSUMER or native_kind.startswith(
        ('matrix_issue', 'async_matrix_issue', 'tensor_transfer_issue',
         'compute_issue', 'global_store')):
        return 'Consumer', 'Observed compute or result store'
    return 'Other', None


def _nvidia_pipeline_roles(actors):
    """Name a warp by observed work in a disjoint TMA and compute pipeline."""
    if not all(actor['kind'] == 'nvidia.recording_thread'
               and actor.get('warp') is not None for actor in actors):
        return {}
    issues = {
        actor['id']
        for actor in actors if any(
            _tma_transfer(event) == 'input' for event in actor['events'])
    }
    matrices = {
        actor['id']
        for actor in actors if any(
            event.get('native_kind') in ('matrix_issue_bracket',
                                         'async_matrix_issue_bracket')
            for event in actor['events'])
    }
    if not issues or not matrices or issues & matrices:
        return {}
    producer_waits = {
        event['native']
        for actor in actors if actor['id'] in issues
        for event in actor['events']
        if event.get('native_kind') == 'mbarrier_wait_bracket'
    }
    roles = {}
    for actor in actors:
        ident = actor['id']
        if ident in issues:
            roles[ident] = ('Producer',
                            'Observed global-to-shared TMA submissions')
        elif ident in matrices:
            roles[ident] = (
                'Consumer',
                'Observed matrix instructions on a different warp from TMA input submissions'
            )
        elif any(event['native'] in producer_waits for event in actor['events']
                 if event.get('native_kind') == 'mbarrier_wait_bracket'):
            roles[ident] = (
                'Producer wait',
                'Observed the issuing warp’s exact native barrier wait sites')
        else:
            roles[ident] = (
                'Other',
                'No observed TMA input or matrix operation on this warp')
    return roles


def _stage_events(events):
    """Build contiguous same-role phase intervals bounded by real observed endpoints."""
    ordered = sorted(events, key=lambda e: (e['start'], e['end'], e['id']))
    runs = []
    for event in ordered:
        role = event['pipeline_role']
        is_span = event['end'] > event['start']
        if role == 'Wait' or (role == 'Other' and is_span):
            runs.append(None)
            continue
        if role not in ('Producer', 'Consumer'):
            continue
        if runs and runs[-1] is not None and runs[-1][0] == role:
            runs[-1][1].append(event)
        else:
            runs.append((role, [event]))

    stages = []
    seen_ids = set()

    def emit_stage(role, run, evidence):
        first = run[0]
        last = max(run, key=lambda e: (e['end'], e['start']))
        if last['end'] <= first['start']:
            return
        members = [e['id']
                   for e in run if e['id'] != last['id']] + [last['id']]
        if not members:
            return
        stage_id = 'stage-' + sha256(f"{role}:{'|'.join(members)}".encode())
        if stage_id in seen_ids:
            return
        seen_ids.add(stage_id)
        stages.append(
            dict(first,
                 id=stage_id,
                 name=f'{role} stage',
                 semantic='pipeline_stage',
                 end=last['end'],
                 duration=None,
                 native=first['native'],
                 boundary_events=members,
                 role_evidence=evidence))

    for entry in runs:
        if entry is None:
            continue
        role, run = entry
        emit_stage(
            role,
            run,
            f"{run[0]['role_evidence']}. Elapsed {role.lower()} phase across {len(run)} observed operation(s).",
        )
    return stages


def _split_colocated_points(events):
    """Keep all spans and at most one non-overlapping point per timestamp on the main track."""
    covered = [(e['start'], e['end']) for e in events if e['end'] > e['start']]

    def is_covered(ts):
        return any(s <= ts <= en for s, en in covered)

    priority = {'Wait': 0, 'Producer': 1, 'Consumer': 2, 'Other': 3}
    by_ts = defaultdict(list)
    main = []
    for event in events:
        if event['end'] > event['start']:
            main.append(event)
        else:
            by_ts[event['start']].append(event)

    colocated = []
    for ts in sorted(by_ts):
        group = sorted(by_ts[ts],
                       key=lambda e:
                       (priority.get(e['pipeline_role'], 9), e['id']))
        if not is_covered(ts):
            main.append(group[0])
            colocated.extend(group[1:])
        else:
            colocated.extend(group)
    main.sort(key=lambda e: (e['start'], e['end'], e['id']))
    colocated.sort(key=lambda e: (e['start'], e['end'], e['id']))
    return main, colocated


def _present(actors, coordinates):
    execution, pipeline, colocated_tracks, detail_tracks = [], [], [], []
    warp_roles = _nvidia_pipeline_roles(actors)
    for actor in actors:
        source = _actor_name(actor)
        warp_role = warp_roles.get(actor['id'])
        physical = []
        for event in actor['events']:
            start, end = coordinates[(actor['id'], event['id'])]
            barrier = (actor['kind'].startswith('metax.')
                       and event.get('kind') == 'interval'
                       and len(event['operations']) == 1
                       and event['operations'][0] in METAX_BARRIERS)
            role, evidence = _event_role(event)
            if (warp_role is not None and warp_role[0].startswith('Producer')
                    and role == 'Consumer' and
                (event.get('role') == 'compute'
                 or event.get('native_kind') == 'compute_issue_bracket')):
                role, evidence = 'Other', None
            if barrier:
                role, evidence = 'Wait', 'Measured bracket around one native shared-memory barrier'
            label = event['name'].split(' [site ', 1)[0]
            if not label or label == event['semantic']:
                label = None
            item = dict(event,
                        start=start,
                        end=end,
                        pipeline_role=role,
                        role_evidence=evidence,
                        observed_by=actor['id'],
                        operation_label=label)
            if barrier:
                item.update(semantic='wait_bracket',
                            original_semantic=event['semantic'])
            physical.append(item)

        main_exec, colocated = _split_colocated_points(physical)
        execution.append(dict(actor, label=source, events=main_exec))
        if colocated:
            colocated_tracks.append(
                dict(actor,
                     id=f'checkpoints-{actor["id"]}',
                     label=f'{source} · co-located points',
                     group='Co-located checkpoints',
                     events=colocated))

        stages = _stage_events(physical)
        waits = [e for e in physical if e['pipeline_role'] == 'Wait']
        wait_main, wait_colocated = _split_colocated_points(waits)
        lane_events = sorted(stages + wait_main,
                             key=lambda e: (e['start'], e['end'], e['id']))
        track = dict(actor,
                     id=f'pipeline-{actor["id"]}',
                     label=source,
                     events=lane_events)
        if warp_role is not None:
            role, evidence = warp_role
            track.update(label=f"Warp {actor['warp']} · {role}",
                         warp_role=role,
                         warp_role_evidence=evidence)
        pipeline.append(track)

        underlying = [e for e in physical if e['pipeline_role'] != 'Wait'
                      ] + wait_colocated
        if underlying:
            underlying.sort(key=lambda e: (e['start'], e['end'], e['id']))
            detail_tracks.append(
                dict(actor,
                     id=f'details-{actor["id"]}',
                     label=f'{source} · underlying ops',
                     group='Underlying operation events',
                     events=underlying))

    execution.extend(colocated_tracks)
    if warp_roles:
        rank = {'Producer': 0, 'Producer wait': 1, 'Consumer': 2, 'Other': 3}
        pipeline.sort(key=lambda t: (rank[t['warp_role']], t['warp']))
    pipeline.extend(detail_tracks)
    return execution, pipeline


def _scopes_for_dual(capture, shared, collective=None):
    if collective:
        programs = defaultdict(list)
        for actor in capture['observers']:
            programs[tuple(actor['program'])].append(actor)
        for program, actors in programs.items():
            evidence = collective[program]
            origin = min(
                int(event['tick']) for actor in actors
                for event in actor['events'])
            width = evidence['warp_size']
            coordinates = {}
            for actor in actors:
                for event in actor['events']:
                    start = int(event['tick']) - origin
                    coordinates[(actor['id'],
                                 event['id'])] = (start, start + event['end'] -
                                                  event['start'])
            tracks = [
                dict(actor,
                     warp=int(actor['local']) // width,
                     lane=int(actor['local']) % width) for actor in actors
            ]
            yield COLLECTIVE_AXIS, tracks, coordinates, dict(
                evidence, origin_tick=str(origin))
        return
    if not all(actor['kind'].startswith('ascend.')
               for actor in capture['observers']):
        yield from _scopes(capture, shared)
        return
    programs = defaultdict(list)
    for actor in capture['observers']:
        programs[tuple(actor['program'] or ())].append(actor)
    for actors in programs.values():
        # Cross-core counters are uncalibrated. viewer_data supplies local
        # deltas from the first observation. Only align those display origins.
        coordinates = {
            (actor['id'], event['id']): (event['start'], event['end'])
            for actor in actors
            for event in actor['events']
        }
        yield ASCEND_AXIS, actors, coordinates, None


def _write_scope(output, prefix, capture, clock, actors, coordinates, proof):
    execution, pipeline = _present(actors, coordinates)
    extent = max(1, max(end for _, end in coordinates.values()))
    nvidia_warps = all(actor['kind'] == 'nvidia.recording_thread'
                       and actor.get('warp') is not None for actor in actors)
    traces = {}
    for name, tracks in [('execution', execution), ('pipeline', pipeline)]:
        locations = {
            (t['id'], e['id']): (e['start'], e['end'])
            for t in tracks
            for e in t['events']
        }
        trace, audit = _encode(capture,
                               clock,
                               tracks,
                               locations,
                               ordered=nvidia_warps)
        file = prefix / f'{name}.pftrace'
        (output / file).write_bytes(trace)
        audit_file = prefix / f'{name}.events.json'
        (output / audit_file).write_text(
            json.dumps(audit, ensure_ascii=False) + '\n', encoding='utf-8')
        traces[name] = dict(path=file.as_posix(),
                            sha256=sha256(trace),
                            audit=audit_file.as_posix(),
                            events=len(audit))
        if name == 'execution':
            waits = [
                row for row in audit
                if row['role'] == 'Wait' and row['dur'] > 0
            ]
    focus, review_event_id = None, None
    if waits:
        central = [
            row for row in waits if row['source_anchors'] and extent //
            6 <= row['ts'] and row['ts'] + row['dur'] <= 5 * extent // 6
        ] if nvidia_warps else []
        wait = max(central or waits, key=lambda row: row['dur'])
        review_event_id = wait['event_id']
        padding = min(max(wait['dur'], extent // (14 if central else 26)),
                      max(1, (extent - wait['dur']) // 5))
        focus = [
            max(0, wait['ts'] - padding),
            min(extent, wait['ts'] + wait['dur'] + padding * 2)
        ]
    limitation = {
        ASCEND_AXIS: ASCEND_LIMIT,
        COLLECTIVE_AXIS: COLLECTIVE_LIMIT
    }.get(clock)
    unit = 'ns' if isinstance(proof, str) else 'ticks'
    html = prefix / 'timeline.html'
    readable = dict(capture,
                    observers=execution,
                    pipeline_observers=pipeline,
                    clock=clock,
                    unit=unit,
                    extent=extent,
                    limitation=limitation)
    if limitation:
        readable['dependencies'] = []
    write_view_data(dict(bundle='FlagPrism dual view', captures=[readable]),
                    output / html)
    return dict(capture=capture['id'],
                canonical_sha256=capture['canonical_sha256'],
                program=actors[0]['program'],
                clock=clock,
                unit=unit,
                clock_proof=proof,
                limitation=limitation,
                full_window=[0, extent],
                review_window=focus,
                review_event_id=review_event_id,
                files=traces,
                html=html.as_posix(),
                observed_warp_roles=[
                    dict(warp=t['warp'],
                         role=t['warp_role'],
                         evidence=t['warp_role_evidence']) for t in pipeline
                    if 'warp_role' in t
                ],
                role_counts={
                    role:
                    sum(e['pipeline_role'] == role for t in execution
                        for e in t['events'])
                    for role in ROLES
                },
                stage_count=sum(e['semantic'] == 'pipeline_stage'
                                for t in pipeline for e in t['events']))


def _index(scopes):
    rows = []
    for scope in scopes:
        links = [('Execution', scope['files']['execution']['path']),
                 ('Pipeline', scope['files']['pipeline']['path']),
                 ('Interactive HTML', scope['html'])]
        cells = ' · '.join(f'<a href="{escape(path)}">{title}</a>'
                           for title, path in links)
        label = escape(f"Program {scope['program']} · {scope['clock']}")
        limit = escape(scope['limitation'] or '')
        rows.append(
            f'<li><p><strong>{label}</strong><br>{cells}</p><p>{limit}</p></li>'
        )
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>FlagPrism timeline</title><style>body{font:16px system-ui;max-width:850px;'
        'margin:3rem auto;padding:0 1.5rem;color:#192838}li{padding:.35rem 0}'
        'a{color:#21558a}</style><h1>FlagPrism timeline</h1>'
        '<p>Open the execution and pipeline traces in <a href="https://ui.perfetto.dev/">Perfetto</a>, '
        'or use the interactive HTML to switch views while keeping the same zoom.</p>'
        '<p>Stage intervals represent retained observations. Gaps may contain unobserved work.</p>'
        '<p><a href="manifest.json">Capture and clock manifest</a></p><ul>' +
        ''.join(rows) + '</ul>')


def write_dual_view(bundle, output, invocation=None):
    bundle, output = Path(bundle), Path(output)
    if output.exists():
        raise FileExistsError(output)
    timeline = bundle / 'timeline'
    candidates = list(_shared_candidates(timeline))
    shared = [(r, view, _event_evidence_digest(c))
              for r, view, c in candidates]
    entries = json.loads(read_artifact(timeline, 'index.json'))['captures']
    projections, collective = collective_projections(timeline, entries,
                                                     invocation)
    projections.update(_warp_projections(candidates))
    captures = viewer_data(bundle, invocation,
                           cta_projections=projections)['captures']
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.dual-view-',
                                     dir=output.parent) as temporary:
        staging = Path(temporary) / 'result'
        staging.mkdir()
        scopes = []
        for capture in captures:
            for clock, actors, coordinates, proof in _scopes_for_dual(
                    capture, shared, collective.get(capture['id'])):
                prefix = Path(
                    f'scope-{len(scopes)+1:03d}') if scopes else Path()
                (staging / prefix).mkdir(exist_ok=True)
                scopes.append(
                    _write_scope(staging, prefix, capture, clock, actors,
                                 coordinates, proof))
        (staging / 'manifest.json').write_text(
            json.dumps(scopes, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8')
        (staging / 'index.html').write_text(_index(scopes), encoding='utf-8')
        output.mkdir()
        try:
            staging.replace(output)
        except OSError:
            output.rmdir()
            raise
    return output / 'index.html'
