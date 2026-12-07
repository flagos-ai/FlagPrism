"""Presentation exports for the ordinary Perfetto UI.

Group by observed actor within a committed shared clock scope. Each remaining
observer gets an independent file and raw-tick axis. This module does not
calibrate clocks, infer activity from gaps, or rewrite the capture bundle.
"""

from html import escape
import heapq
import json
from pathlib import Path
import tempfile

from .timeline_events import canonical_document_byte_budget
from .timeline_perfetto import (
    TRACE_FILE_CLOCK,
    _annotation,
    _bytes,
    _text,
    _uint,
)
from .timeline_store import committed_exports, read_artifact, sha256
from .timeline_viewer import _event_evidence_digest, viewer_data
from .timeline_views import document_sha256

ROLES = {
    'compute': 'Compute',
    'copy_submit': 'Copy submit',
    'matrix': 'Matrix',
    'memory_read': 'Read',
    'memory_write': 'Write',
    'source_phase': 'Source phase',
    'submit': 'Submit',
    'sync': 'Sync',
    'wait': 'Wait',
}


def _presentation_name(event):
    semantic = event['semantic']
    if event['kind'] == 'incomplete':
        return 'Incomplete record'
    if semantic == 'pipeline_stage':
        return event['name']
    label = {
        'wait_bracket': 'Wait bracket',
        'completion_checkpoint': 'Completion marker'
    }.get(semantic)
    if label is None:
        label = event.get('operation_label') or ROLES.get(
            event['role'],
            semantic.replace('_', ' ').capitalize())
        if not event.get(
                'operation_label'
        ) and semantic == 'issue_interval' and event['role'] in ('matrix',
                                                                 'submit'):
            label += ' issue'
    lines = {link['line'] for link in event['sources']}
    if len(lines) == 1:
        label += f' · L{next(iter(lines))}'
    return label


def _actor_name(observer):
    if observer.get('label'):
        return observer['label']
    if observer.get('warp') is not None and observer.get('lane') is not None:
        return f"Warp {observer['warp']} · lane {observer['lane']}"
    kind = observer['kind'].split('.')
    label = 'Recording thread' if kind[-1] == 'recording_thread' else 'Observer'
    if kind[0] == 'ascend' and len(kind) >= 3:
        label = f'{kind[1]} observer'
    local = observer['local']
    return f'{label} {local}' if local is not None else label


def _shared_candidates(directory):
    archives = {}
    for receipt in committed_exports(directory):
        if receipt[
                'clock_status'] != 'shared_counter_epoch_precision_unverified':
            continue
        view = json.loads(read_artifact(directory, receipt['view_file']))
        if view.get('counter_epoch_shared') and len(view.get('observers',
                                                             [])) > 1:
            relative = (Path(receipt['receipt_file']).parent /
                        'canonical.json').as_posix()
            if relative not in archives:
                archived = json.loads(read_artifact(directory, relative))
                archives[relative] = archived, document_sha256(archived)
            archived, digest = archives[relative]
            if view['canonical_sha256'] != digest:
                raise ValueError(
                    'Shared view differs from its qualified canonical evidence'
                )
            yield receipt, view, archived


def _warp_projections(candidates):
    projections = {}
    for receipt, view, canonical in candidates:
        observers = view['observers']
        if not all(o['kind'] == 'nvidia.recording_thread'
                   and o.get('attributes', {}).get('nvidia.lane_id') == 0
                   and type(o['attributes'].get('nvidia.warp_id')) is int
                   for o in observers):
            continue
        if len({o['attributes']['nvidia.warp_id']
                for o in observers}) != len(observers):
            continue
        invocation = receipt['invocation_id']
        previous = projections.setdefault(invocation, canonical)
        if previous != canonical:
            raise ValueError(
                'Conflicting qualified warp projections for a capture')
    return projections


def _project_shared(capture, receipt, view, evidence_digest, observers):
    ids = receipt['observer_ids']
    program = receipt['program_coordinates']
    if (evidence_digest != capture['event_evidence_sha256']
            or view['identity']['binary_id'] != capture['binary']
            or view['program_coordinates'] != program
            or set(ids) != {o['id']
                            for o in view['observers']}
            or len(ids) != len(set(ids)) or any(i not in observers
                                                for i in ids)
            or any(observers[i]['program'] != program for i in ids)):
        return None
    coordinates = {}
    for e in view['events']:
        left = e['start_ns']
        right = e['end_ns']
        if left is None:
            return None
        coordinates[(e['observer_id'],
                     e['id'])] = (left, left if right is None else right)
    needed = {(i, e['id']) for i in ids for e in observers[i]['events']}
    if coordinates.keys() != needed:
        return None
    return coordinates


def _scopes(capture, shared):
    observers = {o['id']: o for o in capture['observers']}
    for receipt, view, evidence_digest in shared:
        coordinates = _project_shared(capture, receipt, view, evidence_digest,
                                      observers)
        if coordinates is None:
            continue
        actors = [observers[i] for i in receipt['observer_ids']]
        for actor in actors:
            del observers[actor['id']]
        yield ('Shared counter · ns scale', actors, coordinates,
               receipt['view_file'])
    for observer in observers.values():
        yield ('Observer-local ticks', [observer], {
            (observer['id'], e['id']): (e['start'], e['end'])
            for e in observer['events']
        }, None)


def _encode(capture, clock, actors, coordinates, *, ordered=False):
    output = bytearray()
    limit = canonical_document_byte_budget()

    def packet(payload, timestamp=None):
        header = _uint(10, 1)
        if not output:
            header += _uint(13, 1)
        if timestamp is not None:
            header += _uint(8, timestamp) + _uint(58, TRACE_FILE_CLOCK)
        output.extend(_bytes(1, header + payload))
        if len(output) > limit:
            raise ValueError('Perfetto explorer trace exceeds its byte budget')

    packet(_bytes(6, _uint(2, TRACE_FILE_CLOCK)))
    program = str(actors[0]['program']
                  ) if actors[0]['program'] is not None else 'unavailable'
    root = 'Program ' + program + ' · ' + clock
    # TrackDescriptor.child_ordering=EXPLICIT sorts by sibling_order_rank.
    explicit_order = _uint(11, 3) if ordered else b''
    packet(_bytes(60, _uint(1, 1) + _text(2, root) + explicit_order))
    pending = []
    pending_bytes = 0
    next_track = 2
    rows = []
    parents = {}
    for actor in actors:
        parent = 1
        if actor.get('group'):
            group = actor['group']
            if group not in parents:
                parents[group] = next_track
                order = _uint(12, next_track) if ordered else b''
                packet(
                    _bytes(
                        60,
                        _uint(1, next_track) + _text(2, group) + _uint(5, 1) +
                        order + explicit_order))
                next_track += 1
            parent = parents[group]
        events = sorted(actor['events'],
                        key=lambda e: (*coordinates[
                            (actor['id'], e['id'])], e['id']))
        active = []
        lane_count = 0
        for e in events:
            start, end = coordinates[(actor['id'], e['id'])]
            if type(start) is not int or type(
                    end) is not int or not 0 <= start <= end < 2**63:
                raise ValueError('Invalid Perfetto explorer event endpoints')
            if active and active[0][0] <= start:
                _, tid = heapq.heappop(active)
            else:
                tid = next_track
                next_track += 1
                label = _actor_name(actor)
                if lane_count:
                    label += f' · overlap {lane_count}'
                lane_count += 1
                if not actor['complete']:
                    label += ' · incomplete'
                order = _uint(12, tid) if ordered else b''
                packet(
                    _bytes(
                        60,
                        _uint(1, tid) + _text(2, label) + _uint(5, parent) +
                        order))
            heapq.heappush(active, (end, tid))
            is_span = end > start
            label = _presentation_name(e)
            event = (_uint(9, 1 if is_span else 3) + _uint(11, tid) +
                     _text(23, label) + _text(22, e['semantic']))
            anchors = sorted({
                f"{s['file']}:{s['line']}:{s['column']}"
                for s in e['sources']
            })
            annotations = dict(
                source_anchors=anchors,
                source_excerpt=e.get('source_excerpt'),
                source_status=(
                    'No source location recorded for this native operation' if
                    not anchors else 'Source text unavailable in this capture'
                    if not e.get('source_excerpt') else None),
                compiler_operations=e['operations'],
                native_site=e['native'],
                role_evidence=e.get('role_evidence'),
                boundary_events=e.get('boundary_events'),
                original_semantic=e.get('original_semantic'),
                event_id=e['id'],
                invocation_id=capture['id'],
                observer_id=e.get('observed_by', actor['id']),
                clock_scope=clock,
                observed_semantic=e['semantic'],
                recorded_site=e['name'],
                raw_endpoint_tick=e['tick'],
                raw_duration_ticks=e['duration'],
                missing_endpoint=e['missing'],
                capture_complete=capture['complete'])
            for key, value in annotations.items():
                if value not in (None, [], ''):
                    event += _annotation(key, value)
            pending_bytes += len(event) + 128
            if len(output) + pending_bytes > limit:
                raise ValueError(
                    'Perfetto explorer trace exceeds its byte budget')
            pending.append((start, 1, event))
            if is_span:
                pending.append((end, 0, _uint(9, 2) + _uint(11, tid)))
            rows.append(
                dict(event_id=e['id'],
                     observer_id=actor['id'],
                     track=tid,
                     ts=start,
                     dur=end - start,
                     name=label))
            if e.get('pipeline_role'):
                rows[-1].update(track_label=_actor_name(actor),
                                role=e['pipeline_role'],
                                source_anchors=anchors,
                                boundary_events=e.get('boundary_events'),
                                role_evidence=e.get('role_evidence'))
    for timestamp, _, message in sorted(pending, key=lambda p: p[:2]):
        packet(_bytes(11, message), timestamp)
    return bytes(output), rows


def _write_index(output, scopes, wait_focus):
    rows = []
    for number, scope in enumerate(scopes, 1):
        coords = str(scope['program']
                     ) if scope['program'] is not None else 'Unavailable'
        observers = scope['observers']
        actors = observers[0]['title'] if len(
            observers) == 1 else f'{len(observers)} observers'
        contents = f"{actors} · {scope['records']} events"
        name = escape(scope['file'], quote=True)
        rows.append(
            f'<tr><td>{number}</td><td>{escape(coords)}</td><td>{escape(scope["clock"])}</td>'
            f'<td>{escape(contents)}</td><td><a href="{name}" download>Download trace</a></td></tr>'
        )
    (output / 'index.html').write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>FlagPrism · Perfetto traces</title><style>'
        'body{font:15px system-ui;color:#192838;max-width:890px;margin:35px auto;padding:0 15px}'
        'table{border-collapse:collapse;width:100%}td,th{padding:.55rem;text-align:left;border-bottom:1px solid #ced8e5}'
        'a{color:#2355aa}</style><h1>Explore FlagPrism traces in Perfetto</h1>'
        '<p>Download a scope and open it in <a href="https://ui.perfetto.dev/">Perfetto</a>. '
        'Expand the program, then select a mark to inspect its source anchors and native site. '
        'Zoom or pan to switch between the full trace and a local window.</p>'
        '<p>Each file has its own axis. Local ticks use Perfetto display coordinates. '
        'Gaps denote a lack of retained events in this view. '
        '<a href="manifest.json">Capture and clock provenance</a></p>' +
        ('<p>Focused view: waits, copy submissions and matrix issues. '
         'Other captured sites are available in the full export.</p>'
         if wait_focus else '') +
        '<table><thead><tr><th>Scope</th><th>Program</th><th>Axis</th><th>Records</th>'
        '<th>Perfetto</th></tr></thead><tbody>' + ''.join(rows) +
        '</tbody></table></html>',
        encoding='utf-8')


def _write_outputs(output, traces, shared, warps, wait_focus):
    index = []
    for capture in traces:
        for clock, actors, coordinates, qualified_view in _scopes(
                capture, shared):
            if warps and qualified_view is None:
                continue
            if wait_focus:
                actors = [
                    dict(actor,
                         events=[
                             e for e in actor['events']
                             if e['semantic'] == 'wait_bracket' or e['role'] in
                             ('copy_submit', 'matrix')
                         ]) for actor in actors
                ]
                actors = [actor for actor in actors if actor['events']]
                if not actors:
                    continue
            payload, rows = _encode(capture, clock, actors, coordinates)
            name = f'scope-{len(index)+1:03d}'
            trace_file = name + '.pftrace'
            (output / trace_file).write_bytes(payload)
            (output / (name + '.events.json')).write_text(
                json.dumps(rows, ensure_ascii=False) + '\n', encoding='utf-8')
            index.append(
                dict(file=trace_file,
                     events_file=name + '.events.json',
                     sha256=sha256(payload),
                     capture=capture['id'],
                     canonical_sha256=capture['canonical_sha256'],
                     program=actors[0]['program'],
                     clock=clock,
                     records=len(rows),
                     qualified_view=qualified_view,
                     observers=[
                         dict(id=o['id'], title=_actor_name(o)) for o in actors
                     ]))
            if wait_focus:
                index[-1]['filter'] = 'wait, copy submission, matrix issue'
    if not index:
        raise ValueError('No records survived the Perfetto explorer selection')
    (output / 'manifest.json').write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    _write_index(output, index, wait_focus)


def write_perfetto_explorer(bundle,
                            output,
                            invocation=None,
                            *,
                            warps=False,
                            wait_focus=False):
    """Publish compact traces as a new directory after every scope is encoded."""
    bundle, output = Path(bundle), Path(output)
    if wait_focus and not warps:
        raise ValueError(
            'Wait focus requires qualified NVIDIA warp representatives')
    if output.exists():
        raise FileExistsError(output)
    candidates = list(_shared_candidates(bundle / 'timeline'))
    projections = _warp_projections(candidates) if warps else None
    if warps and not (invocation in projections
                      if invocation is not None else projections):
        raise ValueError(
            'No qualified NVIDIA warp representatives for this capture')
    traces = viewer_data(bundle, invocation,
                         cta_projections=projections)['captures']
    if warps:
        traces = [
            capture for capture in traces if capture['id'] in projections
        ]
    shared = [(receipt, view, _event_evidence_digest(canonical))
              for receipt, view, canonical in candidates]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.perfetto-explore-',
                                     dir=output.parent) as tmp:
        staging = Path(tmp) / 'result'
        staging.mkdir()
        _write_outputs(staging, traces, shared, warps, wait_focus)
        output.mkdir()
        try:
            staging.replace(output)
        except OSError:
            output.rmdir()
            raise
    return output / 'index.html'
