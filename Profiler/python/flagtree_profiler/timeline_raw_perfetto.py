"""Standard Perfetto fallback for raw local counter ticks, without clock claims.

One file contains one observer. One raw tick advances one synthetic Trace-file
coordinate; native ns units, cross-observer epochs and engine busy time are not
inferred. The derivative uses the same immutable receipt/index mechanism as
qualified views, with its distinct view_kind and explicit unit metadata.
"""
import hashlib
import heapq
from pathlib import Path

from .timeline_events import validate_raw_batch, canonical_document_byte_budget
from .timeline_perfetto import (_uint, _bytes, _text, _annotation,
                                TRACE_FILE_CLOCK, PERFETTO_SCHEMA_COMMIT)
from . import timeline_store


def encode_counter_tick_trace(batch, observer_id):
    batch = validate_raw_batch(batch)
    observer = next((o for o in batch['observers'] if o['id'] == observer_id),
                    None)
    if observer is None:
        raise ValueError('Unknown raw-counter observer')
    original = [e for e in batch['events'] if e['observer_id'] == observer_id]
    events = sorted((e for e in original if e['start_tick'] is not None),
                    key=lambda e: (e['start_tick'], e['id']))
    if not events:
        raise ValueError('Observer has no recorded counter timestamps')
    origin = min(e['start_tick'] for e in events)
    sites = {s['id']: s for s in batch['sites']}
    sources = {s['id']: s for s in batch['sources']}
    output, first = bytearray(), True

    def packet(payload, tick=None):
        nonlocal first
        value = _uint(10, 1)
        if first:
            value += _uint(13, 1)
            first = False
        if tick is not None:
            value += _uint(8, tick) + _uint(58, TRACE_FILE_CLOCK)
        output.extend(_bytes(1, value + payload))
        if len(output) > canonical_document_byte_budget():
            raise ValueError('Raw-counter Perfetto trace exceeds byte budget')

    packet(_bytes(6, _uint(2, TRACE_FILE_CLOCK)))
    root = int.from_bytes(
        hashlib.sha256(observer_id.encode()).digest()[:8], 'little') or 1
    label = ('INCOMPLETE / TRUNCATED — '
             if not batch['complete'] or not observer['complete'] else '')
    label += observer[
        'kind'] + ' / LOCAL COUNTER TICKS (synthetic display; NOT ns)'
    label += ' / program ' + str(observer['program_coordinates'])
    packet(_bytes(60, _uint(1, root) + _text(2, label)))
    tids, active, free, lanes = {}, {}, {}, {}
    pending, projected = [], []
    for event in events:
        sid = event['site_id']
        start = event['start_tick'] - origin
        end = None if event['end_tick'] is None else event['end_tick'] - origin
        if end is not None and end < start:
            raise ValueError('Raw counter interval moved backwards')
        busy, available = active.setdefault(sid, []), free.setdefault(sid, [])
        while busy and busy[0][0] <= start:
            _, lane = heapq.heappop(busy)
            heapq.heappush(available, lane)
        if available:
            lane = heapq.heappop(available)
        else:
            lane = lanes.get(sid, 0)
            lanes[sid] = lane + 1
        heapq.heappush(busy, (end if end is not None else start, lane))
        track = sid, lane
        if track not in tids:
            tid = int.from_bytes(
                hashlib.sha256(
                    (observer_id + sid + str(lane)).encode()).digest()[:8],
                'little') or 1
            tids[track] = tid
            packet(
                _bytes(
                    60,
                    _uint(1, tid) + _text(2, sites[sid]['name']) +
                    _uint(5, root)))
        tid = tids[track]
        interval = event[
            'kind'] == 'interval' and end is not None and end > start
        message = _uint(9, 1 if interval else 3) + _uint(11, tid) + _text(
            23, sites[sid]['name'])
        annotations = dict(
            event_id=event['id'],
            site_id=sid,
            coordinate_unit='raw counter tick; synthetic Perfetto carrier',
            display_coordinate_only=True,
            physical_ns_conversion_verified=False,
            cross_observer_alignment_verified=False,
            capture_complete=batch['complete'],
            observer_complete=observer['complete'],
            raw_start_tick=str(event['start_tick']),
            raw_end_tick=str(event['end_tick']),
            source_ids=sites[sid]['source_ids'],
            source_locations=[sources[x] for x in sites[sid]['source_ids']],
            semantics=event['semantic'],
            missing_reason=event.get('missing_reason'))
        for name, value in annotations.items():
            message += _annotation(name, value)
        pending.append((start, 1, message))
        if interval:
            pending.append((end, 0, _uint(9, 2) + _uint(11, tid)))
        projected.append(
            dict(event_id=event['id'],
                 site_id=sid,
                 start_tick=start,
                 end_tick=end,
                 source_ids=sites[sid]['source_ids'],
                 semantics=event['semantic']))
    for tick, _, payload in sorted(pending, key=lambda x: (x[0], x[1])):
        packet(_bytes(11, payload), tick)
    view = dict(schema_version=1,
                view_kind='raw_counter_ticks',
                observer_id=observer_id,
                origin_tick=origin,
                coordinate_unit='raw_counter_tick',
                physical_ns_conversion_verified=False,
                clock_alignment_verified=False,
                complete=batch['complete'] and observer['complete'],
                events=projected,
                unplotted_event_ids=[
                    e['id'] for e in original if e['start_tick'] is None
                ])
    return bytes(output), view


def write_counter_tick_exports(directory, prefix, batch):
    batch = validate_raw_batch(batch)
    inputs = dict(schema_version=1,
                  view_kind='raw_counter_ticks',
                  identity=batch['identity'],
                  canonical_sha256=timeline_store.sha256(
                      timeline_store.json_bytes(batch)),
                  raw_sha256=batch['raw_artifact']['sha256'],
                  capture_prefix=str(prefix),
                  writer_sha256=timeline_store.sha256(
                      Path(__file__).read_bytes()),
                  perfetto_schema_commit=PERFETTO_SCHEMA_COMMIT)
    rows, files = [], {}
    for index, observer in enumerate(batch['observers']):
        if not any(e['observer_id'] == observer['id']
                   and e['start_tick'] is not None for e in batch['events']):
            continue
        data, view = encode_counter_tick_trace(batch, observer['id'])
        trace_file, view_file = f'observer-{index:03d}.pftrace', f'observer-{index:03d}.view.json'
        files[trace_file] = data
        files[view_file] = timeline_store.json_bytes(view)
        rows.append(
            dict(invocation_id=batch['identity']['invocation_id'],
                 observer_id=observer['id'],
                 program_coordinates=observer['program_coordinates'],
                 trace_file=trace_file,
                 view_file=view_file,
                 clock_status='raw_counter_ticks_unqualified',
                 view_kind='raw_counter_ticks',
                 coordinate_unit='raw_counter_ticks',
                 presentation_only=True,
                 physical_ns_conversion_verified=False,
                 clock_alignment_verified=False,
                 sha256=timeline_store.sha256(data),
                 bytes=len(data)))
    if not rows:
        return []
    with timeline_store.export_lock(directory):
        rows = timeline_store.publish_revision(directory, inputs, files, rows)
        from .timeline_perfetto import _write_committed_index
        _write_committed_index(directory)
    # Compatibility with the original MetaX reader, which used `file`.
    return [dict(row, file=row['trace_file']) for row in rows]
