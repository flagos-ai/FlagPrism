"""Open source-linked, offline views of retained Detail captures."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import tokenize
from io import BytesIO

from .bundle_metadata import load_bundle_json
from .source_locations import location_candidates
from .timeline_capture_store import load_capture
from .timeline_store import (committed_exports, dependency_qualification,
                             read_artifact, sha256)
from .timeline_views import document_sha256
from .timeline_viewer_page import PAGE

CTA_SITE_ROLES = {
    'matrix_issue_bracket': 'matrix',
    'copy_submit_after': 'copy_submit',
}


def _json(root, relative):
    return json.loads(read_artifact(root, relative))


def _event_evidence_digest(canonical):
    # Clock qualification can enrich observer metadata without changing the
    # recorded events, their source bindings, or the capture identity.
    return document_sha256({
        key: value
        for key, value in canonical.items() if key != 'observers'
    })


def _locations(source):
    location = source.get('location')
    if isinstance(location, str):
        # Some adapters store an explicit file:line:column rather than a
        # quoted MLIR location. Keep the exact path in either representation.
        if not location.startswith('loc('):
            match = re.fullmatch(r'(.+):([1-9][0-9]*):([0-9]+)', location)
            if match:
                file, line, column = match.groups()
                location = dict(file=file, line=int(line), column=int(column))
        if isinstance(location, str):
            location = {'source_loc': location}
    return location_candidates(location)


def _source_index(bundle):
    if (bundle / 'ai/source_index.json').is_file():
        return _json(bundle, 'ai/source_index.json')
    entries = {}
    if (bundle / 'ai/binaries.json').is_file():
        for binary in load_bundle_json(bundle, 'ai/binaries.json'):
            binary_id = binary['id']
            source = binary.get('source') or {}
            snapshots = [
                row for row in binary.get('source_snapshots', [])
                if row.get('status') == 'captured'
            ]
            snapshots.append(
                dict(file=source.get('path'),
                     sha256=source.get('file_sha256'),
                     snapshot_file=source.get('file_snapshot_file')))
            for row in snapshots:
                key = binary_id, row.get('file'), row.get('sha256')
                if not all(key) or not row.get('snapshot_file'):
                    continue
                entries[key] = dict(id=sha256(json.dumps(key).encode()),
                                    binary_id=binary_id,
                                    kind='file_snapshot',
                                    file=key[1],
                                    sha256=key[2],
                                    snapshot_file=row['snapshot_file'],
                                    compiled_text_alignment=row.get(
                                        'compiled_text_alignment',
                                        'not_independently_verified'))
    return {'sources': list(entries.values())}


def _source_files(bundle, source_index, binary_id):
    files = defaultdict(list)
    for source in source_index['sources']:
        if source['binary_id'] != binary_id or source[
                'kind'] != 'file_snapshot':
            continue
        try:
            data = read_artifact(bundle, source['snapshot_file'])
            if hashlib.sha256(data).hexdigest() != source['sha256']:
                continue
            encoding, _ = tokenize.detect_encoding(BytesIO(data).readline)
            lines = data.decode(encoding).splitlines()
        except (OSError, ValueError, SyntaxError, LookupError):
            continue
        files[source['file']].append(
            dict(id=source['id'],
                 file=source['file'],
                 lines=lines,
                 sha256=source['sha256'],
                 alignment=source['compiled_text_alignment']))
    return {
        path: entries[0]
        for path, entries in files.items() if len(entries) == 1
    }


def _events(timeline, capture, index_item):
    name = capture.get('events_file')
    if not name:
        return None
    data = read_artifact(timeline, name)
    expected = capture.get('events_storage', {}).get('sha256')
    if expected is not None and expected != sha256(data):
        raise ValueError('Canonical events do not match the capture digest')
    canonical = json.loads(data)
    for key in ('capture_id', 'binary_id'):
        if canonical['identity'][key] != index_item[key]:
            raise ValueError(
                'Canonical events do not match the capture identity')
    return canonical


def _dependencies(timeline, capture, canonical, invocation):
    rows = capture.get('observed_dependency_exports', [])
    qualification = dependency_qualification(timeline, invocation)
    if qualification is not None and qualification['status'] == 'unavailable':
        return []
    if not rows and qualification is None:
        return []
    published = {row['trace_file']: row for row in committed_exports(timeline)}
    requested = (qualification['trace_files'] if qualification is not None else
                 [row['trace_file'] for row in rows])
    referenced = []
    canonical_sha = document_sha256(canonical)
    for relative in requested:
        row = published.get(relative)
        if (row is None or row.get('invocation_id') != invocation
                or not row.get('time_arrows_verified')
                or row.get('view_kind') != 'observed_dynamic_dependencies_ns'):
            continue
        view = _json(timeline, row['view_file'])
        if (view.get('identity') != canonical['identity']
                or view.get('canonical_sha256') != canonical_sha):
            continue
        nodes = {node['id']: node['event_id'] for node in view['nodes']}
        for edge in view['edges']:
            referenced.append(
                dict(source=nodes[edge['source']],
                     target=nodes[edge['target']],
                     label=edge.get('display_label', edge['relation'])))
    return referenced


def _capture_payload(bundle,
                     timeline,
                     source_index,
                     entry,
                     cta_projection=None):
    capture = load_capture(timeline, entry['capture_file'])
    canonical = _events(timeline, capture, entry)
    if canonical is None:
        return None
    if cta_projection is not None:
        # The clock-qualified projection may select a different subset of the
        # same raw threads. Bind it to the original capture and site metadata.
        for field in ('identity', 'raw_artifact', 'sources', 'sites'):
            if cta_projection[field] != canonical[field]:
                raise ValueError(
                    'Qualified warp projection differs from the capture')
        canonical = cta_projection
    sources = {src['id']: src for src in canonical['sources']}
    sites = {site['id']: site for site in canonical['sites']}
    files = _source_files(bundle, source_index, entry['binary_id'])
    used_files = {}
    site_links = {}
    site_ops = {}
    for site in sites.values():
        locations = {}
        ops = set()
        for key in site['source_ids']:
            source = sources[key]
            location = source.get('location')
            if isinstance(location, dict) and location.get('native_operation'):
                ops.add(location['native_operation'])
            for loc in _locations(source):
                file = files.get(loc['file'])
                digest = source.get('source_sha256')
                loc['provenance'] = source.get('provenance')
                if (file and loc['line'] <= len(file['lines'])
                        and (digest is None or digest == file['sha256'])):
                    loc['source'] = file['id']
                    used_files[file['id']] = file
                locations[(loc['file'], loc['line'], loc.get('column', 0),
                           loc['role'])] = loc
        if not ops:
            planned = site.get('attributes', {}).get('flagprism.common_event',
                                                     {})
            for endpoint_key in ('begin_anchor', 'end_anchor'):
                if planned.get(endpoint_key):
                    ops.add(planned[endpoint_key])
        site_links[site['id']] = list(locations.values())
        site_ops[site['id']] = sorted(ops)

    def endpoint(event):
        return event['start_tick'] if event[
            'start_tick'] is not None else event['end_tick']

    streams = defaultdict(list)
    for event in canonical['events']:
        streams[event['observer_id']].append(event)
    observers = []
    for observer in canonical['observers']:
        events = streams[observer['id']]
        if not events:
            continue
        origin = min(map(endpoint, events))
        display = []
        for event in sorted(events, key=lambda e: (endpoint(e), e['id'])):
            site = sites[event['site_id']]
            attributes = site.get('attributes', {})
            tick = endpoint(event)
            end = event['end_tick'] if event['end_tick'] is not None else tick
            duration = str(end - tick) if event['kind'] == 'interval' else None
            links = site_links[site['id']]
            coverage = event.get('coverage')
            display.append(
                dict(id=event['id'],
                     name=site['name'],
                     native=site.get('backend_site_id'),
                     native_kind=next(
                         (attributes.get(f'{backend}.late_kind')
                          for backend in ('nvidia', 'metax', 'hcu')
                          if f'{backend}.late_kind' in attributes), None),
                     native_ordinal=coverage.get('nvidia.raw_ordinal')
                     if isinstance(coverage, dict) else None,
                     operations=site_ops[site['id']],
                     missing=event.get('missing_reason'),
                     semantic=event['semantic'],
                     kind=event['kind'],
                     iteration=event.get('iteration_id'),
                     role=(CTA_SITE_ROLES.get(
                         attributes.get('nvidia.late_kind')) if cta_projection
                           is not None else None) or attributes.get(
                               'flagprism.common_event', {}).get('role'),
                     sources=links,
                     start=tick - origin,
                     source_excerpt=list(
                         dict.fromkeys(
                             files[link['file']]['lines'][link['line'] -
                                                          1].strip()
                             for link in links if link.get('source'))),
                     end=end - origin,
                     tick=str(tick),
                     duration=duration))
        observers.append(
            dict(id=observer['id'],
                 kind=observer['kind'],
                 local=observer['local_id'],
                 program=observer['program_coordinates'],
                 complete=observer['complete'],
                 dropped=observer.get('dropped_records'),
                 domain=observer['clock_domain_id'],
                 physical=observer.get('physical_identity') or {},
                 events=display,
                 extent=max(1, max(r['end'] for r in display))))
        if cta_projection is not None:
            attributes = observer.get('attributes', {})
            observers[-1].update(warp=attributes.get('nvidia.warp_id'),
                                 lane=attributes.get('nvidia.lane_id'))
    if not observers:
        return None
    return dict(id=entry['invocation_id'],
                binary=entry['binary_id'],
                complete=canonical['complete'],
                canonical_sha256=document_sha256(canonical),
                event_evidence_sha256=_event_evidence_digest(canonical),
                clock=canonical['clock_status'],
                observers=observers,
                sources=list(used_files.values()),
                dependencies=_dependencies(timeline, capture, canonical,
                                           entry['invocation_id']))


def viewer_data(bundle, invocation=None, *, cta_projections=None):
    bundle = Path(bundle)
    timeline = bundle / 'timeline'
    index = _json(timeline, 'index.json')
    source_index = _source_index(bundle)
    captures = []
    for entry in index['captures']:
        if invocation is not None and invocation != entry['invocation_id']:
            continue
        projection = (cta_projections or {}).get(entry['invocation_id'])
        capture = _capture_payload(bundle, timeline, source_index, entry,
                                   projection)
        if capture is not None:
            captures.append(capture)
    if not captures:
        raise ValueError(
            'No retained observer events for the requested capture')
    return dict(captures=captures, bundle=bundle.resolve().name)


def write_view(bundle, output, invocation=None):
    """Write a self-contained HTML view without changing the capture bundle."""
    return write_view_data(viewer_data(bundle, invocation), output)


def write_view_data(data, output):
    payload = json.dumps(data,
                         ensure_ascii=False,
                         allow_nan=False,
                         separators=(',', ':'))
    # Prevent a captured source string from closing the inert JSON script.
    payload = payload.replace('<', '\\u003c')
    output = Path(output)
    output.write_text(PAGE.replace('__TRACE__', payload, 1), encoding='utf-8')
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Open a source-linked Detail timeline')
    parser.add_argument('bundle', type=Path, help='Detail output directory')
    parser.add_argument('-o', '--output', type=Path)
    parser.add_argument('--capture', help='Select one invocation ID')
    parser.add_argument(
        '--views',
        choices=['both'],
        help='Export paired Perfetto traces and interactive HTML')
    parser.add_argument(
        '--perfetto',
        action='store_true',
        help='Export a directory of compact observer tracks for Perfetto')
    parser.add_argument(
        '--warps',
        action='store_true',
        help='With --perfetto, use qualified NVIDIA warp representatives')
    parser.add_argument(
        '--wait-focus',
        action='store_true',
        help='With --warps, show waits, copy submissions and matrix issues')
    args = parser.parse_args(argv)
    if args.views and (args.warps or args.wait_focus):
        parser.error(
            '--views both selects its own observer layout and retains all events'
        )
    if args.warps and not args.perfetto:
        parser.error('--warps requires --perfetto')
    if args.wait_focus and not args.warps:
        parser.error('--wait-focus requires --warps')
    try:
        if args.views:
            from .timeline_perfetto_dual import write_dual_view
            output = write_dual_view(args.bundle, args.output
                                     or Path('dual-view-out'), args.capture)
        elif args.perfetto:
            from .timeline_perfetto_explore import write_perfetto_explorer
            output = write_perfetto_explorer(args.bundle,
                                             args.output
                                             or Path('perfetto-view'),
                                             args.capture,
                                             warps=args.warps,
                                             wait_focus=args.wait_focus)
        else:
            output = write_view(args.bundle, args.output
                                or Path('timeline.html'), args.capture)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(output.resolve())


if __name__ == '__main__':
    main()
