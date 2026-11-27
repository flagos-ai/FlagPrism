"""One level policy over backend facts, before any device instrumentation.

Adapters supply an inventory of available sites, not an overview partition.
They resolve the resulting event anchors and emit the requested fields through
their level-independent recorder. This module imports no SDK or backend.
"""
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath

SCHEMA_VERSION = 1
POLICY_VERSION = 7
ROLES = frozenset({
    'memory_read', 'memory_write', 'memory_copy', 'atomic', 'matrix',
    'reduction', 'scan', 'compute', 'submit', 'wait', 'sync', 'control',
    'bookkeeping', 'unknown'
})
BOUNDARY_ROLES = frozenset({'atomic', 'submit', 'wait', 'sync', 'control'})
INTERNAL_NATIVE_ROLES = frozenset({'submit', 'wait', 'sync'})
MAJOR_REGION_ROLES = BOUNDARY_ROLES | frozenset({
    'memory_read', 'memory_write', 'memory_copy', 'matrix', 'reduction', 'scan'
})
SEMANTICS = frozenset({
    'observer_region_elapsed', 'issue', 'wait_bracket',
    'completion_checkpoint', 'control_checkpoint', 'operation_checkpoint',
    'observer_checkpoint'
})
CORE_FIELDS = ('event_id', 'sequence', 'ticks', 'observer_identity',
               'clock_domain', 'completeness')
PAYLOAD_TYPES = frozenset({'u32', 'u64', 'i32', 'i64', 'f32', 'f64'})


def digest(value):
    return hashlib.sha256(
        json.dumps(value,
                   sort_keys=True,
                   separators=(',', ':'),
                   allow_nan=False).encode()).hexdigest()


def policy_identity():
    return {
        'version':
        POLICY_VERSION,
        'implementation_sha256':
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }


def requested_record_fields(level):
    """Early field intent; usable before a late inventory or buffer allocation."""
    if type(level) is not int or level not in (1, 2):
        raise ValueError('Detail level must be integer 1 or 2')
    return CORE_FIELDS + (('available_payload', ) if level == 2 else ())


def policy_request(level, *, max_sites=128):
    fields = requested_record_fields(level)
    if type(max_sites) is not int or not 1 <= max_sites <= 128:
        raise ValueError('Logical source budget must be integer in 1..128')
    return {
        'detail_level': level,
        'max_sites': max_sites,
        'common_policy_sha256': policy_identity()['implementation_sha256'],
        'record_fields': list(fields)
    }


def prepare_event_plan(inventory, request):
    """The shared JSON-request entry point used by every late adapter."""
    if not isinstance(request, dict):
        raise ValueError('Expected common observation request')
    expected = policy_request(request.get('detail_level', 2),
                              max_sites=request.get('max_sites', 128))
    for key in ('common_policy_sha256', 'record_fields'):
        if request.get(key) != expected[key]:
            raise ValueError(f'Common observation request {key} mismatch')
    return build_event_plan(inventory,
                            expected['detail_level'],
                            max_sites=expected['max_sites'])


def _text(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{label} must be a nonempty string')
    return value


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{label} must be an integer >= {minimum}')
    return value


def _source_key(site):
    source = site.get('source')
    if source is None:
        return None
    # A compiler operation identity is used only when the adapter has lineage.
    # Otherwise the common granularity is a source line and its inline chain,
    # never a claimed high-level operation reconstructed from an opcode name.
    identity = source.get('operation_id')
    if identity is not None:
        return ('operation', str(identity),
                digest(source.get('inline_chain', [])))
    return ('line', source['file'], source['line'],
            digest(source.get('inline_chain', [])))


def _statement_key(site):
    source = site.get('source')
    if source is None:
        return None
    # Debug locations inside inlined library code belong to the kernel's call
    # statement at this level. Keep the complete chain in the inventory, while
    # grouping by its outermost located callsite rather than helper line numbers.
    position = source
    for frame in reversed(source.get('inline_chain', [])):
        if (isinstance(frame, dict) and isinstance(frame.get('file'), str)
                and frame['file'] and type(frame.get('line')) is int
                and frame['line'] > 0):
            position = frame
            break
    path = PurePosixPath(position['file'])
    if not path.is_absolute() and position.get('directory'):
        path = PurePosixPath(position['directory']) / path
    return ('statement', str(path), position['line'])


def _is_inlined_call(site):
    return site['kind'] == 'source_region' and site.get(
        'region_kind') == 'inlined_call'


def _atomic_scope(site):
    proof = site.get('atomic_scope_evidence')
    expected = ('single_entry_exit_inlined_call_v1' if _is_inlined_call(site)
                else 'paired_source_operation_boundary')
    return (site.get('region_kind') in ('operation', 'inlined_call')
            and isinstance(proof, dict) and proof.get('kind') == expected
            and proof.get('begin_anchor') == site.get('begin_anchor')
            and proof.get('end_anchor') == site.get('end_anchor')
            and site.get('begin_anchor') is not None
            and site.get('end_anchor') is not None)


def _compiler_scope(site):
    proof = site.get('compiler_region_evidence')
    return (site['kind'] == 'source_region'
            and site.get('region_kind') == 'compiler_region'
            and isinstance(proof, dict)
            and proof.get('kind') == 'paired_compiler_region_boundary_v1'
            and isinstance(proof.get('tag'), str) and bool(proof['tag'])
            and proof.get('begin_anchor') == site.get('begin_anchor')
            and proof.get('end_anchor') == site.get('end_anchor')
            and site.get('begin_anchor') is not None
            and site.get('end_anchor') is not None)


def _compiler_compute_sources(indexed, ancestors):
    """Native arithmetic origins inside each proved compiler envelope."""
    sources = {
        key: {
            'statements': set(),
            'operations': set()
        }
        for key, owner in indexed.items() if _compiler_scope(owner)
    }
    for key, site in indexed.items():
        if site['kind'] != 'native' or site['role'] != 'compute':
            continue
        statement = _statement_key(site)
        if statement is None:
            continue
        for owner in ancestors[key] & sources.keys():
            sources[owner]['statements'].add(statement)
            if (site.get('source') or {}).get('operation_id') is not None:
                sources[owner]['operations'].add(_source_key(site))
    return sources


def _distinct_compiler_phase(site, owner, compute_sources):
    # Real memory/main-compute phases always retain their own observations.
    if (site['kind'] == 'source_region'
            and site['role'] not in ('compute', 'bookkeeping')
            or site['kind'] == 'native'
            and site['role'] in ('matrix', 'reduction', 'scan', 'memory_read',
                                 'memory_write', 'memory_copy', 'atomic')):
        return True
    if site['kind'] != 'native' or site['role'] in ('compute', 'bookkeeping'):
        return False
    known = compute_sources[owner['id']]
    if (site.get('source') or {}).get('operation_id') is not None:
        # Do not discard precise operation identity in favor of a shared line.
        # The envelope's own debug location is not an arithmetic witness.
        return _source_key(site) not in known['operations']
    source = _statement_key(site)
    # Within an actual compiler arithmetic envelope, unlocated native lowering
    # can be summarized by the real enclosing elapsed observation. Its static
    # membership is retained, not promoted to individual dynamic evidence.
    # Separately located computations retain their own observations; standalone
    # primitives never gain containment merely by sharing a source line.
    return (source is not None and bool(known['statements'])
            and source not in known['statements'])


def _internal_native(site, parent):
    same_scope = (site['block'] == parent['block']
                  and site['control_path'] == parent['control_path'])
    return (site['kind'] == 'native' and site['role'] in INTERNAL_NATIVE_ROLES
            and (same_scope or
                 (_is_inlined_call(parent) and _atomic_scope(parent))
                 or _compiler_scope(parent)))


def validate_inventory(inventory):
    if not isinstance(inventory, dict) or inventory.get(
            'schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported observation inventory schema')
    identity = inventory.get('input_sha256')
    if (not isinstance(identity, str) or len(identity) != 64
            or any(c not in '0123456789abcdef' for c in identity)):
        raise ValueError('Missing actual compiler input SHA256')
    sites = inventory.get('sites')
    if not isinstance(sites, list) or not sites or len(sites) > 16384:
        raise ValueError(
            'Inventory needs 1..16384 available observation sites')
    indexed = {}
    for site in sites:
        if not isinstance(site, dict):
            raise ValueError('Malformed observation site')
        key = _integer(site.get('id'), 'site id', 1)
        if key in indexed:
            raise ValueError('Duplicate observation site id')
        indexed[key] = site
        _integer(site.get('order'), 'site order')
        _text(site.get('block'), 'block identity')
        _text(site.get('subject'), 'execution subject scope')
        path = site.get('control_path')
        if not isinstance(path, list) or any(not isinstance(x, str) or not x
                                             for x in path):
            raise ValueError('Missing actual control path')
        if site.get('role') not in ROLES or site.get(
                'semantics') not in SEMANTICS:
            raise ValueError('Unsupported site role or timing semantics')
        if site.get('kind') not in ('native', 'source_region'):
            raise ValueError('Site kind must be native or source_region')
        if site['kind'] == 'source_region' and site.get('region_kind') not in (
                'operation', 'statement', 'fragment', 'inlined_call',
                'compiler_region'):
            raise ValueError(
                'A source region must be an operation, statement or local fragment, not an entire kernel or loop'
            )
        for endpoint in ('begin_anchor', 'end_anchor'):
            value = site.get(endpoint)
            if value is not None:
                _text(value, endpoint)
        if site.get('begin_anchor') is None and site.get('end_anchor') is None:
            _text(site.get('unsupported_reason'), 'unsupported anchor reason')
        source = site.get('source')
        if source is not None:
            if not isinstance(source, dict):
                raise ValueError('Malformed source identity')
            _text(source.get('file'), 'source file')
            _integer(source.get('line'), 'source line', 1)
            _integer(source.get('column', 0), 'source column')
            if (not isinstance(source.get('inline_chain', []), list)
                    or any(not isinstance(frame, dict)
                           for frame in source.get('inline_chain', []))):
                raise ValueError(
                    'Source inline chain needs structured location frames')
            operation_id = source.get('operation_id')
            if operation_id is not None and (type(operation_id)
                                             not in (str, int)
                                             or not str(operation_id)):
                raise ValueError('Invalid compiler source operation identity')
        parents = site.get('parents', [])
        if (not isinstance(parents, list) or len(parents) != len(set(parents))
                or any(type(x) is not int or x <= 0 for x in parents)):
            raise ValueError('Malformed source-region parents')
        fields = site.get('payload_fields', [])
        if not isinstance(fields, list):
            raise ValueError('Malformed payload fields')
        names = set()
        for field in fields:
            if not isinstance(field,
                              dict) or field.get('type') not in PAYLOAD_TYPES:
                raise ValueError('Unsupported payload field type')
            name = _text(field.get('name'), 'payload field name')
            if name in names or name in CORE_FIELDS:
                raise ValueError('Duplicate or reserved payload field name')
            names.add(name)
    # Region ancestry is a compiler fact. Validate a DAG without recursion so
    # a large native inventory does not depend on Python's recursion limit.
    remaining = set(indexed)
    ancestors = {}
    for site in sites:
        if site.get('region_kind') == 'compiler_region' and (
                not _compiler_scope(site)
                or site['semantics'] != 'observer_region_elapsed'):
            raise ValueError(
                'Compiler region requires real paired boundary evidence and elapsed semantics'
            )
        if _is_inlined_call(site):
            proof = site.get('atomic_scope_evidence', {})
            if not isinstance(proof, dict):
                raise ValueError(
                    'Inlined call requires exact compiler region evidence')
            members = proof.get('instruction_ids')
            callsite = proof.get('callsite')
            source = site.get('source') or {}
            operations = {
                op.get('id')
                for op in inventory.get('operations', [])
                if isinstance(op, dict)
            }
            if (not _atomic_scope(site) or not isinstance(members, list)
                    or not members or any(
                        type(x) is not int or x <= 0 or x not in operations
                        for x in members) or len(members) != len(set(members))
                    or proof.get('entry_instruction_id') != members[0]
                    or proof.get('exit_instruction_id') != members[-1]
                    or not isinstance(callsite, dict) or any(
                        callsite.get(key) != source.get(key)
                        for key in ('file', 'line', 'column'))
                    or not source.get('file') or not source.get('column')
                    or site['semantics'] != 'observer_region_elapsed'
                    or site.get('payload_fields')):
                raise ValueError(
                    'Inlined call requires exact compiler region, callsite and elapsed anchors'
                )
        for parent in site.get('parents', []):
            if parent not in indexed or indexed[parent][
                    'kind'] != 'source_region':
                raise ValueError(
                    'Source-region parent is absent or not a region')
            owner = indexed[parent]
            if owner['subject'] != site['subject']:
                raise ValueError(
                    'Source containment cannot cross execution subjects')
            same_scope = (owner['block'] == site['block']
                          and owner['control_path'] == site['control_path'])
            contained = _atomic_scope(owner) or _compiler_scope(owner)
            if not same_scope and not contained:
                raise ValueError(
                    'Cross-control source containment lacks an atomic operation boundary proof'
                )
    while remaining:
        ready = [
            key for key in remaining
            if all(p in ancestors for p in indexed[key].get('parents', []))
        ]
        if not ready:
            raise ValueError('Cyclic source-region ancestry')
        for key in ready:
            parents = indexed[key].get('parents', [])
            ancestors[key] = set(parents).union(*(ancestors[p]
                                                  for p in parents))
            remaining.remove(key)
    # Also checks that the retained inventory is JSON with finite values.
    digest(inventory)
    return indexed, ancestors


def _has_anchor(site):
    return site.get('begin_anchor') is not None or site.get(
        'end_anchor') is not None


def _merge_key(site):
    source = _statement_key(site)
    mergeable_kind = (site['kind'] == 'native'
                      or (site['kind'] == 'source_region'
                          and site.get('region_kind') == 'fragment'))
    if (not mergeable_kind
            or site['role'] in BOUNDARY_ROLES | {'unknown', 'bookkeeping'}):
        return None
    return (source
            or ('native_role_region_without_source_location', ), site['block'],
            tuple(site['control_path']), site['subject'], site['role'],
            site['semantics'], site.get('begin_anchor') is not None,
            site.get('end_anchor') is not None)


def _source_span_runs(inventory):
    if inventory.get('capabilities',
                     {}).get('same_source_issue_span_v1') is not True:
        return {}
    operations = inventory.get('operations', [])
    if (not operations or any(
            type(op.get('order')) is not int
            or not isinstance(op.get('block'), str) for op in operations)):
        raise ValueError(
            'Source span capability requires complete ordered operations')
    operations = sorted(operations, key=lambda op: op['order'])
    orders = [op['order'] for op in operations]
    if any(right != left + 1 for left, right in zip(orders, orders[1:])):
        raise ValueError(
            'Source span operation table is incomplete or duplicated')
    run, previous, by_order = 0, None, {}
    for operation in operations:
        source = _source_key(operation)
        key = (source, operation['block']) if source is not None else None
        if key is None or key != previous:
            run += 1
        by_order[operation['order']] = (run, key)
        previous = key
    result = {}
    for site in inventory['sites']:
        begin, end = site['order'], site.get('end_order')
        if type(end) is not int or end < begin:
            continue
        first, last = by_order.get(begin), by_order.get(end)
        if (first is not None and first == last and first[1] is not None
                and first[1] == (_source_key(site), site['block'])):
            result[site['id']] = first[0]
    return result


def _source_phase_key(site, source_runs):
    # A source phase is a coarse issue window, not an invented high-level op.
    # Precise operation lineage takes priority over line/inline navigation.
    if (site['id'] not in source_runs or site['kind'] != 'native'
            or site.get('single_source_native_span') is not True
            or site['role'] not in ('compute', 'memory_read', 'memory_write')
            or site['semantics'] != 'issue' or site.get('begin_anchor') is None
            or site.get('end_anchor') is None):
        return None
    source = _source_key(site)
    if source is None:
        return None
    return (source, site['block'], tuple(site['control_path']),
            site['subject'], source_runs[site['id']])


def _source_phase_members(rows, source_runs):
    key = _source_phase_key(rows[0], source_runs)
    roles = {row['role'] for row in rows}
    return (key is not None and all(
        _source_phase_key(row, source_runs) == key for row in rows)
            and not {'memory_read', 'memory_write'} <= roles)


def build_event_plan(inventory, level, *, max_sites=128):
    """Select once in the common layer; adapters receive no level decision.

    Source regions are facts supplied by the compiler adapter, with real anchor
    availability. Their member relationships do not prove branch execution.
    The budget counts logical source identities, not native event records.
    """
    if type(level) is not int or level not in (1, 2):
        raise ValueError('Detail level must be integer 1 or 2')
    if type(max_sites) is not int or not 1 <= max_sites <= 128:
        raise ValueError('Logical source budget must be integer in 1..128')
    indexed, ancestors = validate_inventory(inventory)
    source_runs = _source_span_runs(inventory)
    ordered = sorted(indexed.values(), key=lambda s: (s['order'], s['id']))
    compute_sources = _compiler_compute_sources(indexed, ancestors)
    budget_keys, selected = {}, set()
    previous_native_scope = None
    native_run = 0
    for site in ordered:
        # A structural call container adds no logical-source budget entry.
        # Its fine members retain their original selection and identifiers.
        if _is_inlined_call(site):
            continue
        source_key = _source_key(site)
        native_scope = (site['block'], tuple(site['control_path']),
                        site['subject'], site['role'], site['semantics'])
        if source_key is None:
            if native_scope != previous_native_scope:
                native_run += 1
            key = ('native_region_without_source_location', native_run,
                   native_scope)
            previous_native_scope = native_scope
        else:
            key = source_key
            previous_native_scope = None
        if key not in budget_keys:
            budget_keys[key] = len(budget_keys)
        if budget_keys[key] < max_sites:
            selected.add(site['id'])
    call_containers = {s['id'] for s in ordered if _is_inlined_call(s)}
    selected_members = set(selected)
    for key in call_containers:
        children = {
            s['id']
            for s in ordered
            if key in ancestors[s['id']] and not _is_inlined_call(s)
        }
        # A call abstraction must not turn all observable work into one bar.
        # In that case its native phases are the available overview structure.
        if children and children <= selected_members and children != selected_members:
            selected.add(key)
    coverage, candidates = {}, []
    for site in ordered:
        key = site['id']
        if key in call_containers and (level == 2 or key not in selected):
            # Fine expands a structural call; a partial budget must also keep
            # the original members rather than measuring budget-excluded work.
            continue
        elif key not in selected:
            coverage[key] = {'disposition': 'unobserved_source_budget'}
        elif not _has_anchor(site):
            coverage[key] = {
                'disposition': 'unsupported_anchor',
                'reason': site['unsupported_reason']
            }
        elif level == 1 and site['role'] == 'bookkeeping':
            coverage[key] = {'disposition': 'static_only_bookkeeping'}
        else:
            candidates.append(site)
    # A source statement containing several major source operations is not
    # itself a single overview phase. Expose its children and remaining native
    # runs, rather than hiding reduction/matrix/memory inside one large bar.
    expanded = {
        key
        for key in call_containers if level == 2 or key not in selected
    }
    if level == 1:
        # A compiler-provided envelope is a phase, not a source statement
        # guessed from line numbers. Its native microstructure is detailed
        # information; distinct source stages and main compute remain visible.
        for child in candidates:
            for parent in ancestors[child['id']]:
                owner = indexed[parent]
                if _compiler_scope(owner) and (
                        owner['role'] != 'compute' or _distinct_compiler_phase(
                            child, owner, compute_sources)):
                    expanded.add(parent)
                    # An outer source container must not re-absorb the phase
                    # just exposed from an inner compiler envelope.
                    expanded.update(ancestors[parent])
        for child in candidates:
            if child['kind'] != 'source_region' or child[
                    'role'] not in MAJOR_REGION_ROLES:
                continue
            for parent in ancestors[child['id']]:
                owner = indexed[parent]
                left, right = owner.get('source') or {}, child.get(
                    'source') or {}
                same_operation = (left.get('operation_id') is not None
                                  and right.get('operation_id')
                                  == left['operation_id']
                                  and _source_key(owner) == _source_key(child))
                if not same_operation:
                    expanded.add(parent)
        candidates = [s for s in candidates if s['id'] not in expanded]
    available = {s['id'] for s in candidates}
    representatives = {}
    for site in candidates:
        representative = site['id']
        if level == 1:
            parents = [p for p in ancestors[site['id']] if p in available]
            outer = [p for p in parents if not (ancestors[p] & set(parents))]
            if len(outer) == 1:
                parent = indexed[outer[0]]
                internal_native = _internal_native(site, parent)
                if site['role'] not in BOUNDARY_ROLES or internal_native:
                    representative = outer[0]
        representatives[site['id']] = representative
    groups = []
    last_merge = None
    last_phase = None
    for site in ordered:
        key = site['id']
        if key not in representatives:
            # Unknown/unselected dynamic work must not be bridged by a group.
            if site['role'] != 'bookkeeping':
                last_merge = None
                last_phase = None
            continue
        if representatives[key] != key:
            continue
        merge = _merge_key(site) if level == 1 else None
        phase = (_source_phase_key(
            site, source_runs) if level == 1 and inventory.get(
                'capabilities', {}).get('same_source_issue_span_v1') is True
                 else None)
        source_join = (phase is not None
                       and phase == last_phase and _source_phase_members(
                           groups[-1] + [site], source_runs))
        ordinary_join = (merge is not None and merge == last_merge
                         and all(row['role'] == site['role']
                                 for row in groups[-1]))
        if ordinary_join or source_join:
            groups[-1].append(site)
        else:
            groups.append([site])
        last_merge = merge
        last_phase = phase if _source_phase_members(groups[-1],
                                                    source_runs) else None
    events = []
    event_for_site = {}
    for number, group in enumerate(groups, 1):
        first, last = group[0], group[-1]
        fields = [] if level == 1 else list(first.get('payload_fields', []))
        event = {
            'event_id':
            number,
            'members': [s['id'] for s in group],
            'begin_anchor':
            first.get('begin_anchor'),
            'end_anchor':
            last.get('end_anchor'),
            'subject':
            first['subject'],
            'semantics':
            first['semantics'],
            'role':
            first['role'],
            'region_basis':
            ('source_mapping' if _source_key(first) is not None else
             'native_role_region_without_source_location'),
            'core_fields':
            list(CORE_FIELDS),
            'payload_fields':
            fields
        }
        roles = sorted({row['role'] for row in group})
        if len(roles) > 1:
            event['role'] = 'source_phase'
            event['native_roles'] = roles
            event['region_basis'] = 'same_source_native_issue_phase'
        events.append(event)
        for member in group:
            event_for_site[member['id']] = number
    for key, representative in representatives.items():
        event_id = event_for_site[representative]
        event_for_site[key] = event_id
        event = events[event_id - 1]
        if key not in event['members']:
            event['members'].append(key)
        coverage[key] = {
            'disposition': ('observed_site' if len(event['members']) == 1 else
                            'summarized_in_region'),
            'event_id':
            event_id
        }
    # Normalize dispositions after all children have joined their container.
    for event in events:
        event['members'].sort(key=lambda k: (indexed[k]['order'], k))
        if len(event['members']) > 1:
            for member in event['members']:
                coverage[member]['disposition'] = 'summarized_in_region'
    major_overview = False
    if level == 1:
        # Overview observes major regions, not every native submission, wait,
        # scalar arithmetic instruction or synchronization point. Their exact
        # inventory remains available and detailed mode still observes them.
        major = [
            event for event in events
            if event['role'] in ('matrix', 'reduction', 'scan') or any(
                indexed[key]['kind'] == 'source_region'
                for key in event['members'])
        ]
        # A matrix primitive alone does not summarize its surrounding loads,
        # epilogue or stores. Use the coarse-only view only when no available
        # main compute/memory phase would be discarded. Otherwise retain the
        # native-region fallback, with its actual source/control boundaries.
        core_roles = {
            'compute', 'memory_read', 'memory_write', 'memory_copy', 'atomic',
            'source_phase'
        }
        uncovered_core = any(event not in major and event['role'] in core_roles
                             for event in events)

        def source_scope(site):
            source = _source_key(site)
            return None if source is None else (source, site['subject'],
                                                site['block'],
                                                tuple(site['control_path']))

        major_sources = {
            source_scope(indexed[key])
            for event in major
            for key in event['members']
        } - {None}
        # Submission/wait roles may be the only dynamic facts for a source
        # load/store on an asynchronous backend. They are fine detail only if
        # their source computation is already represented by a major event.
        # Unknown source ownership cannot establish that redundancy.
        major_containers = {
            key
            for event in major
            for key in event['members']
            if indexed[key]['kind'] == 'source_region'
        }

        def represented_source(key):
            # Declared region containment also covers its internal branches;
            # a global source-line match alone cannot cover another branch.
            return (bool(ancestors[key] & major_containers)
                    or source_scope(indexed[key]) in major_sources)

        uncovered_source = any(
            event not in major and any(not represented_source(key)
                                       for key in event['members'])
            for event in events)
        if major and not uncovered_core and not uncovered_source:
            major_overview = True
            retained = {key for event in major for key in event['members']}
            for key, row in list(coverage.items()):
                if 'event_id' in row and key not in retained:
                    coverage[key] = {'disposition': 'static_only_fine_detail'}
            events = major
            for number, event in enumerate(events, 1):
                event['event_id'] = number
                for key in event['members']:
                    coverage[key]['event_id'] = number
    for key in expanded:
        # Preserve an earlier explicit unsupported/budget disposition.
        if key not in coverage:
            coverage[key] = {
                'disposition':
                'expanded_source_container',
                'event_ids':
                sorted({
                    event['event_id']
                    for event in events if any(key in ancestors[member]
                                               for member in event['members'])
                })
            }
    plan = {
        'schema_version': SCHEMA_VERSION,
        'policy': policy_identity(),
        'input_sha256': inventory['input_sha256'],
        'inventory_sha256': digest(inventory),
        'source_budget': max_sites,
        'observer_selection': 'runtime_first_last',
        'record_contract': {
            'version': 1,
            'core_fields': list(CORE_FIELDS),
            'requested_fields': list(requested_record_fields(level)),
            'identity_storage': 'record_or_verified_segment_header',
            'capacity_unit': 'completed_native_records',
            'overflow': 'retain_valid_prefix_and_report_loss'
        },
        'ordering': 'runtime_sequence_not_plan_order',
        'coverage_semantics': 'planned_static_membership_not_execution_proof',
        'events': events,
        'coverage': [{
            'site_id': s['id'],
            **coverage[s['id']]
        } for s in ordered]
    }
    if level == 1:
        plan['information_policy'] = {
            'internal_native_submit_wait_sync':
            'same_block_or_proven_inlined_call_summary',
            'standalone_native_detail':
            'static_only_when_major_regions_are_available',
            'optional_dynamic_payload':
            'not_requested',
            'dynamic_granularity':
            'major_regions' if major_overview else 'native_region_fallback'
        }
        if major:
            plan['record_contract'][
                'enclosing_observer_extent'] = 'actual_counter_anchors'
    plan['plan_sha256'] = digest(plan)
    return plan


def project_exit_checkpoints(inventory, plan):
    """Diagnostic projection, never enabled by the public level policy.

    Keep the original region and static membership, but observe only its exit.
    Such a point is neither a region duration nor proof of engine completion.
    """
    validate_event_plan(inventory, plan)
    projected = copy.deepcopy(plan)
    if any(event.get('payload_fields') for event in projected['events']):
        raise ValueError(
            'Exit-checkpoint diagnostic requires payload-free events')
    projected['measurement_projection'] = 'exit_checkpoints_diagnostic'
    for event in projected['events']:
        if event.get('begin_anchor') is None or event.get(
                'end_anchor') is None:
            continue
        event['region_bounds'] = {
            key: event[key]
            for key in ('begin_anchor', 'end_anchor', 'semantics')
        }
        event['measurement'] = 'exit_checkpoint'
        event['begin_anchor'] = None
        event['semantics'] = 'observer_checkpoint'
    projected.pop('plan_sha256')
    projected['plan_sha256'] = digest(projected)
    validate_event_plan(inventory, projected)
    return projected


def validate_event_plan(inventory, plan):
    """Verify input binding and available anchor references before lowering."""
    if not isinstance(
            plan, dict) or plan.get('inventory_sha256') != digest(inventory):
        raise ValueError('Event plan does not belong to this inventory')
    stored = dict(plan)
    checksum = stored.pop('plan_sha256', None)
    if checksum != digest(stored):
        raise ValueError('Event plan checksum mismatch')
    # The generic consumer validates structural facts. Policy selection stays
    # exclusively in build_event_plan; a backend must not reinterpret the level.
    indexed, ancestors = validate_inventory(inventory)
    source_runs = _source_span_runs(inventory)
    compute_sources = _compiler_compute_sources(indexed, ancestors)
    if plan.get('input_sha256') != inventory['input_sha256']:
        raise ValueError('Event plan compiler input mismatch')
    if plan.get('record_contract', {}).get('core_fields') != list(CORE_FIELDS):
        raise ValueError(
            'Event plan loses required identity/clock/completeness fields')
    anchors = {
        s.get(endpoint)
        for s in indexed.values()
        for endpoint in ('begin_anchor', 'end_anchor')
    } - {None}
    emitted = set()
    ids = set()
    for event in plan.get('events', []):
        # Validate a projected event against its original region as well as the
        # actual observation endpoint. No new source or control scope is allowed.
        if 'region_bounds' in event or 'measurement' in event:
            bounds = event.get('region_bounds')
            if (plan.get('measurement_projection')
                    != 'exit_checkpoints_diagnostic'
                    or event.get('measurement') != 'exit_checkpoint'
                    or not isinstance(bounds, dict) or set(bounds)
                    != {'begin_anchor', 'end_anchor', 'semantics'}
                    or bounds['begin_anchor'] is None
                    or bounds['end_anchor'] is None
                    or event.get('begin_anchor') is not None
                    or event.get('end_anchor') != bounds['end_anchor']
                    or event.get('semantics') != 'observer_checkpoint'
                    or event.get('payload_fields')):
                raise ValueError('Invalid exit-checkpoint projection')
            event = {**event, **bounds}
        event_id = _integer(event.get('event_id'), 'event id', 1)
        if event_id in ids:
            raise ValueError('Duplicate event identity')
        ids.add(event_id)
        members = event.get('members')
        if (not isinstance(members, list) or not members or any(
                type(k) is not int or k not in indexed for k in members)
                or len(set(members)) != len(members)):
            raise ValueError('Unknown or duplicate event member')
        if emitted & set(members):
            raise ValueError('A site belongs to multiple selected events')
        emitted.update(members)
        if event.get('core_fields') != list(CORE_FIELDS):
            raise ValueError(
                'Event loses required identity/clock/completeness fields')
        rows = [indexed[key] for key in members]
        if any(row['subject'] != event.get('subject') for row in rows):
            raise ValueError('Event merges different execution subjects')
        member_anchors = {
            row.get(endpoint)
            for row in rows
            for endpoint in ('begin_anchor', 'end_anchor')
        } - {None}
        for endpoint in ('begin_anchor', 'end_anchor'):
            if event.get(endpoint) is not None and event[
                    endpoint] not in anchors & member_anchors:
                raise ValueError(
                    'Unknown event anchor or anchor outside its members')
        member_ids = set(members)
        roots = sorted(
            (row for row in rows if not ancestors[row['id']] & member_ids),
            key=lambda row: (row['order'], row['id']))
        root_ids = {row['id'] for row in roots}
        for row in rows:
            if row['id'] in root_ids:
                continue
            owners = [
                root for root in roots if root['id'] in ancestors[row['id']]
            ]
            if len(owners) != 1 or owners[0]['kind'] != 'source_region':
                raise ValueError(
                    'Event absorbs an ambiguous or undeclared source member')
            parent = owners[0]
            compiler_path = [
                scope for scope in ancestors[row['id']]
                if _compiler_scope(indexed[scope]) and (
                    scope == parent['id'] or parent['id'] in ancestors[scope])
            ]
            if any(
                    _distinct_compiler_phase(row, indexed[scope],
                                             compute_sources)
                    for scope in compiler_path):
                raise ValueError(
                    'Compiler region hides a distinct execution phase')
            if row['role'] in BOUNDARY_ROLES and not _internal_native(
                    row, parent):
                raise ValueError('Event absorbs a required execution boundary')
        representative = roots[0]
        composite = event.get('role') == 'source_phase'
        if composite:
            if (inventory.get('capabilities',
                              {}).get('same_source_issue_span_v1') is not True
                    or len(roots) < 2 or len(roots) != len(rows)
                    or not _source_phase_members(roots, source_runs)
                    or event.get('native_roles') != sorted(
                        {row['role']
                         for row in roots}) or len(event['native_roles']) < 2
                    or event.get('region_basis')
                    != 'same_source_native_issue_phase'
                    or event.get('payload_fields')
                    or plan.get('record_contract', {}).get('requested_fields')
                    != list(CORE_FIELDS)):
                raise ValueError('Invalid composite source issue phase')
            if any(roots[0]['order'] < row['order'] < roots[-1]['order'] and
                   row['id'] not in member_ids and row['role'] != 'bookkeeping'
                   for row in indexed.values()):
                raise ValueError(
                    'Composite source phase skips intervening execution work')
        elif len(roots) > 1:
            key = _merge_key(representative)
            if key is None or any(_merge_key(row) != key for row in roots):
                raise ValueError(
                    'Event crosses a source, control or semantic boundary')
        if not composite and event.get('native_roles') is not None:
            raise ValueError(
                'Native roles are only declared for a composite phase')
        if (event.get('begin_anchor') != roots[0].get('begin_anchor')
                or event.get('end_anchor') != roots[-1].get('end_anchor')):
            raise ValueError(
                'Event endpoints do not enclose its declared members')
        if (event.get('semantics') != representative['semantics'] or
            (not composite and event.get('role') != representative['role'])):
            raise ValueError('Event changes the available measurement meaning')
        allowed_payload = representative.get('payload_fields', [])
        if any(field not in allowed_payload
               for field in event.get('payload_fields', [])):
            raise ValueError('Event requests an unavailable payload')
    return plan
