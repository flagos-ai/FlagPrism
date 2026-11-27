"""Finite selected-observer LLVM boundaries, including shared-end tuples.

Input is the typed index of the actual SDK-verified codegen input. These checks
establish LLVM placement/tuple facts for a lowering-family rule; they do not
independently prove native scheduling, hardware busy time or source-exclusive
cost. No operator names, source hashes, site numbers or block numbers select a
rule. Unsupported control/record shapes remain explicit per-site results.
"""
import re

_CLOCK = '_ZN4tops12global_timerEv'
_LOW_CLOCK = 'flagprism_gcu_clock_low32_v1'
_IDENTITY = 'flagprism_gcu_clock_identity_v1'
_DYNAMIC = -(1 << 31)


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _literal(bits, value):
    return bits, value & ((1 << bits) - 1), ()


def _atom(bits, name):
    return bits, 0, ((name, 1), )


def _scale(value, factor):
    bits, constant, terms = value
    mask = (1 << bits) - 1
    _need(
        not any(
            name.startswith('ssa:') and not (coefficient * factor & mask)
            for name, coefficient in terms),
        'Opaque LLVM value cannot prove a constant by scaling')
    return bits, constant * factor & mask, tuple(
        (name, coefficient * factor & mask) for name, coefficient in terms
        if coefficient * factor & mask)


def _add(left, right):
    _need(left[0] == right[0], 'LLVM integer expression widths differ')
    bits = left[0]
    mask = (1 << bits) - 1
    terms = dict(left[2])
    for name, coefficient in right[2]:
        previous = terms.get(name, 0)
        combined = (previous + coefficient) & mask
        _need(not (name.startswith('ssa:') and previous and not combined),
              'Opaque LLVM value cannot prove a constant by cancellation')
        terms[name] = combined
    _need(len(terms) <= 32, 'LLVM boundary expression exceeds term budget')
    return bits, (left[1] + right[1]) & mask, tuple(
        sorted((name, coefficient) for name, coefficient in terms.items()
               if coefficient))


class _Index:

    def __init__(self, report):
        _need(
            type(report) is dict and type(report.get('schema_version')) is int
            and report['schema_version'] in (1, 2)
            and report.get('status') == 'typed_sdk_llvm_structure_indexed',
            'Invalid typed GCU LLVM index')
        self.location_table = None
        self.location_origins_cache = {}
        if report['schema_version'] == 2:
            table = report.get('location_table')
            _need(
                report.get('location_encoding')
                == 'interned_exact_mlir_location_v1' and type(table) is list
                and len(table) <= 100000
                and all(type(text) is str for text in table)
                and sum(len(text.encode())
                        for text in table) <= 8 * 1024 * 1024,
                'Invalid interned LLVM location table')
            self.location_table = table
        blocks = report.get('blocks')
        _need(
            type(blocks) is list and 0 < len(blocks) <= 8192,
            'LLVM boundary block budget')
        self.blocks, self.definitions, self.types, self.pred = {}, {}, {}, {}
        self.work = 0
        for block in blocks:
            identity = block.get('id')
            _need(
                type(identity) is int and identity >= 0
                and identity not in self.blocks,
                'Invalid or duplicate LLVM block')
            self.blocks[identity] = block
            arguments = block.get('arguments')
            types = block.get('argument_types')
            _need(
                type(arguments) is list and type(types) is list
                and len(arguments) == len(types),
                'LLVM block argument types missing')
            for value, kind in zip(arguments, types):
                self.define(value, kind, None)
            rows = block.get('operations')
            _need(type(rows) is list and rows, 'Empty LLVM block')
            for position, row in enumerate(rows):
                if self.location_table is not None:
                    location_id = row.get('location_id')
                    _need(
                        type(location_id) is int
                        and 0 <= location_id < len(self.location_table)
                        and 'location' not in row,
                        'Invalid interned LLVM location reference')
                results, types = row.get('results'), row.get('result_types')
                _need(
                    type(results) is list and type(types) is list
                    and len(results) == len(types),
                    'LLVM result types missing')
                for value, kind in zip(results, types):
                    self.define(value, kind, (identity, position, row))
        _need(len(self.definitions) <= 250000, 'LLVM boundary value budget')
        _need(
            sum(len(b['operations']) for b in blocks) <= 100000,
            'LLVM boundary operation budget')
        self.pred = {identity: [] for identity in self.blocks}
        self.entry = report.get('entry_block')
        _need(
            type(self.entry) is int and self.entry in self.blocks,
            'Missing LLVM entry block')
        self.false_reachable = {}
        self.inferred_phases = {}
        for identity, block in self.blocks.items():
            for position, row in enumerate(block['operations']):
                _need(
                    type(row.get('operands')) is list and all(
                        type(v) is int and v in self.types
                        for v in row['operands']),
                    'LLVM operand does not belong to indexed function')
                successors = row.get('successors', [])
                _need(type(successors) is list, 'Invalid LLVM successors')
                if successors:
                    _need(position == len(block['operations']) - 1,
                          'Nonterminal LLVM transfer')
                marker = row.get('clock_marker')
                if marker is not None:
                    _need(
                        type(marker) is dict
                        and type(marker.get('site')) is int
                        and marker['site'] > 0
                        and type(marker.get('column')) is int
                        and 1 <= marker['column'] <= 4,
                        'Invalid typed LLVM clock marker')
                for number, edge in enumerate(successors):
                    target = edge.get('block')
                    _need(
                        type(target) is int and target in self.blocks,
                        'LLVM successor escapes indexed function')
                    values = edge.get('arguments')
                    formals = self.blocks[target]['arguments']
                    _need(
                        type(values) is list and len(values) == len(formals)
                        and all(
                            type(v) is int and v in self.types
                            and self.types[v] == self.types[a]
                            for v, a in zip(values, formals)),
                        'LLVM forwarded argument types differ')
                    self.pred[target].append((identity, number))
            terminal = block['operations'][-1]
            if terminal['operation'] == 'llvm.br':
                _need(
                    len(terminal.get('successors', [])) == 1
                    and terminal['operands']
                    == terminal['successors'][0]['arguments'],
                    'Invalid direct LLVM branch')
            elif terminal['operation'] == 'llvm.cond_br':
                edges = terminal.get('successors', [])
                _need(
                    len(edges) == 2 and terminal['operands']
                    and self.bits(terminal['operands'][0]) == 1
                    and terminal['operands'][1:]
                    == edges[0]['arguments'] + edges[1]['arguments'],
                    'Invalid conditional LLVM branch')
        _need(not self.pred[self.entry],
              'LLVM entry block has incoming control')

    def location_origins(self, row):
        if self.location_table is None:
            return _origins(row.get('location', ''))
        identity = row['location_id']
        if identity not in self.location_origins_cache:
            self.location_origins_cache[identity] = _origins(
                self.location_table[identity])
        return self.location_origins_cache[identity]

    def location_reference(self, row):
        if self.location_table is None:
            return dict(location=row.get('location'))
        # Reference the parent typed report's table; never expand per body op.
        return dict(location_id=row['location_id'])

    def infer_legacy_phases(self):
        """Recognize call roles without inventing debug locations or site IDs."""
        if any(
                row.get('clock_marker') is not None
                for block in self.blocks.values()
                for row in block['operations']):
            return False
        for block in self.blocks.values():
            rows = block['operations']
            timers = [
                row for row in rows
                if row.get('callee') in (_CLOCK, _LOW_CLOCK)
            ]
            identities = [
                row for row in rows if row.get('callee') == _IDENTITY
            ]
            if len(timers) != 1 or len(identities) != 1:
                continue
            if rows.index(timers[0]) >= rows.index(identities[0]):
                continue
            terminal = rows[-1]['operation']
            if terminal not in ('llvm.br', 'llvm.cond_br'):
                continue
            column = 1 if terminal == 'llvm.br' else 2
            self.inferred_phases[id(timers[0])] = dict(site=None,
                                                       column=column)
            self.inferred_phases[id(identities[0])] = dict(site=None,
                                                           column=column + 2)
        return True

    def marker(self, row):
        return row.get('clock_marker') or self.inferred_phases.get(id(row))

    def define(self, value, kind, definition):
        _need(
            type(value) is int and value >= 0 and value not in self.types
            and type(kind) is str and len(kind) <= 8192,
            'Invalid or duplicate LLVM SSA value')
        self.types[value] = kind
        self.definitions[value] = definition

    def tick(self):
        self.work += 1
        _need(self.work <= 1000000,
              'LLVM boundary analysis work budget exhausted')

    def bits(self, value):
        match = re.fullmatch(r'i(1|8|16|32|64)', self.types[value])
        return int(match[1]) if match else None

    def value(self, identity, env, active=()):
        self.tick()
        if identity in env:
            return env[identity]
        bits = self.bits(identity)
        _need(bits is not None,
              'Required LLVM boundary value is not a scalar integer')
        if identity in active or len(active) >= 64:
            return _atom(bits, 'ssa:' + str(identity))
        definition = self.definitions[identity]
        if definition is None:
            return _atom(bits, 'ssa:' + str(identity))
        row = definition[2]
        operands = row['operands']

        def get(value):
            return self.value(value, env, (*active, identity))

        op = row['operation']
        _need(
            op not in ('llvm.mlir.undef', 'llvm.mlir.poison', 'llvm.poison'),
            'Undefined or poison value in required LLVM boundary expression')
        if op == 'llvm.mlir.constant' and type(
                row.get('integer_constant')) is int:
            return _literal(bits, row['integer_constant'])
        if op in ('llvm.add', 'llvm.sub', 'llvm.mul') and len(operands) == 2:
            left, right = map(get, operands)
            if op == 'llvm.add':
                return _add(left, right)
            if op == 'llvm.sub':
                return _add(left, _scale(right, -1))
            if not right[2]:
                return _scale(left, right[1])
            if not left[2]:
                return _scale(right, left[1])
        if op in ('llvm.trunc', 'llvm.zext',
                  'llvm.sext') and len(operands) == 1:
            source = get(operands[0])
            _need(bits < source[0] if op == 'llvm.trunc' else bits > source[0],
                  'Invalid LLVM integer cast widths')
            if not source[2]:
                number = source[1]
                if op == 'llvm.sext' and number & (1 << (source[0] - 1)):
                    number -= 1 << source[0]
                return _literal(bits, number)
            if bits <= source[0]:
                return bits, source[1] & ((1 << bits) - 1), source[2]
        if op == 'llvm.lshr' and len(operands) == 2:
            source, count = map(get, operands)
            if not count[2] and count[1] == 32 and source[0] == 64:
                for role in ('begin', 'end'):
                    if source == _atom(64, role + ':clock'):
                        return _atom(bits, role + ':high')
            if not source[2] and not count[2] and count[1] < source[0]:
                return _literal(bits, source[1] >> count[1])
        return _atom(bits, 'ssa:' + str(identity))

    def edges(self, block, env):
        row = self.blocks[block]['operations'][-1]
        op, edges = row['operation'], row.get('successors', [])
        if op == 'llvm.br':
            _need(
                len(edges) == 1 and row['operands'] == edges[0]['arguments'],
                'Invalid direct LLVM branch')
            return [(edges[0], dict(env))]
        _need(
            op == 'llvm.cond_br' and len(edges) == 2
            and row['operands'] == [row['operands'][0]] +
            edges[0]['arguments'] + edges[1]['arguments'],
            'Unsupported LLVM boundary control')
        condition = row['operands'][0]
        _need(self.bits(condition) == 1, 'LLVM branch condition is not i1')
        value = self.value(condition, env)
        choices = [0 if value[1] else 1] if not value[2] else [0, 1]
        result = []
        for number in choices:
            selected = dict(env)
            selected[condition] = _literal(1, number == 0)
            result.append((edges[number], selected))
        return result

    def forward(self, edge, env):
        current = dict(env)
        for formal, actual in zip(self.blocks[edge['block']]['arguments'],
                                  edge['arguments']):
            if self.bits(formal) is not None:
                current[formal] = self.value(actual, env)
        return current

    def clock(self, row, env, role, column):
        _need(
            row['operation'] == 'llvm.call' and not row['operands']
            and len(row['results']) == 1, 'Invalid generated clock call')
        value = row['results'][0]
        if column in (1, 2):
            if row.get('callee') == _LOW_CLOCK:
                _need(self.bits(value) == 32, 'Low counter marker is not i32')
                env[value] = _atom(32, role + ':clock')
            else:
                _need(
                    row.get('callee') == _CLOCK and self.bits(value) == 64,
                    'Counter marker is not the SDK timer call')
                env[value] = _atom(64, role + ':clock')
        else:
            _need(
                row.get('callee') == _IDENTITY and self.bits(value) == 32,
                'Identity marker is not the SDK identity call')
            env[value] = _atom(32, role + ':identity')

    def pointer(self, value, env, depth=0):
        self.tick()
        _need(depth < 32, 'LLVM record pointer exceeds depth budget')
        definition = self.definitions[value]
        if definition is not None and definition[2][
                'operation'] == 'llvm.getelementptr':
            row = definition[2]
            indices = row.get('constant_indices')
            _need(
                row.get('element_type') == 'i32' and type(indices) is list
                and len(indices) == 1, 'Record GEP is not one i32 index')
            if indices[0] == _DYNAMIC:
                _need(len(row['operands']) == 2, 'Invalid dynamic record GEP')
                offset = self.value(row['operands'][1], env)
            else:
                _need(
                    len(row['operands']) == 1 and type(indices[0]) is int,
                    'Invalid constant record GEP')
                offset = _literal(32, indices[0])
            _need(offset[0] == 32, 'Record index is not i32')
            base = row['operands'][0]
            # An existing descriptor/header GEP can have another element type;
            # retain it as the common base, not as a guessed byte displacement.
            parent = self.definitions[base]
            if parent is not None and parent[2][
                    'operation'] == 'llvm.getelementptr' and parent[2].get(
                        'element_type') == 'i32':
                root, previous = self.pointer(base, env, depth + 1)
                return root, _add(previous, offset)
            return base, offset
        raise ValueError('Record store has no typed i32 GEP')


def _origins(location):
    return set((path, int(line)) for path, line in re.findall(
        r'"((?:[^"\\\n]|\\.)*)":(\d+):\d+', location))


def _membership_origins(site):
    membership = site.get('source_membership')
    if membership is None:
        return set(), []
    _need(
        type(membership) is dict
        and type(membership.get('schema_version')) is int
        and membership['schema_version'] == 1,
        'Invalid original execution source-membership schema')
    if membership.get('status') != 'original_execution_members_indexed':
        return set(), []
    members = membership.get('members')
    _need(
        type(members) is list and len(members) <= 8192,
        'Original execution source-member budget exceeded')
    origins, ids, indices = set(), set(), set()
    for member in members:
        _need(
            type(member) is dict and type(member.get('operation_index')) is int
            and member['operation_index'] >= 0
            and member['operation_index'] not in indices,
            'Invalid or duplicate original execution member')
        indices.add(member['operation_index'])
        op_id = member.get('source_op_id')
        _need(
            type(op_id) is int and 0 <= op_id <= 0x7fffffff
            and type(member.get('scope_id')) is int
            and member['scope_id'] >= 0,
            'Invalid original source operation identity')
        if op_id:
            ids.add(op_id)
        path, line = member.get('file'), member.get('line')
        if path is not None:
            _need(
                type(path) is str and len(path) <= 4096 and type(line) is int
                and line >= 0, 'Invalid original source member coordinate')
            if path not in ('', '-', '<unknown>') and line > 0:
                origins.add((path, line))
    return origins, sorted(ids)


def _body_family(index, site, rows, *, legacy=False):
    prefix = {
        'memref_ext.slice_start': 'tops_slice_async_',
        'memref_ext.slice_pad_start': 'tops_slice_pad_async_',
        'memref_ext.slice_deslice_start': 'tops_slice_deslice_async_',
        'memref_ext.deslice_start': 'tops_deslice_async_',
        'memref_ext.memset_start': 'tops_memset_async_',
        'memref_ext.transpose_start': 'tops_transpose_async_',
        'memref_ext.broadcast_start': 'tops_broadcast_async_',
        'memref.dma_start': 'tops_memcpy_async',
        'memref.dma_wait': 'tops_wait_dte',
        'gcu.matmul': 'tops_addmm_',
        'gpu.barrier': 'tops_syncthreads',
    }.get(site.get('operation'))
    origins = _origins(site.get('location', ''))
    member_origins, _ = _membership_origins(site)
    origins.update(member_origins)
    _need(
        origins and all(path not in ('', '-', '<unknown>') and line > 0
                        for path, line in origins),
        'No original source origin for selected observer')
    matching = list(rows) if legacy else [(block, position, row)
                                          for block, position, row in rows
                                          if origins
                                          & index.location_origins(row)]

    if prefix:
        matching = [(b, p, r) for b, p, r in matching
                    if r.get('callee', '').startswith(prefix)]
        family = 'primitive_issue_or_wait'
    elif ((site.get('operation') == 'gcu.border' and site.get('kind') == 5)
          or site.get('context_role') == 'source_math'):
        matching = [
            (b, p, r) for b, p, r in matching
            if r['operation'] in ('llvm.load', 'llvm.store', 'llvm.fadd',
                                  'llvm.fsub', 'llvm.fmul', 'llvm.fdiv',
                                  'llvm.call') and r.get('callee') not in (
                                      _CLOCK, _LOW_CLOCK, _IDENTITY)
        ]
        if legacy:
            sdk_calls = [
                item for item in matching if re.fullmatch(
                    r'tops_(?:mac|floordivf|remsi|vector_step|cvt|select|broadcast|sqrt|extf|truncf|add)_[A-Za-z0-9_]+',
                    item[2].get('callee', ''))
            ]
            direct_math = any(
                item[2]['operation'] in ('llvm.fadd', 'llvm.fsub', 'llvm.fmul',
                                         'llvm.fdiv') for item in matching)
            memory = {item[2]['operation'] for item in matching}
            _need(
                sdk_calls
                or (direct_math and {'llvm.load', 'llvm.store'} <= memory),
                'Legacy fusion bracket has no typed compute body')
        family = ('paired_source_math_context'
                  if site.get('context_role') == 'source_math' else
                  'paired_reduction_observer_body' if site.get('phase_class')
                  == 5 else 'paired_fusion_observer_body')
    else:
        raise ValueError(
            'Source primitive is outside finite LLVM boundary families')
    _need(matching, 'No original source body/caller in selected clock bracket')
    return family, [
        dict(block=b,
             operation=p,
             name=r['operation'],
             callee=r.get('callee'),
             **index.location_reference(r)) for b, p, r in matching
    ]


def _record(index, block, position, env, site, capacity, sites=None):
    rows = index.blocks[block]['operations']
    identity_seen = False
    columns = []
    for row in rows[position:]:
        marker = index.marker(row)
        if marker:
            _need(marker['column'] in (2, 4),
                  'Another begin enters end-record path')
            index.clock(row, env, 'end', marker['column'])
            columns.append((marker['site'], marker['column']))
            identity_seen |= marker['column'] == 4
        else:
            _need(
                row['operation']
                in ('llvm.trunc', 'llvm.lshr', 'llvm.load', 'llvm.icmp',
                    'llvm.add', 'llvm.select', 'llvm.store', 'llvm.cond_br'),
                'Original effect or unsupported operation follows end counter')
    _need(identity_seen, 'End counter has no matching physical identity')
    _need(
        len(columns) == 2 and columns[0][1] == 2 and columns[1][1] == 4
        and columns[0][0] == columns[1][0],
        'End counter and identity markers differ')
    terminal = rows[-1]
    _need(
        terminal['operation'] == 'llvm.cond_br'
        and len(terminal.get('successors', [])) == 2,
        'End-record capacity diamond is missing')
    predicate = index.definitions[terminal['operands'][0]]
    _need(predicate is not None, 'Capacity predicate has no definition')
    compare = predicate[2]
    _need(
        compare['operation'] == 'llvm.icmp'
        and compare.get('predicate') == 'ult'
        and len(compare['operands']) == 2,
        'Record capacity is not an unsigned bound')
    sequence = index.value(compare['operands'][0], env)
    _need(
        index.value(compare['operands'][1], env) == _literal(32, capacity),
        'Record capacity differs from manifest')
    source = index.definitions[compare['operands'][0]]
    _need(
        source is not None and source[0] == block and source[1] >= position
        and source[2]['operation'] == 'llvm.load'
        and index.bits(compare['operands'][0]) == 32,
        'Record sequence is not the actual attempted-count load')
    updates = [
        row for row in rows[position:] if row['operation'] == 'llvm.store'
    ]
    _need(
        len(updates) == 1 and len(updates[0]['operands']) == 2
        and updates[0]['operands'][1] == source[2]['operands'][0],
        'End block writes outside its attempted-count status word')
    update = index.definitions[updates[0]['operands'][0]]
    _need(
        update is not None and update[2]['operation'] == 'llvm.select'
        and len(update[2]['operands']) == 3,
        'Attempted-count update is not the saturating protocol')
    condition, saturated, incremented = update[2]['operands']
    saturating_compare = index.definitions[condition]
    _need(
        saturating_compare is not None
        and saturating_compare[2]['operation'] == 'llvm.icmp'
        and saturating_compare[2].get('predicate') == 'eq',
        'Attempted-count saturation comparison is missing')
    comparison_values = [
        index.value(v, env) for v in saturating_compare[2]['operands']
    ]
    _need(
        len(comparison_values) == 2 and sequence in comparison_values
        and _literal(32, 0x7fffffff) in comparison_values
        and index.value(saturated, env) == sequence
        and index.value(incremented, env) == _add(sequence, _literal(32, 1)),
        'Attempted-count update reuses or changes the record sequence')
    normal, full = terminal['successors']
    current = index.forward(normal, env)
    tail = normal['block']
    tail_rows = index.blocks[tail]['operations']
    _need(
        tail_rows[-1]['operation'] == 'llvm.br'
        and len(tail_rows[-1].get('successors', [])) == 1
        and tail_rows[-1]['successors'][0]['block'] == full['block'],
        'Record/full paths do not rejoin before the next execution')
    stores = []
    for offset, row in enumerate(tail_rows[:-1]):
        index.tick()
        _need(
            not row.get('successors') and not index.marker(row)
            and row['operation']
            in ('llvm.add', 'llvm.sub', 'llvm.mul', 'llvm.trunc', 'llvm.lshr',
                'llvm.shl', 'llvm.and', 'llvm.or', 'llvm.sext', 'llvm.zext',
                'llvm.ptrtoint', 'llvm.addrspacecast', 'llvm.load',
                'llvm.extractvalue', 'llvm.getelementptr',
                'llvm.mlir.constant', 'llvm.icmp', 'llvm.select',
                'llvm.store'), 'Unknown effect in record block')
        if row['operation'] == 'llvm.addrspacecast':
            _need(
                len(row['operands']) == 1 and len(row['results']) == 1 and all(
                    re.fullmatch(r'!llvm\.ptr(?:<\d+>)?', kind)
                    for kind in (index.types[row['operands'][0]],
                                 index.types[row['results'][0]])),
                'Record address-space cast is not a typed pointer conversion')
        if row['operation'] == 'llvm.store':
            _need(
                len(row['operands']) == 2
                and index.bits(row['operands'][0]) == 32,
                'Record field is not an i32 store')
            stores.append((index.pointer(row['operands'][1], current),
                           index.value(row['operands'][0], current), offset))
    record_words = len(stores)
    _need(record_words in (12, 32),
          'Record block does not write one complete record')
    magic = [
        address for address, value, _ in stores
        if value == _literal(32, 0x46504733)
    ]
    _need(len(magic) == 1, 'Missing or ambiguous record magic')
    base, start = magic[0]
    header_words = site.get('header_words', 8) if site is not None else next(
        iter(sites.values())).get('header_words', 8)
    expected_start = _add(_scale(sequence, record_words),
                          _literal(32, header_words))
    _need(start == expected_start, 'Record slot differs from guarded sequence')
    fields = {}
    for (root, address), value, operation in stores:
        _need(root == base and address[2] == start[2],
              'Record field has an unbound alias')
        offset = (address[1] - start[1]) & 0xffffffff
        _need(offset < record_words and offset not in fields,
              'Overlapping or foreign record field')
        fields[offset] = (value, operation)
    discovered = site is None
    if discovered:
        identity = fields[1][0]
        _need(
            identity[0] == 32 and not identity[2] and sites is not None
            and identity[1] in sites,
            'Record site is not a literal member of the producer manifest')
        site = sites[identity[1]]
    _need(
        site.get('record_words', 32) == record_words,
        'Record word count differs from manifest')
    required = {
        0:
        _literal(32, 0x46504733),
        1:
        _literal(32, site['id']),
        2:
        sequence,
        3:
        _literal(32, site['kind']),
        4:
        _atom(32, 'begin:clock'),
        5:
        _literal(32, 0) if site.get('clock_encoding') == 'low32_anchored_v1'
        else _atom(32, 'begin:high'),
        6:
        _atom(32, 'end:clock'),
        7:
        _literal(32, 0) if site.get('clock_encoding') == 'low32_anchored_v1'
        else _atom(32, 'end:high'),
        (18 if record_words == 32 else 8):
        _atom(32, 'begin:identity'),
        (19 if record_words == 32 else 9):
        _atom(32, 'end:identity'),
        (30 if record_words == 32 else 10):
        _literal(32, 0x55543033),
        (31 if record_words == 32 else 11):
        _literal(32, 0x46504743)
    }
    if record_words == 32:
        required.pop(
            30)  # Historical v3 proof did not require its navigation seal.
        required[8] = _atom(32, 'end:identity')
    _need(all(fields[word][0] == value for word, value in required.items()),
          'Site/begin/end/identity tuple does not reach this record')
    result = dict(end_block=block,
                  record_block=tail,
                  join_block=full['block'],
                  field_refs={
                      str(word): dict(block=tail, operation=fields[word][1])
                      for word in required
                  },
                  sequence_value=compare['operands'][0])
    if discovered:
        result['observed_site_id'] = site['id']
    return result


def _selection(index, begin, edge):
    """Accept direct or merged selected diamonds, using actual incoming tuples.

    A previous selected record diamond can precede this reader. The join still
    receives either this reader's fresh tuple or the invariant selector's zero
    tuple. False-selector reachability checks every function entry path rather
    than assuming that an absent immediate guard means an unconditional read.
    """
    guards, selectors = [], set()
    low32 = any(
        row.get('callee') == _LOW_CLOCK
        for row in index.blocks[begin]['operations'])
    tuple_sizes = (2, 3) if low32 else (3, )
    for predecessor, number in index.pred[edge['block']]:
        if predecessor == begin:
            continue
        row = index.blocks[predecessor]['operations'][-1]
        _need(
            row['operation'] == 'llvm.cond_br' and number == 1
            and len(row.get('successors', [])) == 2,
            'Body has an incoming path that bypasses its fresh begin tuple')
        excluded = row['successors'][number]
        _need(
            len(excluded['arguments']) == len(edge['arguments'])
            and len(excluded['arguments']) in tuple_sizes and all(
                index.value(value, {}) == _literal(32, 0)
                for value in excluded['arguments']),
            'Unselected body path has a nonzero begin tuple')
        selectors.add(row['operands'][0])
        guards.append(predecessor)
    _need(guards and len(selectors) == 1,
          'Body has ambiguous observer selection')
    selector = selectors.pop()
    definition = index.definitions[selector]
    _need(
        index.bits(selector) == 1
        and (selector in index.blocks[index.entry]['arguments']
             or definition is not None and definition[0] == index.entry),
        'Observer selector is not an entry-invariant i1 value')
    if selector not in index.false_reachable:
        visited, pending = set(), [index.entry]
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            index.tick()
            visited.add(current)
            row = index.blocks[current]['operations'][-1]
            successors = row.get('successors', [])
            if row['operation'] == 'llvm.cond_br' and row['operands'][
                    0] == selector:
                successors = successors[1:2]
            pending.extend(item['block'] for item in successors)
        index.false_reachable[selector] = visited
    _need(begin not in index.false_reachable[selector],
          'Begin counter can execute for an unselected observer')
    return selector, guards


def _region(index, site, block, capacity, sites=None):
    rows = index.blocks[block]['operations']
    _need(rows[-1]['operation'] == 'llvm.br',
          'Begin reader does not rejoin the body')
    edge = rows[-1]['successors'][0]
    selector, guards = _selection(index, block, edge)
    env = {selector: _literal(1, 1)}
    begin_columns = []
    for row in rows[:-1]:
        marker = index.marker(row)
        if marker:
            _need(
                marker.get('site')
                in (None, site['id'] if site is not None else None)
                and marker.get('column') in (1, 3),
                'Begin marker/site differs')
            begin_columns.append(marker['column'])
            index.clock(row, env, 'begin', marker['column'])
        else:
            _need(
                row['operation']
                in ('llvm.trunc', 'llvm.lshr', 'llvm.mlir.constant'),
                'Begin diamond contains unexpected effects')
    _need(begin_columns == [1, 3], 'Begin counter/identity order differs')
    low32 = any(row.get('callee') == _LOW_CLOCK for row in rows)
    expected_tuple = [_atom(32, 'begin:clock'), _atom(32, 'begin:identity')]
    if not low32 or len(edge['arguments']) == 3:
        expected_tuple.insert(
            1,
            _literal(32, 0) if low32 else _atom(32, 'begin:high'))
    _need([index.value(value, env)
           for value in edge['arguments']] == expected_tuple,
          'Selected and zero tuples do not rejoin the same body')
    pending = [(edge['block'], index.forward(edge, env), (), [])]
    outcomes, observed_sites = [], set()
    while pending:
        _need(len(pending) + len(outcomes) <= 128, 'LLVM boundary path budget')
        current, state, visited, body = pending.pop()
        index.tick()
        _need(current not in visited and len(visited) < 512,
              'Cycle or excessive path inside the selected clock bracket')
        visited = (*visited, current)
        body = list(body)
        found = False
        for position, row in enumerate(index.blocks[current]['operations']):
            index.tick()
            marker = index.marker(row)
            if marker:
                _need(
                    marker.get('column') == 2,
                    'Another marker interrupts selected body')
                record = _record(index,
                                 current,
                                 position,
                                 dict(state),
                                 site,
                                 capacity,
                                 sites=sites)
                actual_site = site if site is not None else sites[record.pop(
                    'observed_site_id')]
                observed_sites.add(actual_site['id'])
                family, references = _body_family(index,
                                                  actual_site,
                                                  body,
                                                  legacy=bool(
                                                      index.inferred_phases))
                outcomes.append(
                    dict(**record,
                         family=family,
                         body_refs=references,
                         body_blocks=list(visited)))
                found = True
                break
            _need(
                row.get('callee') not in (_CLOCK, _LOW_CLOCK, _IDENTITY),
                'Unclassified clock interrupts selected body')
            if row['operation'] not in ('llvm.br', 'llvm.cond_br'):
                body.append((current, position, row))
        if not found:
            for next_edge, next_state in index.edges(current, state):
                pending.append((next_edge['block'],
                                index.forward(next_edge,
                                              next_state), visited, body))
    _need(outcomes, 'Selected begin has no complete end-record path')
    _need(
        len(observed_sites) == 1,
        'One begin reaches different producer sites on selected paths')
    if site is None:
        site = sites[next(iter(observed_sites))]
    result = dict(site_id=site['id'],
                  status='llvm_observer_boundary_checked',
                  selection_value=selector,
                  selection_guards=guards,
                  begin_block=block,
                  origin=site.get('location'),
                  operation=site.get('operation'),
                  paths=outcomes,
                  native_schedule_qualified=False,
                  source_exclusive_cost_qualified=False)
    member_origins, source_ids = _membership_origins(site)
    if member_origins:
        result['source_membership'] = dict(
            source_op_ids=source_ids,
            coordinates=[
                dict(file=path, line=line)
                for path, line in sorted(member_origins)
            ],
            producer_source_identity_required=True)
    try:
        result['loop'] = _loop(index, result)
    except ValueError as error:
        result['loop'] = dict(status='unverified', reason=str(error))
    return result


def _trip_fields(index, trip):
    """Separate a literal iteration bound from a runtime-input witness."""
    value = index.value(trip, {})
    if value[2]:
        return dict(status='llvm_runtime_iteration_checked',
                    runtime_trip_value=trip)
    definition = index.definitions[trip]
    _need(
        definition is not None
        and definition[2]['operation'] == 'llvm.mlir.constant',
        'Constant loop trip must be an actual literal definition')
    _need(0 < value[1] < 1 << (value[0] - 1),
          'Constant loop trip must be positive and non-wrapping')
    return dict(status='llvm_constant_iteration_checked',
                constant_trip_value=trip,
                constant_trip_count=value[1],
                runtime_input_qualified=False)


def _direct_loop(index, region):
    """Check the finite header/body/record/latch family, not arbitrary loops."""
    joins = {path['join_block'] for path in region['paths']}
    _need(len(joins) == 1, 'Region has multiple loop/continuation joins')
    latch = joins.pop()
    visited, pending = set(), [latch]
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        index.tick()
        visited.add(current)
        pending.extend(edge['block']
                       for edge in index.blocks[current]['operations'][-1].get(
                           'successors', []))
    if region['begin_block'] not in visited:
        bracket = {
            block
            for path in region['paths']
            for block in (*path['body_blocks'], path['end_block'],
                          path['record_block'])
        }
        _need(not visited.intersection(bracket),
              'Continuation repeats the body or record without a fresh begin')
        return dict(status='no_enclosing_runtime_loop')
    row = index.blocks[latch]['operations'][-1]
    _need(
        row['operation'] == 'llvm.br' and len(row.get('successors', [])) == 1,
        'Loop continuation is outside the finite latch family')
    back = row['successors'][0]
    header = back['block']
    guard_list = region['selection_guards']
    _need(len(guard_list) == 1, 'Loop selection has multiple external guards')
    guard = guard_list[0]
    decision = index.blocks[header]['operations'][-1]
    _need(
        decision['operation'] == 'llvm.cond_br'
        and len(decision.get('successors', [])) == 2
        and decision['successors'][0]['block'] == guard,
        'Loop header does not enter the selected-body guard')
    comparison = index.definitions[decision['operands'][0]]
    _need(comparison is not None and comparison[0] == header,
          'Runtime loop comparison is not in its header')
    compare = comparison[2]
    _need(
        compare['operation'] == 'llvm.icmp'
        and compare.get('predicate') in ('slt', 'ult')
        and len(compare['operands']) == 2,
        'Runtime loop trip comparison is outside the finite family')
    induction, trip = compare['operands']
    formals = index.blocks[header]['arguments']
    _need(induction in formals and index.bits(induction) in (32, 64),
          'Loop induction is not an integer header argument')
    trip_value = index.value(trip, {})
    trip_fields = _trip_fields(index, trip)
    trip_definition = index.definitions[trip]
    _need(
        not trip_value[2] or trip in index.blocks[index.entry]['arguments']
        or (trip_definition is not None and trip_definition[0] == index.entry),
        'Runtime trip bound is not entry-invariant')
    number = formals.index(induction)
    bits = index.bits(induction)
    token = _atom(bits, 'loop:iteration')
    _need(
        index.value(back['arguments'][number],
                    {induction: token}) == _add(token, _literal(bits, 1)),
        'Loop latch does not forward the next induction value')
    initial = []
    for predecessor, edge_number in index.pred[header]:
        if predecessor == latch:
            continue
        edge = index.blocks[predecessor]['operations'][-1]['successors'][
            edge_number]
        _need(
            index.value(edge['arguments'][number], {}) == _literal(bits, 0),
            'Loop entry does not initialize its induction')
        _need(
            predecessor not in visited,
            'Loop continuation can reset induction through an initial entry')
        initial.append(predecessor)
    _need(initial, 'Runtime loop has no initial entry')
    selector = region['selection_value']
    end_blocks = {path['end_block'] for path in region['paths']}
    todo = [(guard, {selector: _literal(1, 1)}, (), False, False)]
    iteration_blocks, paths = set(), 0
    while todo:
        _need(len(todo) <= 128, 'Loop path budget exceeded')
        current, state, previous, begun, ended = todo.pop()
        index.tick()
        _need(
            current != header and current not in previous
            and len(previous) < 512,
            'Loop iteration bypasses the declared latch or contains another cycle'
        )
        iteration_blocks.add(current)
        if current == region['begin_block']:
            _need(not begun,
                  'Loop reuses or repeats its begin reader before the latch')
            begun = True
        if current in end_blocks:
            _need(begun and not ended,
                  'Loop end is not paired with this iteration begin')
            ended = True
        if current == latch:
            _need(begun and ended, 'Selected loop path bypasses begin or end')
            paths += 1
            continue
        for edge, next_state in index.edges(current, state):
            todo.append((edge['block'], index.forward(edge, next_state),
                         (*previous, current), begun, ended))
    _need(paths, 'Loop has no checked iteration path')
    _need(
        decision['successors'][1]['block'] not in iteration_blocks
        and decision['successors'][1]['block'] != header,
        'Loop exit reenters the declared iteration')
    for current in iteration_blocks:
        for predecessor, number in index.pred[current]:
            if predecessor in iteration_blocks:
                continue
            if predecessor == header and current == guard and number == 0:
                continue
            source = index.blocks[predecessor]['operations'][-1]
            if source['operation'] == 'llvm.cond_br' and source['operands'][
                    0] == selector and number == 1:
                continue
            raise ValueError('External entry into the declared loop iteration')
    return dict(trip_fields,
                header=header,
                latch=latch,
                exit_block=decision['successors'][1]['block'],
                initial_blocks=initial,
                induction_value=induction,
                body_blocks=sorted(iteration_blocks),
                selected_paths=paths,
                source_iteration_id_qualified=False)


def _natural_loops(index):
    if hasattr(index, 'natural_loop_cache'):
        return index.natural_loop_cache
    successors = {
        block: [
            edge['block']
            for edge in rows['operations'][-1].get('successors', [])
        ]
        for block, rows in index.blocks.items()
    }
    reachable, pending = set(), [index.entry]
    while pending:
        current = pending.pop()
        if current in reachable:
            continue
        index.tick()
        reachable.add(current)
        pending.extend(successors[current])
    _need(
        len(reachable) * len(reachable) <= 2097152,
        'Runtime loop dominance set budget exceeded')
    dominators = {
        block: {block} if block == index.entry else set(reachable)
        for block in reachable
    }
    changed = True
    while changed:
        changed = False
        for block in sorted(reachable):
            if block == index.entry:
                continue
            index.tick()
            incoming = [
                dominators[p] for p, _ in index.pred[block] if p in reachable
            ]
            value = {block
                     } | (set.intersection(*incoming) if incoming else set())
            if value != dominators[block]:
                dominators[block] = value
                changed = True
    loops = {}
    for latch in sorted(reachable):
        for header in successors[latch]:
            if header not in dominators[latch]:
                continue
            body, pending = {header}, [latch]
            while pending:
                current = pending.pop()
                if current in body:
                    continue
                index.tick()
                body.add(current)
                pending.extend(p for p, _ in index.pred[current]
                               if p in reachable)
            item = loops.setdefault(
                header, dict(header=header, latches=set(), blocks=set()))
            item['latches'].add(latch)
            item['blocks'].update(body)
    index.loop_dominators = dominators
    index.natural_loop_cache = list(loops.values())
    return index.natural_loop_cache


def _structured_loop(index, region):
    """Finite single-header/latch iteration with intervening observer diamonds.

    State propagation merges equivalent (block, begun, ended) states. Inner
    control cycles may not repeat either endpoint; this does not prove liveness
    or recover source iteration IDs.
    """
    begin = region['begin_block']
    ends = {path['end_block'] for path in region['paths']}
    candidates = [
        item for item in _natural_loops(index)
        if begin in item['blocks'] and ends <= item['blocks']
    ]
    _need(candidates, 'No finite runtime loop contains this complete bracket')
    candidate = min(candidates, key=lambda item: len(item['blocks']))
    header, body = candidate['header'], candidate['blocks']
    _need(
        len(candidate['latches']) == 1,
        'Runtime loop has multiple/reset induction backedges')
    latch = next(iter(candidate['latches']))
    decision = index.blocks[header]['operations'][-1]
    _need(decision['operation'] == 'llvm.cond_br',
          'Runtime loop header has no conditional trip guard')
    comparison = index.definitions[decision['operands'][0]]
    _need(comparison is not None and comparison[0] == header,
          'Runtime loop comparison is not in its header')
    compare = comparison[2]
    _need(
        compare['operation'] == 'llvm.icmp'
        and compare.get('predicate') in ('slt', 'ult')
        and len(compare['operands']) == 2,
        'Runtime loop trip comparison is outside the finite family')
    induction, trip = compare['operands']
    formals = index.blocks[header]['arguments']
    _need(induction in formals and index.bits(induction) in (32, 64),
          'Runtime induction is not a header integer argument')
    trip_definition = index.definitions[trip]
    trip_fields = _trip_fields(index, trip)
    _need(
        not index.value(trip, {})[2]
        or (trip in index.blocks[index.entry]['arguments']
            or trip_definition is not None and trip_definition[0] not in body
            and trip_definition[0] in index.loop_dominators[header]),
        'Runtime trip is not a nonconstant loop-entry-invariant value')
    true_edge, false_edge = decision['successors']
    _need(true_edge['block'] in body and false_edge['block'] not in body,
          'Runtime loop exit reenters the declared iteration')
    back = index.blocks[latch]['operations'][-1]
    _need(
        back['operation'] == 'llvm.br'
        and back['successors'][0]['block'] == header,
        'Runtime latch is not a direct header backedge')
    bits, number = index.bits(induction), formals.index(induction)
    token = _atom(bits, 'loop:iteration')
    _need(
        index.value(back['successors'][0]['arguments'][number],
                    {induction: token}) == _add(token, _literal(bits, 1)),
        'Runtime latch does not advance induction exactly once')
    initial = []
    for predecessor, edge_number in index.pred[header]:
        if predecessor == latch:
            continue
        _need(predecessor not in body,
              'Runtime loop can reset induction internally')
        edge = index.blocks[predecessor]['operations'][-1]['successors'][
            edge_number]
        _need(
            index.value(edge['arguments'][number], {}) == _literal(bits, 0),
            'Runtime initial induction is not zero')
        initial.append(predecessor)
    _need(initial, 'Runtime loop has no initial entry')
    reachable, pending = set(), [header]
    while pending:
        current = pending.pop()
        if current in reachable:
            continue
        index.tick()
        reachable.add(current)
        pending.extend(edge['block']
                       for edge in index.blocks[current]['operations'][-1].get(
                           'successors', []))
    _need(
        not reachable.intersection(initial),
        'Runtime loop continuation can reset induction through initial entry')
    for block in body - {header}:
        _need(all(predecessor in body for predecessor, _ in index.pred[block]),
              'External entry into runtime loop body')
    selector = region['selection_value']
    protected = {begin} | {
        block
        for path in region['paths']
        for block in (*path['body_blocks'], path['record_block'])
    }
    adjacency, reverse = {}, {}
    pending = [true_edge['block']]
    while pending:
        block = pending.pop()
        if block in adjacency:
            continue
        index.tick()
        _need(block in body and block != header,
              'Selected iteration bypasses the declared latch')
        edges = [] if block == latch else [
            edge['block']
            for edge, _ in index.edges(block, {selector: _literal(1, 1)})
        ]
        adjacency[block] = edges
        for target in edges:
            reverse.setdefault(target, []).append(block)
        pending.extend(edges)
    # Two finite DFS passes identify actual strongly connected components;
    # merely checking DFS backedges can miss a protected node in the same SCC.
    seen, order, pending = set(), [], [(true_edge['block'], False)]
    while pending:
        block, leaving = pending.pop()
        index.tick()
        if leaving:
            order.append(block)
            continue
        if block in seen:
            continue
        seen.add(block)
        pending.append((block, True))
        pending.extend((target, False) for target in adjacency[block])
    seen = set()
    for root in reversed(order):
        if root in seen:
            continue
        component, pending = set(), [root]
        while pending:
            block = pending.pop()
            if block in seen:
                continue
            index.tick()
            seen.add(block)
            component.add(block)
            pending.extend(reverse.get(block, []))
        cyclic = len(component) > 1 or root in adjacency[root]
        _need(not (cyclic and protected.intersection(component)),
              'Runtime control repeats a bracket or record before its latch')

    visited, pending, terminal = set(), [(true_edge['block'], False, False)
                                         ], set()
    while pending:
        block, begun, ended = pending.pop()
        index.tick()
        state = (block, begun, ended)
        if state in visited:
            continue
        _need(len(visited) < 32768, 'Runtime loop state budget exceeded')
        visited.add(state)
        _need(block in body and block != header,
              'Selected iteration bypasses the declared latch')
        if block == begin:
            _need(not begun and not ended,
                  'Runtime loop repeats a begin before its latch')
            begun = True
        if block in ends:
            _need(begun and not ended,
                  'Runtime end is not paired with a fresh begin')
            ended = True
        if block == latch:
            _need(begun and ended,
                  'Selected runtime path bypasses begin or end')
            terminal.add((block, begun, ended))
            continue
        for edge, _ in index.edges(block, {selector: _literal(1, 1)}):
            pending.append((edge['block'], begun, ended))
    _need(terminal, 'Runtime iteration has no checked latch state')
    return dict(trip_fields,
                rule='single_header_latch_observer_state',
                header=header,
                latch=latch,
                exit_block=false_edge['block'],
                initial_blocks=initial,
                induction_value=induction,
                body_blocks=sorted(body),
                selected_terminal_states=len(terminal),
                checked_states=len(visited),
                source_iteration_id_qualified=False,
                termination_qualified=False)


def _loop(index, region):
    try:
        return _direct_loop(index, region)
    except ValueError as original:
        try:
            return _structured_loop(index, region)
        except ValueError:
            raise original


def analyze_regions(report, manifest):
    """Check every selected site independently; no cached qualification is read."""
    index = _Index(report)
    _need(
        type(manifest) is dict and type(manifest.get('sites')) is list
        and 0 < len(manifest['sites']) <= 512
        and type(manifest.get('capacity')) is int
        and 0 < manifest['capacity'] <= 1048576, 'Invalid GCU region manifest')
    legacy = index.infer_legacy_phases()
    sites, starts, legacy_starts = {}, {}, []
    for site in manifest['sites']:
        _need(
            type(site) is dict and type(site.get('id')) is int
            and site['id'] > 0 and site['id'] not in sites
            and type(site.get('kind')) is int,
            'Invalid or duplicate LLVM region site')
        sites[site['id']] = site
    for identity, block in index.blocks.items():
        for row in block['operations']:
            marker = index.marker(row)
            _need(
                marker is None or marker['site'] is None
                or marker['site'] in sites,
                'LLVM clock marker does not belong to the manifest')
            if marker and marker.get('column') == 1:
                if legacy:
                    legacy_starts.append(identity)
                else:
                    starts.setdefault(marker.get('site'), []).append(identity)
    # Discover each actual begin once. The physical record chooses a candidate
    # manifest site; all tuple, source-body and path checks still run before
    # that result is retained. This avoids a quadratic sites x begins search.
    legacy_matches, discovery_budget = {}, None
    if legacy:
        for begin in legacy_starts:
            try:
                result = _region(index,
                                 None,
                                 begin,
                                 manifest['capacity'],
                                 sites=sites)
                legacy_matches.setdefault(result['site_id'], []).append(result)
            except ValueError as error:
                if index.work > 1000000:
                    discovery_budget = str(error)
                    break
    regions = []
    for identity, site in sites.items():
        try:
            if legacy:
                _need(discovery_budget is None, discovery_budget
                      or 'Incomplete legacy record discovery')
                matches = legacy_matches.get(identity, [])
                _need(
                    len(matches) == 1,
                    discovery_budget if not matches and discovery_budget else
                    'Missing or ambiguous typed legacy clock/record tuple')
                result = matches[0]
                result['clock_binding'] = 'typed_timer_identity_call_roles'
                result['source_binding'] = 'producer_site_and_typed_record'
                result['producer_source_identity_required'] = True
                regions.append(result)
            else:
                _need(
                    len(starts.get(identity, [])) == 1,
                    'Missing or ambiguous selected begin marker')
                result = _region(index, site, starts[identity][0],
                                 manifest['capacity'])
                result['clock_binding'] = 'explicit_debug_markers'
                regions.append(result)
        except ValueError as error:
            regions.append(
                dict(site_id=identity, status='unverified', reason=str(error)))
    return dict(schema_version=1,
                rule_version='gcu300.selected_llvm_tuple.v4',
                semantics='selected_observer_issue_wait_or_body_elapsed',
                regions=regions,
                native_schedule_qualified=False,
                source_exclusive_cost_qualified=False)
