"""Level-independent facts from the verified pre-instrumentation LLVM index.

No sampling policy lives here. Each anchor names an actual indexed instruction;
fragments never claim a complete high-level operation or cross a basic block.
The caller supplies the actor kind from the actual SDK target argument.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

_MARKER = re.compile(
    r'/\* flagprism\.source_census_site\.v3:(\d+):(\d+):(\d+) \*/\Z')
_CONTROLS = {
    'llvm.hivm.SET.FLAG.IMM': ('submit', 'issue'),
    'llvm.hivm.WAIT.FLAG.IMM': ('wait', 'wait_bracket'),
    'llvm.hivm.WAIT.FLAG.DEV.REG': ('wait', 'wait_bracket'),
    'llvm.hivm.SET.CROSS.CORE': ('submit', 'issue'),
    'llvm.hivm.PIPE.BARRIER': ('sync', 'wait_bracket')
}
_TERMINATORS = {
    'ret', 'br', 'switch', 'indirectbr', 'invoke', 'resume', 'unreachable',
    'callbr', 'catchswitch', 'catchret', 'cleanupret'
}
_BOOKKEEPING = {'phi', 'alloca'}


def _role(operation):
    """Semantic operation families, never operator-specific capture policy."""
    name = operation.rsplit('.', 1)[-1].lower()
    if name.startswith('atomic'):
        return 'atomic'
    for prefix, role in (('load', 'memory_read'), ('store', 'memory_write'),
                         ('copy', 'memory_copy'), ('dot', 'matrix'),
                         ('matmul', 'matrix'), ('reduce', 'reduction'),
                         ('scan', 'scan')):
        if name.startswith(prefix):
            return role
    return 'compute' if operation else 'unknown'


def _native_role(instruction):
    op = instruction['opcode']
    if instruction.get('atomic') or op in {'atomicrmw', 'cmpxchg', 'fence'}:
        return 'atomic'
    if op == 'load':
        return 'memory_read'
    if op == 'store':
        return 'memory_write'
    if op in _BOOKKEEPING:
        return 'bookkeeping'
    if op in _TERMINATORS:
        return 'control'
    callee = instruction.get('callee', '')
    if callee.startswith(('llvm.memcpy.', 'llvm.memmove.')):
        return 'memory_copy'
    if op == 'call' and not callee.startswith(
        ('llvm.fma.', 'llvm.fmuladd.', 'llvm.exp.', 'llvm.sqrt.')):
        return 'unknown'
    return 'compute'


def _source(location, operation_id=None):
    if not location or not location.get('file') or not location.get('line', 0):
        return None
    path = PurePosixPath(location['file'])
    if not path.is_absolute() and location.get('directory'):
        path = PurePosixPath(location['directory']) / path
    result = {
        'file': str(path),
        'line': location['line'],
        'column': location.get('column', 0),
        'inline_chain': location.get('inline_chain', [])
    }
    if operation_id is not None:
        result['operation_id'] = operation_id
    return result


def build_inventory(structure, *, actor_kind, tracked_ops=()):
    """Project one SDK actor index to the common observation inventory.

    ``tracked_ops`` is the compiler-produced table (opId/mlirOpName), not a
    user annotation or a guessed mapping of native callees to source operations.
    Missing locations remain missing. Coordinate availability is recorded as a
    lowering capability, independently from source containment or execution.
    """
    if (structure.get('model') != 'ascend.actor_llvm15.structure.v1'
            or structure.get('schema_version') != 1):
        raise ValueError(
            'Expected the verified Ascend LLVM15 structural index')
    if actor_kind not in {'AIC', 'AIV'}:
        raise ValueError('Actor kind must come from the actual SDK target')
    sha = structure.get('input_sha256', '')
    if not re.fullmatch('[0-9a-f]{64}', sha):
        raise ValueError('Missing exact actor input hash')
    entries = structure.get('kernel_entries')
    if not isinstance(entries, list) or len(set(entries)) != 1:
        raise ValueError('Exactly one annotated kernel entry is required')
    functions = [f for f in structure['functions'] if f['name'] == entries[0]]
    if len(functions) != 1:
        raise ValueError('Annotated kernel definition is absent or ambiguous')
    function = functions[0]
    tracked_ops = list(tracked_ops)
    tracked = {int(row['opId']): row for row in tracked_ops}
    if len(tracked) != len(tracked_ops):
        raise ValueError('Duplicate compiler source operation identity')
    loops = function.get('loops', [])
    sites, anchors, carriers = [], {}, {}
    subject = f"{function['name']}:{actor_kind}:logical_program_and_runtime_subactor"
    positions = {
        instruction['id']: (block_number, instruction_number)
        for block_number, block in enumerate(function['blocks'])
        for instruction_number, instruction in enumerate(block['instructions'])
    }

    def anchor(instruction, block):
        key = f"llvm15:{function['name']}:{instruction['id']}:before"
        anchors[key] = {
            'instruction_id': instruction['id'],
            'block_id': block['id'],
            'function': function['name'],
            'block_ordinal': positions[instruction['id']][0],
            'instruction_ordinal': positions[instruction['id']][1],
            'position': 'before'
        }
        return key

    def emit(members, stop, block, marker, role, semantics):
        if not members:
            return
        first = members[0]
        location = first.get('location')
        sid = marker['source_op_id'] if marker else None
        # A carrier is an actual source lineage fact for its same-block suffix.
        if marker and marker.get('location'):
            location = marker['location']
        source = _source(location, sid)
        path = [f"block:{block['id']}"]
        path += [
            f"loop:{loop['header']}" for loop in loops
            if block['id'] in loop['blocks']
        ]
        begin = anchor(first, block)
        end = anchor(stop, block) if stop is not None else None
        row = {
            'id': len(sites) + 1,
            'order': len(sites),
            'kind': 'native',
            'block': f"{function['name']}:{block['id']}",
            'control_path': path,
            'subject': subject,
            'role': role,
            'semantics': semantics,
            'begin_anchor': begin,
            'end_anchor': end,
            'source': source,
            'parents': [],
            'payload_fields': [],
            'ascend': {
                'scope':
                'same_original_llvm_basic_block_fragment',
                'instruction_ids': [item['id'] for item in members],
                'coordinate_carrier':
                marker,
                'available_coordinate_carrier':
                (marker['instruction_id']
                 if marker else first.get('available_coordinate_carrier')),
                'boundary_proof':
                'indexed_instruction_positions_only'
            }
        }
        sites.append(row)

    for block in function['blocks']:
        marker = None
        instructions = block['instructions']
        for index, instruction in enumerate(instructions):
            assembly = instruction.get('assembly', '')
            match = _MARKER.fullmatch(assembly)
            if 'flagprism.source_census_site.' in assembly and match is None:
                raise ValueError('Unsupported source carrier ABI')
            if match:
                sid, column, columns = map(int, match.groups())
                args = instruction.get('arguments', [])
                if (not 0 < sid <= 0x7fffffff
                        or not 0 <= column < columns <= 128
                        or instruction.get('constraints') != 'l,l,l,l,l,l'
                        or not instruction.get('side_effects')
                        or len(args) != 6 or any(
                            a.get('type', {}).get('integer_bits') != 64
                            for a in args)):
                    raise ValueError('Invalid six-coordinate source carrier')
                marker = {
                    'source_op_id': sid,
                    'column': column,
                    'columns': columns,
                    'instruction_id': instruction['id'],
                    'anchor': anchor(instruction, block),
                    'arguments': args,
                    'location': instruction.get('location')
                }
                carriers[str(instruction['id'])] = marker
                continue
            if instruction.get('callee', '').startswith('llvm.dbg.'):
                continue
            native = _CONTROLS.get(instruction.get('callee'))
            op = instruction['opcode']
            stop = instructions[index +
                                1] if index + 1 < len(instructions) else None
            if native or op in _TERMINATORS:
                role, semantic = native or ('control', 'control_checkpoint')
            else:
                role = (_role(
                    tracked.get(marker['source_op_id'], {}).get(
                        'mlirOpName', ''))
                        if marker else _native_role(instruction))
                # Typed atomic and SSA structural facts override source-family navigation.
                typed = _native_role(instruction)
                if typed in {'atomic', 'bookkeeping'}:
                    role = typed
                semantic = 'observer_region_elapsed'
            emit([instruction], stop, block, marker, role, semantic)
            if op == 'phi':
                sites[-1]['begin_anchor'] = sites[-1]['end_anchor'] = None
                sites[-1][
                    'unsupported_reason'] = 'phi_is_not_a_legal_record_insertion_point'
    for site in sites:
        binding = site['ascend']['available_coordinate_carrier']
        if str(binding) not in carriers:
            site['begin_anchor'] = site['end_anchor'] = None
            site[
                'unsupported_reason'] = 'no_dominating_six_coordinate_operands'
        else:
            # A changed coordinate expression is a changed execution subject,
            # even if debug locations/roles happen to match. The shared planner
            # must not join such observations into one runtime interval.
            coordinates = carriers[str(binding)]['arguments']
            identity = hashlib.sha256(
                json.dumps(coordinates, sort_keys=True,
                           separators=(',', ':')).encode()).hexdigest()
            site['subject'] += ':coordinates:' + identity
    # Static native operations and dynamic probes are separate facts. Preserve
    # the original source-owned fragment pair rather than replacing its elapsed
    # interval with instruction samples. Every level sees this same probe set.
    operations = sites
    actual_instructions = {
        instruction['id']: instruction
        for block in function['blocks']
        for instruction in block['instructions']
    }
    for operation in operations:
        operation['llvm'] = actual_instructions[operation['ascend']
                                                ['instruction_ids'][0]]
    by_instruction = {
        row['ascend']['instruction_ids'][0]: row
        for row in operations
    }
    dynamic = []
    positions_in_function = {
        instruction['id']: number
        for number, instruction in enumerate(
            instruction for block in function['blocks']
            for instruction in block['instructions'])
    }
    controls = {}
    for block in function['blocks']:
        for instruction in block['instructions']:
            if instruction.get('callee') in _CONTROLS:
                row = dict(by_instruction[instruction['id']])
                row['order'] = positions_in_function[instruction['id']] * 2 + 1
                row['ascend'] = dict(
                    row['ascend'],
                    scope='original_native_control_scalar_bracket')
                dynamic.append(row)
                controls[instruction['id']] = row
        instructions = block['instructions']
        for index, instruction in enumerate(instructions):
            binding = carriers.get(str(instruction['id']))
            if binding is None:
                continue
            body = []
            stop = None
            for following in instructions[index + 1:]:
                if (str(following['id']) in carriers
                        or following['opcode'] in _TERMINATORS):
                    stop = following
                    break
                if not following.get('callee', '').startswith('llvm.dbg.'):
                    body.append(following)
            if stop is None:
                raise ValueError(
                    'Source carrier lacks an original fragment endpoint')
            coords = hashlib.sha256(
                json.dumps(binding['arguments'],
                           sort_keys=True,
                           separators=(',', ':')).encode()).hexdigest()
            location = instruction.get('location') or (body[0].get('location')
                                                       if body else None)
            path = [f"block:{block['id']}"] + [
                f"loop:{loop['header']}"
                for loop in loops if block['id'] in loop['blocks']
            ]
            row = {
                'id':
                0,
                'order':
                positions_in_function[instruction['id']] * 2,
                'kind':
                'source_region',
                'region_kind':
                'fragment',
                'block':
                f"{function['name']}:{block['id']}",
                'control_path':
                path,
                'subject':
                subject + ':coordinates:' + coords,
                'role':
                _role(
                    tracked.get(binding['source_op_id'],
                                {}).get('mlirOpName', '')),
                'semantics':
                'observer_region_elapsed',
                'source':
                _source(location, binding['source_op_id']),
                'begin_anchor':
                anchor(instruction, block) if body else None,
                'end_anchor':
                anchor(stop, block) if body else None,
                'parents': [],
                'payload_fields': [],
                'ascend': {
                    'scope':
                    'same_original_llvm_basic_block_source_owned_fragment',
                    'instruction_ids': [item['id'] for item in body],
                    'coordinate_carrier':
                    binding,
                    'available_coordinate_carrier':
                    binding['instruction_id'],
                    'boundary_proof':
                    'original_carrier_to_next_carrier_or_terminator'
                }
            }
            if not body:
                row['unsupported_reason'] = 'empty_lowered_source_owned_fragment'
            dynamic.append(row)
            for member in body:
                if member['id'] in controls:
                    controls[member['id']]['_parent_region'] = row
    dynamic.sort(key=lambda row: row['order'])
    for number, row in enumerate(dynamic, 1):
        row['id'] = number
    for row in dynamic:
        parent = row.pop('_parent_region', None)
        if parent is not None and parent['subject'] == row['subject']:
            row['parents'] = [parent['id']]
    sites = dynamic
    if not sites or len(sites) > 16384:
        raise ValueError(
            'Observation inventory is empty or exceeds the common site limit')
    return {
        'schema_version':
        1,
        'input_sha256':
        sha,
        'sites':
        sites,
        'operations':
        operations,
        'backend':
        'ascend',
        'actor_kind':
        actor_kind,
        'anchor_table':
        anchors,
        'coordinate_carriers':
        carriers,
        'source_table_sha256':
        hashlib.sha256(
            json.dumps(list(tracked_ops),
                       sort_keys=True,
                       separators=(',', ':')).encode()).hexdigest(),
        'capabilities': {
            'source_region_atomic_exit': False,
            'clock': 'SYS_CNT_per_observer_epoch',
            'payload_fields': [],
            'record_codec': 'ascend_pair64_v1',
            'native_schedule_qualified': False
        }
    }


def prepare_plan_files(input_path, *, structure_tool, actor_kind, tracked_ops,
                       request, common_module, output_directory):
    """Read-only late inventory -> shared planner -> one lowering envelope.

    This adapter does not inspect the request's level or select record fields.
    The stdlib-only module load also keeps SDK/Torch initialization out of the
    vendor compiler subprocess. The full inventory and common plan are retained.
    """
    input_path, output = Path(input_path), Path(output_directory)
    before = hashlib.sha256(input_path.read_bytes()).hexdigest()
    result = subprocess.run(
        [str(structure_tool), str(input_path)],
        capture_output=True,
        timeout=60)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'inventory-tool.stderr').write_bytes(result.stderr)
    if result.returncode:
        raise RuntimeError(
            f'Ascend inventory tool failed (exit {result.returncode})')
    structure = json.loads(result.stdout)
    if (structure.get('input_sha256') != before
            or hashlib.sha256(input_path.read_bytes()).hexdigest() != before):
        raise RuntimeError(
            'Actor LLVM input changed during read-only inventory')
    spec = importlib.util.spec_from_file_location(
        '_flagprism_common_observation_plan', common_module)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    inventory = build_inventory(structure,
                                actor_kind=actor_kind,
                                tracked_ops=tracked_ops)
    plan = common.prepare_event_plan(inventory, request)
    common.validate_event_plan(inventory, plan)
    envelope = {'schema_version': 1, 'inventory': inventory, 'plan': plan}
    for filename, value in (('actor-structure.json', structure),
                            ('observation-inventory.json',
                             inventory), ('observation-plan.json', plan),
                            ('observation-lowering.json', envelope)):
        (output / filename
         ).write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')
    return output / 'observation-lowering.json'
