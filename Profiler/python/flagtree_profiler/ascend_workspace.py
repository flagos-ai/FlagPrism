"""Ascend recorder ABI for vector kernels with no ordinary workspace use."""

from collections import Counter
import re
import subprocess

# The vector-only subset avoids mixed cube/vector objects, which must agree on
# every parameter offset. The LLVM and SDK checks below still establish whether
# this particular compilation can use the slot.
_VECTOR_POINTER_OPS = {
    'tt.addptr',
    'tt.broadcast',
    'tt.get_num_programs',
    'tt.get_program_id',
    'tt.load',
    'tt.make_range',
    'tt.splat',
    'tt.store',
}
_ENTRY = re.compile(r'^define dso_local void @[^\s(]+\((.*)\)(?=[^{\n]*\{)',
                    re.M)


def eligible_pointwise_plan(tracked):
    names = Counter(row.get('mlirOpName', '') for row in tracked)
    return (names['tt.load'] == 2 and names['tt.store'] == 1 and all(
        name in _VECTOR_POINTER_OPS or name.startswith(('arith.', 'math.'))
        for name in names))


def relocate_workspace_argument(adapted, source_abi, opt, actor):
    """Try to reuse the existing unused workspace formal without changing grid positions."""
    if actor != 'AIV' or not source_abi.get('ffts_control_present'):
        return None
    formals = [
        row for row in source_abi['formals']
        if row.get('role') in ('workspace', 'dynamic_trace')
    ]
    roles = {row['role']: row['source_formal_index'] + 1 for row in formals}
    if (len(formals) != 2 or set(roles) != {'workspace', 'dynamic_trace'}
            or roles['workspace'] != 2):
        return None
    named = adapted.with_name('workspace-instnamer.ll')
    subprocess.run(
        [opt, '-passes=instnamer', '-S',
         str(adapted), '-o',
         str(named)],
        timeout=60,
        check=True)
    ir = named.read_text()
    matches = list(_ENTRY.finditer(ir))
    if len(matches) != 1:
        return None
    entry, = matches
    args = entry[1].split(', ')
    workspace = roles['workspace']
    trace = roles['dynamic_trace']
    if not (workspace < trace == len(args) - 4 and args[0].startswith('i64 ')
            and all(
                arg.startswith('ptr addrspace(1) ')
                for arg in args[1:trace + 1])
            and all(arg.startswith('i32 ') for arg in args[trace + 1:])):
        return None
    workspace_name = args[workspace].split()[-1]
    trace_name = args[trace].split()[-1]
    body, end, suffix = ir[entry.end():].partition('\n}\n')
    workspace_pattern = re.escape(workspace_name) + r'(?![A-Za-z0-9_.$-])'
    trace_pattern = re.escape(trace_name) + r'(?![A-Za-z0-9_.$-])'
    if not end or re.search(workspace_pattern, body):
        return None
    body, uses = re.subn(trace_pattern, workspace_name, body)
    if not uses:
        return None
    args.pop(trace)
    candidate = adapted.with_name('workspace-remapped.ll')
    candidate.write_text(ir[:entry.start(1)] + ', '.join(args) +
                         ir[entry.end(1):entry.end()] + body + end + suffix)
    subprocess.run([opt, '-passes=verify', '-disable-output',
                    str(candidate)],
                   timeout=60,
                   check=True)
    candidate.replace(adapted)
    return dict(version=1,
                ordinary_workspace_formal_index=workspace,
                original_trace_formal_index=trace,
                workspace_was_unused=True,
                redirected_use_count=uses,
                physical_argument_count=len(args))


def workspace_abi_receipt(codegen_jobs):
    actors = [job for job in codegen_jobs if job.get('actor_kind')]
    routed = [job for job in actors if 'workspace_recorder_abi' in job]
    if not routed:
        return None
    if (len(actors) != 1 or routed != actors
            or actors[0]['actor_kind'] != 'AIV'
            or actors[0].get('target_arch') != 'dav-c220-vec'):
        raise RuntimeError(
            'Ascend workspace recorder requires one verified vector object')
    return actors[0]['workspace_recorder_abi']
