"""Add profiling instructions to the GCU IR produced by the SDK compiler."""
from functools import lru_cache
import hashlib
import json
import struct
from pathlib import Path
import subprocess
import tempfile
import threading

_hash_cache = {}
_hash_lock = threading.Lock()


def _file_hash(path):
    path = path.resolve(strict=True)

    def stamp():
        value = path.stat()
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns

    with _hash_lock:
        before = stamp()
        saved = _hash_cache.get(path)
        if saved is not None and saved[0] == before:
            return saved[1]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if stamp() != before:
            raise RuntimeError("Compiler/SDK input changed while hashing: " +
                               str(path))
        _hash_cache[path] = before, digest
        return digest


def packaged_tool():
    return Path(__file__).with_name('_bin') / 'gcu-timeline'


def tool_identity():
    """Bind the tool, bridge, compiler and SDK before timeline cache lookup."""
    from triton._C import libtriton
    from .gcu_clock import IDENTITY_SOURCE
    paths = [
        packaged_tool(),
        Path(__file__),
        Path(__file__).with_name('compiler.py'),
        Path(__file__).with_name('gcu_clock.py'),
        Path(__file__).with_name('observation_plan.py'),
        Path(__file__).with_name('gcu_native_analysis.py'),
        Path(__file__).with_name('gcu_native_control.py'),
        Path(__file__).with_name('gcu_native_image.py'),
        Path(__file__).with_name('gcu_native_values.py'),
        Path(__file__).with_name('gcu_llvm_regions.py'),
        Path(libtriton.__file__),
        Path('/opt/tops/bin/opt'),
        Path('/opt/tops/llvm11/bin/opt'),
        Path('/opt/tops/llvm11/bin/llvm-objdump'),
        Path('/opt/triton_gcu/bin/gcu-compiler-opt'),
        Path('/opt/triton_gcu/bin/gcu-compiler-compile'),
        Path('/opt/tops/llvm11/lib/krt/gcu300_api_profile.bc')
    ]
    from importlib.util import find_spec
    spec = find_spec('triton.backends.enflame')
    if spec is None or not spec.origin:
        raise RuntimeError(
            'Enflame Detail requires the FlagTree Enflame compiler')
    backend = Path(spec.origin).parent
    paths.extend(backend / name
                 for name in ('compiler.py', 'driver.py', 'triton-gcu300-opt'))
    paths.extend(backend.glob('_triton_gcu300*.so'))
    paths.extend(backend.glob('libtriton_gcu300*.so'))
    files = {str(path.resolve()): _file_hash(path) for path in paths}
    return dict(version=3,
                files=files,
                clock_helper_source_sha256=hashlib.sha256(
                    IDENTITY_SOURCE.encode()).hexdigest())


def prepare_ttir(module, metadata, request, binding):
    from triton._C.libtriton import ir, passes
    from .compiler import _run_pass_manager
    from .native import runtime_binding
    # GCU's generic GPUTarget arch is the driver's architecture label. The
    # SDK execution pipeline is selected by the resolved GCUOptions.arch,
    # which Triton copies into compilation metadata before this callback.
    if metadata.get('arch') != 'gcu300':
        raise ValueError(
            'Late GCU timeline currently requires the actual gcu300 target')
    if getattr(runtime_binding(), 'GCU_EXECUTION_TIMELINE_VERSION', None) != 1:
        raise RuntimeError(
            'Late GCU timeline requires its matching runtime and packaged native tool'
        )
    if (request.get('semantics') != ['source_control_interval']
            or request.get('programs') is not None
            or request.get('sample_every') != 1
            or request.get('automatic') is not True
            or type(request.get('max_events_per_instance')) is not int):
        raise ValueError(
            'Late GCU timeline requires automatic unsampled first/last selection'
        )
    include_context = request.get('include_phase_context', False)
    if type(include_context) is not bool:
        raise ValueError('GCU include_phase_context must be bool')
    if include_context:
        metadata['flagprism_include_phase_context'] = True
    else:
        metadata.pop('flagprism_include_phase_context', None)
    identity = tool_identity()
    mode = metadata.get('instrumentation_mode', '')
    frozen = json.loads(mode.split('|config=',
                                   1)[1]).get('debug_gcu_execution_identity')
    if frozen != identity:
        raise RuntimeError(
            'GCU execution recorder changed after compile option freezing')
    manager = ir.pass_manager(module.context)
    passes.common.add_inliner(manager)
    passes.common.add_symbol_dce(manager)
    binding.add_resolve_debug_scope(manager)
    binding.add_assign_debug_op_id(manager)
    _run_pass_manager(manager, module, 'FlagPrism GCU timeline preparation')
    metadata['debug_metadata_json'] = binding.get_debug_kernel_metadata_json(
        module)
    metadata['debug_tracked_table'] = json.loads(
        binding.get_debug_tracked_op_table_json(module))
    metadata['debug_kernel_id'] = binding.get_debug_kernel_id(module)
    hidden = binding.prepare_late_observation_abi(module)
    # A bounded on-chip ring replaces mid-kernel publication. Public automatic
    # capture keeps its 512-record default; explicit capacity is propagated to
    # the existing native producer and checked against its 16384-record bound.
    level = request.get("detail_level", 2)
    if type(level) is not int or level not in (1, 2):
        raise ValueError("GCU detail level must be 1 or 2")
    metadata["flagprism_detail_level"] = level
    capacity = request['max_events_per_instance']
    if not 1 <= capacity <= 16384:
        raise ValueError('GCU execution capacity must be in 1..16384')
    fields = request.get('record_fields')
    common = fields is not None
    if common:
        from .observation_plan import policy_identity
        if request.get('common_policy_sha256') != policy_identity(
        )['implementation_sha256']:
            raise RuntimeError(
                'Common observation policy changed after request freezing')
        metadata['flagprism_requested_record_fields'] = list(fields)
        metadata['flagprism_common_policy_sha256'] = request[
            'common_policy_sha256']
        metadata['debug_observation_request'] = dict(request)
    compact = 'available_payload' not in fields if common else level == 1
    record_size = 48 if compact else 128
    layout = 'gcu_execution_phase_v5' if compact else 'gcu_execution_timeline_v3'
    version = 5 if compact else 3
    header_size = 64 if compact else 32
    metadata.update(
        debug_clock_endpoint_encoding=("low32_anchored_v1"
                                       if compact else "full64_v1"),
        debug_record_header_size=header_size,
        debug_launch_hidden_arg=True,
        debug_protocol_version=2,
        debug_record_level=1,
        debug_record_size=record_size,
        debug_record_layout=layout,
        debug_records_per_instance=0,
        debug_record_capacity=capacity,
        debug_record_plan=[],
        debug_export_mode='POST_KERNEL_EXPORT',
        debug_dynamic_storage_version=version,
        debug_dynamic_publisher_version=version,
        debug_dynamic_index_bits=32,
        debug_dynamic_program_policy='runtime_first_last',
        debug_dynamic_selected_actor=0,
        debug_dynamic_sample_every=1,
        debug_dynamic_slot_bytes=header_size + capacity * record_size,
        debug_clock_carrier='llvm_i64_words',
        debug_clock_domain='enflame.sdk.global_timer',
        debug_clock_bits=46,
        debug_clock_unit='tick',
        debug_clock_identity_version=1,
        debug_clock_identity_primitive='llvm.dtu.movs.sipinfo',
        debug_execution_version=1,
        debug_execution_hidden_argument=int(hidden),
        debug_execution_max_sites=request["max_sites"],
        debug_execution_tool_identity=identity)


@lru_cache(maxsize=1)
def _supports_loop_unroll(compiler):
    try:
        result = subprocess.run([compiler, "-scf-loop-unroll"],
                                input="module {}\n",
                                capture_output=True,
                                text=True,
                                errors="replace",
                                timeout=60)
    except (OSError, subprocess.SubprocessError):
        # Keep the option unless the SDK explicitly reports that it is unknown.
        return True
    return "Unknown command line argument '-scf-loop-unroll'" not in result.stderr


def transform_compiler_artifact(stage, value, metadata, options):
    execution_timeline = metadata.get("debug_execution_version") == 1
    sdk_clock = metadata.get(
        "debug_clock_domain") == "enflame.sdk.global_timer"
    if stage == "lowering_options":
        from dataclasses import replace

        dynamic_words = metadata.get("debug_clock_carrier") == "llvm_i64_words"
        full_dump = metadata.get("debug_full_dump_payload_bytes_per_instance",
                                 0) > 0
        if not dynamic_words and (sdk_clock or full_dump):
            metadata["enable_i64"] = True
            return replace(options, enable_i64=True)
        return value
    if stage == "extern_libs" and sdk_clock:
        from triton.backends.enflame import toolkit

        if options.arch != "gcu300":
            raise RuntimeError("FlagPrism SDK clock requires the GCU300 SDK")
        tops_home = toolkit.get_tops_home()
        library = Path(tops_home) / "llvm11/lib/krt/gcu300_api_profile.bc"
        metadata.update(
            debug_clock_library=str(library),
            debug_clock_library_sha256=_file_hash(library),
            debug_clock_primitive="_ZN4tops12global_timerEv",
            debug_clock_frequency_verified=False,
        )
        libraries = dict(value)
        libraries["flagprism_sdk_global_timer"] = str(library)
        if metadata.get("debug_clock_identity_version") == 1:
            from .gcu_clock import identity_library

            identity = identity_library(tops_home=tops_home)
            metadata["debug_clock_identity_library_sha256"] = identity[
                "sha256"]
            metadata["debug_clock_identity_tool_sha256"] = identity["inputs"][
                "tool_sha256"]
            libraries["flagprism_clock_identity"] = identity["file"]
        return list(libraries.items())
    if stage == "lowering_passes" and options.arch == "gcu300":
        from triton.backends.enflame import toolkit

        if not _supports_loop_unroll(
                Path(toolkit.TOOLKIT_PATH) / "gcu-compiler-opt"):
            value = [entry for entry in value if entry != "-scf-loop-unroll"]
    if not execution_timeline:
        return value
    if options.arch != "gcu300":
        raise RuntimeError(
            "FlagPrism execution timeline requires the GCU300 SDK")
    if stage in ("print_debug_info", "gcuir_print_passes"):
        metadata["gcu_source_location_provenance"] = "compiler_location_chain"
        # Older FlagTree versions expect the option in a list of compiler passes.
        return True if stage == "print_debug_info" else [
            *value, "mlir-print-debuginfo"
        ]
    if stage == "gcuir":
        return rewrite_execution_ir(value, metadata)
    if stage == "lowering_passes":
        scope_pass = "--ensure-debug-info-scope-on-llvm-func"
        return [
            *(entry for entry in value if entry != scope_pass),
            "--mlir-print-debuginfo"
        ]
    if stage == "codegen_input":
        from triton.backends.enflame import toolkit

        scoped = preserve_native_locations(value, metadata)
        verified = toolkit.gcu_compiler_opt(scoped, "--mlir-print-debuginfo")
        metadata["debug_execution_native_ir_sha256"] = hashlib.sha256(
            verified.encode()).hexdigest()
        bind_execution_structure(verified, metadata)
        return verified
    if stage == "codegen_binary":
        bind_native_clock_locations(value, metadata)
    return value


def rewrite_execution_ir(text, metadata):
    if metadata.get('debug_execution_version') != 1:
        return text
    expected = metadata['debug_execution_tool_identity']
    if tool_identity() != expected:
        raise RuntimeError(
            'Late GCU recorder changed before execution IR rewriting')
    if not isinstance(text, str) or len(text.encode()) > 16 * 1024 * 1024:
        raise ValueError('GCU execution IR exceeds its budget')
    # Keep failed inputs and native diagnostics. Offline export uses the
    # retained bundle copies, never these live compilation directories.
    root = Path(tempfile.mkdtemp(prefix='flagprism-gcu-execution-'))
    source = root / 'input.mlir'
    output = root / 'output.mlir'
    manifest = root / 'manifest.json'
    source.write_text(text)
    command = [
        str(packaged_tool()),
        str(source),
        str(output),
        str(manifest),
        str(metadata['debug_execution_hidden_argument']),
        str(metadata['debug_record_capacity']),
        str(metadata['debug_execution_max_sites']),
        str(metadata.get('flagprism_detail_level', 2)),
        str(int(metadata.get('flagprism_include_phase_context', False)))
    ]
    if 'flagprism_requested_record_fields' in metadata:
        from .observation_plan import prepare_event_plan, validate_event_plan, policy_identity
        if policy_identity()['implementation_sha256'] != metadata[
                'flagprism_common_policy_sha256']:
            raise RuntimeError(
                'Common observation policy changed before late planning')
        inventory_root = root / 'inventory'
        inventory_root.mkdir()
        inventory_bytes, inventory_receipt = _native_file_stage(
            text.encode(), metadata, '--observation-inventory', inventory_root)
        inventory = json.loads(inventory_bytes)
        common_plan = prepare_event_plan(inventory,
                                         metadata['debug_observation_request'])
        validate_event_plan(inventory, common_plan)
        if common_plan['record_contract']['requested_fields'] != metadata[
                'flagprism_requested_record_fields']:
            raise ValueError(
                'Late common plan contradicts prepared recorder fields')
        plan_file = root / 'event-plan.json'
        plan_file.write_text(json.dumps(common_plan, indent=2))
        command = [
            str(packaged_tool()), '--rewrite-plan',
            str(source),
            str(output),
            str(manifest),
            str(plan_file),
            str(metadata['debug_execution_hidden_argument']),
            str(metadata['debug_record_capacity'])
        ]
        metadata['debug_observation_inventory'] = inventory
        metadata['debug_observation_plan'] = common_plan
        metadata['debug_observation_inventory_receipt'] = inventory_receipt
    with (root / 'stdout').open('wb') as out, (root /
                                               'stderr').open('wb') as err:
        child = subprocess.Popen(command,
                                 stdout=out,
                                 stderr=err,
                                 start_new_session=True)
        receipt = dict(pid=child.pid,
                       argv=command,
                       tool_identity=expected,
                       source_sha256=hashlib.sha256(text.encode()).hexdigest())
        try:
            # Registration can fail after Popen has already started the tool.
            stat = Path('/proc') / str(child.pid) / 'stat'
            fields = stat.read_text().rsplit(')', 1)[1].split()
            receipt.update(pgid=int(fields[2]), startticks=int(fields[19]))
            (root / 'launch.json').write_text(json.dumps(receipt, indent=2))
            result = child.wait(timeout=30)
        except BaseException:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
            (root / 'terminal.json').write_text(
                json.dumps(dict(receipt,
                                state='failed_or_timed_out',
                                returncode=child.returncode),
                           indent=2))
            raise
    receipt.update(state='terminal', returncode=result)
    (root / 'terminal.json').write_text(json.dumps(receipt, indent=2))
    if result:
        raise RuntimeError('Late GCU execution rewrite failed; retained at ' +
                           str(root) + ': ' +
                           (root / 'stderr').read_text()[-8192:])
    if output.stat().st_size > 16 * 1024 * 1024 or manifest.stat(
    ).st_size > 8 * 1024 * 1024:
        raise ValueError(
            'Late GCU recorder output exceeds its budget; retained at ' +
            str(root))
    rewritten = output.read_text()
    plan = json.loads(manifest.read_text())
    if (plan.get('schema_version') != 1
            or plan.get('record_layout') != metadata['debug_record_layout']
            or plan.get('hidden_argument_index')
            != metadata['debug_execution_hidden_argument']
            or plan.get('capacity') != metadata['debug_record_capacity']
            or plan.get('include_phase_context', False) != metadata.get(
                'flagprism_include_phase_context', False)
            or plan.get('record_size') != metadata['debug_record_size']
            or plan.get('slot_bytes') != metadata['debug_dynamic_slot_bytes']):
        raise ValueError(
            'Native execution manifest contradicts the prepared ABI')
    if tool_identity() != expected:
        raise RuntimeError(
            'GCU recorder/compiler/SDK changed during rewriting; retained at '
            + str(root))
    metadata['debug_execution_source_tracked_table'] = metadata.get(
        'debug_tracked_table', [])
    metadata['debug_tracked_table'] = [
        dict(opId=site['id'],
             scopeId=1,
             mlirOpName=site['operation'],
             sourceLoc=site['location'],
             recordLevel=1,
             addrLevel=0) for site in plan['sites']
    ]
    metadata.update(debug_execution_manifest=plan,
                    debug_execution_input_ir=text,
                    debug_execution_rewrite_receipt=receipt,
                    debug_execution_input_sha256=hashlib.sha256(
                        text.encode()).hexdigest(),
                    debug_execution_output_sha256=hashlib.sha256(
                        rewritten.encode()).hexdigest())
    return rewritten


def _native_file_stage(data, metadata, mode, root):
    """Run the packaged child on one immutable, bounded input snapshot."""
    expected = metadata['debug_execution_tool_identity']
    if tool_identity() != expected:
        raise RuntimeError('GCU toolchain changed before native inspection')
    if type(data) is not bytes or len(data) > 16 * 1024 * 1024:
        raise ValueError('GCU native inspection input exceeds its budget')
    native = mode == '--native-locations'
    source = root / ('input.elf' if native else 'input.mlir')
    output = root / ('output.json'
                     if mode in ('--native-locations', '--execution-structure',
                                 '--observation-inventory') else 'output.mlir')
    source.write_bytes(data)
    command = [str(packaged_tool()), mode, str(source), str(output)]
    with (root / 'stdout').open('wb') as out, (root /
                                               'stderr').open('wb') as err:
        child = subprocess.Popen(command,
                                 stdin=subprocess.DEVNULL,
                                 stdout=out,
                                 stderr=err,
                                 start_new_session=True)
        receipt = dict(pid=child.pid,
                       argv=command,
                       tool_identity=expected,
                       source_sha256=hashlib.sha256(data).hexdigest(),
                       input_kind='ELF' if native else 'LLVM_MLIR')
        try:
            # The packaged native helper has no subprocesses. Always reap it,
            # including errors while recording ownership or writing receipts.
            fields = (Path('/proc') / str(child.pid) /
                      'stat').read_text().rsplit(')', 1)[1].split()
            receipt.update(pgid=int(fields[2]), startticks=int(fields[19]))
            (root / 'launch.json').write_text(json.dumps(receipt, indent=2))
            result = child.wait(timeout=30)
        except BaseException:
            if child.poll() is None:
                child.kill()
            state = 'failed_or_timed_out'
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                state = 'termination_pending'
            receipt.update(state=state, returncode=child.returncode)
            (root / 'terminal.json').write_text(json.dumps(receipt, indent=2))
            raise
    receipt.update(state='terminal', returncode=result)
    (root / 'terminal.json').write_text(json.dumps(receipt, indent=2))
    if result:
        raise RuntimeError('GCU native inspection failed; retained at ' +
                           str(root) + ': ' +
                           (root / 'stderr').read_text()[-8192:])
    if not output.is_file() or output.stat().st_size > 16 * 1024 * 1024:
        raise ValueError(
            'GCU native inspection output is missing/oversized: ' + str(root))
    if source.read_bytes() != data or tool_identity() != expected:
        raise RuntimeError(
            'GCU native inspection inputs changed; retained at ' + str(root))
    return output.read_bytes(), receipt


def preserve_native_locations(text, metadata):
    """Add DI scopes; the caller must use the real SDK verifier before codegen."""
    if metadata.get('debug_execution_version') != 1:
        return text
    if not isinstance(text, str):
        raise ValueError('GCU debug scopes require serialized LLVM MLIR')
    source_bytes = text.encode()
    root = Path(tempfile.mkdtemp(prefix='flagprism-gcu-debug-scopes-'))
    scoped, receipt = _native_file_stage(source_bytes, metadata,
                                         '--debug-scopes', root)
    metadata.update(debug_execution_native_marker_version=1,
                    debug_execution_native_scope_receipt=receipt,
                    debug_execution_native_scope_input_sha256=hashlib.sha256(
                        source_bytes).hexdigest(),
                    debug_execution_native_scope_output_sha256=hashlib.sha256(
                        scoped).hexdigest())
    return scoped.decode()


def bind_execution_structure(text, metadata):
    """Index the actual SDK-verified LLVM input before its binary is generated.

    This typed index supplies CFG/SSA references for lowering-family rules;
    merely constructing it grants no native timing or source-region rights.
    """
    if metadata.get('debug_execution_version') != 1:
        return
    if not isinstance(text, str):
        raise ValueError(
            'GCU execution structure requires serialized LLVM MLIR')
    data = text.encode()
    digest = hashlib.sha256(data).hexdigest()
    if digest != metadata.get('debug_execution_native_ir_sha256'):
        raise ValueError(
            'GCU execution structure differs from final SDK input')
    root = Path(tempfile.mkdtemp(prefix='flagprism-gcu-llvm-structure-'))
    output, receipt = _native_file_stage(data, metadata,
                                         '--execution-structure', root)
    report = json.loads(output)
    if (type(report) is not dict
            or type(report.get('schema_version')) is not int
            or report.get('schema_version') not in (1, 2)
            or report.get('status') != 'typed_sdk_llvm_structure_indexed'
            or report.get('source_region_qualified') is not False
            or report.get('native_schedule_qualified') is not False):
        raise ValueError(
            'Invalid GCU execution structure index; retained at ' + str(root))
    from .gcu_llvm_regions import analyze_regions
    boundaries = analyze_regions(report, metadata['debug_execution_manifest'])
    metadata['debug_execution_llvm_structure'] = dict(
        schema_version=1,
        llvm_ir_sha256=digest,
        output_sha256=hashlib.sha256(output).hexdigest(),
        manifest_sha256=hashlib.sha256(
            json.dumps(metadata['debug_execution_manifest'],
                       sort_keys=True).encode()).hexdigest(),
        report=report,
        boundary_report=boundaries,
        receipt=receipt)


def _gcu300_bundle_image(binary):
    """Extract the unique current SDK GCU300 image with checked byte extents."""
    magic = b'__CLANG_OFFLOAD_BUNDLE__'
    if not binary.startswith(magic) or len(binary) < len(magic) + 8:
        raise ValueError('Unknown GCU native bundle format')
    count, = struct.unpack_from('<Q', binary, len(magic))
    if not 0 < count <= 32:
        raise ValueError('Invalid GCU native bundle image count')
    cursor, images = len(magic) + 8, []
    for _ in range(count):
        if cursor + 24 > len(binary):
            raise ValueError('Truncated GCU bundle header')
        offset, size, length = struct.unpack_from('<QQQ', binary, cursor)
        cursor += 24
        if length > 1024 or cursor + length > len(
                binary) or offset + size > len(binary):
            raise ValueError('Invalid GCU bundle byte extent')
        target = binary[cursor:cursor + length].decode()
        cursor += length
        if size:
            images.append((offset, size, target))
    end = cursor
    for offset, size, _ in sorted(images):
        if offset < end:
            raise ValueError('Overlapping GCU bundle header/images')
        end = offset + size
    selected = [(offset, size, target) for offset, size, target in images
                if target == 'tops-dtu-enflame-tops--gcu300']
    if len(selected) != 1:
        raise ValueError('Missing or ambiguous GCU300 native image')
    offset, size, target = selected[0]
    return binary[offset:offset + size], target


def bind_native_clock_locations(binary, metadata):
    """Keep final ELF site/phase rows automatically; no new timing rights."""
    if metadata.get('debug_execution_version') != 1:
        return
    if not isinstance(binary,
                      (bytes, bytearray)) or len(binary) > 64 * 1024 * 1024:
        raise ValueError('GCU executable inspection exceeds its budget')
    binary = bytes(binary)
    root = Path(tempfile.mkdtemp(prefix='flagprism-gcu-native-locations-'))
    (root / 'input.fatbin').write_bytes(binary)
    try:
        elf, target = _gcu300_bundle_image(binary)
        output, receipt = _native_file_stage(elf, metadata,
                                             '--native-locations', root)
        report = json.loads(output)
        if (type(report) is not dict
                or type(report.get('schema_version')) is not int
                or report['schema_version'] != 1 or report.get('status')
                not in ('compiler_locations_mapped', 'unavailable')
                or report.get('semantics') != 'compiler_debug_location_rows'
                or report.get('marker_file') != '__flagprism_gcu_clock_v1__'
                or any(
                    report.get(k) is not False
                    for k in ('source_region_qualified',
                              'reader_valueflow_qualified',
                              'hardware_busy_qualified'))
                or type(report.get('locations')) is not list):
            raise ValueError('Invalid GCU native location report')
        sites = {
            s['id']
            for s in metadata['debug_execution_manifest']['sites']
        }
        phases = ('begin_counter', 'end_counter', 'begin_identity',
                  'end_identity')
        present = set()
        for point in report['locations']:
            site, column = point.get('site_id'), point.get('column')
            if (type(site) is not int or site not in sites
                    or type(column) is not int or not 1 <= column <= 4
                    or point.get('phase') != phases[column - 1]
                    or type(point.get('address')) is not int
                    or point['address'] < 0
                    or type(point.get('section_offset')) is not int
                    or point['section_offset'] < 0):
                raise ValueError(
                    'Native location does not match the generated execution manifest'
                )
            present.add((site, column))
        missing = [
            dict(site_id=site,
                 columns=[c for c in range(1, 5) if (site, c) not in present])
            for site in sorted(sites)
            if any((site, c) not in present for c in range(1, 5))
        ]
        metadata.update(
            debug_execution_native_locations=dict(
                schema_version=1,
                coordinate_system='ELF_sectioned_code_address',
                fatbin_sha256=hashlib.sha256(binary).hexdigest(),
                elf_sha256=hashlib.sha256(elf).hexdigest(),
                target=target,
                report=report,
                missing_phase_locations=missing),
            debug_execution_native_locations_receipt=receipt,
            debug_execution_native_locations_output_sha256=hashlib.sha256(
                output).hexdigest())
        metadata['debug_execution_native_analysis'] = _native_shape_stage(
            elf,
            report,
            metadata['debug_execution_manifest'],
            expected=metadata['debug_execution_tool_identity'],
            root=root / 'analysis')
        structure = metadata.get('debug_execution_llvm_structure')
        if structure is not None:
            manifest_digest = hashlib.sha256(
                json.dumps(metadata['debug_execution_manifest'],
                           sort_keys=True).encode()).hexdigest()
            if (type(structure) is not dict or structure.get('llvm_ir_sha256')
                    != metadata.get('debug_execution_native_ir_sha256')
                    or structure.get('manifest_sha256') != manifest_digest):
                raise ValueError(
                    'GCU execution structure input binding differs')
            metadata['debug_execution_llvm_structure'] = dict(
                structure,
                fatbin_sha256=hashlib.sha256(binary).hexdigest(),
                elf_sha256=hashlib.sha256(elf).hexdigest(),
                target=target)
    except Exception as error:
        raise RuntimeError('GCU native location binding failed; retained at ' +
                           str(root)) from error


def _native_shape_stage(elf, locations, manifest, *, expected, root):
    """Run the actual SDK decoder; unsupported shapes preserve raw capture."""
    if tool_identity() != expected:
        raise RuntimeError('GCU toolchain changed before shape inspection')
    root.mkdir()
    source = root / 'input.elf'
    source.write_bytes(elf)
    tool = Path('/opt/tops/llvm11/bin/llvm-objdump')
    command = [
        str(tool), '-d', '--triple=dtu', '--mcpu=gcu300', '--demangle',
        '--line-numbers',
        str(source)
    ]
    receipt = dict(argv=command,
                   tool_sha256=_file_hash(tool),
                   elf_sha256=hashlib.sha256(elf).hexdigest())
    try:
        with (root / 'stdout').open('wb') as out, (root /
                                                   'stderr').open('wb') as err:
            child = subprocess.Popen(command,
                                     stdin=subprocess.DEVNULL,
                                     stdout=out,
                                     stderr=err,
                                     start_new_session=True)
            try:
                receipt['pid'] = child.pid
                fields = (Path('/proc') / str(child.pid) /
                          'stat').read_text().rsplit(')', 1)[1].split()
                receipt.update(pid=child.pid,
                               pgid=int(fields[2]),
                               startticks=int(fields[19]))
                (root / 'launch.json').write_text(json.dumps(receipt,
                                                             indent=2))
                result = child.wait(timeout=20)
            except BaseException:
                if child.poll() is None:
                    child.kill()
                state = 'failed_or_timed_out'
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    state = 'termination_pending'
                receipt.update(state=state, returncode=child.returncode)
                (root / 'terminal.json').write_text(
                    json.dumps(receipt, indent=2))
                raise
        receipt.update(state='terminal', returncode=result)
        (root / 'terminal.json').write_text(json.dumps(receipt, indent=2))
        if result or (root / 'stdout').stat().st_size > 16 * 1024 * 1024:
            raise ValueError(
                'SDK native decoder failed or exceeded output budget')
        from .gcu_native_analysis import analyze_native
        report = analyze_native(elf, (root / 'stdout').read_bytes(),
                                locations=locations,
                                manifest=manifest)
        encoded = json.dumps(report, sort_keys=True).encode()
        if len(encoded) > 256 * 1024:
            raise ValueError('Native diagnostic report exceeds byte budget')
        (root / 'analysis.json').write_bytes(encoded)
        report['analysis_sha256'] = hashlib.sha256(encoded).hexdigest()
    except Exception as error:
        report = dict(schema_version=1,
                      status='unavailable',
                      reason=str(error)[:1024],
                      source_region_qualified=False,
                      reader_valueflow_qualified=False,
                      external_entries_qualified=False,
                      hardware_busy_qualified=False)
    if source.read_bytes() != elf or tool_identity() != expected:
        raise RuntimeError('GCU shape inspection inputs/toolchain changed')
    report.update(elf_sha256=hashlib.sha256(elf).hexdigest(),
                  decoder_receipt=receipt,
                  analyzer_identity_sha256=hashlib.sha256(
                      json.dumps(expected,
                                 sort_keys=True).encode()).hexdigest())
    return report


def inspect_native_execution(binary, metadata, *, llvm_ir=None):
    """Reinspect immutable captured bytes with the installed analyzer.

    Producer metadata is not rewritten and the application is never replayed.
    The returned supplement has its own analyzer identity and qualification.
    """
    if not isinstance(binary, (bytes, bytearray)):
        raise ValueError('Captured native image must be bytes')
    binary = bytes(binary)
    if (type(metadata.get('debug_execution_version')) is not int
            or metadata.get('debug_execution_version') != 1):
        raise ValueError('Not a GCU execution capture')
    elf, target = _gcu300_bundle_image(binary)
    captured = metadata.get('debug_execution_native_locations')
    if (type(captured) is not dict or captured.get('fatbin_sha256')
            != hashlib.sha256(binary).hexdigest()
            or captured.get('elf_sha256') != hashlib.sha256(elf).hexdigest()
            or captured.get('target') != target):
        raise ValueError(
            'Captured native image identity is missing or differs')
    current = dict(metadata)
    producer = current.get('debug_execution_tool_identity')
    current['debug_execution_tool_identity'] = tool_identity()
    boundaries = dict(status='unverified',
                      reason='captured_final_llvm_input_not_supplied')
    legacy_fallback = metadata.get(
        'debug_math_compat'
    ) == 'scalar_fabs' and not metadata.get('debug_execution_codegen_ir')
    if llvm_ir is not None:
        if not isinstance(llvm_ir, str):
            raise ValueError('Captured final LLVM input must be text')
        if hashlib.sha256(llvm_ir.encode()).hexdigest() != metadata.get(
                'debug_execution_native_ir_sha256'):
            raise ValueError('Captured final LLVM input identity differs')
        if legacy_fallback:
            boundaries = dict(
                status='unverified',
                reason='legacy_fallback_final_input_not_retained')
        else:
            bind_execution_structure(llvm_ir, current)
            boundaries = current['debug_execution_llvm_structure'][
                'boundary_report']
    bind_native_clock_locations(binary, current)
    return dict(schema_version=1,
                fatbin_sha256=hashlib.sha256(binary).hexdigest(),
                producer_identity_sha256=hashlib.sha256(
                    json.dumps(producer, sort_keys=True).encode()).hexdigest(),
                locations=current['debug_execution_native_locations'],
                analysis=current['debug_execution_native_analysis'],
                llvm_boundaries=boundaries)
