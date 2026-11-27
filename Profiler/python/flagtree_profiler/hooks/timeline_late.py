"""NVIDIA default late recorder with common per-invocation owner lifecycle.

Raw observer issue/checkpoint events are distinct from final-machine timing,
clock comparability, engine busy and source-region cost qualifications.
"""
import base64
import copy
import hashlib
import importlib
import json
import sys
from pathlib import Path
import time
import zlib

from .instrumentation import InstrumentationHook
from .timeline import TimelineAllocator, _persist
from ..timeline_nvidia_late_compile import LateLLVMTransform
from ..timeline_nvidia_late_storage import LateCudaTimelineTransport


class LateTimelineHook(InstrumentationHook):
    profile_buffer_alignment = 8
    timeline_cache_options = ':timeline_stage=optimized_llvm:late_record=1:late_layout=1:late_transform=2'
    _function_metadata_paths = {}
    _function_observation_metadata = {}

    def __init__(self, mode_obj, *, observation_plan, staging_base):
        if observation_plan['output_selection']['programs'] is not None:
            raise ValueError(
                'Automatic late timeline selects runtime first/last programs')
        self._late_base = Path(staging_base)
        self._late_objects = self._late_base.with_suffix('.late-objects')
        self._late_objects.mkdir(parents=True, exist_ok=True)
        tool = Path(__file__).parents[1] / '_bin/late-timeline'
        options = {}
        if observation_plan.get('common_policy_sha256') is not None:
            from functools import partial
            from flagtree.debugger.observation_plan import prepare_event_plan, policy_request
            request = policy_request(observation_plan.get('detail_level', 2),
                                     max_sites=observation_plan['max_sites'])
            if any(
                    observation_plan.get(key) != request[key]
                    for key in ('common_policy_sha256', 'record_fields')):
                raise ValueError('NVIDIA common observation request mismatch')
            options.update(event_planner=partial(prepare_event_plan,
                                                 request=request),
                           selection_identity=request)
        self._late_transform = LateLLVMTransform(
            tool,
            self._late_base.with_suffix('.late-compiles'),
            max_sites=observation_plan['max_sites'],
            capacity=observation_plan.get('record_capacity'),
            **options)
        self._separate_compiler_retention_deadline = True
        super().__init__(mode_obj, observation_plan=observation_plan)

    def _init_timeline(self):
        capacity = self._late_transform.capacity
        # Geometry is validated at compile/admission. This is an admission
        # ceiling, not a preallocation; only actual selected programs allocate.
        budget = (8 * 1024 * 1024 if capacity is None else 2 * 1024 *
                  (6 + 4 * capacity) * 8 + 128)
        self._init_timeline_state(LateCudaTimelineTransport(),
                                  guard_bytes=128,
                                  max_cumulative_raw_bytes=budget,
                                  max_pending_bytes=budget)
        self.allocator = TimelineAllocator(self)

    def _timeline_fingerprint(self):
        from triton.backends.nvidia.compiler import CUDABackend
        if getattr(CUDABackend, 'optimized_llvm_transform_version', None) != 1:
            raise RuntimeError(
                'Install optimized-llvm.patch and the matching packaged late recorder'
            )
        inherited = super()._timeline_fingerprint()
        from .. import timeline_nvidia_late_compile, timeline_nvidia_late_raw
        from .. import timeline_nvidia_late_storage, timeline_storage
        from .. import timeline_nvidia_late_async, timeline_nvidia_late_model
        from .. import timeline_events_nvidia_late, timeline_unit_nvidia_late
        from .. import timeline_nvidia_late_control, timeline_nvidia_control
        modules = [
            importlib.import_module(CUDABackend.__module__),
            timeline_nvidia_late_compile, timeline_nvidia_late_raw,
            timeline_nvidia_late_storage, timeline_storage,
            timeline_nvidia_late_async, timeline_nvidia_late_model,
            timeline_events_nvidia_late, timeline_unit_nvidia_late,
            timeline_nvidia_late_control, timeline_nvidia_control
        ]
        hashes = [
            hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in modules
        ]
        return hashlib.sha256(
            json.dumps(dict(inherited=inherited,
                            hook_sha256=hashlib.sha256(
                                Path(__file__).read_bytes()).hexdigest(),
                            modules=hashes,
                            transform=self._late_transform.cache_identity),
                       sort_keys=True).encode()).hexdigest()

    def activate(self):
        super().activate()
        from triton.backends import backends
        # Parent early hooks still exist for legacy/census clients. This capture
        # registers no early scopes or conversion passes, only the O3 callback.
        backends['nvidia'].compiler.instrumentation.manager = {
            'optimized_llvm': self._late_transform
        }

    def init_handle(self, module, function, name, metadata_group, hash):
        if not function:
            return
        metadata_path = next(
            (path
             for key, path in metadata_group.items() if key.endswith('json')),
            None)
        if metadata_path is None:
            raise RuntimeError(
                'Late timeline requires actual compiled metadata')
        compiler = json.loads(Path(metadata_path).read_text())
        plan = copy.deepcopy(compiler.get('flagprism_late_manifest'))
        if not isinstance(plan, dict):
            raise RuntimeError(
                'Loaded binary lacks its late recording manifest')
        binding = plan.get('compiler_binding') or {}
        if binding.get('tool_sha256') != self._late_transform.tool_sha256:
            raise RuntimeError(
                'Loaded late executable binding differs from this capture')
        llvm_path = next(
            (path
             for key, path in metadata_group.items() if key.endswith('llir')),
            None)
        if llvm_path is None or hashlib.sha256(Path(llvm_path).read_bytes(
        )).hexdigest() != binding.get('output_sha256'):
            raise RuntimeError(
                'Loaded optimized LLVM differs from its late manifest')
        # Original optimized IR travels in the compiler cache as compressed data,
        # so a warm binary does not depend on an earlier session's staging dir.
        encoded = compiler.pop('flagprism_late_ordinary_llvm_zlib_b64', None)
        if not isinstance(encoded, str):
            raise RuntimeError(
                'Loaded late metadata lacks retained ordinary LLVM')
        compressed = base64.b64decode(encoded, validate=True)
        inflater = zlib.decompressobj()
        original = inflater.decompress(compressed, 16 * 1024 * 1024 + 1)
        if (len(original) > 16 * 1024 * 1024 or not inflater.eof
                or inflater.unused_data or inflater.unconsumed_tail
                or hashlib.sha256(original).hexdigest()
                != binding.get('input_sha256')):
            raise RuntimeError('Retained ordinary LLVM provenance is invalid')
        # Cached JSON alone cannot authorize a smaller allocation than the
        # native producer. Reconstruct it with this capture's executable/options.
        verified = {}
        reconstructed = self._late_transform(original.decode('utf-8'),
                                             verified)
        expected_plan = verified['flagprism_late_manifest']
        supplied = {
            key: value
            for key, value in plan.items() if key != 'compiler_binding'
        }
        expected = {
            key: value
            for key, value in expected_plan.items()
            if key != 'compiler_binding'
        }
        actual_llvm = Path(llvm_path).read_text()
        if (supplied != expected
                or not actual_llvm.startswith("; ModuleID = '")
                or not reconstructed.startswith("; ModuleID = '")
                or actual_llvm.split('\n', 1)[1] != reconstructed.split(
                    '\n', 1)[1]):
            raise RuntimeError(
                'Cached late layout/LLVM does not match actual native producer reconstruction'
            )
        object_root = self._late_objects / hashlib.sha256(
            hash.encode()).hexdigest()
        original_path = object_root / 'ordinary.ll'
        _persist(original_path, original)
        plan['binary_id'] = hash
        self.timeline_pool.transport.plan_storage(
            plan,
            grid=(1, 1, 1),
            scratch_size=compiler['profile_scratch_size'],
            alignment=compiler['profile_scratch_align'],
            num_ctas=compiler['num_ctas'])
        prefix = 'binaries/' + hashlib.sha256(hash.encode()).hexdigest()
        artifacts = []
        source_paths = set()
        for site in plan['sites']:
            for member in site.get('members', []):
                file = member.get('file')
                if isinstance(file, str) and file:
                    path = Path(member.get('directory') or '') / file
                    if path.is_file():
                        source_paths.add(path)
        paths = [Path(p) for p in metadata_group.values()
                 ] + [original_path] + sorted(source_paths)
        for index, path in enumerate(paths):
            if path.is_file():
                artifacts.append(
                    dict(path=str(path),
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         retained_file=prefix + '/' + str(index) +
                         path.suffix))
        self.metadata_path[function] = metadata_path
        self.observation_metadata[function] = dict(
            binary_id=hash,
            automatic_plan=plan,
            compiler_metadata=compiler,
            timeline_artifacts=artifacts,
            late_metadata_group=dict(metadata_group),
            late_name=name,
            late_binding_capture_id=self.timeline_pool.capture_id,
            scope_id_names=[],
            scope_id_parents=[],
            scope_id_origins={},
            scope_origin_sources={},
            compiler_ir_sha256=binding['output_sha256'])

    def _before_timeline_admission(self, function):
        metadata = self.observation_metadata.get(function)
        if metadata is not None and metadata.get(
                'late_binding_capture_id') != self.timeline_pool.capture_id:
            self.init_handle(None, function, metadata['late_name'],
                             metadata['late_metadata_group'],
                             metadata['binary_id'])
        directory = self._late_base.with_suffix('.timeline').resolve()
        deadline = time.monotonic() + 60
        for identity in tuple(self.timeline_pool.invocation_ids):
            if self.timeline_pool.completion_ready_now(identity):
                self._retain_timeline_original(identity, directory, deadline)

    def _decode_timeline_original(self, identity, directory, deadline):
        from ..timeline_nvidia_late_raw import decode_late_raw
        from ..timeline_capture_store import load_capture
        capture = load_capture(directory, self._timeline_pending[identity])
        owner = capture['owner']
        raw = (directory / capture['raw_file']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != capture['raw_sha256']:
            raise RuntimeError('Retained late timeline raw changed')
        guard = capture.get('readback_guard')
        if guard is not None:
            data = (directory / guard['file']).read_bytes()
            if len(data) != guard['bytes'] or hashlib.sha256(
                    data).hexdigest() != guard['sha256']:
                raise RuntimeError('Retained late guard changed')
        if owner.get('readback_integrity', {}).get('status') == 'invalid':
            raise ValueError('Late timeline readback integrity failed: ' +
                             repr(owner['readback_integrity']))
        prefix = Path('captures') / identity
        capture['capture_status'] = 'aborted'
        if owner['submission_outcome'] == 'returned':
            decoded = decode_late_raw(owner['plan'],
                                      raw,
                                      slots=owner['layout']['slots'])
            capture['capture_status'] = 'raw_complete' if decoded[
                'complete'] else 'incomplete'
            capture['decoded_file'] = str(
                prefix.with_suffix('.late-decoded.json.gz'))
            from ..timeline_decoded_reports import encode_decoded_report, GZIP_JSON
            capture['decoded_encoding'] = GZIP_JSON
            _persist(directory / capture['decoded_file'],
                     encode_decoded_report(decoded))
            from ..timeline_nvidia_late_async import derive_late_async
            facts = derive_late_async(decoded,
                                      owner['plan'],
                                      shared_bytes=capture['metadata']
                                      ['compiler_metadata']['shared'])
            capture['async_file'] = str(prefix.with_suffix('.late-async.json'))
            _persist(directory / capture['async_file'],
                     json.dumps(facts, separators=(',', ':')).encode())
        capture['record_backend'] = 'nvidia-late-1'
        if owner['submission_outcome'] == 'returned':
            from ..timeline_events_nvidia_late import canonicalize_late_capture
            from ..timeline_unit_nvidia_late import inspect_late_capture_binary, load_late_counter_unit_proofs
            from ..timeline_views import derive_counter_ns_views
            from ..timeline_perfetto import write_counter_exports
            canonical = canonicalize_late_capture(raw,
                                                  owner=owner,
                                                  metadata=capture['metadata'])
            capture['events_file'] = str(
                prefix.with_suffix('.late-events.json'))

            key = (str(directory), owner['binary_id'])
            if key not in self._timeline_machine:
                self._timeline_machine[key] = inspect_late_capture_binary(
                    directory,
                    metadata=capture['metadata'],
                    plan=owner['plan'],
                    deadline=deadline)
            capture['machine_counter_mapping'] = self._timeline_machine[key]
            # Allocation/identity provenance is independent of clock units.
            from ..timeline_unit_nvidia_late import load_late_machine_map
            from ..timeline_nvidia_late_origins import inspect_native_header_origins, _rule_digests
            try:
                header_machine = load_late_machine_map(directory, capture)
            except (ValueError, OSError, KeyError, TypeError) as error:
                origins = dict(
                    status='unverified_native_header_origins_or_pattern',
                    reason=str(error),
                    header_allocation_origin_verified=False,
                    time_flows_qualified=False,
                    implementation_sha256=_rule_digests())
            else:
                origins = inspect_native_header_origins(
                    directory, capture, header_machine)
            capture['native_header_origins_file'] = str(
                prefix.with_suffix('.native-header-origins.json'))
            _persist(directory / capture['native_header_origins_file'],
                     (json.dumps(origins, separators=(',', ':')) +
                      '\n').encode())
            try:
                proofs = load_late_counter_unit_proofs(directory, capture,
                                                       canonical)
                from ..timeline_unit_nvidia_late import load_late_machine_map
                from ..timeline_nvidia_late_control import inspect_late_wait_control
                from ..timeline_store import read_artifact
                machine_base = Path('machine') / owner['binary_id']
                actual_machine = load_late_machine_map(directory, capture)
                control = inspect_late_wait_control(
                    machine_map=actual_machine,
                    sass_lines=read_artifact(
                        directory, str(machine_base / 'lines.stdout')),
                    sass_json=read_artifact(directory,
                                            str(machine_base / 'json.stdout')),
                    plan=owner['plan'])
                capture['native_wait_control_file'] = str(
                    machine_base / 'late-wait-control.json')
                _persist(directory / capture['native_wait_control_file'],
                         (json.dumps(control, indent=2) + '\n').encode())
                from ..timeline_nvidia_late_boundaries import load_native_boundary_report
                try:
                    boundaries = load_native_boundary_report(
                        directory, capture, actual_machine)
                except (ValueError, OSError, KeyError, TypeError) as error:
                    boundaries = dict(status='native_boundaries_unavailable',
                                      reason=str(error),
                                      time_flows_qualified=False)
                capture['native_boundary_control_file'] = str(
                    machine_base / 'late-native-boundaries.json')
                _persist(directory / capture['native_boundary_control_file'],
                         (json.dumps(boundaries, indent=2) + '\n').encode())
                from ..timeline_nvidia_late_records import load_control_payload_agreement
                try:
                    agreement = load_control_payload_agreement(
                        directory, capture,
                        boundaries['relative_record_fields'])
                except (ValueError, OSError, KeyError, TypeError) as error:
                    agreement = dict(
                        status='native_control_payloads_unverified',
                        reason=str(error),
                        time_flows_qualified=False)
                capture['native_control_payload_file'] = str(
                    prefix.with_suffix('.native-control-payloads.json'))
                _persist(directory / capture['native_control_payload_file'],
                         (json.dumps(agreement, separators=(',', ':')) +
                          '\n').encode())
                from ..timeline_nvidia_late_payloads import load_shared_payload_bindings
                try:
                    binding = load_shared_payload_bindings(
                        directory, capture,
                        boundaries['shared_payload_values'])
                except (ValueError, OSError, KeyError, TypeError) as error:
                    binding = dict(
                        status='native_shared_payload_bindings_unverified',
                        reason=str(error),
                        time_flows_qualified=False)
                capture['native_shared_payload_file'] = str(
                    prefix.with_suffix('.native-shared-payloads.json'))
                _persist(directory / capture['native_shared_payload_file'],
                         (json.dumps(binding, separators=(',', ':')) +
                          '\n').encode())
                from ..timeline_nvidia_late_addresses import load_record_ordinal_bindings
                try:
                    ordinals = load_record_ordinal_bindings(
                        directory, capture,
                        boundaries['record_address_arithmetic'])
                except (ValueError, OSError, KeyError, TypeError) as error:
                    ordinals = dict(
                        status='native_record_ordinal_bindings_unverified',
                        reason=str(error),
                        time_flows_qualified=False)
                capture['native_record_ordinal_file'] = str(
                    prefix.with_suffix('.native-record-ordinals.json'))
                _persist(directory / capture['native_record_ordinal_file'],
                         (json.dumps(ordinals, separators=(',', ':')) +
                          '\n').encode())
            except (ValueError, OSError, KeyError, TypeError) as error:
                capture['counter_ns_status'] = dict(status='unavailable',
                                                    reason=str(error))
            else:
                views = derive_counter_ns_views(canonical, proofs)
                capture['counter_ns_exports'] = write_counter_exports(
                    directory, prefix, views, canonical, proofs=proofs)
                capture['counter_ns_status'] = dict(
                    status='counter_unit_only',
                    read_precision_status='unverified',
                    time_arrows_verified=False)
        if owner['submission_outcome'] == 'returned':
            try:
                from ..timeline_nvidia_offline import observed_dependency_inputs
                from ..timeline_dependency_perfetto import write_dependency_exports
                dependency_batch, dependency_proofs = observed_dependency_inputs(
                    directory, capture, raw)
                capture[
                    'observed_dependency_exports'] = write_dependency_exports(
                        directory, dependency_batch, dependency_proofs)
                capture['observed_dependency_status'] = dict(
                    status='observed_dynamic_dependencies_ns',
                    physical_temporal_comparison_verified=False,
                    read_precision_status='unverified',
                    time_arrows_verified=True)
            except (ValueError, OSError, KeyError, TypeError) as error:
                capture['observed_dependency_status'] = dict(
                    status='unavailable',
                    reason=str(error),
                    time_arrows_verified=False)
        if owner['submission_outcome'] == 'returned' and not capture.get(
                'observed_dependency_exports'):
            try:
                from ..timeline_nvidia_offline import shared_counter_inputs
                from ..timeline_perfetto import write_shared_counter_exports
                shared_batch, shared_proofs = shared_counter_inputs(
                    directory, capture, raw)
                capture[
                    'shared_counter_exports'] = write_shared_counter_exports(
                        directory, shared_batch, shared_proofs)
                capture['shared_counter_status'] = dict(
                    status='shared_counter_epoch_precision_unverified',
                    physical_temporal_comparison_verified=False,
                    time_arrows_verified=False)
            except (ValueError, OSError, KeyError, TypeError) as error:
                capture['shared_counter_status'] = dict(status='unavailable',
                                                        reason=str(error))
        if owner['submission_outcome'] == 'returned':
            from ..timeline_store import export_lock, find_committed_canonical
            with export_lock(directory):
                reused = find_committed_canonical(directory, canonical)
                if reused is not None:
                    capture['events_file'] = reused['file']
                    capture['events_storage'] = dict(
                        kind='committed_canonical_alias_v1', **reused)
                else:
                    _persist(directory / capture['events_file'],
                             (json.dumps(canonical, separators=(',', ':')) +
                              '\n').encode())
                    capture['events_storage'] = dict(kind='standalone_json_v1')
        from ..timeline_capture_store import persist_capture
        persist_capture(directory, str(prefix.with_suffix('.json')), capture)
        self._timeline_rows.append(
            dict(invocation_id=identity,
                 capture_id=owner['capture_id'],
                 binary_id=owner['binary_id'],
                 capture_file=str(prefix.with_suffix('.json')),
                 capture_status=capture['capture_status']))
        del self._timeline_pending[identity]

    def _retain_compiler_attempts(self, directory, deadline):
        """Copy original compiler receipts/logs before session staging cleanup."""
        allowed = {
            'ordinary.ll', 'instrumented.ll', 'manifest.json', 'stdout.log',
            'stderr.log', 'compile-receipt.json', 'inventory.json',
            'event-plan.json', 'inventory.stdout.log', 'inventory.stderr.log'
        }
        rows, total = [], 0
        root = self._late_transform.root
        attempts = sorted(root.iterdir())
        if len(attempts) > 128:
            raise RuntimeError(
                'Compiler attempt count exceeds retention budget')
        for attempt in attempts:
            if (attempt.is_symlink() or not attempt.is_dir()
                    or len(attempt.name) != 40
                    or not attempt.name.startswith('compile-')
                    or any(char not in '0123456789abcdef'
                           for char in attempt.name[8:])):
                raise RuntimeError('Unexpected compiler attempt path')
            for path in sorted(attempt.iterdir()):
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        'Compiler receipt retention exceeded export deadline')
                if path.is_symlink(
                ) or not path.is_file() or path.name not in allowed:
                    raise RuntimeError('Unexpected compiler attempt artifact')
                size = path.stat().st_size
                total += size
                if size > 16 * 1024 * 1024 or total > 32 * 1024 * 1024:
                    raise RuntimeError(
                        'Compiler attempt artifacts exceed retention budget')
                data = path.read_bytes()
                if len(data) != size:
                    raise RuntimeError(
                        'Compiler attempt changed during retention')
                retained = Path('compiler-attempts') / attempt.name / path.name
                _persist(directory / retained, data)
                rows.append(
                    dict(file=str(retained),
                         bytes=len(data),
                         sha256=hashlib.sha256(data).hexdigest()))
        _persist(
            directory / 'compiler-attempts/index.json',
            (json.dumps(dict(schema_version=1, artifacts=rows), indent=2) +
             '\n').encode())

    def flush_timeline(self, base):
        self.timeline_pool._check_thread()
        deadline = time.monotonic() + 60
        directory = Path(base).with_suffix('.timeline').resolve()
        if self._timeline_directory not in (None, str(directory)):
            raise RuntimeError(
                'Recover late timeline into its original evidence directory')

        def retain_compiler_attempts():
            # A large CUDA trace may use the raw-export time before retention
            # begins. Retention itself still has the original time and byte caps.
            retention_deadline = (time.monotonic() + 60 if getattr(
                self, '_separate_compiler_retention_deadline', False) else
                                  deadline)
            self._retain_compiler_attempts(directory, retention_deadline)

        try:
            # First give every completed device owner a raw-salvage opportunity.
            result = super().flush_timeline(base)
        except BaseException as primary:
            try:
                retain_compiler_attempts()
            except BaseException as secondary:
                if hasattr(primary, 'add_note'):
                    primary.add_note(
                        'Compiler receipt retention also failed: ' +
                        repr(secondary))
                else:
                    print('Compiler receipt retention also failed: ' +
                          repr(secondary),
                          file=sys.stderr)
            raise
        retain_compiler_attempts()
        return result
