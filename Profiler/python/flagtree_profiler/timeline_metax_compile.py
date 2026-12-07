"""MetaX compiler LLVM transform used by automatic timeline capture.

The matching parent compiler invokes this after O3 and scratch metadata
extraction. Each attempt retains original IR, native output, logs and an
identity receipt. Metadata is committed only after bounded native validation.
This module does not launch kernels or assert machine/time qualifications.
"""
import base64
import zlib
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from ._llvm_recorder import (
    LateCompileError,
    bounded_integer as _integer,
    file_sha256 as _sha,
    retain_failure_receipt,
    run_recorder,
    validate_record_layout,
)
from . import _llvm_recorder

NAVIGATION_NORMALIZATION = 'llvm-module-id-comment-v1'


def navigation_input_sha256(llvm_text):
    # Only this nonsemantic compiler-temporary comment is normalized. Raw LLVM
    # and its input_sha256 remain unchanged and independently retained.
    first, separator, remainder = llvm_text.partition('\n')
    normalized = ("; ModuleID = '<flagprism-navigation-v1>'" + separator +
                  remainder
                  if first.startswith('; ModuleID = ') else llvm_text)
    return hashlib.sha256(normalized.encode()).hexdigest()


class MetaxLLVMTransform:
    recorder_backend = "metax"
    """One capture's callable compiler hook with retained per-compile attempts."""

    def __init__(self,
                 tool,
                 artifact_root,
                 *,
                 max_sites=8,
                 detail_level=2,
                 event_planner=None,
                 selection_identity=None,
                 compact_core_records=False,
                 capacity=None,
                 record_batch_size=8,
                 timeout=120):
        self.tool = Path(tool).resolve(strict=True)
        if not self.tool.is_file() or not os.access(self.tool, os.X_OK):
            raise LateCompileError('Late recorder is not an executable file')
        self.tool_sha256 = _sha(self.tool)
        self.recorder_validation_sha256 = _sha(Path(_llvm_recorder.__file__))
        self.root = Path(artifact_root)
        self.root.mkdir(parents=True, exist_ok=True)
        if (event_planner is None) != (selection_identity is None):
            raise LateCompileError(
                'Planner and opaque selection identity must be paired')
        if event_planner is not None and not callable(event_planner):
            raise LateCompileError('Expected a callable common event planner')
        self.event_planner = event_planner
        if type(compact_core_records) is not bool:
            raise LateCompileError(
                'Expected a boolean recorder codec capability')
        self.compact_core_records = compact_core_records
        self.selection_identity = (
            None if selection_identity is None else json.loads(
                json.dumps(selection_identity, sort_keys=True)))
        self.detail_level = _integer(detail_level, 'detail level', 1, 2)
        self.max_sites = _integer(max_sites, 'site budget', 1, 128)
        self.capacity = None if capacity is None else _integer(
            capacity, 'record capacity', 1, 32768)
        self.timeout = _integer(timeout, 'compile timeout', 1, 120)
        self.record_batch_size = _integer(record_batch_size,
                                          'record batch size', 1, 32)

    @property
    def cache_identity(self):
        if self.event_planner is not None:
            return dict(
                backend=self.recorder_backend,
                transform_version=5,
                selection_identity=self.selection_identity,
                tool_sha256=self.tool_sha256,
                recorder_validation_sha256=self.recorder_validation_sha256,
                navigation_input_normalization=NAVIGATION_NORMALIZATION,
                inventory_version=1,
                recorder='shared-event-plan-v1',
                capacity=self.capacity,
                record_batch_size=self.record_batch_size,
                **({
                    'compact_core_records': True
                } if self.compact_core_records else {}),
                profile_argument_abi=1)
        return dict(backend=self.recorder_backend,
                    transform_version=4,
                    detail_level=self.detail_level,
                    navigation_input_normalization=NAVIGATION_NORMALIZATION,
                    phase_policy=
                    'cfg-source-or-native-role-after-checkpoint-coordinates-v5'
                    if self.detail_level == 1 else 'legacy-logical-sites-v1',
                    tool_sha256=self.tool_sha256,
                    recorder_validation_sha256=self.recorder_validation_sha256,
                    max_sites=self.max_sites,
                    capacity=self.capacity,
                    capacity_policy='bounded-actor-bytes-v4'
                    if self.capacity is None else 'explicit-record-count',
                    profile_argument_abi=1,
                    actors='one-actual-thread-per-program',
                    compact_programs=True,
                    batch_records=self.record_batch_size > 1,
                    record_batch_size=self.record_batch_size,
                    bypass_unselected_programs=True,
                    publication_policy=
                    "bounded-eight-register-tail-and-streaming-batches-v5"
                    if self.detail_level == 1 else "bounded-site-batches-v3")

    def __call__(self, llvm_text, metadata):
        if not isinstance(llvm_text, str) or not llvm_text.strip():
            raise LateCompileError('Expected nonempty optimized LLVM text')
        if not isinstance(metadata, dict):
            raise LateCompileError('Expected mutable compiler metadata')
        if metadata.get('debug_enabled') or metadata.get(
                'debug_launch_hidden_arg'):
            raise LateCompileError(
                'MetaX timeline cannot overwrite an active debugger ABI')
        if (metadata.get('profile_scratch_size', 0) != 0
                or 'flagprism_late_manifest' in metadata):
            raise LateCompileError(
                'Existing instrumentation cannot be overwritten')
        if _sha(self.tool) != self.tool_sha256:
            raise LateCompileError(
                'Recorder executable changed after capture binding')
        attempt = self.root / ('compile-' + uuid.uuid4().hex)
        attempt.mkdir(exist_ok=False)
        source, output, manifest = (attempt / n
                                    for n in ('ordinary.ll', 'instrumented.ll',
                                              'manifest.json'))
        source.write_text(llvm_text)
        argv = [
            str(self.tool),
            str(source), '--flagtree-profile-abi=1', '--group-matrix',
            '--compact-programs', '--bypass-unselected-programs',
            '--record-batch-size=' + str(self.record_batch_size),
            '--max-sites=' + str(self.max_sites), '--capacity=' +
            str(self.capacity if self.capacity is not None else 4096),
            '--output=' + str(output), '--manifest=' + str(manifest)
        ]
        if self.event_planner is None:
            argv.append('--detail-level=' + str(self.detail_level))
        elif self.compact_core_records:
            argv.append('--compact-core-records')
        if self.capacity is None:
            argv.append('--auto-capacity')
        receipt = dict(state='starting',
                       argv=argv,
                       cache_identity=self.cache_identity,
                       input_sha256=_sha(source))
        receipt_path = attempt / 'compile-receipt.json'

        def save():
            receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')

        save()
        started = time.monotonic_ns()
        try:
            common_inventory = common_event_plan = None
            if self.event_planner is not None:
                from flagtree.debugger.observation_plan import (
                    validate_inventory, validate_event_plan)
                inventory_path = attempt / 'inventory.json'
                inspect_argv = [
                    str(self.tool),
                    str(source), '--flagtree-profile-abi=1', '--group-matrix',
                    '--inventory-only', '--output=' + str(output),
                    '--manifest=' + str(inventory_path)
                ]
                receipt.update(state='inspecting', inventory_argv=inspect_argv)
                save()
                code = run_recorder(inspect_argv,
                                    attempt,
                                    self.timeout,
                                    receipt,
                                    save,
                                    inventory=True,
                                    started=started)
                if code:
                    raise LateCompileError(
                        'Native inventory analysis failed (exit ' + str(code) +
                        ')')
                if inventory_path.stat().st_size > 64 * 1024 * 1024:
                    raise LateCompileError(
                        'Native inventory exceeds artifact budget')
                common_inventory = json.loads(inventory_path.read_text())
                validate_inventory(common_inventory)
                if common_inventory['input_sha256'] != receipt['input_sha256']:
                    raise LateCompileError(
                        'Inventory ordinary input binding differs')
                common_event_plan = self.event_planner(common_inventory)
                validate_event_plan(common_inventory, common_event_plan)
                event_path = attempt / 'event-plan.json'
                event_path.write_text(
                    json.dumps(common_event_plan, indent=2) + '\n')
                argv.append('--event-plan=' + str(event_path))
                receipt.update(
                    state='planned',
                    inventory_sha256=common_event_plan['inventory_sha256'],
                    event_plan_sha256=common_event_plan['plan_sha256'])
                save()
            code = run_recorder(argv,
                                attempt,
                                self.timeout,
                                receipt,
                                save,
                                inventory=False,
                                started=started)
            if code:
                raise LateCompileError('Native LLVM recorder failed (exit ' +
                                       str(code) + ')')
            if output.stat().st_size > 64 * 1024 * 1024 or manifest.stat(
            ).st_size > 8 * 1024 * 1024:
                raise LateCompileError(
                    'Native LLVM output exceeds artifact budget')
            transformed = output.read_text()
            if not transformed.strip():
                raise LateCompileError(
                    'Native LLVM recorder returned empty IR')
            plan = json.loads(manifest.read_text())
            if (type(plan) is not dict
                    or plan.get('recorder_backend') != self.recorder_backend
                    or plan.get('schema_version') != 1
                    or plan.get('profile_argument_abi') != 1
                    or plan.get('word_layout') != 'program/logical_word/actor'
                    or plan.get('compact_programs') is not True
                    or plan.get('batch_records') is not (self.record_batch_size
                                                         > 1)
                    or plan.get('record_batch_size') != self.record_batch_size
                    or plan.get('bypass_unselected_programs') is not True
                    or plan.get('max_sites') != self.max_sites
                    or (self.event_planner is None
                        and plan.get('detail_level', 2) != self.detail_level)):
                raise LateCompileError(
                    'Native manifest does not match requested recording ABI')
            if self.event_planner is None and self.detail_level == 1 and (
                    plan.get('header_identity_version') != 2
                    or plan.get('header_encoding')
                    != 'metax-program-coordinates-v2'
                    or plan.get('program_identity_encoding')
                    != 'coordinates-x32-y32-z32' or plan.get('phase_policy')
                    != self.cache_identity['phase_policy']
                    or plan.get('publication_policy')
                    != self.cache_identity['publication_policy'] or any(
                        site.get('record_semantics') !=
                        'observer_checkpoint_after'
                        for site in plan.get('sites', []))):
                raise LateCompileError(
                    'Native overview observation policy differs')
            if self.event_planner is not None:
                if (plan.get('observation_inventory') != common_inventory
                        or plan.get('event_plan') != common_event_plan
                        or 'detail_level' in plan
                        or plan.get('header_encoding') != 'linear-program-v1'
                        or plan.get('phase_policy') != 'public-event-plan-v1'
                        or plan.get('shared_base_status')
                        != ('recorded' if 'available_payload'
                            in common_event_plan['record_contract']
                            ['requested_fields'] else 'not_requested') or [
                                site.get('common_event')
                                for site in plan.get('sites', [])
                            ] != common_event_plan['events']):
                    raise LateCompileError(
                        'Native recorder changed the public event plan')
                plan['selection_identity'] = self.selection_identity
                expected_core = (self.compact_core_records
                                 and plan.get('actors') == 1
                                 and 'available_payload'
                                 not in common_event_plan['record_contract']
                                 ['requested_fields']
                                 and all(not e['payload_fields']
                                         for e in common_event_plan['events']))
                if (plan.get('record_layout_version',
                             1) != (2 if expected_core else 1)
                        or plan.get('record_encoding')
                        != ('metax-core16-delta32-escape-v1'
                            if expected_core else None)):
                    raise LateCompileError(
                        'Native recorder codec differs from public field capability'
                    )
            actors = _integer(plan.get('actors'), 'actual actor count', 1,
                              1024)
            dims = plan.get('block_dimensions')
            if not isinstance(dims, list) or len(dims) != 3:
                raise LateCompileError('Missing actual block dimensions')
            product = 1
            for value in dims:
                product *= _integer(value, 'actual block dimension', 1, 1024)
            if actors > product:
                raise LateCompileError(
                    'Observer count exceeds actual block dimensions')
            stride, _ = validate_record_layout(plan, actors, self.capacity)
            # Keep this outside compiler_binding: the existing cache verifier
            # reconstructs and compares all other plan fields from raw LLVM.
            plan['navigation_input_sha256'] = navigation_input_sha256(
                llvm_text)
            plan['navigation_input_normalization'] = NAVIGATION_NORMALIZATION
            plan['compiler_binding'] = dict(
                input_sha256=receipt['input_sha256'],
                output_sha256=_sha(output),
                tool_sha256=self.tool_sha256,
                transform_version=5 if self.event_planner is not None else 4)
            receipt.update(state='validated',
                           output_sha256=_sha(output),
                           manifest_sha256=_sha(manifest),
                           stride_bytes=stride)
            save()
            metadata.update(
                flagprism_late_ordinary_llvm_zlib_b64=base64.b64encode(
                    zlib.compress(llvm_text.encode())).decode("ascii"),
                profile_scratch_size=stride,
                profile_scratch_align=8,
                flagprism_late_manifest=plan)
            return transformed
        except BaseException as error:
            receipt.update(state='failed',
                           error_type=type(error).__name__,
                           error=str(error),
                           wall_ns=time.monotonic_ns() - started)
            retain_failure_receipt(save, error)
            raise
