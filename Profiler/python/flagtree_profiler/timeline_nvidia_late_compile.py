"""NVIDIA optimized-LLVM transform used by automatic timeline capture.

The matching parent compiler invokes this after O3 and scratch metadata
extraction. Each attempt retains original IR, native output, logs and an
identity receipt. Metadata is committed only after bounded native validation.
This module does not launch kernels or assert machine/time qualifications.
"""
import base64
import zlib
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


class LateLLVMTransform:
    """One capture's callable compiler hook with retained per-compile attempts."""

    def __init__(self,
                 tool,
                 artifact_root,
                 *,
                 max_sites=8,
                 capacity=None,
                 event_planner=None,
                 selection_identity=None,
                 timeout=120):
        self.tool = Path(tool).resolve(strict=True)
        if not self.tool.is_file() or not os.access(self.tool, os.X_OK):
            raise LateCompileError('Late recorder is not an executable file')
        self.tool_sha256 = _sha(self.tool)
        self.recorder_validation_sha256 = _sha(Path(_llvm_recorder.__file__))
        self.root = Path(artifact_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_sites = _integer(max_sites, 'site budget', 1, 128)
        self.capacity = None if capacity is None else _integer(
            capacity, 'record capacity', 1, 4096)
        if (event_planner is None) != (selection_identity is None):
            raise LateCompileError(
                'Planner and selection identity must be paired')
        if event_planner is not None and not callable(event_planner):
            raise LateCompileError('Expected a callable common event planner')
        self.event_planner = event_planner
        self.selection_identity = (
            None if selection_identity is None else json.loads(
                json.dumps(selection_identity, sort_keys=True)))
        self.timeout = _integer(timeout, 'compile timeout', 1, 120)

    @property
    def _batch_records_requested(self):
        # Preserve the existing machine/store provenance path for payloads.
        # Timing-only observations can publish promptly with lower live ranges.
        return (self.event_planner is None or 'available_payload'
                in self.selection_identity['record_fields'])

    @property
    def cache_identity(self):
        if self.event_planner is not None:
            return dict(
                transform_version=7,
                recorder='shared-event-plan-v1',
                tool_sha256=self.tool_sha256,
                recorder_validation_sha256=self.recorder_validation_sha256,
                selection_identity=self.selection_identity,
                max_sites=self.max_sites,
                capacity=self.capacity,
                profile_argument_abi=1,
                actors='full-cta',
                compact_programs=True,
                batch_records=self._batch_records_requested)
        return dict(transform_version=2,
                    tool_sha256=self.tool_sha256,
                    recorder_validation_sha256=self.recorder_validation_sha256,
                    max_sites=self.max_sites,
                    capacity=self.capacity,
                    capacity_policy='bounded-actor-bytes-v4'
                    if self.capacity is None else 'explicit-record-count',
                    profile_argument_abi=1,
                    actors='full-cta',
                    compact_programs=True,
                    batch_records=True)

    def __call__(self, llvm_text, metadata):
        if not isinstance(llvm_text, str) or not llvm_text.strip():
            raise LateCompileError('Expected nonempty optimized LLVM text')
        if not isinstance(metadata, dict):
            raise LateCompileError('Expected mutable compiler metadata')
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
            '--compact-programs', '--full-cta',
            '--max-sites=' + str(self.max_sites), '--capacity=' +
            str(self.capacity if self.capacity is not None else 4096),
            '--output=' + str(output), '--manifest=' + str(manifest)
        ]
        # Auxiliary payloads retain legacy batch/store provenance; timing-only
        # common observations publish at each coalesced boundary.
        if self._batch_records_requested:
            argv.append('--batch-records')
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
                from flagtree.debugger.observation_plan import validate_inventory, validate_event_plan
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
                if (common_event_plan['source_budget'] != self.max_sites
                        or common_event_plan['record_contract']
                    ['requested_fields']
                        != self.selection_identity['record_fields']
                        or common_event_plan['policy']['implementation_sha256']
                        != self.selection_identity['common_policy_sha256']):
                    raise LateCompileError(
                        'Plan differs from this capture selection identity')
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
            if (type(plan) is not dict or plan.get('schema_version') != 1
                    or plan.get('profile_argument_abi') != 1
                    or plan.get('word_layout') != 'program/logical_word/actor'
                    or plan.get('compact_programs') is not True
                    or plan.get('batch_records')
                    is not self._batch_records_requested
                    or plan.get('max_sites') != self.max_sites):
                raise LateCompileError(
                    'Native manifest does not match requested recording ABI')
            actors = _integer(plan.get('actors'), 'actual actor count', 1,
                              1024)
            dims = plan.get('block_dimensions')
            if not isinstance(dims, list) or len(dims) != 3:
                raise LateCompileError('Missing actual block dimensions')
            product = 1
            for value in dims:
                product *= _integer(value, 'actual block dimension', 1, 1024)
            if (actors != product
                    or plan.get('dependency_footprint_complete') is not True):
                raise LateCompileError(
                    'Full CTA capture does not cover the actual block')
            stride, sites = validate_record_layout(plan, actors, self.capacity)
            if self.event_planner is not None:
                if (plan.get('observation_inventory') != common_inventory
                        or plan.get('event_plan') != common_event_plan
                        or [site.get('common_event')
                            for site in sites] != common_event_plan['events']):
                    raise LateCompileError(
                        'Native output differs from its public event plan')
            plan['compiler_binding'] = dict(
                input_sha256=receipt['input_sha256'],
                output_sha256=_sha(output),
                tool_sha256=self.tool_sha256,
                transform_version=self.cache_identity['transform_version'])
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
