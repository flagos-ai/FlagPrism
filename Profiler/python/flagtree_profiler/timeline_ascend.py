"""Deferred Ascend stream transport and automatic public timeline collector."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

from .hooks.timeline import DebuggerTimelineCollector, _persist
from .timeline_events_ascend import LAYOUT, compiler_actors, retained_binary


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def plan_ascend_storage(plan, *, grid, scratch_size, alignment, num_ctas,
                        max_raw_bytes):
    metadata = plan.get('compiler_metadata') or {}
    _need(
        metadata.get('hash') == plan.get('binary_id'),
        'Ascend plan/binary mismatch')
    compiler_actors(metadata)
    _need(
        type(grid) in (list, tuple) and len(grid) == 3
        and all(type(x) is int and 0 <= x <= 0x7fffffff for x in grid),
        'Invalid actual Ascend grid')
    volume = grid[0] * grid[1] * grid[2]
    _need(volume <= 0x7fffffff, 'Ascend logical grid exceeds bounded indexing')
    capacity = metadata['debug_record_capacity']
    stride = 64 + 64 * capacity
    _need(
        type(scratch_size) is int and scratch_size == stride
        and type(alignment) is int and alignment == 64 and num_ctas is None,
        'Ascend storage request contradicts the paired publisher')
    programs = () if not volume else (0, ) if volume == 1 else (0, volume - 1)
    size = len(programs) * 3 * stride
    _need(
        type(max_raw_bytes) is int and 0 < max_raw_bytes <= 0x7fffffff
        and size <= max_raw_bytes,
        'Ascend compact storage exceeds the admission budget')
    return dict(storage_version=1,
                publisher_version=1,
                grid=tuple(grid),
                programs=programs,
                slots=tuple(enumerate(programs)),
                alignment=64,
                scratch_size=stride,
                raw_bytes=size)


class AscendTimelineTransport:

    def __init__(self):
        import torch
        import torch_npu  # noqa: F401
        self.torch = torch
        self._prepared = {}

    def validate_executable(self, function, *, binary_id):
        kernel = self._prepared.get(binary_id)
        _need(
            kernel is not None and kernel.hash == binary_id
            and kernel.function is not None and type(function) is dict
            and function.get('kind') == 'ascend.compiled_kernel'
            and function.get('binary_id') == binary_id
            and function.get('binary_sha256') == hashlib.sha256(
                bytes(kernel.kernel)).hexdigest(),
            'Ascend requires the actual loaded compiled executable')

    def plan_storage(self, plan, **kwargs):
        return plan_ascend_storage(plan, **kwargs)

    def validate_target(self, *, device, stream):
        from flagtree.debugger.graph_guard import require_eager
        _need(self.torch.npu.current_device() == device,
              'Ascend launch device changed')
        actual = self.torch.npu.current_stream(device)
        _need(
            int(actual.npu_stream) == stream,
            'Ascend launch stream differs from the actual current queue')
        require_eager('ascend', stream=stream)

    def allocate(self, owner):
        torch = self.torch
        with torch.npu.device(owner['device']):
            stream = torch.npu.current_stream(owner['device'])
            _need(
                int(stream.npu_stream) == owner['stream'],
                'Ascend queue changed before allocation')
            event = torch.npu.Event(enable_timing=False)
            # No initialization is submitted until the owner holds all resources.
            allocation = torch.empty(owner['physical_bytes'],
                                     dtype=torch.uint8,
                                     device='npu:' + str(owner['device']))
        _need(
            owner['guard_bytes'] == 128 and allocation.data_ptr() % 64 == 0,
            'Ascend timeline requires aligned storage and both allocation guards'
        )
        return dict(allocation=allocation,
                    buffer=allocation[64:-64],
                    stream=stream,
                    event=event,
                    kernel_ref=self._prepared[owner['binary_id']])

    def initialize(self, owner):
        resource = owner['resource']
        with self.torch.npu.device(owner['device']), self.torch.npu.stream(
                resource['stream']):
            resource['buffer'].zero_()
            resource['allocation'][:64].fill_(165)
            resource['allocation'][-64:].fill_(165)

    def launch_buffer(self, owner):
        return int(owner['resource']['buffer'].data_ptr())

    def record_completion(self, owner):
        with self.torch.npu.device(owner['device']):
            owner['resource']['event'].record(owner['resource']['stream'])

    def completion_ready(self, owner):
        with self.torch.npu.device(owner['device']):
            return owner['resource']['event'].query()

    def read_raw(self, owner):
        from .timeline_runtime import TimelineReadback
        resource = owner['resource']
        with self.torch.npu.device(owner['device']), self.torch.npu.stream(
                resource['stream']):
            data = resource['allocation'].cpu().numpy().tobytes()
        guard = data[:64] + data[-64:]
        errors = () if guard == bytes([165]) * 128 else (
            'allocation_guard_changed', )
        return TimelineReadback(data[64:-64], guard, errors)

    def release(self, owner):
        owner['resource'] = None


def ascend_pending_byte_budget(record_capacity=None):
    """Keep the default admission window when explicitly enlarging each ring.

    A maximum-size launch owns two programs, three actor slots per program,
    and allocation guards. Scaling their physical size preserves the number of
    pending full-size launches admitted by the original 8 MiB policy. This is
    an admission ceiling, not eager allocation; owner-count limits still apply.
    """
    default_budget = 8 * 1024 * 1024
    if record_capacity is None:
        return default_budget
    if type(record_capacity) is not int or not 1 <= record_capacity <= 16384:
        raise ValueError('Ascend timeline pair capacity must be 1..16384')
    default_physical = 2 * 3 * (64 + 64 * 2048) + 128
    physical = 2 * 3 * (64 + 64 * record_capacity) + 128
    return max(default_budget,
               (default_budget * physical + default_physical - 1) //
               default_physical)


class AscendTimelineCollector(DebuggerTimelineCollector):

    def __init__(self, *, staging_base, record_capacity=None):
        super().__init__(
            AscendTimelineTransport(),
            staging_base,
            guard_bytes=128,
            max_pending_bytes=ascend_pending_byte_budget(record_capacity))

    executable_kind = 'ascend.compiled_kernel'
    device_type = 'npu'

    def _validate_compiled_kernel(self, actual, binary):
        _need(
            retained_binary(actual) == binary,
            'Actual loaded binary differs from the retained SDK output')

    def _launch_layout(self, actual):
        fields = dict(
            record_layout=LAYOUT,
            record_plan=[],
            records_per_instance=actual['debug_records_per_instance'])
        return fields, 64 + 64 * actual['debug_record_capacity'], 64

    def _entry_identity(self, kernel):
        return dict(entry_name=kernel.name)

    def _launch_evidence(self, device_api, device):
        return dict(runtime_device=dict(
            device=device, name=device_api.get_device_name(device)))

    @contextmanager
    def _bind_executable(self, kernel):
        prepared = self.timeline_pool.transport._prepared
        prepared[kernel.hash] = kernel
        try:
            yield
        finally:
            prepared.pop(kernel.hash, None)

    def _decode_timeline_original(self, identity, directory, deadline):
        from .timeline_events_ascend import attach_ascend_timeline_export
        from .timeline_capture_store import load_capture
        capture = load_capture(directory, self._timeline_pending[identity])
        owner = capture['owner']
        raw = (directory / capture['raw_file']).read_bytes()
        _need(
            hashlib.sha256(raw).hexdigest() == capture['raw_sha256'],
            'Retained Ascend raw changed')
        _need(
            owner.get('readback_integrity', {}).get('status') != 'invalid',
            'Ascend readback integrity failed')
        prefix = Path('captures') / identity
        capture['capture_status'] = 'aborted'
        if owner['submission_outcome'] == 'returned':
            exported = attach_ascend_timeline_export(
                raw,
                owner=owner,
                metadata=capture['metadata']['compiler_metadata'],
                association=capture['launch'])
            batch = exported['canonical_timeline']
            capture.update(events_file=str(prefix.with_suffix('.events.json')),
                           capture_status='raw_complete'
                           if batch['complete'] else 'incomplete')
            _persist(
                directory / capture['events_file'],
                json.dumps(batch, separators=(',', ':'),
                           allow_nan=False).encode())
            from .timeline_ascend_machine import inspect_capture_binary
            capture['machine_counter_mapping'] = inspect_capture_binary(
                directory, metadata=capture['metadata'], deadline=deadline)
            try:
                from .timeline_unit_ascend import load_counter_unit_proofs
                from .timeline_views import derive_counter_ns_views
                from .timeline_perfetto import write_counter_exports
                proofs = load_counter_unit_proofs(directory, capture, batch)
                views = derive_counter_ns_views(batch, proofs)
                capture['counter_ns_exports'] = write_counter_exports(
                    directory, prefix, views, batch, proofs=proofs)
                capture['counter_ns_status'] = dict(
                    status='counter_unit_only',
                    read_precision_status='unverified',
                    time_arrows_verified=False)
            except (ValueError, OSError, KeyError, TypeError,
                    UnicodeError) as error:
                capture['counter_ns_status'] = dict(status='unavailable',
                                                    reason=str(error))
            if not capture.get('counter_ns_exports'):
                from .timeline_raw_perfetto import write_counter_tick_exports
                capture['counter_tick_exports'] = write_counter_tick_exports(
                    directory, prefix, batch)
            try:
                from .timeline_ascend_native import load_observed_dependency_inputs
                from .timeline_dependency_perfetto import write_dependency_exports
                dependency_batch, dependency_proofs = load_observed_dependency_inputs(
                    directory, capture, raw)
                capture[
                    'observed_dependency_exports'] = write_dependency_exports(
                        directory, dependency_batch, dependency_proofs)
                capture['observed_dependency_status'] = dict(
                    status='observed_dynamic_dependencies',
                    clock_scope_kind='single_observer',
                    observer_epoch_alignment_verified=False,
                    physical_completion_time_qualified=False,
                    hardware_busy_qualified=False)
            except (ValueError, OSError, KeyError, TypeError,
                    UnicodeError) as error:
                capture['observed_dependency_status'] = dict(
                    status='unavailable', reason=str(error))
            from flagtree.debugger import api
            api._exported_runs.append(exported)
        from .timeline_capture_store import persist_capture
        persist_capture(directory, str(prefix.with_suffix('.json')), capture)
        self._timeline_rows.append(
            dict(invocation_id=identity,
                 capture_id=owner['capture_id'],
                 binary_id=owner['binary_id'],
                 capture_file=str(prefix.with_suffix('.json')),
                 capture_status=capture['capture_status']))
        del self._timeline_pending[identity]
