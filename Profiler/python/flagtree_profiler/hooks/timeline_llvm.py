"""Shared compilation and launch lifecycle for LLVM Detail recorders."""
import functools
import hashlib
import json
from pathlib import Path
from contextlib import ExitStack
from .timeline_late import LateTimelineHook
from .instrumentation import InstrumentationHook
from .timeline import TimelineAllocator, _persist


def _replace(stack, obj, name, value):
    previous = getattr(obj, name)
    setattr(obj, name, value)

    def restore():
        if getattr(obj, name) is value:
            setattr(obj, name, previous)

    stack.callback(restore)


class LLVMTimelineHook(LateTimelineHook):
    install_profile_allocator = True

    def __init__(self, mode_obj, *, observation_plan, staging_base):
        from ..mode import Default
        self._late_base = Path(staging_base)
        self._late_objects = self._late_base.with_suffix('.late-objects')
        self._late_objects.mkdir(parents=True, exist_ok=True)
        tool = Path(__file__).parents[1] / '_bin' / self.tool_filename
        options = dict(max_sites=observation_plan['max_sites'],
                       capacity=observation_plan.get('record_capacity'))
        if observation_plan.get('common_policy_sha256') is not None:
            from functools import partial
            from flagtree.debugger.observation_plan import prepare_event_plan, policy_request
            request = policy_request(observation_plan.get('detail_level', 2),
                                     max_sites=observation_plan['max_sites'])
            if any(
                    observation_plan.get(key) != request[key]
                    for key in ('common_policy_sha256', 'record_fields')):
                raise ValueError('Common observation request mismatch')
            options.update(event_planner=partial(prepare_event_plan,
                                                 request=request),
                           selection_identity=request)
        else:
            options['detail_level'] = observation_plan.get('detail_level', 2)
        self._late_transform = self.transform_class(
            tool, self._late_base.with_suffix('.late-compiles'), **options)
        InstrumentationHook.__init__(self,
                                     Default(buffer_size=32768),
                                     observation_plan=observation_plan)

    def _init_timeline(self):
        capacity = self._late_transform.capacity or 4096
        budget = max(8 * 1024 * 1024, 2 * 4 * (6 + 4 * capacity) * 8 + 128)
        self._init_timeline_state(self.transport_class(),
                                  guard_bytes=128,
                                  max_pending_bytes=budget)
        self.allocator = TimelineAllocator(self)

    def _timeline_fingerprint(self):
        return hashlib.sha256(
            json.dumps(dict(tool=self._late_transform.cache_identity,
                            hook=hashlib.sha256(
                                Path(__file__).read_bytes()).hexdigest()),
                       sort_keys=True).encode()).hexdigest()

    def activate(self):
        from triton.runtime.jit import JITFunction
        from ..flags import run_with_instrumentation, set_instrumentation_on

        if InstrumentationHook.active_count:
            raise RuntimeError('Another instrumentation backend is active')
        self._timeline_cache_key = self._timeline_fingerprint()
        mode = (f'flagprism_{self.recorder_backend}_timeline_v1:' +
                self._timeline_cache_key)
        previous_run = JITFunction.run
        activation = {'enabled': False}

        @functools.wraps(previous_run)
        def run(jit, *args, **kwargs):
            if not activation['enabled']:
                return previous_run(jit, *args, **kwargs)
            self.timeline_pool._check_thread()
            kwargs['instrumentation_mode'] = mode
            try:
                return run_with_instrumentation(previous_run, jit, args,
                                                kwargs)
            except BaseException as error:
                self._timeline_abort(error)
                raise

        with ExitStack() as stack:
            self._install_host(stack, mode, activation)
            if self.install_profile_allocator:
                from triton.runtime import _allocation
                previous_allocator = _allocation._profile_allocator.get()

                def restore_allocator():
                    if _allocation._profile_allocator.get() is self.allocator:
                        _allocation.set_profile_allocator(previous_allocator)

                self.allocator.recording_mode = mode
                stack.callback(setattr, self.allocator, "recording_mode", None)
                _allocation.set_profile_allocator(self.allocator)
                stack.callback(restore_allocator)
            _replace(stack, JITFunction, 'run', run)
            set_instrumentation_on()
            self._host_hooks = stack.pop_all()
        self._run_activation = activation
        self._activated = activation['enabled'] = True
        InstrumentationHook.active_count += 1

    def deactivate(self):
        from ..flags import set_instrumentation_off

        if not self._activated:
            return
        self._run_activation['enabled'] = False
        self._activated = False
        try:
            self._host_hooks.close()
        finally:
            InstrumentationHook.active_count -= 1
            set_instrumentation_off()

    def _install_llvm_stage(self,
                            stack,
                            mode,
                            activation,
                            matches,
                            *,
                            cache_token=None):
        from triton import knobs
        from flagtree.debugger.compiler import get_instrumentation_mode, set_instrumentation_mode

        previous_stages = knobs.runtime.add_stages_inspection_hook
        previous_mode = knobs.compilation.instrumentation_mode
        previous_debugger_mode = get_instrumentation_mode()

        def stages_hook(backend=None,
                        stages=None,
                        options=None,
                        language=None,
                        capability=None):
            if backend is None:
                key, prior = previous_stages() if previous_stages else ('', '')
                if cache_token is None or not activation['enabled']:
                    return key, prior
                digest = hashlib.sha256(
                    (str(prior) + cache_token).encode()).hexdigest()
                return f'{key}:flagprism_{self.recorder_backend}', digest
            if previous_stages is not None:
                previous_stages(backend, stages, options, language, capability)
            if activation['enabled'] and matches(backend):
                ordinary = stages['llir']

                def llir(source, metadata):
                    return self._late_transform(ordinary(source, metadata),
                                                metadata)

                stages['llir'] = llir

        def restore_mode():
            if knobs.compilation.instrumentation_mode == mode:
                knobs.compilation.instrumentation_mode = previous_mode
            if get_instrumentation_mode() == mode:
                set_instrumentation_mode(previous_debugger_mode)

        knobs.compilation.instrumentation_mode = mode
        stack.callback(restore_mode)
        _replace(stack, knobs.runtime, 'add_stages_inspection_hook',
                 stages_hook)

    def _install_scratch_admission(self, stack, activation, launcher_type):
        previous_launch = launcher_type.__call__

        @functools.wraps(previous_launch)
        def launch(launcher, grid_x, grid_y, grid_z, stream, function, *args):
            if activation['enabled'] and getattr(
                    launcher.metadata, 'flagprism_late_manifest', None):
                self.allocator.validate_launch(
                    function=function,
                    grid=(grid_x, grid_y, grid_z),
                    scratch_size=launcher.profile_scratch_size,
                    alignment=launcher.profile_scratch_align,
                    num_ctas=launcher.metadata.num_ctas,
                    stream=stream,
                )
            return previous_launch(launcher, grid_x, grid_y, grid_z, stream,
                                   function, *args)

        _replace(stack, launcher_type, '__call__', launch)

    def _decode_timeline_original(self, identity, directory, deadline):
        from ..timeline_capture_store import load_capture
        capture = load_capture(directory, self._timeline_pending[identity])
        owner = capture['owner']
        raw = (directory / capture['raw_file']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != capture['raw_sha256']:
            raise RuntimeError(self.recorder_backend + ' retained raw changed')
        if owner['submission_outcome'] == 'returned':
            canonical = self._canonicalize(raw,
                                           owner=owner,
                                           metadata=capture['metadata'])
            events_file = str(
                (Path('captures') / identity).with_suffix('.events.json'))
            _persist(directory / events_file,
                     json.dumps(canonical, separators=(',', ':')).encode())
            from ..timeline_raw_perfetto import write_counter_tick_exports
            capture['counter_tick_exports'] = write_counter_tick_exports(
                directory,
                Path('captures') / identity, canonical)
            capture.update(capture_status='raw_complete'
                           if canonical['complete'] else 'incomplete',
                           events_file=events_file,
                           record_backend=self.recorder_backend + '-late-1',
                           counter_ns_status={
                               'status':
                               'unavailable',
                               'reason':
                               self.recorder_backend +
                               ' counter period/alignment not qualified'
                           })
        else:
            capture['capture_status'] = 'aborted'
        prefix = Path('captures') / identity
        from ..timeline_capture_store import persist_capture
        # The original helper updates the common capture ledger and preserves its raw bindings.
        persist_capture(directory, str(prefix.with_suffix('.json')), capture)
        self._timeline_rows.append(
            dict(invocation_id=identity,
                 capture_id=owner['capture_id'],
                 binary_id=owner['binary_id'],
                 capture_file=str(prefix.with_suffix('.json')),
                 capture_status=capture['capture_status']))
        del self._timeline_pending[identity]
