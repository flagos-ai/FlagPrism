"""
Test module for FlagTree Profiler's API functionality.
No GPU kernel should be declared in this test.
Profile correctness tests involving GPU kernels should be placed in `test_profile.py`.
"""

import importlib
import json
import flagtree.profiler as profiler
import pathlib
from types import SimpleNamespace
from unittest.mock import Mock, call
import pytest
import triton
from flagtree.profiler.hooks.hook import HookManager, RecordingAllocator
from flagtree.profiler.hooks.launch import LaunchHook
from flagtree.profiler.hooks.instrumentation import InstrumentationHook

_profile_module = importlib.import_module("flagtree.profiler.profile")


def _uses_single_session_vendor_runtime():
    try:
        selected = _profile_module._select_backend()
    except Exception:
        return False
    return selected not in {"nvidia", "cupti", "roctracer"}


def _lacks_gpu_instrumentation_runtime():
    try:
        backend = triton.runtime.driver.active.get_current_target().backend
    except RuntimeError:
        return False
    return backend not in {"cuda", "hip"}


@pytest.fixture(autouse=True)
def _cleanup_active_sessions():
    yield
    try:
        profiler.finalize()
    except Exception:
        _profile_module._drop_all_sessions()


def test_profile_single_session(tmp_path: pathlib.Path):
    temp_file0 = tmp_path / "test_profile0.hatchet"
    session_id0 = profiler.start(str(temp_file0.with_suffix("")))
    # FlagPrism: native tests may have consumed session IDs before this test;
    # use the returned ID instead of assuming the first process ID is zero.
    profiler.activate(session_id0)
    profiler.deactivate(session_id0)
    profiler.finalize()
    assert isinstance(session_id0, int)
    assert temp_file0.exists()

    temp_file1 = tmp_path / "test_profile1.hatchet"
    session_id1 = profiler.start(str(temp_file1.with_suffix("")))
    profiler.activate(session_id1)
    profiler.deactivate(session_id1)
    profiler.finalize(session_id1)
    assert session_id1 == session_id0 + 1
    assert temp_file1.exists()

    temp_file2 = tmp_path / "test_profile2.hatchet"
    session_id2 = profiler.start(str(temp_file2.with_suffix("")))
    profiler.activate(session_id2)
    profiler.deactivate(session_id2)
    profiler.finalize()
    assert session_id2 == session_id1 + 1
    assert temp_file2.exists()


@pytest.mark.skipif(_uses_single_session_vendor_runtime(),
                    reason="Vendor adapter sessions cannot overlap")
def test_profile_multiple_sessions(tmp_path: pathlib.Path):
    temp_file0 = tmp_path / "test_profile0.hatchet"
    session_id0 = profiler.start(str(temp_file0.with_suffix("")))
    temp_file1 = tmp_path / "test_profile1.hatchet"
    session_id1 = profiler.start(str(temp_file1.with_suffix("")))
    # FlagPrism: session IDs are process-lifetime IDs, so activate the two
    # sessions explicitly instead of assuming the first ID is always zero.
    profiler.activate(None)
    profiler.deactivate(None)
    profiler.finalize()
    assert temp_file0.exists()
    assert temp_file1.exists()

    temp_file2 = tmp_path / "test_profile2.hatchet"
    session_id2 = profiler.start(str(temp_file2.with_suffix("")))
    temp_file3 = tmp_path / "test_profile3.hatchet"
    session_id3 = profiler.start(str(temp_file3.with_suffix("")))
    profiler.deactivate(session_id2)
    profiler.deactivate(session_id3)
    profiler.finalize()
    assert temp_file2.exists()
    assert temp_file3.exists()


def test_profile_decorator(tmp_path: pathlib.Path):
    temp_file = tmp_path / "test_profile_decorator.hatchet"

    @profiler.profile(name=str(temp_file.with_suffix("")))
    def foo0(a, b):
        return a + b

    foo0(1, 2)
    profiler.finalize()
    assert temp_file.exists()

    default_file = tmp_path / "test_profile_default.hatchet"

    @profiler.profile(name=str(default_file.with_suffix("")))
    def foo1(a, b):
        return a + b

    foo1(1, 2)
    profiler.finalize()
    assert default_file.exists()


def test_scope(tmp_path: pathlib.Path):
    # Scope can be annotated even when profiling is off
    with profiler.scope("test"):
        pass

    temp_file = tmp_path / "test_scope.hatchet"
    profiler.start(str(temp_file.with_suffix("")))
    with profiler.scope("test"):
        pass

    @profiler.scope("test")
    def foo():
        pass

    foo()

    profiler.enter_scope("test")
    profiler.exit_scope()

    profiler.enter_scope("test0")
    profiler.exit_scope("test0")

    profiler.finalize()
    assert temp_file.exists()


def test_hook(tmp_path: pathlib.Path):
    temp_file = tmp_path / "test_hook.hatchet"
    session_id0 = profiler.start(str(temp_file.with_suffix("")), hook="triton")
    profiler.activate(session_id0)
    profiler.activate(session_id0)
    assert len(HookManager.active_hooks) == 1, (
        "Activate a session multiple times should maintain a single instance of hook"
    )
    assert list(HookManager.session_hooks[session_id0].values())[0] is True
    profiler.deactivate(session_id0)
    assert list(HookManager.session_hooks[session_id0].values())[0] is False
    assert len(HookManager.active_hooks) == 0
    # Deactivate a session multiple times should not raise an error
    profiler.deactivate(session_id0)
    profiler.finalize(None)
    assert temp_file.exists()


@pytest.mark.skipif(_lacks_gpu_instrumentation_runtime(),
                    reason="native instrumentation hooks require CUDA or HIP")
def test_hook_manager(tmp_path: pathlib.Path):
    # Launch hook is a singleton
    HookManager.register(LaunchHook(), 0)
    HookManager.register(LaunchHook(), 0)
    assert len(HookManager.active_hooks) == 1
    assert isinstance(HookManager.active_hooks[0], LaunchHook)
    assert HookManager.session_hooks[0][HookManager.active_hooks[0]] is True

    # Only unregister one session
    HookManager.register(LaunchHook(), 1)
    HookManager.unregister(0)
    assert len(HookManager.active_hooks) == 1
    HookManager.unregister(1)
    assert len(HookManager.active_hooks) == 0

    # Heterogenous hooks
    HookManager.register(InstrumentationHook(""), 2)
    HookManager.register(LaunchHook(), 2)
    assert len(HookManager.active_hooks) == 2
    # Launch hook has a higher priority
    assert isinstance(HookManager.active_hooks[0], LaunchHook)
    assert isinstance(HookManager.active_hooks[1], InstrumentationHook)
    assert HookManager.session_hooks[2][HookManager.active_hooks[0]] is True
    assert HookManager.session_hooks[2][HookManager.active_hooks[1]] is True
    HookManager.unregister()
    assert len(HookManager.active_hooks) == 0


@pytest.fixture
def recording_allocator():
    calls = Mock()

    class Allocator(RecordingAllocator):

        def validate_launch(self, **kwargs):
            calls.validate_launch(**kwargs)

        def __call__(self, size, alignment, stream):
            return calls.allocate(size, alignment, stream)

    return Allocator(), calls


@pytest.mark.parametrize("compiled, active", [
    pytest.param(None, "detail", id="missing"),
    pytest.param("", "", id="empty"),
    pytest.param("detail", "other", id="mismatched"),
    pytest.param("detail", None, id="deactivated"),
])
def test_recording_allocator_rejects_mode_before_allocation(
        recording_allocator, compiled, active):
    allocator, calls = recording_allocator
    allocator.recording_mode = active
    metadata = SimpleNamespace(profile_scratch_size=32,
                               profile_scratch_align=16,
                               num_ctas=2)
    if compiled is not None:
        metadata.instrumentation_mode = compiled
    with pytest.raises(RuntimeError, match="mode used to compile this kernel"):
        allocator.allocate_for_launch(metadata, 5, (2, 3, 4), 7)
    assert calls.mock_calls == []


def test_recording_allocator_allocates_for_every_cta(recording_allocator):
    allocator, calls = recording_allocator
    allocator.recording_mode = "detail"
    metadata = SimpleNamespace(instrumentation_mode="detail",
                               profile_scratch_size=32,
                               profile_scratch_align=16,
                               num_ctas=2)
    buffer = allocator.allocate_for_launch(metadata, 5, (2, 3, 4), 7)
    assert calls.mock_calls == [
        call.validate_launch(function=5,
                             grid=(2, 3, 4),
                             scratch_size=32,
                             alignment=16,
                             num_ctas=2,
                             stream=7),
        call.allocate(2 * 3 * 4 * 2 * 32, 16, 7),
    ]
    assert buffer is calls.allocate.return_value


def test_scope_metrics(tmp_path: pathlib.Path):
    temp_file = tmp_path / "test_scope_metrics.hatchet"
    session_id = profiler.start(str(temp_file.with_suffix("")))
    # Test different scope creation methods
    with profiler.scope("test0", {"a": 1.0}):
        pass

    @profiler.scope("test1", {"a": 1.0})
    def foo():
        pass

    foo()

    # After deactivation, the metrics should be ignored
    profiler.deactivate(session_id)
    profiler.enter_scope("test2", metrics={"a": 1.0})
    profiler.exit_scope()

    # Metrics should be recorded again after reactivation
    profiler.activate(session_id)
    profiler.enter_scope("test3", metrics={"a": 1.0})
    profiler.exit_scope()

    profiler.enter_scope("test3", metrics={"a": 1.0})
    profiler.exit_scope()

    # exit_scope can also take metrics
    profiler.enter_scope("test4")
    profiler.exit_scope(metrics={"b": 1.0})

    profiler.finalize()
    assert temp_file.exists()
    with temp_file.open() as f:
        data = json.load(f)
    assert len(data[0]["children"]) == 4
    for child in data[0]["children"]:
        if child["frame"]["name"] == "test3":
            assert child["metrics"]["a"] == 2.0
        elif child["frame"]["name"] == "test4":
            assert child["metrics"]["b"] == 1.0


def test_scope_properties(tmp_path: pathlib.Path):
    temp_file = tmp_path / "test_scope_properties.hatchet"
    profiler.start(str(temp_file.with_suffix("")))
    # Test different scope creation methods
    # Different from metrics, properties could be str
    with profiler.scope("test0", {"a (pty)": "1"}):
        pass

    @profiler.scope("test1", {"a (pty)": "1"})
    def foo():
        pass

    foo()

    # Properties do not aggregate
    profiler.enter_scope("test2", metrics={"a (pty)": 1.0})
    profiler.exit_scope()

    profiler.enter_scope("test2", metrics={"a (pty)": 1.0})
    profiler.exit_scope()

    profiler.finalize()
    assert temp_file.exists()
    with temp_file.open() as f:
        data = json.load(f)
    for child in data[0]["children"]:
        if child["frame"]["name"] == "test2":
            assert child["metrics"]["a"] == 1.0
        elif child["frame"]["name"] == "test0":
            assert child["metrics"]["a"] == "1"


def test_scope_exclusive(tmp_path: pathlib.Path):
    temp_file = tmp_path / "test_scope_exclusive.hatchet"
    profiler.start(str(temp_file.with_suffix("")))
    # metric a only appears in the outermost scope
    # metric b only appears in the innermost scope
    # both metrics do not appear in the root scope
    with profiler.scope("test0", metrics={"a (exc)": "1"}):
        with profiler.scope("test1", metrics={"b (exc)": "1"}):
            pass

    profiler.finalize()
    assert temp_file.exists()
    with temp_file.open() as f:
        data = json.load(f)
    root_metrics = data[0]["metrics"]
    assert len(root_metrics) == 0
    test0_frame = data[0]["children"][0]
    test0_metrics = test0_frame["metrics"]
    assert len(test0_metrics) == 1
    assert test0_metrics["a"] == "1"
    test1_frame = test0_frame["children"][0]
    test1_metrics = test1_frame["metrics"]
    assert len(test1_metrics) == 1
    assert test1_metrics["b"] == "1"


def test_state(tmp_path: pathlib.Path):
    temp_file = tmp_path / "test_state.hatchet"
    profiler.start(str(temp_file.with_suffix("")))
    profiler.enter_scope("test0")
    profiler.enter_state("state")
    profiler.enter_scope("test1", metrics={"a": 1.0})
    profiler.exit_scope()
    profiler.exit_state()
    profiler.exit_scope()
    profiler.finalize()
    assert temp_file.exists()
    with temp_file.open() as f:
        data = json.load(f)
    # test0->test1->state
    assert len(data[0]["children"]) == 1
    child = data[0]["children"][0]
    assert child["frame"]["name"] == "test0"
    assert len(child["children"]) == 1
    child = child["children"][0]
    assert child["frame"]["name"] == "test1"
    assert len(child["children"]) == 1
    child = child["children"][0]
    assert child["frame"]["name"] == "state"
    assert child["metrics"]["a"] == 1.0


def test_context_depth(tmp_path: pathlib.Path):
    temp_file = tmp_path / "test_context_depth.hatchet"
    session_id = profiler.start(str(temp_file.with_suffix("")))
    assert profiler.context.depth(session_id) == 0
    profiler.enter_scope("test0")
    assert profiler.context.depth(session_id) == 1
    profiler.enter_scope("test1")
    assert profiler.context.depth(session_id) == 2
    profiler.exit_scope()
    assert profiler.context.depth(session_id) == 1
    profiler.exit_scope()
    assert profiler.context.depth(session_id) == 0
    profiler.finalize()


def test_throw(tmp_path: pathlib.Path):
    # Catch an exception thrown by c++
    session_id = 100
    temp_file = tmp_path / "test_throw.hatchet"
    activate_error = ""
    try:
        session_id = profiler.start(str(temp_file.with_suffix("")))
        profiler.activate(session_id + 1)
    except Exception as e:
        activate_error = str(e)
    finally:
        profiler.finalize()
    assert "Session has not been initialized: " + str(session_id +
                                                      1) in activate_error

    deactivate_error = ""
    try:
        session_id = profiler.start(str(temp_file.with_suffix("")))
        profiler.deactivate(session_id + 1)
    except Exception as e:
        deactivate_error = str(e)
    finally:
        profiler.finalize()
    assert "Session has not been initialized: " + str(session_id +
                                                      1) in deactivate_error


@pytest.mark.parametrize("driver_backend, expected", [("hcu", "hcu"),
                                                      ("amd", "roctracer")])
def test_detail_resolves_hip_driver(driver_backend, expected):
    from flagtree.profiler.timeline_backends import select_detail_backend

    target = SimpleNamespace(backend="hip", arch="gfx938")
    driver = type("HIPDriver", (),
                  {"__module__": f"triton.backends.{driver_backend}.driver"})()
    assert select_detail_backend(target, driver, None,
                                 public=True).backend == expected
    with pytest.raises(ValueError, match="active"):
        select_detail_backend(target, driver, "cuda", public=True)


def test_detail_rejects_unknown_hip_driver():
    from flagtree.profiler.timeline_backends import select_detail_backend

    with pytest.raises(ValueError, match="cannot select a recorder"):
        select_detail_backend(SimpleNamespace(backend="hip"),
                              object(),
                              None,
                              public=True)


def test_detail_activation_restores_prior_state(monkeypatch):
    from flagtree.profiler.hooks.timeline_llvm import LLVMTimelineHook, _replace
    from triton.runtime import _allocation
    from triton.runtime.jit import JITFunction

    original_run = JITFunction.run
    original_allocator = _allocation._profile_allocator.get()
    original_count = InstrumentationHook.active_count
    host = SimpleNamespace(callback=object())
    original_callback = host.callback

    class Hook(LLVMTimelineHook):
        recorder_backend = "test"

        def _timeline_fingerprint(self):
            return "test-identity"

        def _install_host(self, stack, mode, activation):
            _replace(stack, host, "callback", self)
            if self.fail:
                raise RuntimeError("failed after installing callback")

    hook = object.__new__(Hook)
    hook._activated = False
    hook.allocator = lambda *args: None
    hook.fail = True
    with pytest.raises(RuntimeError, match="failed after installing callback"):
        hook.activate()
    assert host.callback is original_callback
    assert JITFunction.run is original_run
    assert _allocation._profile_allocator.get() is original_allocator
    assert InstrumentationHook.active_count == original_count

    hook.fail = False
    for _ in range(2):
        hook.activate()
        assert host.callback is hook
        assert _allocation._profile_allocator.get() is hook.allocator
        hook.deactivate()
        assert host.callback is original_callback
        assert JITFunction.run is original_run
        assert _allocation._profile_allocator.get() is original_allocator
        assert InstrumentationHook.active_count == original_count

    # A launcher providing its own scratch storage needs no host allocator slot.
    hook.install_profile_allocator = False
    monkeypatch.delattr(_allocation, "_profile_allocator")
    hook.activate()
    hook.deactivate()
    assert JITFunction.run is original_run


def test_detail_registered_debugger_backend_reaches_collector(
        tmp_path, monkeypatch):
    import sys
    from importlib import import_module
    from unittest.mock import Mock
    from flagtree.profiler import timeline_backends as registry

    api = import_module("flagtree.profiler.profile")
    factory = Mock(side_effect=RuntimeError("collector unavailable"))
    monkeypatch.setitem(sys.modules, "test_device",
                        SimpleNamespace(Collector=factory))
    entry = registry.DetailBackend("test-device", (),
                                   "test_device:Collector",
                                   256,
                                   debugger_launch=registry.DebuggerLaunch(16))
    monkeypatch.setattr(registry, "_BACKENDS", (entry, ))
    driver = SimpleNamespace(
        get_current_target=lambda: SimpleNamespace(backend=entry.backend))
    runtime = SimpleNamespace(driver=SimpleNamespace(active=driver))
    monkeypatch.setattr(api, "triton", SimpleNamespace(runtime=runtime))

    with pytest.raises(RuntimeError, match="collector unavailable"):
        profiler.start(str(tmp_path / "bundle"),
                       mode=profiler.mode.Detail(level=1, record_capacity=16))
    factory.assert_called_once()
    assert factory.call_args.kwargs["record_capacity"] == 16
    assert not (tmp_path / "bundle").exists()


def test_detail_hidden_launch_reclaims_only_completed_writers(tmp_path):
    from unittest.mock import Mock
    from flagtree.profiler.hooks.timeline import DebuggerTimelineCollector

    transport = Mock()
    transport.plan_storage.return_value = {"raw_bytes": 1}
    transport.torch.device.current_device.return_value = 0
    transport.launch_buffer.return_value = 1
    transport.read_raw.return_value = b"x"
    transport.completion_ready.return_value = False
    collector = DebuggerTimelineCollector(transport,
                                          tmp_path / "capture",
                                          max_pending_bytes=1)
    collector.device_type = "device"
    collector.executable_kind = "test"
    collector._validate_compiled_kernel = Mock()
    collector._launch_layout = Mock(return_value=({}, 1, 1))
    collector._launch_evidence = Mock(return_value={})
    kernel = SimpleNamespace(kernel=b"kernel",
                             hash="deadbeef",
                             src=None,
                             asm={})
    identity = SimpleNamespace(_flagprism_launch_context={"kernel": kernel},
                               _flagprism_invocation_identity={
                                   "binary_id": "deadbeef",
                                   "evidence": "same_launch_metadata_object"
                               })
    launch = {"grid": [1], "_flagprism_launch_identity_object": identity}

    def submit():
        prepared = collector.prepare_launch({"hash": "deadbeef"}, 0, launch,
                                            ())
        prepared.finalize(None)

    submit()
    with pytest.raises(RuntimeError, match="pending-owner budget"):
        submit()
    transport.release.assert_not_called()
    transport.completion_ready.return_value = True
    for _ in range(65):
        submit()
    directory = tmp_path / "capture.timeline"
    collector._retain_completed(directory)
    assert not collector.timeline_pool.invocation_ids
    assert len(list((directory / "captures").glob("*.raw"))) == 66
    assert transport.release.call_count == 66
