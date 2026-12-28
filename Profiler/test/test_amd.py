# FlagPrism：session pause/resume membership and rejected-overlap retry on a
# real device, for the native ROCm `amd` backend (rocprofiler-sdk based).
"""AMD session isolation and failure-recovery on real hardware."""

import json

import pytest


def test_amd_session_launch_membership(tmp_path):
    torch = pytest.importorskip("torch")
    triton = pytest.importorskip("triton")
    import triton.language as tl
    from flagtree import profiler

    if ".amd." not in type(triton.runtime.driver.active).__module__:
        pytest.skip("amd backend required")

    @triton.jit
    def session_probe(X, Y, TAG: tl.constexpr):
        i = tl.arange(0, 32)
        x = tl.load(X + i)
        tl.store(Y + i, x + TAG)

    x = torch.ones(32, device="cuda")
    y = torch.empty_like(x)
    # Compile before collecting to avoid timing compilation or initialization.
    for tag in range(5):
        session_probe[(1, )](x, y, tag)
    torch.cuda.synchronize()
    paths = [tmp_path / "first", tmp_path / "second"]
    mode = "runtime_base:vendor_metrics=launch_stats,kernel_duration:runtime_events=true"
    first = profiler.start(str(paths[0]),
                           backend="amd",
                           hook="triton",
                           mode=mode)
    second = None
    try:
        session_probe[(1, )](x, y, 0)  # first only
        profiler.deactivate(first)
        session_probe[(1, )](x, y, 1)  # paused: neither
        # Vendor adapters currently reject overlapping sessions, even paused
        # ones. Preserve that API contract rather than enabling it implicitly.
        with pytest.raises(RuntimeError, match="does not support overlapping"):
            profiler.start(str(paths[1]),
                           backend="amd",
                           hook="triton",
                           mode=mode)
        profiler.activate(first)
        session_probe[(1, )](x, y, 3)  # resumed first
        session_probe[(1, )](x, y, 4)  # first only
    finally:
        profiler.finalize(first)
        if second is not None:
            profiler.finalize(second)
    second = profiler.start(str(paths[1]),
                            backend="amd",
                            hook="triton",
                            mode=mode)
    try:
        session_probe[(1, )](x, y, 2)
    finally:
        profiler.finalize(second)
    events = []
    for path in paths:
        document = json.loads(path.with_suffix(".vendor.json").read_text())
        # Assert exact launch membership, not merely a nonempty timing report.
        associations = document["associations"]
        events.append({
            a["runtime_event"]["correlation_id"]
            for a in associations if a["source"] == "amd_activity"
        })
    assert len(events[0]) == 3
    assert len(events[1]) == 1
    assert not events[0] & events[1]


def test_amd_failed_hook_is_retryable(tmp_path, monkeypatch):
    triton = pytest.importorskip("triton")
    if ".amd." not in type(triton.runtime.driver.active).__module__:
        pytest.skip("amd backend required")
    import importlib
    api = importlib.import_module("flagtree.profiler.profile")
    original = api.HookManager.register

    def fail(*args, **kwargs):
        raise RuntimeError("injected hook registration failure")

    monkeypatch.setattr(api.HookManager, "register", fail)
    with pytest.raises(RuntimeError, match="injected hook"):
        api.start(str(tmp_path / "failed"), backend="amd", hook="triton")
    monkeypatch.setattr(api.HookManager, "register", original)
    session = api.start(str(tmp_path / "retry"), backend="amd")
    api.finalize(session)
    assert not api._active_sessions


# FlagPrism: AmdAdapter::configureRuntimeProfiler() (AmdProfiler.cpp) rejects
# a malformed runtime_events value and an out-of-range/malformed device_id
# before any session state is touched; verify each is rejected cleanly and
# that a subsequent, valid session still starts fine (mirrors
# test_hcu_extended.py::test_invalid_configuration_is_retryable).
@pytest.mark.parametrize(
    "mode", ["runtime_events=invalid", "device_id=-1", "device_id=9999"])
def test_amd_invalid_configuration_is_retryable(tmp_path, mode):
    triton = pytest.importorskip("triton")
    if ".amd." not in type(triton.runtime.driver.active).__module__:
        pytest.skip("amd backend required")
    from flagtree import profiler

    with pytest.raises((RuntimeError, ValueError)):
        profiler.start(str(tmp_path / "invalid"), backend="amd", mode=mode)
    session = profiler.start(str(tmp_path / "retry"), backend="amd")
    profiler.finalize(session)


# FlagPrism: AmdAdapter::makePlan() throws "AMD metric unsupported: <name>"
# when require_metrics=true and an unsupported metric is requested (the
# different, "required-but-missing" branch from the hardware_counters
# validation tests in test_amd_counters.py); mirrors
# test_hcu_extended.py::test_required_unsupported_metric_rejected.
def test_amd_required_unsupported_metric_rejected(tmp_path):
    triton = pytest.importorskip("triton")
    if ".amd." not in type(triton.runtime.driver.active).__module__:
        pytest.skip("amd backend required")
    from flagtree import profiler

    with pytest.raises(RuntimeError, match="unsupported"):
        profiler.start(
            str(tmp_path / "required"),
            backend="amd",
            mode="vendor_metrics=unsupported_counter:require_metrics=true")
    session = profiler.start(str(tmp_path / "retry"), backend="amd")
    profiler.finalize(session)
