# FlagPrism：launch APIs beyond the plain hipModuleLaunchKernel path --
# hipGraphLaunch (captured graph replay) and hipModuleLaunchCooperativeKernel
# (cooperative grids) -- both already appear in isTrackedLaunchOrCopy()'s
# tracked-API list in AmdProfiler.cpp; these exercise that they are actually
# reached, not merely listed.
#
# hipModuleUnload is in the same tracked-API list but has no known
# deterministic, user-facing Triton trigger to force a module eviction
# mid-process; it is intentionally not covered here. If one is found, add a
# test alongside these.
import json

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
import triton.language as tl
from flagtree import profiler

# FlagPrism: requesting resource_usage and theoretical_occupancy together
# was found to occasionally race with rocprofiler-sdk/HSA's device-record
# delivery (see test_amd_occupancy.py's note and AmdProfiler.cpp's
# doFlush()); retry the whole launch+session cycle a bounded number of
# times to tolerate that known flake rather than treating one drop as a
# regression in the graph-launch tracking itself.
_ROCPROFILER_RECORD_DROP_ATTEMPTS = 5


@pytest.fixture(autouse=True)
def amd_device():
    if ".amd." not in type(triton.runtime.driver.active).__module__:
        pytest.skip("amd backend required")


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def test_hip_graph_launch_is_tracked_and_degrades_resource_usage(tmp_path):
    n = 1 << 20
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    grid = (triton.cdiv(n, 1024), )
    add_kernel[grid](x, y, out, n, BLOCK=1024)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        add_kernel[grid](x, y, out, n, BLOCK=1024)

    kernels, runtime_calls = [], []
    for attempt in range(_ROCPROFILER_RECORD_DROP_ATTEMPTS):
        path = tmp_path / f"graph_{attempt}"
        session = profiler.start(
            str(path),
            backend="amd",
            hook="triton",
            mode=("runtime_base:vendor_metrics=launch_stats,resource_usage,"
                  "kernel_duration,theoretical_occupancy:runtime_events=true"))
        try:
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
        finally:
            profiler.finalize(session)
        assert torch.equal(out, x + y)
        document = json.loads(path.with_suffix(".vendor.json").read_text())
        kernels = [
            a for a in document["associations"]
            if a["source"] == "amd_activity"
        ]
        runtime_calls = [
            a for a in document["associations"]
            if a["source"] == "amd_runtime_activity"
        ]
        if len(kernels) == 3 and len(runtime_calls) == 3:
            break
    assert len(kernels) == 3, (
        f"kernel-dispatch records missing across all "
        f"{_ROCPROFILER_RECORD_DROP_ATTEMPTS} attempts (got {len(kernels)}/3)")
    assert len(runtime_calls) == 3  # one hipGraphLaunch host_api event each
    # A graph-replayed dispatch has no hipModuleLaunchKernel ENTER-phase
    # callback of its own (the capture, not the replay, triggered that), so
    # resource_usage/theoretical_occupancy must degrade with a clear note
    # instead of silently reporting stale or wrong data.
    for kernel in kernels:
        assert "amd.theoretical_occupancy_pct(pty)" not in kernel["metrics"]
        assert "not a hipModuleLaunchKernel-style launch" in kernel.get(
            "note", "")
    assert any("unavailable for" in reason
               for reason in document["degrade_reasons"])


def test_cooperative_kernel_launch_is_tracked(tmp_path):
    # Cooperative launches are capped by the device's actual resident-block
    # limit (roughly one block per CU); keep the grid well under that.
    n = 64 * 1024
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    grid = (64, )

    compiled = add_kernel[grid](x,
                                y,
                                out,
                                n,
                                BLOCK=1024,
                                launch_cooperative_grid=True)
    torch.cuda.synchronize()
    assert getattr(compiled.metadata, "launch_cooperative_grid", False) is True
    assert torch.equal(out, x + y)

    path = tmp_path / "cooperative"
    session = profiler.start(
        str(path),
        backend="amd",
        hook="triton",
        mode=
        "runtime_base:vendor_metrics=launch_stats,kernel_duration:runtime_events=true"
    )
    try:
        add_kernel[grid](x,
                         y,
                         out,
                         n,
                         BLOCK=1024,
                         launch_cooperative_grid=True)
        torch.cuda.synchronize()
    finally:
        profiler.finalize(session)
    assert torch.equal(out, x + y)

    document = json.loads(path.with_suffix(".vendor.json").read_text())
    assert not document["degrade_reasons"]
    kernels = [
        a for a in document["associations"] if a["source"] == "amd_activity"
    ]
    runtime_calls = [
        a for a in document["associations"]
        if a["source"] == "amd_runtime_activity"
    ]
    assert len(kernels) == 1
    assert len(runtime_calls) == 1  # hipModuleLaunchCooperativeKernel host_api
