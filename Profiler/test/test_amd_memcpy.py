# FlagPrism: device-side memcpy/memset timing via
# ROCPROFILER_BUFFER_TRACING_MEMORY_COPY (AmdProfiler.cpp), including the
# derived amd.bandwidth_gb_s metric added to close the gap found comparing
# against NVIDIA's memory_bandwidth_gb_s vendor metric.
import json

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
import triton.language as tl
from flagtree import profiler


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


def test_memcpy_device_timing_and_bandwidth(tmp_path):
    n = 1 << 22  # large enough for a non-trivial, stable device transfer time
    host_src = torch.randn(n, dtype=torch.float32)
    host_dst = torch.empty(n, dtype=torch.float32, pin_memory=True)
    x = torch.empty(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    grid = (triton.cdiv(n, 1024), )
    add_kernel[grid](x, y, out, n, BLOCK=1024)
    torch.cuda.synchronize()

    path = tmp_path / "memcpy"
    session = profiler.start(
        str(path),
        backend="amd",
        hook="triton",
        mode=
        "runtime_base:vendor_metrics=launch_stats,kernel_duration:runtime_events=true"
    )
    try:
        for _ in range(3):
            x.copy_(host_src, non_blocking=True)  # H2D
            add_kernel[grid](x, y, out, n, BLOCK=1024)
            host_dst.copy_(out, non_blocking=True)  # D2H
        torch.cuda.synchronize()
    finally:
        profiler.finalize(session)

    document = json.loads(path.with_suffix(".vendor.json").read_text())
    assert not document["degrade_reasons"]
    copies = [
        a for a in document["associations"]
        if a["source"] == "amd_memory_activity"
    ]
    expected_bytes = n * 4  # float32
    by_direction = {"host_to_device": 0, "device_to_host": 0}
    for a in copies:
        metrics = a["metrics"]
        assert metrics["amd.bytes"] == expected_bytes
        assert metrics[
            "amd.byte_count_source"] == "rocprofiler_sdk_device_record"
        direction = metrics["amd.copy_kind"]
        by_direction[direction] = by_direction.get(direction, 0) + 1
        # A real, device-measured transfer: bandwidth must be positive and
        # within a sane order of magnitude (a wrong unit conversion would be
        # off by 1e9x or more; this just rules that class of bug out, not
        # asserting a specific peak bandwidth number).
        bandwidth = metrics["amd.bandwidth_gb_s"]
        assert 0 < bandwidth < 2000, bandwidth
        duration_ns = a["runtime_event"]["end_time_ns"] - a["runtime_event"][
            "start_time_ns"]
        assert duration_ns > 0
        expected_bandwidth = expected_bytes / duration_ns
        assert bandwidth == pytest.approx(expected_bandwidth, rel=1e-6)

    assert by_direction["host_to_device"] == 3
    assert by_direction["device_to_host"] == 3
