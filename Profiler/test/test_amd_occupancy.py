# FlagPrism：cross-check theoretical occupancy and resource usage against the
# real HIP module-occupancy API, using both lightweight and register/LDS-heavy
# (matmul) kernels on the `amd` backend.
import ctypes
import json

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
import triton.language as tl
from flagtree import profiler

# FlagPrism: with both `resource_usage` and `theoretical_occupancy`
# requested, rocprofiler-sdk/HSA was found to occasionally fail to deliver
# a kernel dispatch's device-side record at all -- a genuine, timing-
# sensitive race below FlagPrism's control (AmdProfiler.cpp's doFlush()
# retries the buffer flush while the event count keeps growing, which
# measurably reduces but does not eliminate this; see its comment for what
# is understood about the root cause). Retrying the whole launch+session
# cycle here tolerates that known flake for testing purposes without
# masking a true regression: a real regression fails every attempt, a
# transient record drop does not.
_ROCPROFILER_RECORD_DROP_ATTEMPTS = 5


@pytest.fixture(autouse=True)
def amd_device():
    if ".amd." not in type(triton.runtime.driver.active).__module__:
        pytest.skip("amd backend required")


@triton.jit
def occupancy_copy(X, Y, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    tl.store(Y + i, tl.load(X + i) + 1)


@pytest.mark.parametrize("num_warps,block", [(1, 256), (2, 256), (4, 256),
                                             (8, 256)])
def test_module_theoretical_occupancy(tmp_path, num_warps, block):
    x = torch.ones(block, device="cuda")
    y = torch.empty(block, device="cuda")
    compiled = occupancy_copy[(1, )](x, y, block, num_warps=num_warps)
    torch.cuda.synchronize()
    kernels = []
    for attempt in range(_ROCPROFILER_RECORD_DROP_ATTEMPTS):
        path = tmp_path / f"occupancy_{attempt}"
        session = profiler.start(
            str(path),
            backend="amd",
            hook="triton",
            mode=
            ("runtime_base:vendor_metrics=theoretical_occupancy,launch_stats,"
             "resource_usage:runtime_events=true"))
        try:
            occupancy_copy[(1, )](x, y, block, num_warps=num_warps)
        finally:
            profiler.finalize(session)
        torch.testing.assert_close(y, x + 1)
        document = json.loads(path.with_suffix(".vendor.json").read_text())
        kernels = [
            a for a in document["associations"]
            if a["source"] == "amd_activity"
        ]
        if len(kernels) == 1:
            break
    assert len(kernels) == 1, (f"kernel-dispatch record missing across all "
                               f"{_ROCPROFILER_RECORD_DROP_ATTEMPTS} attempts")
    metrics = kernels[0]["metrics"]
    assert "amd.theoretical_occupancy_pct(pty)" in metrics, kernels[0].get(
        "note")
    threads = (metrics["amd.block_x(pty)"] * metrics["amd.block_y(pty)"] *
               metrics["amd.block_z(pty)"])
    assert threads == metrics["amd.threads_per_block(pty)"]

    runtime = ctypes.CDLL("libamdhip64.so")
    runtime.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int,
        ctypes.c_size_t
    ]
    active = ctypes.c_int()
    shared = compiled.metadata.shared
    assert runtime.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(active), compiled.function, threads, shared) == 0
    assert active.value == metrics["amd.active_blocks_per_cu(pty)"]
    assert shared == metrics["amd.dynamic_shared_memory_bytes(pty)"]
    assert metrics["amd.occupancy_source(pty)"] == "hip_module_occupancy_api"
    assert metrics["amd.theoretical_occupancy_pct(pty)"] == pytest.approx(
        100 * active.value * threads / metrics["amd.max_threads_per_cu(pty)"])
    assert 0 < metrics["amd.theoretical_occupancy_pct(pty)"] <= 100


@triton.jit
def _matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = b_ptr + rk[:, None] * stride_bk + rn[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=rk[None, :] + k < K, other=0.0)
        b = tl.load(b_ptrs, mask=rk[:, None] + k < K, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptrs, acc, mask=mask)


def test_resource_usage_under_register_and_lds_pressure(tmp_path):
    """Exercise resource_usage/theoretical_occupancy on a register- and
    LDS-heavy real compute kernel (matmul via tl.dot), not just a trivial
    elementwise copy, and verify correctness and metric stability across
    repeated launches of the same compiled kernel."""
    M, N, K = 2048, 2048, 2048
    BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 32
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)
    c = torch.empty((M, N), device="cuda", dtype=torch.float32)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    args = (a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0),
            b.stride(1), c.stride(0), c.stride(1))
    kwargs = dict(BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

    _matmul_kernel[grid](*args, **kwargs)
    torch.cuda.synchronize()
    torch.testing.assert_close(c, a.float() @ b.float(), atol=1e-1, rtol=1e-2)

    kernels = []
    for attempt in range(_ROCPROFILER_RECORD_DROP_ATTEMPTS):
        path = tmp_path / f"matmul_{attempt}"
        session = profiler.start(
            str(path),
            backend="amd",
            hook="triton",
            mode=("runtime_base:vendor_metrics=launch_stats,resource_usage,"
                  "kernel_duration,theoretical_occupancy:runtime_events=true"))
        try:
            for _ in range(3):
                _matmul_kernel[grid](*args, **kwargs)
            torch.cuda.synchronize()
        finally:
            profiler.finalize(session)
        document = json.loads(path.with_suffix(".vendor.json").read_text())
        assert not document["degrade_reasons"]
        kernels = [
            a for a in document["associations"]
            if a["source"] == "amd_activity"
        ]
        if len(kernels) == 3:
            break
    assert len(kernels) == 3, (
        f"kernel-dispatch records missing across all "
        f"{_ROCPROFILER_RECORD_DROP_ATTEMPTS} attempts (got {len(kernels)}/3)")
    registers = {
        k["metrics"]["amd.registers_per_thread(pty)"]
        for k in kernels
    }
    shared = {
        k["metrics"]["amd.dynamic_shared_memory_bytes(pty)"]
        for k in kernels
    }
    occupancy = {
        k["metrics"]["amd.theoretical_occupancy_pct(pty)"]
        for k in kernels
    }
    # Repeated launches of the same compiled kernel must report identical,
    # non-trivial resource usage, not noise.
    assert len(registers) == 1 and next(iter(registers)) > 0
    assert len(shared) == 1 and next(iter(shared)) > 0
    assert len(occupancy) == 1
    assert 0 < next(iter(occupancy)) <= 100
