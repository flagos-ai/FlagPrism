# FlagPrism: "instruction" vendor metric (rocprofiler-sdk PC sampling),
# CDNA/MI300-series only -- rocprofiler-sdk exposes no PC sampling
# configuration at all on RDNA (confirmed via `rocprofv3 --list-avail` on
# W7900/R9700), so this test degrades to a skip there rather than a
# failure, mirroring the hardware_counters RDNA gaps in
# test_amd_counters.py.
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
def _heavy_kernel(x_ptr, out_ptr, n, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    acc = tl.load(x_ptr + offs, mask=mask)
    for _ in range(ITERS):
        acc = acc * 1.0000001 + 0.0000001
    tl.store(out_ptr + offs, acc, mask=mask)


def test_pc_sampling_instruction_metric(tmp_path):
    n = 1 << 18
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    grid = (triton.cdiv(n, 256), )
    _heavy_kernel[grid](x, out, n, ITERS=20000, BLOCK=256)
    torch.cuda.synchronize()

    path = tmp_path / "pc_sampling"
    session = profiler.start(
        str(path), backend="amd", hook="triton",
        mode=("runtime_base:vendor_metrics=launch_stats,instruction"
              ":runtime_events=true"))
    try:
        for _ in range(3):
            _heavy_kernel[grid](x, out, n, ITERS=20000, BLOCK=256)
        torch.cuda.synchronize()
    finally:
        profiler.finalize(session)

    document = json.loads(path.with_suffix(".vendor.json").read_text())
    if "instruction" not in document["enabled_metrics"]:
        pytest.skip(
            "AMD PC sampling unavailable on this host (RDNA, or no agent "
            f"accepted a configuration); degrade_reasons={document['degrade_reasons']}")

    kernels = [
        a for a in document["associations"] if a["source"] == "amd_activity"
    ]
    assert len(kernels) == 3
    for kernel in kernels:
        metrics = kernel["metrics"]
        assert metrics.get("amd.instruction_samples", 0) > 0, (
            "instruction enabled but this kernel has no PC samples", kernel)
        bucket_total = sum(
            v for k, v in metrics.items() if k.startswith("amd.pcsample."))
        assert bucket_total == metrics["amd.instruction_samples"]


def test_hardware_counters_and_instruction_are_mutually_exclusive(tmp_path):
    torch.ones(1, device="cuda")  # ensure HIP is touched before profiler use
    path = tmp_path / "conflict"
    session = profiler.start(
        str(path), backend="amd", hook="triton",
        mode=("runtime_base:vendor_metrics=launch_stats,hardware_counters,"
              "instruction:runtime_events=true:amd_hardware_counters=SQ_WAVES"))
    profiler.finalize(session)
    document = json.loads(path.with_suffix(".vendor.json").read_text())
    assert "instruction" not in document["enabled_metrics"]
    assert any("cannot share a rocprofiler-sdk context" in reason
              for reason in document["degrade_reasons"])
