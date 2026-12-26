# FlagPrism: the amd backend has never been exercised end-to-end with the
# "instrumentation" hook (every other amd test added this session only used
# hook="triton"), even though it's wired up generically (not gated to
# specific backends) and AmdTimelineTransport already exists. This is a
# minimal smoke test confirming the path actually runs and produces a
# session artifact on real hardware, not a full feature validation (unlike
# test_hcu.py::test_hcu_ir_and_native_metrics, which additionally asserts
# HCU-specific IR-level vendor metrics that amd has no equivalent of).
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
def instrumentation_probe(X, Y):
    i = tl.arange(0, 32)
    tl.store(Y + i, tl.load(X + i) + 1)


def test_instrumentation_hook_smoke(tmp_path):
    x = torch.ones(32, device="cuda")
    y = torch.empty_like(x)
    instrumentation_probe[(1, )](x, y)
    torch.cuda.synchronize()

    path = tmp_path / "instrumentation"
    # Instrumentation uses its own mode grammar (metric_type/buffer_type/...,
    # see hooks/instrumentation.py), not the vendor-profile
    # "runtime_base:vendor_metrics=..." grammar the other amd tests use;
    # the default mode (cycle counting) is enough for this smoke test.
    session = profiler.start(str(path), backend="amd", hook="instrumentation")
    try:
        instrumentation_probe[(1, )](x, y)
        torch.cuda.synchronize()
    finally:
        profiler.finalize(session)
    torch.testing.assert_close(y, x + 1)

    document = json.loads(path.with_suffix(".vendor.json").read_text())
    kernels = [
        a for a in document["associations"] if a["source"] == "amd_activity"
    ]
    assert kernels, (
        "instrumentation hook produced no amd_activity association; "
        f"degrade_reasons={document.get('degrade_reasons')}")
