# FlagPrism：device attribution must stay correct with every GPU visible and
# interleaved launches across them (not merely with other devices masked
# out, which is what the HIP/CUDA/ROCR_VISIBLE_DEVICES device-id fix covers).
import json

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
import triton.language as tl
from flagtree import profiler


@pytest.fixture(autouse=True)
def amd_devices():
    if ".amd." not in type(triton.runtime.driver.active).__module__:
        pytest.skip("amd backend required")
    previous = torch.cuda.current_device()
    yield
    torch.cuda.set_device(previous)


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def test_multidevice_attribution_no_cross_contamination(tmp_path):
    # Some hosts expose an integrated/APU graphics device alongside the real
    # discrete GPU(s) (torch.cuda sees it as an ordinary extra device); it
    # isn't a real compute-capable Triton target and running a kernel on it
    # segfaults, so only genuine discrete GPUs are used here.
    devices = [
        i for i in range(torch.cuda.device_count())
        if not torch.cuda.get_device_properties(i).is_integrated
    ]
    if len(devices) < 2:
        pytest.skip("at least two discrete amd devices required")
    n = 1 << 20
    grid = (triton.cdiv(n, 1024), )
    tensors = {}
    for dev in devices:
        torch.cuda.set_device(dev)
        x = torch.randn(n, device=f"cuda:{dev}", dtype=torch.float32)
        y = torch.randn(n, device=f"cuda:{dev}", dtype=torch.float32)
        out = torch.empty_like(x)
        add_kernel[grid](x, y, out, n, BLOCK=1024)
        torch.cuda.synchronize()
        tensors[dev] = (x, y, out)

    path = tmp_path / "multidevice"
    session = profiler.start(
        str(path), backend="amd", hook="triton",
        mode="runtime_base:vendor_metrics=launch_stats,kernel_duration:runtime_events=true")
    try:
        # Interleave launches across devices (round-robin, not sequential
        # per-device blocks) to stress correlation-id/device-id attribution
        # under concurrent multi-GPU activity, with every device visible.
        for _ in range(3):
            for dev in devices:
                torch.cuda.set_device(dev)
                x, y, out = tensors[dev]
                add_kernel[grid](x, y, out, n, BLOCK=1024)
        for dev in devices:
            torch.cuda.synchronize(dev)
    finally:
        profiler.finalize(session)

    document = json.loads(path.with_suffix(".vendor.json").read_text())
    assert not document["degrade_reasons"]
    device_counts = {}
    for a in document["associations"]:
        if a["source"] == "amd_activity":
            device_counts.setdefault(a["runtime_event"]["device_id"], 0)
            device_counts[a["runtime_event"]["device_id"]] += 1
    assert device_counts == {dev: 3 for dev in devices}
