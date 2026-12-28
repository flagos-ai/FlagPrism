# FlagPrism：device attribution must stay correct with every GPU visible and
# interleaved launches across them (not merely with other devices masked
# out, which is what the HIP/CUDA/ROCR_VISIBLE_DEVICES device-id fix covers).
import json
from concurrent.futures import ThreadPoolExecutor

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


def _discrete_devices():
    # Some hosts expose an integrated/APU graphics device alongside the real
    # discrete GPU(s) (torch.cuda sees it as an ordinary extra device); it
    # isn't a real compute-capable Triton target and running a kernel on it
    # segfaults, so only genuine discrete GPUs are used here.
    return [
        i for i in range(torch.cuda.device_count())
        if not torch.cuda.get_device_properties(i).is_integrated
    ]


def test_multidevice_attribution_no_cross_contamination(tmp_path):
    devices = _discrete_devices()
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
        str(path),
        backend="amd",
        hook="triton",
        mode=
        "runtime_base:vendor_metrics=launch_stats,kernel_duration:runtime_events=true"
    )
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


@pytest.mark.parametrize("repeat", range(3))
def test_threaded_multidevice_session(tmp_path, repeat):
    # FlagPrism: test_multidevice_attribution_no_cross_contamination above
    # only round-robins from a single Python thread; this exercises a
    # genuinely different race surface -- two OS threads concurrently
    # triggering hipApiCallback()/bufferCallback() for different devices at
    # the same time, which the device-id masking fix was never stressed
    # against. Modeled on
    # test_hcu_extended.py::test_threaded_multidevice_session; repeated
    # (parametrize) to catch an intermittent cross-thread mixup rather than
    # relying on a single lucky/unlucky interleaving.
    devices = _discrete_devices()[:2]
    if len(devices) < 2:
        pytest.skip("at least two discrete amd devices required")
    tensors = {}
    for dev in devices:
        torch.cuda.set_device(dev)
        x = torch.ones(32, device=f"cuda:{dev}")
        y = torch.empty_like(x)
        stream = torch.cuda.Stream()
        add_kernel[(1, )](x, x, y, 32, BLOCK=32)
        torch.cuda.synchronize()
        tensors[dev] = (x, y, stream)

    path = tmp_path / "threaded"
    torch.cuda.set_device(devices[1])
    session = profiler.start(
        str(path),
        backend="amd",
        hook="triton",
        mode=
        "runtime_base:vendor_metrics=launch_stats,kernel_duration:runtime_events=true"
    )

    def launch(dev):
        torch.cuda.set_device(dev)
        x, y, stream = tensors[dev]
        with torch.cuda.stream(stream):
            for _ in range(200):
                add_kernel[(1, )](x, x, y, 32, BLOCK=32)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(launch, devices))
        for dev in devices:
            torch.cuda.synchronize(dev)
    finally:
        profiler.finalize(session)
    assert torch.cuda.current_device() == devices[1]

    document = json.loads(path.with_suffix(".vendor.json").read_text())
    assert not document["degrade_reasons"]
    kernels = [
        a for a in document["associations"] if a["source"] == "amd_activity"
    ]
    assert len(kernels) == 400
    assert {a["runtime_event"]["device_id"] for a in kernels} == set(devices)
    for dev in devices:
        assert sum(a["runtime_event"]["device_id"] == dev
                   for a in kernels) == 200
        torch.testing.assert_close(tensors[dev][1], tensors[dev][0] * 2)
