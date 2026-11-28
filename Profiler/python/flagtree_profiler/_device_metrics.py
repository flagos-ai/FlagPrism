"""Report device properties and management samples with their native scope."""
from contextlib import ExitStack, contextmanager, nullcontext
import subprocess
import threading
import time


def metric(name, value, unit, description=None):
    result = dict(name=name, value=value, unit=unit)
    if description:
        result["description"] = description
    return result


def logical_work(groups):
    """Count source-level arithmetic only for ATen operations with a known formula."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    class Work(TorchDispatchMode):

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            result = func(*args, **kwargs)
            if func not in (torch.ops.aten.mm.default,
                            torch.ops.aten.addmm.default,
                            torch.ops.aten.add.Tensor):
                return result
            if (result.device.type == "cpu" or not result.is_floating_point()
                    or kwargs.get("alpha", 1) != 1
                    or kwargs.get("beta", 1) != 1):
                return result
            out = result.numel()
            if func is torch.ops.aten.add.Tensor:
                value, formula = out, "numel(output)"
            else:
                fused = func is torch.ops.aten.addmm.default
                k = args[1 if fused else 0].shape[-1]
                value = 2 * out * k + (out if fused else 0)
                formula = "2 × M × N × K" + (" + M × N" if fused else "")
            groups.append(
                dict(name=str(func),
                     scope="logical_operator",
                     source="ATen schema and runtime shapes",
                     device=str(result.device),
                     dtype=str(result.dtype),
                     input_shapes=[
                         list(a.shape) for a in args
                         if isinstance(a, torch.Tensor)
                     ],
                     metrics=[
                         metric("logical operations", value, "FLOP", formula)
                     ]))
            return result

    return Work()


_SDK_ERRORS = (ImportError, OSError, RuntimeError, ValueError, AttributeError,
               subprocess.SubprocessError)


@contextmanager
def _poll(sample, index, groups, notes):
    finished = threading.Event()

    def monitor():
        try:
            while True:
                before = time.monotonic_ns()
                group = sample(index)
                group.update(runtime_device=index,
                             sample_start_monotonic_ns=before,
                             sample_end_monotonic_ns=time.monotonic_ns())
                groups.append(group)
                if finished.wait(1):
                    return
        except _SDK_ERRORS as error:
            notes.append(f"Device activity unavailable: {error}")

    thread = threading.Thread(target=monitor,
                              name="FlagPrism device sample",
                              daemon=True)
    thread.start()
    try:
        yield
    finally:
        finished.set()
        thread.join()


@contextmanager
def observe(runtime, device, properties, sample=None, *, window=None):
    """Keep property and sampling failures local while executing the target exactly once."""
    index = runtime.current_device() if device is None else device
    groups, notes = [], []
    for field in properties:
        try:
            groups.extend(field(index))
        except _SDK_ERRORS as error:
            notes.append(
                f"Device properties ({getattr(field, '__name__', type(field).__name__)}): {error}"
            )
    try:
        work = logical_work(groups)
    except (ImportError, AttributeError) as error:
        notes.append(f"ATen logical operation counts unavailable: {error}")
        work = nullcontext()
    stack = ExitStack()
    try:
        finish = None
        try:
            if window:
                finish = stack.enter_context(window(index))
            else:
                stack.enter_context(_poll(sample, index, groups, notes))
        except _SDK_ERRORS as error:
            notes.append(f"Device activity unavailable: {error}")
        with work:
            yield dict(counter_groups=groups, capture_notes=notes)
        runtime.synchronize(index)
        if finish:
            try:
                groups.append(finish())
            except _SDK_ERRORS as error:
                notes.append(f"Device activity unavailable: {error}")
    finally:
        try:
            stack.close()
        except _SDK_ERRORS as error:
            notes.append(f"Device sampling cleanup failed: {error}")


def triton_properties(device):
    from triton.runtime import driver
    props = driver.active.utils.get_device_properties(device)
    units = {
        "max_shared_mem": "B/block",
        "max_num_regs": "registers/block",
        "multiprocessor_count": "multiprocessors",
        "warpSize": "threads/wave",
        "max_threads_per_sm": "threads/MP",
        "max_threads_per_block": "threads/block",
        "mem_clock_rate": "kHz",
        "sm_clock_rate": "kHz",
        "mem_bus_width": "bits"
    }
    return [
        dict(name="Triton device properties",
             source="triton_device_properties",
             scope="device_specification",
             runtime_device=device,
             architecture=props.get("arch", props.get("arch_name")),
             metrics=[
                 metric(k, props[k], unit) for k, unit in units.items()
                 if isinstance(props.get(k), (int, float))
             ])
    ]


def runtime_memory(runtime, device):
    props = runtime.get_device_properties(device)
    return [
        dict(name=str(props.name),
             source="runtime_device_properties",
             scope="device_specification",
             runtime_device=device,
             metrics=[metric("visible memory", props.total_memory, "B")])
    ]


def driver_check(rc, operation):
    if rc:
        raise RuntimeError(f"{operation} returned {rc}")
