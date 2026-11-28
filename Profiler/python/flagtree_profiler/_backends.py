"""Small, lazy capture extensions; SDK activity normalization stays in collectors."""
from dataclasses import dataclass
from typing import Callable, Optional, Union


@dataclass(frozen=True)
class CaptureBackend:
    software_modules: tuple[str, ...] = ()
    collect_counters: Optional[Callable] = None
    counter_replay_modes: tuple[str, ...] = ()
    coverage_module: Optional[str] = None
    coverage_mode: Optional[Union[str, Callable[[], str]]] = None


def _enflame_counters(command, output, *, metrics, replay_mode, env):
    from .tcu import collect
    if replay_mode not in ("none", "application"):
        raise ValueError("TCU supports replay modes none and application")
    return collect(command,
                   output,
                   metrics=metrics or "SIP/BUSY",
                   replay_mode=replay_mode,
                   env=env)


def _ascend_counters(command, output, *, metrics, replay_mode, env):
    if replay_mode != "independent":
        raise ValueError(
            "CANN counters require explicit --replay-mode independent; collection replays the application"
        )
    from .cann import collect_msprof
    if isinstance(metrics, str):
        metrics = tuple(part.strip() for part in metrics.split(",")
                        if part.strip())
    return collect_msprof(command,
                          output,
                          metrics=metrics
                          or ("ArithmeticUtilization", "PipeUtilization"),
                          replay_mode=replay_mode,
                          env=env)


_DEFAULT = CaptureBackend()
_ENFLAME = CaptureBackend(("torch_gcu", ), _enflame_counters,
                          ("none", "application"), "tcu")
_BACKENDS = dict.fromkeys(("enflame", "gcu", "tops"), _ENFLAME)
_ASCEND = CaptureBackend(("torch_npu", ), _ascend_counters, ("independent", ),
                         "cann")
_BACKENDS.update(dict.fromkeys(("ascend", "npu", "cann"), _ASCEND))

_HCU = CaptureBackend(
    coverage_module="hcu",
    coverage_mode=
    ("runtime_base:vendor_metrics=launch_stats,resource_usage,theoretical_occupancy"
     ))

_BACKENDS.update(dict.fromkeys(("hcu", "hygon"), _HCU))


def capture_backend(name):
    return _BACKENDS.get(str(name or "").lower(), _DEFAULT)
