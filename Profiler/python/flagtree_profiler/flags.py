"""
This file contains the global flags used by FlagTree Profiler.
"""

from threading import local

_launch_mode = local()


def run_with_instrumentation(run, jit, args, kwargs):
    # The compiler callback reads the mode from this thread. Older FlagTree versions read it from kwargs.
    previous = getattr(_launch_mode, "value", None)
    _launch_mode.value = kwargs["instrumentation_mode"]
    try:
        return run(jit, *args, **kwargs)
    finally:
        _launch_mode.value = previous


def apply_compile_options(options):
    mode = getattr(_launch_mode, "value", None)
    if mode is not None:
        options["instrumentation_mode"] = mode


# Whether to enable profiling. Default is False.
profiling_on = False
# Whether instrumentation is enabled. Default is False.
instrumentation_on = False
# Whether the script is run from the command line. Default is False.
command_line = False


def set_profiling_on():
    global profiling_on
    profiling_on = True


def set_profiling_off():
    global profiling_on
    profiling_on = False


def get_profiling_on():
    global profiling_on
    return profiling_on


def set_command_line():
    global command_line
    command_line = True


def is_command_line():
    global command_line
    return command_line


def get_instrumentation_on():
    return instrumentation_on


def set_instrumentation_on():
    global instrumentation_on
    instrumentation_on = True


def set_instrumentation_off():
    global instrumentation_on
    instrumentation_on = False
