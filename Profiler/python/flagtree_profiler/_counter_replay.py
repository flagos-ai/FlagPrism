"""Run explicitly authorized metric replays independently of the foreground session."""
from functools import partial
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from ._deadline import worker_command


def run_tool(argv, output, env):
    log = output / "collector.log"
    with log.open("w") as stream:
        result = subprocess.run(argv,
                                env=env,
                                stdout=stream,
                                stderr=subprocess.STDOUT)
    (output / "command.json").write_text(
        json.dumps({
            "argv": argv,
            "exit_code": result.returncode
        },
                   default=os.fspath,
                   indent=2))
    if result.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 2048))
            lines = stream.read().decode(errors="replace").strip().splitlines()
        detail = lines[-1][:512] if lines else "no diagnostic output"
        raise RuntimeError(
            f"{Path(argv[0]).name} exited {result.returncode}: {detail}; see {log}"
        )


def collect(module_name, backend, device, target, output):
    module = importlib.import_module("." + module_name, __package__)
    command = worker_command(
        __package__ + "._counter_replay",
        [backend, str(device) if device is not None else "-", *target])
    passes = dict(module.coverage_passes())
    passes["device"] = partial(in_process, module_name, "device")
    groups, notes, availability, summaries = [], [], {}, []
    for name, collector in passes.items():
        directory = output / name
        directory.mkdir(parents=True)
        done = directory / "application-completed"
        env = {**os.environ, "FLAGPRISM_REPLAY_RECEIPT": str(done)}
        try:
            report = collector(command, directory, env, device)
            if not done.is_file():
                raise RuntimeError(
                    "Collector did not confirm successful application execution"
                )
            for group in report.get("counter_groups", []):
                group["collection_pass"] = name
                groups.append(group)
            summaries.extend(report.get("kernel_summaries", []))
            notes.extend(report.get("capture_notes", []))
            availability[name] = {
                "status":
                "available" if report.get("counter_groups") else "empty"
            }
        except Exception as error:
            # Each optional backend pass owns its parser/SDK failures. The verified
            # foreground execution and other independent passes remain available.
            notes.append(f"{name}: {error}")
            availability[name] = {
                "status": "collection_failed",
                "reason": str(error)
            }
        (directory / "pass.json").write_text(
            json.dumps(availability[name], indent=2))
    derive = getattr(module, "derived_metrics", None)
    if derive:
        try:
            derive(groups)
        except (ArithmeticError, KeyError, TypeError, ValueError) as error:
            notes.append(f"Optional derived metrics unavailable: {error}")
    return dict(counter_groups=groups,
                kernel_summaries=summaries,
                capture_notes=notes,
                availability=availability,
                capture=dict(replay_mode="independent", passes=availability))


def in_process(module_name, probe, command, output, env, device):
    path = output / "readings.json"
    run_tool(
        command, output, {
            **env, "FLAGPRISM_REPLAY_MODULE": module_name,
            "FLAGPRISM_REPLAY_PROBE": probe,
            "FLAGPRISM_REPLAY_REPORT": str(path)
        })
    return json.loads(path.read_text())


def main():
    from .cli import _set_runtime_device, do_setup_and_execute
    backend, number, *target = sys.argv[1:]
    device = None if number == "-" else int(number)
    _set_runtime_device(backend, device)

    def application():
        try:
            do_setup_and_execute(target)
        except SystemExit as exit_status:
            if exit_status.code not in (None, 0):
                raise

    observer = os.environ.get("FLAGPRISM_REPLAY_MODULE")
    if observer:
        module = importlib.import_module("." + observer, __package__)
        path = Path(os.environ["FLAGPRISM_REPLAY_REPORT"])
        probe = os.environ["FLAGPRISM_REPLAY_PROBE"]
        if probe == "device":
            with module.observe_device(device) as report:
                application()
        else:
            report = getattr(module, probe)(device, application, path.parent)
        path.write_text(json.dumps(report, allow_nan=False))
    else:
        application()
    Path(os.environ["FLAGPRISM_REPLAY_RECEIPT"]).touch()


if __name__ == "__main__":
    main()
