"""Internal collection orchestration and automatic human/machine export."""
import json
import time
import os
from pathlib import Path
import sys
import tempfile
import shutil

from . import _report
from ._metadata import snapshot as metadata_snapshot
from ._backends import capture_backend

INTERNAL_ENV = "FLAGPRISM_CAPTURE_INTERNAL"


def sanitize_call_tree(value):
    """Runtime IDs/configuration were summed by the legacy tree; discard them."""
    if isinstance(value, list):
        return [sanitize_call_tree(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = dict(value)
    if isinstance(value.get("metrics"), dict):
        omitted = [
            key for key in value["metrics"]
            if key.startswith(("activity.", "runtime.", "vendor."))
        ]
        result["metrics"] = {
            key: item
            for key, item in value["metrics"].items() if key not in omitted
        }
        if omitted:
            result["omitted_nonadditive_fields"] = omitted
    if "children" in value:
        result["children"] = sanitize_call_tree(value["children"])
    return result


def capture_software(backend=None):
    versions = {"python": sys.version.split()[0]}
    for name in ("triton", "torch",
                 "flag_gems") + capture_backend(backend).software_modules:
        module = sys.modules.get(name)
        version = getattr(module, "__version__", None)
        if version is not None:
            versions[name] = str(version)
    return {
        "versions": versions,
        "source": "capture_process",
        "status": "partial"
    }


def _foreground_metrics(document):
    """Publish typed foreground observations without inventing device timestamps or joins."""
    from ._device_metrics import metric
    from importlib import import_module
    adapter = capture_backend(document.get("backend")).coverage_module
    project = getattr(import_module("." + adapter, __package__),
                      "foreground_metrics", None) if adapter else None
    for index, row in enumerate(document.get("associations", ())):
        source, values = row.get("source"), row.get("metrics", {})
        if source == "flagtree_ir_kernel":
            metrics = []
            if "host_duration_ns" in values:
                metrics.append(
                    metric("synchronized host window",
                           values["host_duration_ns"], "ns"))
            if values.get("op_event_count",
                          0) > 0 and "memory_access_bytes" in values:
                metrics.append(
                    metric(
                        "estimated memory access",
                        values["memory_access_bytes"], "B",
                        "IR access size × vector width × observed record count"
                    ))
            scope = "instrumented_kernel_run"
        elif project:
            scope, metrics = project(source, values)
        else:
            continue
        if metrics:
            event = row["runtime_event"]
            yield dict(name=event["op_name"],
                       source=source,
                       scope=scope,
                       device=event.get("device_id"),
                       correlation=event.get("correlation_id"),
                       raw_association=index,
                       metrics=metrics)


def export_capture(base,
                   output,
                   counters=None,
                   context=None,
                   *,
                   compact_html=False):
    from ._deadline import export_phase
    with export_phase():
        return _export_capture_impl(base,
                                    output,
                                    counters,
                                    context,
                                    compact_html=compact_html)


def _export_capture_impl(base,
                         output,
                         counters=None,
                         context=None,
                         *,
                         compact_html=False):
    export_started = time.monotonic()
    base = Path(base)
    if not any(
            base.with_suffix(suffix).exists()
            for suffix in (".vendor.json", ".hatchet", ".chrome_trace",
                           ".timeline.json")):
        raise RuntimeError("Collector produced no profiling data")
    vendor = base.with_suffix(".vendor.json")
    document = json.loads(vendor.read_text()) if vendor.exists() else {
        "backend": "native",
        "associations": []
    }
    if document.get("backend") == "cann":
        from .cann_native import normalize_legacy_activity_kinds
        document = normalize_legacy_activity_kinds(document)
    metadata = base.with_suffix(".meta.json")
    if metadata.exists():
        document["session_metadata"] = json.loads(metadata.read_text())
        document["session_metadata"]["session_name"] = str(output)
        document["session_metadata"].get("config",
                                         {}).pop("artifact_layout", None)
    automatic_request = None
    launches_path = base.with_suffix(".launches.json")
    if launches_path.exists():
        snapshot = json.loads(launches_path.read_text())
        request = snapshot.get("observation_request")
        if isinstance(request, dict) and request.get("automatic"):
            automatic_request = request
        # The hook snapshot already filters by active session membership. Keep
        # launches even when a backend cannot associate device events yet.
        launches = snapshot["launches"]
        document["launches"] = launches
        document["binaries"] = snapshot["binaries"]
        document["software"] = snapshot.get("software", {})
        document["metadata_rejections"] = snapshot.get("metadata_rejections",
                                                       [])
        if context is None:
            context = snapshot.get("context")
        if launches:
            document.setdefault("capture_notes", []).append(
                "Launch metadata extraction adds host-side profiler overhead; host gaps are not unprofiled application timings."
            )
    else:
        document["software"] = capture_software(document.get("backend"))
    task_identities = base.with_suffix(".cann-task-identities.json")
    native_task_proof = None
    if document.get("backend") == "cann" and task_identities.exists():
        from .cann_native import augment_native_tasks
        native_task_proof = json.loads(task_identities.read_text())
        document = augment_native_tasks(document, native_task_proof)
    if counters is not None:
        if counters.get("capture", {}).get("passes"):
            document.setdefault("counter_groups",
                                []).extend(_foreground_metrics(document))
        for key in ("counter_groups", "kernel_summaries"):
            document.setdefault(key, []).extend(counters.get(key, []))
        document.setdefault("capture", {})["external_counters"] = counters.get(
            "capture", {})
        document.setdefault("capture_notes",
                            []).extend(counters.get("capture_notes", []))
        external_availability = counters.get("availability", {})
        document["external_counter_availability"] = external_availability
        if "counters" in external_availability:
            document.setdefault("availability", {}).setdefault(
                "counters", external_availability["counters"])
    document.setdefault("availability", {}).setdefault(
        "counters", {
            "status": "unknown",
            "reason": "Collector did not declare counter availability"
        })
    rows = document.get("associations", [])
    # Older collectors lack activity classification. Preserve their records and
    # call trees without inventing device event kinds or hardware timings.
    normalized = not rows or any("activity.kind" in row.get("metrics", {})
                                 for row in rows)
    result = _report.analyze(
        document if normalized else dict(document, associations=[]))
    if not normalized:
        result["rejected"] = {
            "Collector does not provide normalized activity kinds": len(rows)
        }
    native_trace = base.with_suffix(".timeline.json")
    if not native_trace.exists():
        native_trace = base.with_suffix(".chrome_trace")
    unverified_trace = None
    if native_trace.exists() and not result["events"]:
        # Inherited instrumentation writers may assume a frequency and shift
        # independent instance clocks. Preserve their output, but do not present
        # it as a calibrated device timeline just because no native rows exist.
        unverified_trace = json.loads(native_trace.read_text())
        result.setdefault("capture_notes", []).append(
            "Unnormalized collector trace retained in ai/raw_native_trace.json; "
            "its timing/association has not been validated for this capture.")
    tree = base.with_suffix(".hatchet")
    payload = sanitize_call_tree(json.loads(
        tree.read_text())) if tree.exists() else None
    timeline = base.with_suffix('.timeline')
    if timeline.is_dir():
        result.setdefault('capture_notes', []).append(
            'Internal timestamps: timeline/index.json; clock qualification is reported there.'
        )
    _report.write_bundle(result,
                         document,
                         output,
                         context,
                         complete=False,
                         compact_html=compact_html)
    raw_native = Path(output) / "raw/native"
    raw_native.mkdir(parents=True, exist_ok=False)
    for suffix in (".vendor.json", ".meta.json", ".hatchet", ".timeline.json",
                   ".chrome_trace", ".launches.json", ".finalization.json",
                   ".cann-launch-receipts.json", ".cann-task-identities.json",
                   ".cann-raw-sys.json", ".observations.json"):
        source = base.with_suffix(suffix)
        if source.exists():
            shutil.copyfile(source, raw_native / ("capture" + suffix))
    from .cann_artifacts import retain_native_capture
    retain_native_capture(base, output)
    if timeline.is_dir():
        shutil.copytree(timeline, Path(output) / 'timeline')
    (raw_native / "README.txt").write_text(
        "Original collector artifacts. A legacy trace may contain unverified clock assumptions; "
        "use normalized ai/events.jsonl and typed ai/observations.json for analysis.\n"
    )
    if unverified_trace is not None:
        (Path(output) / "ai/raw_native_trace.json").write_text(
            json.dumps({
                "source": "legacy_collector_trace",
                "timing_status": "unverified",
                "original_trace": unverified_trace,
            }) + "\n")
    observations = base.with_suffix('.observations.json')
    if observations.exists():
        observation_document = json.loads(observations.read_text())
        if native_task_proof is not None:
            from .cann_source_clock import calibrate_source_durations
            observation_document = calibrate_source_durations(
                observation_document, document, native_task_proof)
        (Path(output) / 'ai/observations.json').write_text(
            json.dumps(observation_document, allow_nan=False) + '\n')
        from .reconstruction import write_view
        write_view(output,
                   observation_document,
                   result,
                   compact_html=compact_html)
    raw_sys = base.with_suffix(".cann-raw-sys.json")
    if raw_sys.exists():
        shutil.copyfile(raw_sys, Path(output) / "ai/native_task_sys.json")
    # Retain native call-tree data for backends that have richer scope metrics.
    # This is machine-readable data, not another legacy user-facing artifact.
    if payload is not None:
        (Path(output) /
         "ai/call_tree.json").write_text(json.dumps(payload) + "\n")
    if automatic_request is not None:
        from .fine_grained import require_automatic_records
        require_automatic_records(output, automatic_request)
    if compact_html and timeline.is_dir():
        _report.write_timeline_page(output)
        from .bundle_metadata import compact_timeline_metadata
        compact_timeline_metadata(output)
    _report.write_manifest(output, result)
    # The source is retained if any preceding export step failed. Cleanup is
    # allowed only after the full bundle and verified SDK copy are present.
    from .cann_artifacts import cleanup_retained_native_capture
    cleanup_retained_native_capture(base, output)
    from .export_timing import write_receipt
    phases = {'bundle_materialization_s': time.monotonic() - export_started}
    finalization = base.with_suffix('.finalization.json')
    complete = False
    if finalization.is_file():
        recorded = json.loads(finalization.read_text())
        if (recorded.get('schema_version') == 1
                and recorded.get('includes_bundle_export') is False):
            phases['collector_finalize_s'] = recorded['collector_finalize_s']
            complete = True
    write_receipt(output,
                  phases=phases,
                  complete=complete,
                  scope='collector_finalize_then_bundle_export'
                  if complete else 'bundle_materialization_only')


def run_capture(args, target_args, execute):
    """Own collection, optional process wrappers, and automatic bundle export."""
    from .mode import parse_detail_mode
    detail_mode = parse_detail_mode(args.mode)
    if not target_args:
        raise ValueError("Provide a Python script or pytest target")
    backend = capture_backend(args.backend)
    coverage = args.counters and getattr(args, "counter_metrics",
                                         None) == "coverage"
    if coverage and (not backend.coverage_module
                     or args.replay_mode != "independent"):
        raise ValueError(
            "Metric coverage requires a supported backend and --replay-mode independent"
        )
    if args.counters and not coverage and backend.collect_counters is None:
        raise ValueError(
            f"External counters are not supported by {args.backend}")
    allowed_replay = getattr(backend, 'counter_replay_modes', ())
    if args.counters and not coverage and allowed_replay and args.replay_mode not in allowed_replay:
        raise ValueError(
            f"External counters for {args.backend} require --replay-mode "
            f"{' or '.join(allowed_replay)} (requested {args.replay_mode})")
    output = Path(args.name or "profile-run").expanduser().resolve()
    context = None
    if args.metadata:
        context = json.loads(Path(args.metadata).read_text())
        context = metadata_snapshot(context)
    output.mkdir(parents=True, exist_ok=False)
    stage = tempfile.mkdtemp(prefix="flagprism-capture-")
    from ._deadline import phase, worker_command
    phase('startup', output=str(output), staging=stage)
    try:
        base = str(Path(stage) / "capture")
        counters = None
        if args.counters and not coverage:
            child = [
                "--backend", args.backend, "--name", base, "--context",
                args.context, "--data", args.data
            ]
            if args.mode:
                child += ["--mode", args.mode]
            if args.hook:
                child += ["--hook", args.hook]
            if getattr(args, "device", None) is not None:
                child += ["--device", str(args.device)]
            if getattr(args, "detail", None):
                child += ["--detail", args.detail]
            if getattr(args, "timeline_max_sites", None) is not None:
                child += ["--timeline-max-sites", str(args.timeline_max_sites)]
            if getattr(args, "observation_request", None):
                child += ["--observation-request", args.observation_request]
            child += target_args
            command = worker_command(f"{__package__}.cli", child)
            counters = backend.collect_counters(command,
                                                output / "raw",
                                                metrics=args.counter_metrics,
                                                replay_mode=args.replay_mode,
                                                env={
                                                    **os.environ, INTERNAL_ENV:
                                                    "1"
                                                })
        else:
            old = os.environ.get(INTERNAL_ENV)
            original_name, original_mode = args.name, args.mode
            try:
                os.environ[INTERNAL_ENV] = "1"
                args.name = base
                if coverage and args.mode is None:
                    mode = backend.coverage_mode
                    args.mode = mode() if callable(mode) else mode
                    if args.mode and args.device is not None:
                        args.mode += f":device_id={args.device}"
                execute(args, target_args)
            finally:
                args.name, args.mode = original_name, original_mode
                if old is None:
                    os.environ.pop(INTERNAL_ENV, None)
                else:
                    os.environ[INTERNAL_ENV] = old
        if coverage:
            from ._counter_replay import collect
            counters = collect(backend.coverage_module, args.backend,
                               args.device, target_args, output / "raw")
        export_capture(base,
                       output,
                       counters,
                       context,
                       compact_html=detail_mode is not None
                       or getattr(args, 'detail', None) == 'timeline')
    except BaseException as error:
        message = f"Capture intermediates retained at {stage}; output: {output}"
        if isinstance(error, Exception) and hasattr(error, "add_note"):
            error.add_note(message)
        else:
            print(message, file=sys.stderr)
        raise
    else:
        shutil.rmtree(stage)
    print(output)
