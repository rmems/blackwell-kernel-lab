#!/usr/bin/env python3
"""CPU tests for correlated F0 bundles (no GPU, NVML fakes).

The sampler side is the real sampler on the fake backend. The Agoge side copies
the event order and GPU identity that agoge-forger emits: lifecycle markers with
null counters, step_begin(N+1) right after step_end(N), a torch-style bare uuid,
and ``pci_bus_id`` holding a bus number. Synthetic; this is not a live capture.
See docs/f0-correlation-schema.md. Used by .github/workflows/ci-cpu.yml.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import stat
import sys
import tempfile
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import check_f0_correlation as f0corr
import f0_bundle
import f0_gpu_sampler as sampler
import summarize_f0_efficiency as f0eff
from nvml_fakes import FakeNvmlBackend

RUN_ID = "run_bundle_fixture_001"
MINICPM5 = "openbmb/MiniCPM5-1B-Base"
GRANITE = "ibm-granite/granite-4.1-3b-base"
REVISION = "156170697656c48f69915b33a2fb44110242187c"
DIGEST = "sha256:" + "a" * 64
COMMIT = "b" * 40
WALL0 = 1_789_408_800_000_000_000
MONO0 = 1_000_000_000
NS = 1_000_000_000
SAMPLES = 8
TOKENS_PER_STEP = 128
STEPS = 4
FLOOR = 2048


class CheckError(Exception):
    """A bundle assertion failed."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise CheckError(message)


def close(actual: float | None, expected: float, message: str) -> None:
    require(actual is not None, f"{message}: got None, expected {expected}")
    require(math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6), f"{message}: {actual} != {expected}")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def sample_dir(tmp: Path, fake: str = "full-support") -> Path:
    options = sampler.SampleOptions(
        run_id=RUN_ID,
        out_root=tmp / "sampler",
        cadence_ms=1000,
        max_duration_s=60,
        max_samples=SAMPLES,
        hostname="ShipOfTheseus",
        fake=fake,
    )
    code = sampler.sample_run(options, clock=sampler.ScriptedClock(WALL0, MONO0))
    require(code == 0, f"fake sampler exit {code}")
    return tmp / "sampler" / RUN_ID


def torch_identity() -> dict[str, Any]:
    nvml = FakeNvmlBackend("full-support").identity(0)
    return {
        "pci_bus_id": "1",
        "uuid": nvml.uuid.removeprefix("GPU-"),
        "name": nvml.name,
        "compute_capability": "12.0",
    }


class Stream:
    """Stamps markers on the sampler's clock, offset from its first sample."""

    def __init__(self, first_sample: dict[str, Any], model_id: str) -> None:
        self.first = first_sample
        self.model_id = model_id
        self.rows: list[dict[str, Any]] = []

    def stamp(self, offset_s: float) -> tuple[str, int]:
        when = f0corr.parse_rfc3339_utc(self.first["timestamp_utc"]) + timedelta(seconds=offset_s)
        text = when.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        return text, self.first["monotonic_ns"] + int(offset_s * NS)

    def emit(self, offset_s: float, event: str, phase: str, step: int, tokens: int | None = None) -> None:
        timestamp, monotonic_ns = self.stamp(offset_s)
        self.rows.append(
            {
                "schema_version": "bkl.f0_correlation.v1",
                "record_kind": "agoge_marker",
                "agoge_run_id": RUN_ID,
                "host": {"hostname": "ShipOfTheseus"},
                "gpu": torch_identity(),
                "timestamp_utc": timestamp,
                "monotonic_ns": monotonic_ns,
                "collector": {"id": "agoge-forger", "version": "fixture"},
                "cadence_ms": None,
                "event": event,
                "model_id": self.model_id,
                "model_revision": REVISION,
                "dataset": {"id": "tiny_sft.jsonl", "split": "train", "config_digest": DIGEST},
                "phase": phase,
                "global_step": step,
                "microstep": None,
                "tokens_accepted": tokens,
                "examples_accepted": None,
            }
        )


def agoge_markers(first_sample: dict[str, Any], model_id: str) -> list[dict[str, Any]]:
    """One second per optimizer step, on offsets that never land on the 1 s sample grid."""
    stream = Stream(first_sample, model_id)
    stream.emit(0.2, "run_start", "setup", 0)
    stream.emit(1.5, "train_start", "train", 0)
    for step in range(1, STEPS + 1):
        start = 0.5 + step
        stream.emit(start + 0.001, "step_begin", "train", step)
        stream.emit(start + 1.0, "step_end", "train", step, tokens=step * TOKENS_PER_STEP)
    stream.emit(5.6, "train_end", "train", STEPS)
    return stream.rows


def profile_window(first_sample: dict[str, Any]) -> dict[str, Any]:
    """Step 2 of the stream above, spelled the way Agoge's session writes it."""
    timestamp = first_sample["timestamp_utc"]
    return {
        "schema_version": "bkl.f0_correlation.v1",
        "record_kind": "agoge_profile_window",
        "agoge_run_id": RUN_ID,
        "host": {"hostname": "ShipOfTheseus"},
        "gpu": torch_identity(),
        "timestamp_utc": timestamp,
        "monotonic_ns": first_sample["monotonic_ns"] + int(5.7 * NS),
        "collector": {"id": "agoge-forger", "version": "fixture"},
        "cadence_ms": None,
        "profile_window_id": f"{RUN_ID}:train:2-2",
        "phase": "train",
        "start_step": 2,
        "end_step": 2,
        "actual_end_step": 2,
        "complete": True,
        "monotonic_ns_start": first_sample["monotonic_ns"] + int(2.5 * NS),
        "monotonic_ns_end": first_sample["monotonic_ns"] + int(3.5 * NS),
        "backend": "torch",
        "overhead": {"status": "ok", "profiled_step_mean_s": 1.1, "unprofiled_step_mean_s": 1.0, "ratio": 1.1},
        "kernels": [
            {"name": "fixture_gemm", "family": "gemm", "count": 2, "duration_us": {"sum": 8000.0, "unit": "us"}}
        ],
        "kernel_duration": {"status": "ok", "p50": 12.0, "p95": 40.0, "sum": 8000.0, "count": 4, "unit": "us"},
        "sync": {"status": "ok", "count": 1, "duration_us": {"sum": 1100.0, "unit": "us"}},
        "transfers": {"status": "unavailable", "h2d_us": None, "d2h_us": None},
    }


def agoge_manifest() -> dict[str, Any]:
    return {
        "timestamp": "2026-09-14T18:00:00Z",
        "git": {"commit": COMMIT, "branch": "main", "dirty": False},
        "config": {},
        "metrics": {"telemetry": {"agoge_run_id": RUN_ID}},
    }


def write_agoge_run(root: Path, first_sample: dict[str, Any], model_id: str) -> Path:
    run_dir = root / "agoge-run"
    (run_dir / "telemetry").mkdir(parents=True)
    write_jsonl(run_dir / "telemetry/agoge-markers.jsonl", agoge_markers(first_sample, model_id))
    write_json(run_dir / "telemetry/profile-window.json", profile_window(first_sample))
    write_json(run_dir / "manifest.json", agoge_manifest())
    return run_dir


def prepared(tmp: Path, model_id: str = MINICPM5, fake: str = "full-support") -> tuple[Path, Path]:
    bundle_dir = sample_dir(tmp, fake)
    first = f0corr.load_jsonl(bundle_dir / "samples.jsonl")[0]
    return bundle_dir, write_agoge_run(tmp, first, model_id)


def run_tool(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = f0_bundle.main(["f0_bundle.py", *argv])
    return code, out.getvalue()


def assemble(bundle_dir: Path, run_dir: Path) -> tuple[int, str]:
    return run_tool("assemble", "--sampler-dir", str(bundle_dir), "--agoge-run-dir", str(run_dir))


def failed_gates(bundle_dir: Path) -> set[str]:
    record = read_json(bundle_dir / "bundle.json")
    return {gate["name"] for gate in record["gates"] if not gate["passed"]}


def in_tmp(fn: Callable[[Path], None]) -> Callable[[], None]:
    def run() -> None:
        with tempfile.TemporaryDirectory() as raw:
            fn(Path(raw))

    return run


def check_qualified_numbers(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    code, output = assemble(bundle_dir, run_dir)
    require(code == 0, f"expected qualified bundle:\n{output}")
    summary = read_json(bundle_dir / "efficiency.json")
    require(summary["coverage"]["joined_count"] > 0, "torch and NVML identities must join")
    require(summary["step_time"]["count"] == STEPS, "one interval per optimizer step")
    close(summary["step_time"]["mean"], 1.0, "step time is a step, not the gap between steps")
    close(summary["throughput"]["tokens_per_s"], 128.0, "tokens/s ignores null lifecycle counters")
    close(summary["energy"]["approximate_joules_per_step"], 135.0, "180 W over 3 s, 4 steps")
    close(summary["energy"]["approximate_joules_per_token"], 0.9375, "180 W over 2 s, 384 tokens")
    require(summary["energy"]["rates_omitted_reason"] is None, "sampler bracketing the trainer stays aligned")
    require(summary["energy"]["pairs_integrated"] == SAMPLES - 1, "whole-run energy keeps every sample")


def check_window_is_attributed_by_interval(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    code, output = assemble(bundle_dir, run_dir)
    require(code == 0, f"expected qualified bundle:\n{output}")
    window = read_json(bundle_dir / "efficiency.json")["profile_windows"][0]
    require(window["profile_window_ref"] == f"{RUN_ID}:train:2-2", "window id comes from Agoge")
    require(window["sample_count"] == 1, "one 1 s sample falls inside the 1 s window")
    require(window["joined_phases"] == ["train"], "phase comes from the marker join")
    compact = window["compact_summary"]
    require(compact["cuda_event_count"] == 4, "CUDA event count from Agoge")
    close(compact["cuda_event_time_ms"], 8.0, "CUDA event time from microseconds")
    close(compact["runtime_ms"], 1000.0, "window wall time from Agoge's bounds")
    require(compact["h2d_ms"] is None, "unavailable transfers stay null")
    for sample in f0corr.load_jsonl(bundle_dir / "samples.jsonl"):
        require(sample["profile_window_ref"] is None, "recorded samples are not rewritten")


def check_same_contract_for_granite(tmp: Path) -> None:
    (tmp / "mini").mkdir()
    (tmp / "granite").mkdir()
    mini_dir, mini_run = prepared(tmp / "mini", MINICPM5)
    granite_dir, granite_run = prepared(tmp / "granite", GRANITE)
    require(assemble(mini_dir, mini_run)[0] == 0, "MiniCPM5 qualifies")
    require(assemble(granite_dir, granite_run)[0] == 0, "Granite qualifies through the same gates")
    mini = read_json(mini_dir / "efficiency.json")
    granite = read_json(granite_dir / "efficiency.json")
    require(granite["run"]["model_id"] == GRANITE, "Granite model id survives")
    for key in ("step_time", "throughput", "energy", "vram"):
        require(mini[key] == granite[key], f"{key} must not depend on the model")


def check_missing_stays_explicit(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp, fake="partial-support")
    code, output = assemble(bundle_dir, run_dir)
    require(code == 0, f"an unsupported memory temperature is not a failure:\n{output}")
    counts = read_json(bundle_dir / "bundle.json")["field_status_counts"]["temperature_memory"]
    require(counts["unsupported"] == SAMPLES and counts["ok"] == 0, f"unsupported stays counted: {counts}")


def check_missing_power_blocks_rates(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    samples = f0corr.load_jsonl(bundle_dir / "samples.jsonl")
    samples[3]["power"] = {"value": None, "unit": "W", "status": "unavailable"}
    write_jsonl(bundle_dir / "samples.jsonl", samples)
    code, _output = assemble(bundle_dir, run_dir)
    require(code == 1, "missing power inside the window must not qualify")
    require(failed_gates(bundle_dir) == {"energy"}, f"only energy fails: {failed_gates(bundle_dir)}")
    energy = read_json(bundle_dir / "efficiency.json")["energy"]
    require(energy["approximate_joules_per_step"] is None, "a gap never becomes 0 W")
    require(energy["rates_omitted_reason"] == "energy_window_mismatch", "record why rates are omitted")


def edit_markers(run_dir: Path, change: Callable[[dict[str, Any]], None]) -> None:
    path = run_dir / "telemetry/agoge-markers.jsonl"
    rows = f0corr.load_jsonl(path)
    for row in rows:
        change(row)
    write_jsonl(path, rows)


def edit_window(run_dir: Path, **updates: Any) -> None:
    path = run_dir / "telemetry/profile-window.json"
    write_json(path, {**read_json(path), **updates})


def unpinned_revision(_bundle: Path, run_dir: Path) -> None:
    edit_markers(run_dir, lambda row: row.update(model_revision="unpinned"))


def branch_revision(_bundle: Path, run_dir: Path) -> None:
    edit_markers(run_dir, lambda row: row.update(model_revision="main"))


def no_dataset_digest(_bundle: Path, run_dir: Path) -> None:
    edit_markers(run_dir, lambda row: row["dataset"].update(config_digest=None))


def dirty_agoge(_bundle: Path, run_dir: Path) -> None:
    write_json(run_dir / "manifest.json", {**agoge_manifest(), "git": {"commit": COMMIT, "dirty": True}})


def no_manifest(_bundle: Path, run_dir: Path) -> None:
    (run_dir / "manifest.json").unlink()


def failed_run(_bundle: Path, run_dir: Path) -> None:
    path = run_dir / "telemetry/agoge-markers.jsonl"
    rows = f0corr.load_jsonl(path)
    write_jsonl(path, [*rows[:-1], {**rows[-1], "event": "run_failed", "phase": "failed"}])


def no_tokens(_bundle: Path, run_dir: Path) -> None:
    edit_markers(run_dir, lambda row: row.update(tokens_accepted=None))


def no_window(_bundle: Path, run_dir: Path) -> None:
    (run_dir / "telemetry/profile-window.json").unlink()


def incomplete_window(_bundle: Path, run_dir: Path) -> None:
    edit_window(run_dir, complete=False)


def window_between_samples(bundle_dir: Path, run_dir: Path) -> None:
    first = f0corr.load_jsonl(bundle_dir / "samples.jsonl")[0]
    edit_window(
        run_dir,
        monotonic_ns_start=first["monotonic_ns"] + int(2.2 * NS),
        monotonic_ns_end=first["monotonic_ns"] + int(2.8 * NS),
    )


def no_profiler_baseline(_bundle: Path, run_dir: Path) -> None:
    edit_window(run_dir, overhead={"status": "unavailable", "reason": "one step", "ratio": None})


def check_profiler_overhead_ratio(tmp: Path) -> None:
    # The means give 1.1. One part per million at that ratio is 0.0000011.
    complete = {"status": "ok", "profiled_step_mean_s": 2.2, "unprofiled_step_mean_s": 2.0, "ratio": 1.1}
    cases = (
        ("consistent", complete, None),
        ("wrong_ratio", {**complete, "ratio": 1.12}, "recomputed_ratio=1.1"),
        ("missing_baseline", {
            "status": "ok", "profiled_step_mean_s": 2.2, "ratio": 1.1,
        }, "unprofiled_step_mean_s"),
        ("zero_baseline", {**complete, "unprofiled_step_mean_s": 0.0}, "unprofiled_step_mean_s"),
        ("inside_tolerance", {**complete, "ratio": 1.10000109}, None),
        ("at_lower_tolerance", {**complete, "profiled_step_mean_s": 2.0, "ratio": 0.999999}, None),
        ("outside_tolerance", {**complete, "ratio": 1.10000111}, "recomputed_ratio=1.1"),
    )
    for name, overhead, failure_detail in cases:
        root = tmp / name
        root.mkdir()
        bundle_dir, run_dir = prepared(root)
        edit_window(run_dir, overhead=overhead)
        code, output = assemble(bundle_dir, run_dir)
        require(code == int(failure_detail is not None), f"{name}: unexpected exit status:\n{output}")
        expected = set() if failure_detail is None else {"profiler_overhead"}
        require(failed_gates(bundle_dir) == expected, f"{name}: expected failed gates {expected}:\n{output}")
        if failure_detail is not None:
            require("FAIL profiler_overhead:" in output and failure_detail in output, f"{name}: {output}")


def floor_breach(bundle_dir: Path, _run_dir: Path) -> None:
    path = bundle_dir / "samples.jsonl"
    samples = f0corr.load_jsonl(path)
    for sample in samples:
        sample["headroom"] = {"value": 1000, "unit": "MiB", "status": "ok"}
        sample["vram_free"] = {"value": 1000, "unit": "MiB", "status": "ok"}
    write_jsonl(path, samples)
    write_json(bundle_dir / "overhead.json", {**read_json(bundle_dir / "overhead.json"), "floor_held": False})


def sampler_over_budget(bundle_dir: Path, _run_dir: Path) -> None:
    samples = f0corr.load_jsonl(bundle_dir / "samples.jsonl")
    for sample in samples:
        sample["collect_duration_ns"] = 50_000_001
    write_jsonl(bundle_dir / "samples.jsonl", samples)
    overhead = sampler.make_overhead(RUN_ID, 1000, samples)
    require(overhead["overhead_ok"] is False, "fixture must exceed the sampler budget")
    write_json(bundle_dir / "overhead.json", overhead)


def stale_sampler_pass(bundle_dir: Path, run_dir: Path) -> None:
    sampler_over_budget(bundle_dir, run_dir)
    path = bundle_dir / "overhead.json"
    write_json(path, {**read_json(path), "overhead_ok": True})


def check_sampler_overhead(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    require(assemble(bundle_dir, run_dir)[0] == 0, "zero-duration samples should qualify")
    recorded = read_json(bundle_dir / "bundle.json")["sampler"]
    require(recorded["overhead_ratio"] == 0.0, "a measured zero ratio must survive publication")
    require(recorded["collect_duration_ns"] == {"median": 0.0, "max": 0}, "preserve zero durations")
    inputs = f0_bundle.load_inputs(bundle_dir)
    require(all(row["collect_duration_ns"] == 0 for row in inputs.samples), "expected scripted zero durations")
    for key, wrong in (
        ("sample_count", SAMPLES - 1),
        ("cadence_ms", 500),
        ("observed_interval_ns", {"median": 1.0, "max": 1}),
        ("jitter_ns", {"median": 0.0, "max": 1}),
        ("collect_duration_ns", {"median": 1.0, "max": 0}),
        ("collect_duration_ns", {"median": 0.0, "max": 1}),
        ("collect_duration_ns", {"median": False, "max": 0}),
        ("overhead_ratio", 0.01),
        ("overhead_budget_ratio", 0.10),
        ("overhead_budget_ratio", "0.05"),
        ("overhead_budget_collect_ns", 100_000_000),
        ("overhead_budget_collect_ns", 50_000_000.0),
        ("overhead_ok", False),
        ("overhead_ok", 1),
        ("overhead_ok", "true"),
    ):
        missing = inputs.overhead.copy()
        del missing[key]
        for record in (missing, {**inputs.overhead, key: wrong}):
            passed, detail = f0_bundle.gate_sampler_overhead(replace(inputs, overhead=record))
            require(not passed and key in detail, f"{key}={record.get(key)!r}: {detail}")

    first, *rest = inputs.samples
    missing = first.copy()
    del missing["collect_duration_ns"]
    for changed in (
        missing,
        dict(first, collect_duration_ns=False),
        dict(first, collect_duration_ns=-1),
        dict(first, collect_duration_ns=1),
        dict(first, cadence_ms=500),
    ):
        passed, detail = f0_bundle.gate_sampler_overhead(replace(inputs, samples=[changed, *rest]))
        require(not passed, f"accepted changed sample: {detail}")
    require(not f0_bundle.gate_sampler_overhead(replace(inputs, samples=[]))[0], "empty stream cannot qualify")

    for duration, within_budget in ((25_000_000, True), (25_000_001, False)):
        samples = [dict(first, cadence_ms=500, collect_duration_ns=duration)]
        overhead = sampler.make_overhead(RUN_ID, 500, samples)
        passed, detail = f0_bundle.gate_sampler_overhead(replace(inputs, samples=samples, overhead=overhead))
        require(passed is within_budget, f"5% cadence limit at {duration} ns: {detail}")


def check_sampler_timing(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    require(assemble(bundle_dir, run_dir)[0] == 0, "assemble timing fixture")
    inputs = f0_bundle.load_inputs(bundle_dir)
    first, second, third = inputs.samples[:3]
    # Move the second read one ns early. The adjacent gaps have opposite jitter.
    early = dict(second, monotonic_ns=second["monotonic_ns"] - 1, observed_interval_ns=NS - 1, jitter_ns=-1)
    late = dict(third, observed_interval_ns=NS + 1, jitter_ns=1)
    samples = [late, first, early]
    overhead = sampler.make_overhead(RUN_ID, 1000, samples)
    passed, detail = f0_bundle.gate_sampler_overhead(replace(inputs, samples=samples, overhead=overhead))
    require(passed, f"valid shuffled samples with signed jitter: {detail}")

    for key in ("observed_interval_ns", "jitter_ns"):
        missing = second.copy()
        del missing[key]
        for samples in (
            [{**first, key: 0}, second],
            [first, missing],
            [first, {**second, key: None}],
            [first, {**second, key: 1}],
            [first, {**second, key: False}],
        ):
            # Make the sidecar agree with the bad readings, leaving timestamps as independent evidence.
            overhead = sampler.make_overhead(RUN_ID, 1000, samples)
            passed, detail = f0_bundle.gate_sampler_overhead(replace(inputs, samples=samples, overhead=overhead))
            require(not passed and key in detail, f"expected a failed gate for {key}: {detail}")


def check_strict_evidence(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    path = bundle_dir / "overhead.json"
    original = path.read_bytes()
    markers = run_dir / f0_bundle.AGOGE_INPUTS[f0_bundle.MARKERS]
    argv = ["summarize_f0_efficiency.py", "--markers", str(markers),
            "--samples", str(bundle_dir / "samples.jsonl"), "--train-fit-ref", str(path),
            "--out", str(bundle_dir / "efficiency.json"), "--report", str(bundle_dir / "efficiency.md")]
    for fragment, reason in (
        ('{"status":"failed","status":"ok"}', "duplicate JSON key 'status'"),
        (r'{"status":"failed","\u0073tatus":"ok"}', "duplicate JSON key 'status'"),
        *((token, "non-finite JSON number") for token in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999")),
    ):
        # An otherwise valid measurement with an extra nested field ignored by the gates.
        path.write_text('{"extra":[' + fragment + '],' + original.decode("utf-8")[1:], encoding="utf-8")
        before = {item: item.read_bytes() for item in bundle_dir.iterdir()}
        code, output = assemble(bundle_dir, run_dir)
        require(code == 1 and str(path) in output and reason in output, output)
        require_summary_rejection(argv, path, reason)
        require(set(bundle_dir.iterdir()) == set(before), f"partial output for {fragment}")
        require(all(item.read_bytes() == data for item, data in before.items()), "input changed")
    path.write_bytes(original)


def require_summary_rejection(argv: list[str], path: Path, reason: str) -> None:
    errors = io.StringIO()
    with contextlib.redirect_stderr(errors):
        code = f0eff.main(argv)
    output = errors.getvalue()
    require(code == 1 and str(path) in output and reason in output, output)


def require_private_input(path: Path) -> None:
    if os.name == "posix":
        mode = stat.S_IMODE(path.stat().st_mode)
        require(mode == 0o600, f"{path}: expected private mode 0600, got {mode:#o}")


def check_source_change_during_copy(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    before = set(bundle_dir.iterdir())
    manifest = run_dir / "manifest.json"
    original = manifest.read_bytes()
    copy_input = f0_bundle.copy_private_input

    def change_then_copy(source: Path, staged: Path) -> None:
        if source == manifest:
            source.write_text('{"nested":{"status":0,"status":1}}', encoding="utf-8")
        copy_input(source, staged)
        require_private_input(staged)
        # The source is valid again by the time the staged bytes are checked.
        if source == manifest:
            source.write_bytes(original)

    with patch.object(f0_bundle, "copy_private_input", change_then_copy):
        code, output = assemble(bundle_dir, run_dir)
    require(code == 1 and "duplicate JSON key" in output, output)
    require(set(bundle_dir.iterdir()) == before, "invalid staged manifest left partial evidence")
    require(str(manifest) in output, output)
    code, output = assemble(bundle_dir, run_dir)
    require(code == 0, f"corrected source must qualify on retry: {output}")
    for name, relative in f0_bundle.AGOGE_INPUTS.items():
        installed = bundle_dir / name
        require_private_input(installed)
        require(installed.read_bytes() == (run_dir / relative).read_bytes(), f"wrong bytes for {name}")


def check_sampler_summary_shape(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    path = bundle_dir / "overhead.json"
    overhead = read_json(path)
    overhead["overhead_ratio"] = {"value": 0}
    overhead["sample_count"] = True
    overhead["collect_duration_ns"] = {"median": {"value": 0}, "max": 0, "extra": 1}
    overhead["jitter_ns"] = 0
    write_json(path, overhead)
    digest = f0_bundle.sha256_file(path)

    code, output = assemble(bundle_dir, run_dir)
    require(code == 1 and failed_gates(bundle_dir) == {"sampler_overhead"}, output)
    record = read_json(bundle_dir / "bundle.json")
    require(record["inputs"]["overhead.json"] == digest, "retain the original sidecar digest")
    summary = record["sampler"]
    require(summary["overhead_ratio"] is None, "ratio must be a scalar")
    require(summary["sample_count"] is None, "a boolean is not a sample count")
    require(summary["jitter_ns"] is None, "jitter must be a statistics object")
    require(summary["collect_duration_ns"] == {"median": None, "max": 0}, "keep only immediate median and max")
    code, output = run_tool("verify", "--bundle-dir", str(bundle_dir))
    require(code == 1 and "reproduced; qualified=False" in output, output)


def foreign_manifest(_bundle: Path, run_dir: Path) -> None:
    other = {**agoge_manifest(), "metrics": {"telemetry": {"agoge_run_id": "another-run"}}}
    write_json(run_dir / "manifest.json", other)


def foreign_gpu(_bundle: Path, run_dir: Path) -> None:
    edit_markers(run_dir, lambda row: row["gpu"].update(uuid="aaaaaaaa-0000"))


NOT_QUALIFIED = (
    ("unpinned_revision", unpinned_revision, {"model_revision"}),
    ("branch_revision", branch_revision, {"model_revision"}),
    ("no_dataset_digest", no_dataset_digest, {"dataset_digest"}),
    ("dirty_agoge", dirty_agoge, {"agoge_commit"}),
    ("no_manifest", no_manifest, {"agoge_commit"}),
    ("failed_run", failed_run, {"run_completed"}),
    ("no_tokens", no_tokens, {"throughput", "energy"}),
    ("no_window", no_window, {"profile_window", "profiler_overhead"}),
    ("incomplete_window", incomplete_window, {"profile_window"}),
    ("window_between_samples", window_between_samples, {"profile_window"}),
    ("no_profiler_baseline", no_profiler_baseline, {"profiler_overhead"}),
    ("floor_breach", floor_breach, {"headroom"}),
    ("sampler_over_budget", sampler_over_budget, {"sampler_overhead"}),
    ("stale_sampler_pass", stale_sampler_pass, {"sampler_overhead"}),
    ("foreign_manifest", foreign_manifest, {"run_identity"}),
    ("foreign_gpu", foreign_gpu, {"joined", "headroom", "energy", "profile_window"}),
)


def check_not_qualified(tmp: Path) -> None:
    for name, mutate, expected in NOT_QUALIFIED:
        root = tmp / name
        root.mkdir()
        bundle_dir, run_dir = prepared(root)
        mutate(bundle_dir, run_dir)
        code, output = assemble(bundle_dir, run_dir)
        require(code == 1, f"{name}: must not qualify:\n{output}")
        found = failed_gates(bundle_dir)
        require(found == expected, f"{name}: failed {sorted(found)}, expected {sorted(expected)}")


def check_verify_reproduces(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    require(assemble(bundle_dir, run_dir)[0] == 0, "assemble")
    (run_dir / "telemetry/agoge-markers.jsonl").write_text("", encoding="utf-8")
    code, output = run_tool("verify", "--bundle-dir", str(bundle_dir))
    require(code == 0, f"an Agoge rerun resetting its marker file must not matter:\n{output}")
    require("reproduced" in output, "verify reports reproduction")


def check_verify_detects_tampering(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    require(assemble(bundle_dir, run_dir)[0] == 0, "assemble")
    samples = f0corr.load_jsonl(bundle_dir / "samples.jsonl")
    samples[2]["power"]["value"] = 90.0
    write_jsonl(bundle_dir / "samples.jsonl", samples)
    code, output = run_tool("verify", "--bundle-dir", str(bundle_dir))
    require(code == 1 and "samples.jsonl" in output, f"edited samples must fail verify: {output}")


def check_verify_refuses_not_qualified(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    unpinned_revision(bundle_dir, run_dir)
    require(assemble(bundle_dir, run_dir)[0] == 1, "assemble reports failed gates")
    code, output = run_tool("verify", "--bundle-dir", str(bundle_dir))
    require(code == 1 and "qualified=False" in output, f"reproducible is not qualified: {output}")
    path = bundle_dir / "bundle.json"
    write_json(path, {**read_json(path), "qualified": True})
    code, output = run_tool("verify", "--bundle-dir", str(bundle_dir))
    require(code == 1 and "does not reproduce" in output, f"edited qualification must fail: {output}")


def check_verify_rejects_edited_outputs(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    require(assemble(bundle_dir, run_dir)[0] == 0, "assemble")
    for name in ("efficiency.json", "efficiency.md"):
        path = bundle_dir / name
        original = path.read_bytes()
        path.write_bytes(b"edited")
        code, output = run_tool("verify", "--bundle-dir", str(bundle_dir))
        require(code == 1 and name in output, f"edited {name} must fail: {output}")
        path.write_bytes(original)


def check_recorded_inputs_are_immutable(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    edit_markers(run_dir, lambda row: row.update(agoge_run_id="unrelated-canary"))
    require(assemble(bundle_dir, run_dir)[0] == 1, "foreign run must fail")
    require(not (bundle_dir / "agoge").exists(), "foreign markers must not poison a retry")
    edit_markers(run_dir, lambda row: row.update(agoge_run_id=RUN_ID))
    require(assemble(bundle_dir, run_dir)[0] == 0, "assemble")
    require(assemble(bundle_dir, run_dir)[0] == 0, "same bytes may assemble again")
    unpinned_revision(bundle_dir, run_dir)
    code, output = assemble(bundle_dir, run_dir)
    require(code == 1 and "immutable" in output, f"different bytes must be refused: {output}")


def check_requires_markers(tmp: Path) -> None:
    bundle_dir, run_dir = prepared(tmp)
    (run_dir / "telemetry/agoge-markers.jsonl").unlink()
    code, output = assemble(bundle_dir, run_dir)
    require(code == 1 and "agoge-markers.jsonl" in output, f"no markers, no bundle: {output}")
    require(not (bundle_dir / "bundle.json").exists(), "no bundle record without markers")


def check_compact_jsonl_still_loads(tmp: Path) -> None:
    from f0_efficiency_compare import load_optional_json, load_profile_rows

    zero = tmp / "zero.json"
    zero.write_text('{"samples":[{"count":0},{"count":0.0}]}', encoding="utf-8")
    require(load_optional_json(zero) == {"samples": [{"count": 0}, {"count": 0.0}]}, "preserve zeros")

    path = tmp / "two.jsonl"
    write_jsonl(path, [{"profile_window_ref": "a"}, {"profile_window_ref": "b"}])
    require(len(load_profile_rows(path)) == 2, "multi-row compact JSONL")
    valid = path.read_text(encoding="utf-8")
    duplicate = r'{"nested":{"status":1,"\u0073tatus":0}}' + "\n"
    for text, line, reason in (
        (duplicate + valid, 1, "duplicate JSON key"),
        ('{"v":1e999}\n' + valid, 1, "non-finite JSON number"),
        (valid + duplicate, 3, "duplicate JSON key"),
    ):
        path.write_text(text, encoding="utf-8")
        try:
            load_profile_rows(path)
        except f0corr.SchemaError as error:
            require(f"{path}:{line}:" in str(error) and reason in str(error), str(error))
        else:
            raise CheckError(f"JSONL accepted invalid row {line}")
    write_json(tmp / "one.json", profile_window({"timestamp_utc": "2026-09-14T18:00:00Z", "monotonic_ns": 0}))
    require(len(load_profile_rows(tmp / "one.json")) == 1, "indented Agoge object")


def check_profile_diagnostics(tmp: Path) -> None:
    from f0_efficiency_compare import load_profile_rows

    first = '{"status":0,"status":1}'
    for name in ("profile-windows", "windows.json", "windows.jsonl"):
        path = tmp / name
        path.write_text("\n" + first + "\n{}\n", encoding="utf-8")
        try:
            load_profile_rows(path)
        except f0corr.SchemaError as error:
            require(f"{path}:2: duplicate JSON key" in str(error), str(error))
        else:
            raise CheckError(f"{name}: accepted duplicate first row")

        path.write_text('{\n  "status":0,\n  "status":1\n}', encoding="utf-8")
        try:
            load_profile_rows(path)
        except f0eff.SummaryError as error:
            require(f"{path}: duplicate JSON key" in str(error), str(error))
        else:
            raise CheckError(f"{name}: accepted duplicate indented keys")


def check_profile_error_boundaries(tmp: Path) -> None:
    from f0_efficiency_compare import load_profile_rows

    path = tmp / "profile-windows"
    out = tmp / "summary.json"
    fixtures = _TOOLS_DIR.parent / "fixtures" / "f0-correlation"
    argv = [
        "summarize_f0_efficiency.py",
        "--markers", str(fixtures / "agoge-markers.jsonl"),
        "--samples", str(fixtures / "bkl-gpu-samples.jsonl"),
        "--profile-windows", str(path),
        "--out", str(out),
    ]
    deep = "[" * 1500 + "0" + "]" * 1500
    path.write_text('{"v":NaN,"tail":' + deep + '}', encoding="utf-8")
    require_summary_rejection(argv, path, "non-finite JSON number")

    note = "before\u2028after"
    path.write_text('{"note":"' + note + '","status":0,"status":1}\n{}\n', encoding="utf-8")
    require_summary_rejection(argv, path, ":1: duplicate JSON key")
    require(not out.exists(), "invalid profiles published a summary")
    path.write_text('{"note":"' + note + '"}\n{}\n', encoding="utf-8")
    require(load_profile_rows(path) == [{"note": note}, {}], "quoted separator split a JSONL record")


def check_floor_constant() -> None:
    require(sampler.HEADROOM_FLOOR_MIB == FLOOR, "host floor is 2048 MiB")


CASES = (
    ("qualified_numbers", in_tmp(check_qualified_numbers)),
    ("window_is_attributed_by_interval", in_tmp(check_window_is_attributed_by_interval)),
    ("same_contract_for_granite", in_tmp(check_same_contract_for_granite)),
    ("missing_stays_explicit", in_tmp(check_missing_stays_explicit)),
    ("missing_power_blocks_rates", in_tmp(check_missing_power_blocks_rates)),
    ("profiler_overhead_ratio", in_tmp(check_profiler_overhead_ratio)),
    ("sampler_overhead", in_tmp(check_sampler_overhead)),
    ("sampler_timing", in_tmp(check_sampler_timing)),
    ("strict_evidence", in_tmp(check_strict_evidence)),
    ("source_change_during_copy", in_tmp(check_source_change_during_copy)),
    ("sampler_summary_shape", in_tmp(check_sampler_summary_shape)),
    ("not_qualified", in_tmp(check_not_qualified)),
    ("verify_reproduces", in_tmp(check_verify_reproduces)),
    ("verify_detects_tampering", in_tmp(check_verify_detects_tampering)),
    ("verify_refuses_not_qualified", in_tmp(check_verify_refuses_not_qualified)),
    ("verify_rejects_edited_outputs", in_tmp(check_verify_rejects_edited_outputs)),
    ("recorded_inputs_are_immutable", in_tmp(check_recorded_inputs_are_immutable)),
    ("requires_markers", in_tmp(check_requires_markers)),
    ("compact_jsonl_still_loads", in_tmp(check_compact_jsonl_still_loads)),
    ("profile_diagnostics", in_tmp(check_profile_diagnostics)),
    ("profile_error_boundaries", in_tmp(check_profile_error_boundaries)),
    ("floor_constant", check_floor_constant),
)


def main(argv: list[str]) -> int:
    del argv
    failed = 0
    for name, fn in CASES:
        try:
            fn()
        except (
            CheckError, f0corr.SchemaError, f0eff.SummaryError, OSError, KeyError, TypeError, ValueError, AttributeError
        ) as error:
            print(f"FAIL {name}: {error}", file=sys.stderr)
            failed += 1
            continue
        print(f"ok  {name}")
    if failed:
        print(f"{failed} F0 bundle checks failed", file=sys.stderr)
        return 1
    print(f"{len(CASES)} F0 bundle checks ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
