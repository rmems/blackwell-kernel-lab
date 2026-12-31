#!/usr/bin/env python3
"""Assemble and verify one correlated F0 bundle (CPU, no GPU).

A bundle is one sampler directory plus a copy of the Agoge run's markers,
profile window, and manifest. ``assemble`` copies those inputs (Agoge resets its
marker file on the next run of the same name), derives the efficiency summary,
and records digests and gates in ``bundle.json``. ``verify`` recomputes
everything from the copied inputs. Gates are the same for every model.
See docs/f0-correlation-schema.md.

Usage:
    python3 tools/f0_bundle.py assemble \\
      --sampler-dir results/f0-sampler/<id> --agoge-run-dir <agoge>/runs/<run_name>
    python3 tools/f0_bundle.py verify --bundle-dir results/f0-sampler/<id>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import check_f0_correlation as f0corr
import summarize_f0_efficiency as f0eff
from f0_clock import ClockError, check_clock_skew_record
from f0_efficiency_numbers import (
    SummaryError,
    coalesced_headroom_values,
    sorted_samples,
)
from f0_efficiency_report import write_report
from f0_gpu_sample import interval_ns
from f0_json import decode_object
from f0_sampler_support import make_overhead
from host_cli import STDERR_DEVNULL, CalledProcessError, capture_git
from nvml_schema import bind_samples

SCHEMA = "bkl.f0_bundle.v1"
COMPUTE_CAPABILITY = "12.0"
FULL_SHA = re.compile(r"[0-9a-f]{40}")
DATASET_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
PROFILER_RATIO_REL_TOL = 1e-6
SAMPLER_INPUTS = ("samples.jsonl", "capability.json", "clock-skew.json", "overhead.json")
SAMPLER_TIMING_FIELDS = ("observed_interval_ns", "jitter_ns", "collect_duration_ns")
SAMPLER_FIELDS = ("cadence_ms", "sample_count", *SAMPLER_TIMING_FIELDS, "overhead_ratio")
AGOGE_INPUTS = {
    "agoge/agoge-markers.jsonl": "telemetry/agoge-markers.jsonl",
    "agoge/profile-window.json": "telemetry/profile-window.json",
    "agoge/manifest.json": "manifest.json",
}
MARKERS = "agoge/agoge-markers.jsonl"
WINDOW = "agoge/profile-window.json"
MANIFEST = "agoge/manifest.json"


class BundleError(Exception):
    """Inputs could not be assembled or reproduced."""


@dataclass
class Inputs:
    markers: list[dict[str, Any]]
    samples: list[dict[str, Any]]
    capability: dict[str, Any]
    skew: dict[str, Any]
    overhead: dict[str, Any]
    window: dict[str, Any] | None
    manifest: dict[str, Any] | None
    summary: dict[str, Any]

    @property
    def run_id(self) -> str:
        return self.summary["run"]["agoge_run_id"]


def sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def load_object(path: Path) -> dict[str, Any]:
    try:
        return decode_object(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise BundleError(f"{path}: {error}") from error


def load_optional_object(path: Path) -> dict[str, Any] | None:
    return load_object(path) if path.is_file() else None


def load_inputs(bundle_dir: Path) -> Inputs:
    window_path = bundle_dir / WINDOW
    summary = f0eff.summarize_paths(
        bundle_dir / MARKERS,
        bundle_dir / "samples.jsonl",
        profile_windows_path=window_path if window_path.is_file() else None,
    )
    return Inputs(
        markers=f0corr.load_jsonl(bundle_dir / MARKERS),
        samples=f0corr.load_jsonl(bundle_dir / "samples.jsonl"),
        capability=load_object(bundle_dir / "capability.json"),
        skew=load_object(bundle_dir / "clock-skew.json"),
        overhead=load_object(bundle_dir / "overhead.json"),
        window=load_optional_object(window_path),
        manifest=load_optional_object(bundle_dir / MANIFEST),
        summary=summary,
    )


def _manifest_run_id(manifest: dict[str, Any] | None) -> Any:
    metrics = (manifest or {}).get("metrics")
    telemetry = metrics.get("telemetry") if isinstance(metrics, dict) else None
    return telemetry.get("agoge_run_id") if isinstance(telemetry, dict) else None


def gate_run_identity(inputs: Inputs) -> tuple[bool, str]:
    found = {
        "capability": inputs.capability.get("agoge_run_id"),
        "clock_skew": inputs.skew.get("agoge_run_id"),
        "overhead": inputs.overhead.get("agoge_run_id"),
    }
    if inputs.window is not None:
        found["profile_window"] = inputs.window.get("agoge_run_id")
    if inputs.manifest is not None:
        found["manifest"] = _manifest_run_id(inputs.manifest)
    wrong = sorted(name for name, value in found.items() if value != inputs.run_id)
    return not wrong, f"run {inputs.run_id}" if not wrong else f"not {inputs.run_id}: {wrong}"


def gate_run_completed(inputs: Inputs) -> tuple[bool, str]:
    events = {marker.get("event") for marker in inputs.markers}
    if "run_failed" in events:
        return False, "Agoge recorded run_failed"
    return "train_end" in events, "train_end present" if "train_end" in events else "no train_end marker"


def gate_model_revision(inputs: Inputs) -> tuple[bool, str]:
    pairs = sorted({(str(m.get("model_id")), str(m.get("model_revision"))) for m in inputs.markers})
    if len(pairs) != 1:
        return False, f"markers disagree: {pairs}"
    model_id, revision = pairs[0]
    return FULL_SHA.fullmatch(revision) is not None, f"{model_id}@{revision}"


def gate_dataset_digest(inputs: Inputs) -> tuple[bool, str]:
    digests = {str((m.get("dataset") or {}).get("config_digest")) for m in inputs.markers}
    if len(digests) != 1:
        return False, f"markers disagree: {sorted(digests)}"
    digest = digests.pop()
    return DATASET_DIGEST.fullmatch(digest) is not None, f"dataset digest {digest}"


def gate_agoge_commit(inputs: Inputs) -> tuple[bool, str]:
    git = (inputs.manifest or {}).get("git")
    if not isinstance(git, dict):
        return False, "no Agoge manifest git block"
    commit = str(git.get("commit"))
    passed = FULL_SHA.fullmatch(commit) is not None and git.get("dirty") is False
    return passed, f"{commit} dirty={git.get('dirty')}"


def gate_device(inputs: Inputs) -> tuple[bool, str]:
    found = {str(sample["gpu"].get("compute_capability")) for sample in inputs.samples}
    return found == {COMPUTE_CAPABILITY}, f"compute capability {sorted(found)}"


def gate_capability_bound(inputs: Inputs) -> tuple[bool, str]:
    try:
        bind_samples(inputs.capability, inputs.samples)
    except f0corr.SchemaError as error:
        return False, str(error)
    return True, f"{len(inputs.samples)} samples bound to {inputs.capability['capability_digest']}"


def gate_joined(inputs: Inputs) -> tuple[bool, str]:
    check_clock_skew_record(inputs.skew)
    report, ok_pairs, degraded, refused = f0corr.gate_joins(inputs.markers, inputs.samples)
    train = sum(1 for marker, _sample in ok_pairs if marker.get("phase") == "train")
    detail = (
        f"train_joined={train} joined={len(ok_pairs)} degraded={len(degraded)} "
        f"refused={len(refused)} clock={report['validity']}"
    )
    return train > 0 and not refused and inputs.skew.get("validity") != "refused", detail


def _selected_window(inputs: Inputs) -> dict[str, Any] | None:
    window_id = (inputs.window or {}).get("profile_window_id")
    for window in inputs.summary["profile_windows"]:
        if window["profile_window_ref"] == window_id:
            return window
    return None


def has_kernel_group(window: dict[str, Any]) -> bool:
    for row in window.get("kernels") or []:
        if not isinstance(row, dict):
            continue
        count = row.get("count")
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            if row.get("family") in {"gemm", "attention", "other"}:
                return True
    return False


def gate_profile_window(inputs: Inputs) -> tuple[bool, str]:
    if inputs.window is None:
        return False, "no profile-window.json"
    selected = _selected_window(inputs)
    count = selected["sample_count"] if selected else 0
    kernels = inputs.window.get("kernel_duration") or {}
    status = kernels.get("status")
    evidence = has_kernel_group(inputs.window)
    complete = inputs.window.get("complete")
    passed = (complete is True and status == "ok" and evidence and count > 0 and "train" in selected["joined_phases"])
    return passed, f"complete={complete} cuda_events={status} kernel_group_found={evidence} samples_in_window={count}"


def gate_profiler_overhead(inputs: Inputs) -> tuple[bool, str]:
    overhead = (inputs.window or {}).get("overhead") or {}
    if not isinstance(overhead, dict):
        return False, "profiler overhead must be an object"
    status = overhead.get("status")
    ratio = overhead.get("ratio")
    detail = f"status={status} ratio={ratio}"
    if status != "ok":
        return False, detail

    for key in ("profiled_step_mean_s", "unprofiled_step_mean_s", "ratio"):
        value = overhead.get(key)
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not 0 < value <= sys.float_info.max):
            return False, f"{key} must be a finite positive number"

    expected = overhead["profiled_step_mean_s"] / overhead["unprofiled_step_mean_s"]
    if not math.isfinite(expected) or expected <= 0:
        return False, "recomputed profiler overhead ratio must be finite and positive"
    tolerance = expected * PROFILER_RATIO_REL_TOL
    # Compare in ratio space so subtracting near-equal values cannot reject a boundary.
    if not expected - tolerance <= ratio <= expected + tolerance:
        return False, f"{detail} recomputed_ratio={expected} relative_tolerance={PROFILER_RATIO_REL_TOL:g}"
    return True, detail


def sampler_timings(samples: list[dict[str, Any]], cadence: int) -> list[dict[str, Any]]:
    """Validate the recorded gaps and give make_overhead independently derived timings."""
    timings = []
    previous_ns = None
    for index, sample in enumerate(sorted_samples(samples), start=1):
        f0corr.require_positive_int(sample.get("cadence_ms"), f"sample {index}: invalid cadence_ms")
        f0corr.require(sample["cadence_ms"] == cadence, f"sample {index}: inconsistent cadence_ms")
        # make_overhead skips missing durations. Qualification requires every reading.
        duration = sample.get("collect_duration_ns")
        f0corr.require_nonneg_int(duration, f"sample {index}: invalid collect_duration_ns")
        observed, jitter = interval_ns(sample["monotonic_ns"], previous_ns, cadence)
        previous_ns = sample["monotonic_ns"]
        timing = {"observed_interval_ns": observed, "jitter_ns": jitter}
        for key, value in timing.items():
            if key not in sample or type(sample[key]) is not type(value) or sample[key] != value:
                raise f0corr.SchemaError(f"sample {index}: expected {key}={value} from monotonic timestamps")
        timings.append({**timing, "collect_duration_ns": duration})
    return timings


def gate_sampler_overhead(inputs: Inputs) -> tuple[bool, str]:
    if not inputs.samples:
        return False, "empty sample stream"
    cadence = inputs.samples[0].get("cadence_ms")
    try:
        timings = sampler_timings(inputs.samples, cadence)
        expected = make_overhead(inputs.run_id, cadence, timings)
    except (f0corr.SchemaError, OverflowError) as error:
        return False, str(error)

    for key in (*SAMPLER_FIELDS, "overhead_budget_ratio", "overhead_budget_collect_ns", "overhead_ok"):
        # Compare the producer's JSON values so a boolean cannot stand in for a numeric zero or one.
        try:
            recorded = canonical_json(inputs.overhead.get(key))
        except ValueError:
            return False, f"overhead.json {key} contains a non-finite value"
        if recorded != canonical_json(expected[key]):
            return False, f"overhead.json {key} disagrees with samples or budget: expected {expected[key]}"
    detail = f"overhead_ok={expected['overhead_ok']} ratio={expected['overhead_ratio']}"
    return expected["overhead_ok"] is True, detail


def gate_headroom(inputs: Inputs) -> tuple[bool, str]:
    vram = inputs.summary["vram"]
    missing = len(inputs.samples) - len(coalesced_headroom_values(inputs.samples))
    passed = missing == 0 and inputs.overhead.get("floor_held") is True and vram.get("meets_host_floor") is True
    return passed, f"effective_min_headroom_mib={vram.get('effective_min_headroom_mib')} missing_readings={missing}"


def gate_throughput(inputs: Inputs) -> tuple[bool, str]:
    tokens_per_s = inputs.summary["throughput"]["tokens_per_s"]
    steps = inputs.summary["step_time"]["count"]
    return tokens_per_s is not None and steps > 0, f"tokens_per_s={tokens_per_s} step_intervals={steps}"


def gate_energy(inputs: Inputs) -> tuple[bool, str]:
    energy = inputs.summary["energy"]
    per_step = energy["approximate_joules_per_step"]
    per_token = energy["approximate_joules_per_token"]
    detail = f"J/step={per_step} J/token={per_token} omitted={energy['rates_omitted_reason']}"
    return per_step is not None and per_token is not None, detail


GATES = (
    ("run_identity", gate_run_identity),
    ("run_completed", gate_run_completed),
    ("model_revision", gate_model_revision),
    ("dataset_digest", gate_dataset_digest),
    ("agoge_commit", gate_agoge_commit),
    ("device", gate_device),
    ("capability_bound", gate_capability_bound),
    ("joined", gate_joined),
    ("profile_window", gate_profile_window),
    ("profiler_overhead", gate_profiler_overhead),
    ("sampler_overhead", gate_sampler_overhead),
    ("headroom", gate_headroom),
    ("throughput", gate_throughput),
    ("energy", gate_energy),
)


def run_gates(inputs: Inputs) -> list[dict[str, Any]]:
    results = []
    for name, gate in GATES:
        passed, detail = gate(inputs)
        results.append({"name": name, "passed": passed, "detail": detail})
    return results


def input_digests(bundle_dir: Path) -> dict[str, str]:
    names = [*SAMPLER_INPUTS, *AGOGE_INPUTS]
    return {name: sha256_file(bundle_dir / name) for name in names if (bundle_dir / name).is_file()}


def copy_private_input(source: Path, staged: Path) -> None:
    # Hard-link installation preserves the inode's mode. Restrict access at
    # creation, before writing even the first byte of the Agoge input.
    with source.open("rb") as reader, open(
        staged, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)
    ) as writer:
        shutil.copyfileobj(reader, writer)


def stage_agoge_inputs(agoge_run_dir: Path, bundle_dir: Path, staging: Path) -> None:
    for name, relative in AGOGE_INPUTS.items():
        source = agoge_run_dir / relative
        target = bundle_dir / name
        if not source.is_file():
            if target.exists():
                raise BundleError(f"{target}: source disappeared; recorded inputs are immutable")
            if name == MARKERS:
                raise BundleError(f"{agoge_run_dir}: no {relative}")
            continue
        staged = staging / name
        copy_private_input(source, staged)
        if target.is_file() and sha256_file(target) != sha256_file(staged):
            raise BundleError(f"{target} already holds different bytes; recorded inputs are immutable")


def validate_staged_inputs(staging: Path, agoge_run_dir: Path, bundle_dir: Path) -> None:
    try:
        markers = f0corr.load_jsonl(staging / MARKERS)
    except (f0corr.SchemaError, UnicodeError) as error:
        raise BundleError(f"{agoge_run_dir / AGOGE_INPUTS[MARKERS]}: {error}") from error
    samples = f0corr.load_jsonl(bundle_dir / "samples.jsonl")
    f0eff.resolve_run_id(markers, samples, None)
    for name in (WINDOW, MANIFEST):
        try:
            load_optional_object(staging / name)
        except BundleError as error:
            raise BundleError(f"{agoge_run_dir / AGOGE_INPUTS[name]}: {error}") from error


def copy_agoge_inputs(agoge_run_dir: Path, bundle_dir: Path) -> None:
    # Validate the entire snapshot before linking any immutable input. Agoge
    # may reset its source files while the copy is in progress.
    with tempfile.TemporaryDirectory(dir=bundle_dir) as temp:
        staging = Path(temp)
        (staging / MARKERS).parent.mkdir()
        stage_agoge_inputs(agoge_run_dir, bundle_dir, staging)
        validate_staged_inputs(staging, agoge_run_dir, bundle_dir)
        (bundle_dir / MARKERS).parent.mkdir(exist_ok=True)
        for name in AGOGE_INPUTS:
            staged = staging / name
            if staged.is_file():
                install_input(staged, bundle_dir / name)


def install_input(staged: Path, target: Path) -> None:
    try:
        os.link(staged, target)
    except FileExistsError:
        if sha256_file(target) != sha256_file(staged):
            raise BundleError(f"{target}: another assembly recorded different bytes")


def bkl_checkout() -> dict[str, Any]:
    """This repository at assembly time. The sampler does not record a commit."""
    try:
        commit = capture_git("rev-parse", "HEAD", cwd=_TOOLS_DIR, stderr=STDERR_DEVNULL).decode().strip()
        status = capture_git("status", "--porcelain", cwd=_TOOLS_DIR, stderr=STDERR_DEVNULL)
    except (CalledProcessError, OSError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def workload(inputs: Inputs) -> dict[str, Any]:
    run = inputs.summary["run"]
    return {"model_id": run["model_id"], "model_revision": run["model_revision"], "dataset": run["dataset"]}


def sampler_reading(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        return value
    return None


def sampler_block(overhead: dict[str, Any]) -> dict[str, Any]:
    block: dict[str, Any] = {}
    for key in SAMPLER_FIELDS:
        value = overhead.get(key)
        if key not in SAMPLER_TIMING_FIELDS:
            block[key] = sampler_reading(value)
        elif isinstance(value, dict):
            block[key] = {stat: sampler_reading(value.get(stat)) for stat in ("median", "max")}
        else:
            block[key] = None
    return block


def build_record(inputs: Inputs, digests: dict[str, str], summary_text: str, checkout: dict[str, Any]) -> dict[str, Any]:
    gates = run_gates(inputs)
    return {
        "schema_version": SCHEMA,
        "record_kind": "bkl_f0_bundle",
        "agoge_run_id": inputs.run_id,
        "qualified": all(gate["passed"] for gate in gates),
        "gates": gates,
        "workload": workload(inputs),
        "agoge_git": (inputs.manifest or {}).get("git"),
        "bkl_git_at_assembly": checkout,
        "sampler": sampler_block(inputs.overhead),
        "profiler_overhead": (inputs.window or {}).get("overhead"),
        "field_status_counts": inputs.summary["field_status_counts"],
        "inputs": digests,
        "summary_sha256": "sha256:" + hashlib.sha256(summary_text.encode()).hexdigest(),
    }


def print_gates(gates: list[dict[str, Any]]) -> None:
    for gate in gates:
        print(f"{'ok  ' if gate['passed'] else 'FAIL'} {gate['name']}: {gate['detail']}")


def publish_text(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        staged.write_bytes(text.encode("utf-8"))
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def assemble(sampler_dir: Path, agoge_run_dir: Path) -> int:
    previous = load_optional_object(sampler_dir / "bundle.json")
    if previous is not None:
        current = input_digests(sampler_dir)
        for name, digest in previous["inputs"].items():
            if current.get(name) != digest:
                raise BundleError(f"{name} changed; recorded inputs are immutable")
    for name in SAMPLER_INPUTS:
        if name.endswith(".json"):
            load_object(sampler_dir / name)
    copy_agoge_inputs(agoge_run_dir, sampler_dir)
    digests = input_digests(sampler_dir)
    inputs = load_inputs(sampler_dir)
    summary_text = canonical_json(inputs.summary)
    record = build_record(inputs, digests, summary_text, bkl_checkout())
    record_text = canonical_json(record)
    if input_digests(sampler_dir) != digests:
        raise BundleError("inputs changed during assembly; stop sampling before assembling")
    publish_text(sampler_dir / "efficiency.json", summary_text)
    publish_text(sampler_dir / "efficiency.md", write_report(None, inputs.summary))
    publish_text(sampler_dir / "bundle.json", record_text)
    print_gates(record["gates"])
    print(f"{sampler_dir / 'bundle.json'}: qualified={record['qualified']}")
    return 0 if record["qualified"] else 1


def verify(bundle_dir: Path) -> int:
    record = load_object(bundle_dir / "bundle.json")
    current = input_digests(bundle_dir)
    if current != record["inputs"]:
        changed = sorted(set(current.items()) ^ set(record["inputs"].items()))
        raise BundleError(f"recorded inputs changed: {sorted({name for name, _digest in changed})}")
    inputs = load_inputs(bundle_dir)
    summary_text = canonical_json(inputs.summary)
    expected = build_record(inputs, current, summary_text, record["bkl_git_at_assembly"])
    if canonical_json(expected) != canonical_json(record):
        raise BundleError("bundle record does not reproduce from the recorded inputs")
    for name, content in (("efficiency.json", summary_text), ("efficiency.md", write_report(None, inputs.summary))):
        if (bundle_dir / name).read_bytes() != content.encode("utf-8"):
            raise BundleError(f"{name} does not reproduce from the recorded inputs")
    print_gates(expected["gates"])
    print(f"{bundle_dir / 'bundle.json'}: reproduced; qualified={expected['qualified']}")
    return 0 if expected["qualified"] else 1


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("assemble")
    build.add_argument("--sampler-dir", type=Path, required=True)
    build.add_argument("--agoge-run-dir", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("--bundle-dir", type=Path, required=True)
    return parser.parse_args(argv[1:])


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        if args.command == "assemble":
            return assemble(args.sampler_dir, args.agoge_run_dir)
        return verify(args.bundle_dir)
    except (
        BundleError,
        ClockError,
        SummaryError,
        f0corr.SchemaError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        print(f"f0_bundle: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
