#!/usr/bin/env python3
"""Fixture and formula checks for F0 efficiency summaries (CPU, no GPU).

See docs/f0-efficiency-metrics.md. Used by .github/workflows/ci-cpu.yml.

Usage:
    python3 tools/check_f0_efficiency.py
"""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import check_f0_correlation as f0corr
import summarize_f0_efficiency as f0eff
from f0_efficiency_numbers import field_block

ROOT = Path(__file__).resolve().parents[1]
MARKERS = ROOT / "fixtures/f0-correlation/agoge-markers.jsonl"
SAMPLES = ROOT / "fixtures/f0-correlation/bkl-gpu-samples.jsonl"
PROFILE = ROOT / "fixtures/f0-efficiency/profile-windows.jsonl"
TRAIN_FIT = ROOT / "fixtures/f0-efficiency/train-fit-reference.json"
EXAMPLE = ROOT / "fixtures/f0-efficiency/minicpm5-summary.json"


class CheckError(Exception):
    """A formula or fixture assertion failed."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise CheckError(message)


def close(actual: float | None, expected: float, message: str) -> None:
    require(actual is not None, f"{message}: got None, expected {expected}")
    require(math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-9), f"{message}: {actual} != {expected}")


def load_minicpm5() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    markers = f0corr.load_jsonl(MARKERS)
    samples = f0corr.load_jsonl(SAMPLES)
    for rec in markers:
        f0corr.check_marker(rec)
    for rec in samples:
        f0corr.check_sample(rec)
    return markers, samples


def summarize_minicpm5() -> dict[str, Any]:
    return f0eff.summarize_paths(
        MARKERS,
        SAMPLES,
        profile_windows_path=PROFILE,
        train_fit_ref_path=TRAIN_FIT,
    )


def clone(record: dict[str, Any], **updates: Any) -> dict[str, Any]:
    out = copy.deepcopy(record)
    out.update(updates)
    return out


def set_measurement(record: dict[str, Any], field: str, value: float | None, unit: str, status: str) -> None:
    record[field] = {"value": value, "unit": unit, "status": status}


def check_minicpm5_machine_readable() -> None:
    summary = summarize_minicpm5()
    require(summary["schema_version"] == f0eff.SCHEMA_OUT, "unexpected summary schema")
    require(summary["run"]["agoge_run_id"] == "run_minicpm5_fixture_001", "unexpected run id")
    require(summary["run"]["formulas_are_model_agnostic"] is True, "formulas must be model-agnostic")
    require(EXAMPLE.is_file(), f"missing example JSON {EXAMPLE}")
    example = json.loads(EXAMPLE.read_text())
    require(example == summary, "example summary drifted; regenerate fixtures/f0-efficiency/minicpm5-summary.json")


def ok_field_values(samples: list[dict[str, Any]], field: str) -> list[float]:
    return [value for value in (f0eff.ok_value(sample[field]) for sample in samples) if value is not None]


def check_peak_vram_matches_samples() -> None:
    markers, samples = load_minicpm5()
    summary = f0eff.summarize_run(markers, samples, max_gap_factor=3.0, profile_rows=[], train_fit_ref=None)
    close(summary["vram"]["peak_used_mib"], max(ok_field_values(samples, "vram_used")), "peak VRAM")
    close(summary["vram"]["min_free_mib"], min(ok_field_values(samples, "vram_free")), "min free")
    close(summary["vram"]["min_headroom_mib"], min(ok_field_values(samples, "headroom")), "min headroom")
    require(summary["vram"]["peak_used_mib"] == 9800, "fixture peak used is 9800 MiB")
    require(summary["vram"]["min_headroom_mib"] == 6503, "fixture min headroom is 6503 MiB")


def check_tokens_from_agoge_not_gpu() -> None:
    markers, samples = load_minicpm5()
    baseline = f0eff.summarize_run(markers, samples, max_gap_factor=3.0, profile_rows=[], train_fit_ref=None)
    close(baseline["throughput"]["tokens_per_s"], 64.0, "tokens/s from 128 tokens / 2.0 s")
    close(baseline["throughput"]["examples_per_s"], 0.5, "examples/s from 1 example / 2.0 s")
    close(baseline["step_time"]["mean"], 2.0, "one Agoge step interval")
    require(baseline["throughput"]["source"] == "agoge_counters_and_monotonic_ns", "wrong throughput source")
    require(baseline["throughput"]["not_inferred_from_gpu_load"] is True, "must not use GPU load")
    hot = [clone(sample) for sample in samples]
    for sample in hot:
        set_measurement(sample, "utilization_gpu", 100.0, "%", "ok")
    hot_summary = f0eff.summarize_run(markers, hot, max_gap_factor=3.0, profile_rows=[], train_fit_ref=None)
    close(hot_summary["throughput"]["tokens_per_s"], baseline["throughput"]["tokens_per_s"], "util must not change tokens/s")
    close(hot_summary["step_time"]["mean"], baseline["step_time"]["mean"], "util must not change step-time")


def check_energy_skips_long_gap() -> None:
    summary = summarize_minicpm5()
    energy = summary["energy"]
    require(energy["label"] == "approximate", "energy must be labeled approximate")
    require(energy["method"] == "trapezoidal_board_power", "unexpected integration method")
    require(energy["pairs_integrated"] == 0, "MiniCPM5 fixture pair is a long gap")
    require(energy["pairs_skipped_long_gap"] == 1, "expected one long-gap skip")
    require(energy["approximate_joules"] is None, "missing energy must not become 0 J")
    require(energy["approximate_joules_per_step"] is None, "J/step requires an integral")
    report = f0eff.write_report(None, summary)
    for unit in ("step", "token"):
        require(f"| approximate J/{unit} | n/a (`energy_window_mismatch`) |" in report,
                f"explain missing J/{unit} for sparse power without a reset")
    require("APPROXIMATE" in energy["note"], "caveat missing")
    require(summary["coverage"]["coverage_ratio"] is not None, "coverage_ratio required")
    close(summary["coverage"]["coverage_ratio"], 0.5, "2 observed / 4 expected")


def check_energy_trapezoid_regular() -> None:
    markers, samples = load_minicpm5()
    template = samples[0]
    grid = []
    powers = (100.0, 200.0, 100.0)
    for index, power in enumerate(powers):
        sample = clone(template, monotonic_ns=1_500_000_000 + index * 500_000_000)
        set_measurement(sample, "power", power, "W", "ok")
        sample["cadence_ms"] = 500
        grid.append(sample)
    energy = f0eff.integrate_board_power(grid, 3.0)
    close(energy["approximate_joules"], 150.0, "0.5*(100+200)*0.5 + 0.5*(200+100)*0.5")
    require(energy["pairs_integrated"] == 2, "both 500 ms pairs should integrate")
    require(energy["pairs_skipped_long_gap"] == 0, "no long gaps on the 500 ms grid")


def check_missing_power_is_not_zero() -> None:
    _markers, samples = load_minicpm5()
    template = samples[0]
    prev = clone(template, monotonic_ns=1_000_000_000)
    cur = clone(template, monotonic_ns=1_500_000_000)
    set_measurement(prev, "power", 100.0, "W", "ok")
    set_measurement(cur, "power", None, "W", "unavailable")
    energy = f0eff.integrate_board_power([prev, cur], 3.0)
    require(energy["pairs_skipped_missing_power"] == 1, "unavailable power pair must skip")
    require(energy["approximate_joules"] is None, "unavailable power must not integrate as 0 W")


def check_missing_counts() -> None:
    summary = summarize_minicpm5()
    temp_counts = summary["field_status_counts"]["temperature_gpu"]
    mem_counts = summary["field_status_counts"]["temperature_memory"]
    require(temp_counts["ok"] == 1, "one ok GPU temp")
    require(temp_counts["unavailable"] == 1, "one unavailable GPU temp")
    require(mem_counts["unsupported"] == 2, "memory temp unsupported on both samples")
    require(summary["temperature_gpu"]["missing_count"] == 1, "temp missing_count")
    require(summary["coverage"]["unjoined_count"] == 0, "fixture samples join")
    require("missing_sample_policy" in summary["coverage"], "policy must be recorded")


def check_granite_same_formulas() -> None:
    markers, samples = load_minicpm5()
    granite = [clone(marker, model_id="ibm-granite/granite-4.1") for marker in markers]
    for marker in granite:
        f0corr.check_marker(marker)
    mini = f0eff.summarize_run(markers, samples, max_gap_factor=3.0, profile_rows=[], train_fit_ref=None)
    other = f0eff.summarize_run(granite, samples, max_gap_factor=3.0, profile_rows=[], train_fit_ref=None)
    require(other["run"]["model_id"] == "ibm-granite/granite-4.1", "model_id should pass through")
    close(other["throughput"]["tokens_per_s"], mini["throughput"]["tokens_per_s"], "same counters")
    close(other["vram"]["peak_used_mib"], mini["vram"]["peak_used_mib"], "same VRAM extrema")
    close(other["step_time"]["mean"], mini["step_time"]["mean"], "same step times")
    source = Path(f0eff.__file__).read_text()
    require("minicpm" not in source.lower(), "summarizer must not special-case MiniCPM")
    require("granite" not in source.lower(), "summarizer must not special-case Granite")


def check_train_fit_not_overwritten() -> None:
    summary = summarize_minicpm5()
    fit = summary["train_fit_comparison"]
    require(fit["derived_is_evidence_only"] is True, "derived must not become SoT")
    require(fit["comparable_peak"] is False, "trainer allocated vs sampler used")
    require(fit["peak_vram"]["reason"] == "different_measurement_basis", "must flag basis mismatch")
    require(fit["peak_vram"]["agreement"] is None, "do not claim agreement across bases")
    require("#44" in fit["source_of_truth"], "must cite train-fit issue")
    same_basis = {
        "peak_allocated_mib": 9800,
        "peak_basis": "bkl_gpu_sample.vram_used",
        "min_free_mib": 6503,
        "min_free_basis": "bkl_gpu_sample.vram_free",
    }
    markers, samples = load_minicpm5()
    agreed = f0eff.summarize_run(
        markers, samples, max_gap_factor=3.0, profile_rows=[], train_fit_ref=same_basis
    )
    require(agreed["train_fit_comparison"]["comparable_peak"] is True, "same basis is comparable")
    require(agreed["train_fit_comparison"]["peak_vram"]["agreement"] is True, "9800 vs 9800")
    require(agreed["train_fit_comparison"]["min_headroom"]["agreement"] is True, "6503 vs 6503")


def check_phase_and_profile() -> None:
    markers, samples = load_minicpm5()
    eval_marker = clone(markers[-1], phase="eval", global_step=2, monotonic_ns=4_000_000_000)
    eval_marker["timestamp_utc"] = "2026-09-14T18:00:04Z"
    eval_sample = clone(samples[-1], monotonic_ns=4_250_000_000)
    eval_sample["timestamp_utc"] = "2026-09-14T18:00:04.250Z"
    eval_sample["profile_window_ref"] = None
    set_measurement(eval_sample, "utilization_gpu", 11.0, "%", "ok")
    bundle_markers = markers + [eval_marker]
    bundle_samples = samples + [eval_sample]
    for rec in bundle_markers:
        f0corr.check_marker(rec)
    for rec in bundle_samples:
        f0corr.check_sample(rec)
    profile_rows = f0corr.load_jsonl(PROFILE)
    summary = f0eff.summarize_run(
        bundle_markers, bundle_samples, max_gap_factor=3.0, profile_rows=profile_rows, train_fit_ref=None
    )
    require(set(summary["by_phase"]) == {"train", "eval"}, f"phases {summary['by_phase'].keys()}")
    close(summary["by_phase"]["eval"]["utilization_gpu"]["avg"], 11.0, "eval util")
    refs = [window["profile_window_ref"] for window in summary["profile_windows"]]
    require("fwd-window-fixture-1" in refs, "profile ref from samples")
    window = next(item for item in summary["profile_windows"] if item["profile_window_ref"] == "fwd-window-fixture-1")
    require(window["compact_summary"]["kernel_count"] == 4, "compact #54 summary should join")


def check_vram_free_compares_min_free() -> None:
    markers, samples = load_minicpm5()
    mixed = [clone(sample) for sample in samples]
    set_measurement(mixed[0], "headroom", 9000.0, "MiB", "ok")
    set_measurement(mixed[0], "vram_free", 1000.0, "MiB", "ok")
    set_measurement(mixed[1], "headroom", 9000.0, "MiB", "ok")
    set_measurement(mixed[1], "vram_free", 1000.0, "MiB", "ok")
    reference = {
        "peak_allocated_mib": 9800,
        "peak_basis": "bkl_gpu_sample.vram_used",
        "min_free_mib": 1000,
        "min_free_basis": "bkl_gpu_sample.vram_free",
    }
    summary = f0eff.summarize_run(
        markers, mixed, max_gap_factor=3.0, profile_rows=[], train_fit_ref=reference
    )
    require(summary["train_fit_comparison"]["comparable_headroom"] is True, "vram_free basis is comparable")
    require(summary["train_fit_comparison"]["min_headroom"]["agreement"] is True, "compare min free, not headroom")
    close(summary["vram"]["min_free_mib"], 1000.0, "min free stays 1000")


def check_foreign_gpu_excluded() -> None:
    markers, samples = load_minicpm5()
    foreign = clone(samples[-1])
    foreign["gpu"] = {
        "pci_bus_id": "0000:02:00.0",
        "uuid": "GPU-fixture-other",
        "name": "NVIDIA GeForce RTX 5080",
        "compute_capability": "12.0",
    }
    set_measurement(foreign, "vram_used", 16000.0, "MiB", "ok")
    set_measurement(foreign, "vram_free", 100.0, "MiB", "ok")
    set_measurement(foreign, "headroom", 100.0, "MiB", "ok")
    f0corr.check_sample(foreign)
    summary = f0eff.summarize_run(
        markers, samples + [foreign], max_gap_factor=3.0, profile_rows=[], train_fit_ref=None
    )
    close(summary["vram"]["peak_used_mib"], 9800.0, "foreign GPU must not raise peak")
    require(summary["vram"]["meets_host_floor"] is True, "foreign 100 MiB must not flip the floor")
    require(summary.get("excluded_foreign_sample_count") == 1, "record the dropped other-device sample")


def check_partial_headroom_cannot_hide_floor() -> None:
    markers, samples = load_minicpm5()
    mixed = [clone(sample) for sample in samples]
    set_measurement(mixed[0], "headroom", 5000.0, "MiB", "ok")
    set_measurement(mixed[0], "vram_free", 5000.0, "MiB", "ok")
    set_measurement(mixed[1], "headroom", None, "MiB", "unavailable")
    set_measurement(mixed[1], "vram_free", 1000.0, "MiB", "ok")
    summary = f0eff.summarize_run(
        markers, mixed, max_gap_factor=3.0, profile_rows=[], train_fit_ref=None
    )
    require(summary["vram"]["meets_host_floor"] is False, "1000 MiB free must fail the 2048 floor")
    close(summary["vram"]["effective_min_headroom_mib"], 1000.0, "coalesce per-sample free when headroom is missing")


def check_energy_rates_require_aligned_window() -> None:
    markers, samples = load_minicpm5()
    template = samples[0]
    grid = []
    for index, power in enumerate((100.0, 100.0)):
        sample = clone(template, monotonic_ns=1_000_000_000 + index * 500_000_000)
        set_measurement(sample, "power", power, "W", "ok")
        sample["cadence_ms"] = 500
        grid.append(sample)
    energy = f0eff.integrate_board_power(grid, 3.0)
    close(energy["approximate_joules"], 50.0, "0.5*(100+100)*0.5")
    throughput = f0eff.throughput_from_markers(markers)
    rated = f0eff.energy_rates(dict(energy), throughput, 1, markers=markers, samples=grid)
    require(rated["approximate_joules_per_token"] is None, "0.5 s integral must not divide by the 2.0 s token delta")
    require(rated.get("rates_omitted_reason") == "energy_window_mismatch", "record why rates are omitted")


def check_long_gap_recorded_when_power_missing() -> None:
    _markers, samples = load_minicpm5()
    template = samples[0]
    prev = clone(template, monotonic_ns=1_000_000_000)
    cur = clone(template, monotonic_ns=2_000_000_000)
    set_measurement(prev, "power", 100.0, "W", "ok")
    set_measurement(cur, "power", None, "W", "unavailable")
    prev["cadence_ms"] = 100
    cur["cadence_ms"] = 100
    energy = f0eff.integrate_board_power([prev, cur], 3.0)
    require(energy["pairs_skipped_missing_power"] == 1, "unavailable power still skips")
    require(energy["pairs_skipped_long_gap"] == 1, "1 s gap at 100 ms cadence is also a long gap")
    require(len(energy["long_gaps"]) == 1, "coverage must see the cadence gap")


def check_fractional_cadence_median() -> None:
    _markers, samples = load_minicpm5()
    first = clone(samples[0], monotonic_ns=0)
    second = clone(samples[1], monotonic_ns=6_000_000)
    first["cadence_ms"] = 1
    second["cadence_ms"] = 2
    expected = f0eff.expected_sample_count([first, second])
    require(expected == 5, f"median 1.5 ms over 6 ms expects 5 samples, got {expected}")


def check_max_gap_factor_rejects_inf() -> None:
    argv = [
        "summarize_f0_efficiency.py",
        "--markers",
        str(MARKERS),
        "--samples",
        str(SAMPLES),
        "--max-gap-factor",
        "inf",
    ]
    require(f0eff.main(argv) == 1, "non-finite max-gap-factor must be a handled CLI error")


def check_global_step_jump_denominator() -> None:
    markers, samples = load_minicpm5()
    jumped = clone(markers[1], global_step=10, monotonic_ns=3_000_000_000)
    bundle = [markers[0], jumped]
    close(f0eff.step_durations_s(bundle)[0], 0.2, "2.0 s over 10 steps is 0.2 s/step")
    require(f0eff.global_step_delta_sum(bundle) == 10, "energy denominator sums step deltas")


def check_training_event_boundaries() -> None:
    base = load_minicpm5()[0][0]
    rows = [
        clone(base, event=event, global_step=step, tokens_accepted=tokens, monotonic_ns=ms * 1_000_000)
        for event, step, tokens, ms in (
            ("train_start", 0, None, 0),
            ("step_begin", 1, None, 1),
            ("step_end", 1, 40, 1000),
            ("step_begin", 2, None, 1001),
            ("step_end", 2, 80, 2000),
            ("train_end", 2, None, 2300),
        )
    ]
    require(f0eff.step_durations_s(rows) == [1.0, 1.0], "use completed optimizer steps")
    close(f0eff.throughput_from_markers(rows)["tokens_per_s"], 40.0, "counter-bearing window")
    close(f0eff.throughput_from_markers(rows)["token_elapsed_s"], 1.0, "token measurement span")
    close(f0eff.step_durations_s(rows[1:])[0], 0.999, "mid-capture first completed step")
    sample = load_minicpm5()[1][0]
    grid = [clone(sample, monotonic_ns=ms * 1_000_000, cadence_ms=500)
            for ms in (0, 500, 1000, 1500, 2000, 2500)]
    for reading in grid:
        set_measurement(reading, "power", 100.0, "W", "ok")
    for markers in (rows, [dict(row, event=None) for row in (rows[0], rows[2], rows[4], rows[5])]):
        rated = f0eff.energy_rates(f0eff.integrate_board_power(grid, 3.0),
                                   f0eff.throughput_from_markers(markers), 2, markers=markers, samples=grid)
        close(rated["approximate_joules_per_step"], 100.0, "exclude teardown energy")
        close(rated["approximate_joules_per_token"], 2.5, "use token counter interval")


def counter_reset_streams() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    markers, samples = load_minicpm5()
    reset = (0, 100, 20, 150)
    tokens = (0, 50, 100, 150)
    examples = (0, 1, 1, 3)
    rows, grid = [], []
    for run_id, token_counts, example_counts in (
        ("token-reset", reset, examples),
        ("example-reset", tokens, reset),
        ("monotone", tokens, examples),
    ):
        for step, (token_count, example_count) in enumerate(zip(token_counts, example_counts, strict=True)):
            stamp = step * 1_000_000_000
            rows.append(clone(markers[0], agoge_run_id=run_id, monotonic_ns=stamp, global_step=step,
                              event="step_end" if step else "train_start",
                              tokens_accepted=token_count, examples_accepted=example_count))
            sample = clone(samples[0], agoge_run_id=run_id, monotonic_ns=stamp, cadence_ms=1000)
            set_measurement(sample, "power", 100.0, "W", "ok")
            grid.append(sample)
        # Between the second and third reports, one counter is null and the other absent.
        lifecycle = clone(markers[0], agoge_run_id=run_id, event="step_begin", global_step=2,
                          monotonic_ns=1_500_000_000, tokens_accepted=None)
        del lifecycle["examples_accepted"]
        rows.append(lifecycle)
    return rows, grid


def check_counter_resets() -> None:
    rows, grid = counter_reset_streams()
    with tempfile.TemporaryDirectory() as tmp:
        marker_path, sample_path = Path(tmp) / "markers.jsonl", Path(tmp) / "samples.jsonl"
        marker_path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)), encoding="utf-8")
        sample_path.write_text("".join(json.dumps(row) + "\n" for row in grid), encoding="utf-8")
        baseline = f0eff.summarize_paths(marker_path, sample_path, run_id="monotone")
        token_reset = f0eff.summarize_paths(marker_path, sample_path, run_id="token-reset")
        example_reset = f0eff.summarize_paths(marker_path, sample_path, run_id="example-reset")
        # A single power reading cannot cover the three-second counter window.
        sample_path.write_text(json.dumps(grid[0]) + "\n", encoding="utf-8")
        combined = f0eff.summarize_paths(marker_path, sample_path, run_id="token-reset")

    close(baseline["throughput"]["tokens_per_s"], 50.0, "monotone tokens in a separate run")
    close(baseline["throughput"]["examples_per_s"], 1.0, "equal readings are allowed")
    close(baseline["energy"]["approximate_joules_per_token"], 2.0, "300 J / 150 tokens")
    for summary, counter, affected, independent in (
        (token_reset, "tokens_accepted", "tokens_per_s", "examples_per_s"),
        (example_reset, "examples_accepted", "examples_per_s", "tokens_per_s"),
    ):
        throughput = summary["throughput"]
        require(throughput[f"{counter}_delta"] is None, f"{counter}: reset invalidates the delta")
        require(throughput[affected] is None, f"{affected}: reset invalidates the rate")
        require(throughput[f"{affected}_omitted_reason"] == f"{counter}_reset", f"explain missing {affected}")
        close(throughput[independent], baseline["throughput"][independent], f"preserve {independent}")
        close(summary["energy"]["approximate_joules"], 300.0, "whole-run energy survives")
        close(summary["energy"]["approximate_joules_per_step"], 100.0, "step energy survives")
    energy = token_reset["energy"]
    require(energy["approximate_joules_per_token"] is None, "reset tokens cannot divide energy")
    require(energy["token_count_for_energy"] is None, "discard the reset denominator")
    require(energy["token_energy_window"] == baseline["energy"]["token_energy_window"], "retain measured energy")
    require(energy["rates_omitted_reason"] == "tokens_accepted_reset", "explain missing J/token")
    require("joules_per_token_omitted_reason" not in energy, "a reset alone needs only the existing reason")
    require(example_reset["energy"] == baseline["energy"], "example reset leaves all energy metrics intact")
    require(combined["throughput"] == token_reset["throughput"], "sparse power must not alter throughput")
    sparse = combined["energy"]
    require(sparse["approximate_joules_per_step"] is None, "sparse power cannot yield J/step")
    require(sparse["approximate_joules_per_token"] is None, "reset and sparse power cannot yield J/token")
    require(sparse["rates_omitted_reason"] == "energy_window_mismatch", "preserve the energy window failure")
    require(sparse.get("joules_per_token_omitted_reason") == "tokens_accepted_reset", "also explain the token reset")

    check_counter_reset_reports(baseline, token_reset, example_reset, combined)


def check_counter_reset_reports(
    baseline: dict[str, Any], token_reset: dict[str, Any], example_reset: dict[str, Any], combined: dict[str, Any]
) -> None:
    require("| approximate J/step | n/a (`energy_window_mismatch`) |" in f0eff.write_report(None, combined),
            "explain the missing step energy alongside the token reset")
    require("| approximate J/step | 100.0 J/step |" in f0eff.write_report(None, token_reset),
            "a token reset alone preserves step energy")
    for summary in (token_reset, combined):
        report = f0eff.write_report(None, summary)
        require("| tokens/s | n/a (`tokens_accepted_reset`) |" in report, "explain reset tokens/s in Markdown")
        require("| approximate J/token | n/a (`tokens_accepted_reset`) |" in report, "explain reset J/token")
        require("| examples/s | 1.0 example/s |" in report, "keep the independent example rate")
    report = f0eff.write_report(None, example_reset)
    require("| examples/s | n/a (`examples_accepted_reset`) |" in report, "explain reset examples/s in Markdown")
    require("| tokens/s | 50.0 token/s |" in report, "keep the independent token rate")
    require("| approximate J/token | 2.0 J/token |" in report, "keep the independent token energy")
    require("_reset" not in f0eff.write_report(None, baseline), "ordinary rates need no reset annotation")


def run_counter_cli(run_id: str, missing: str) -> tuple[dict[str, Any], str]:
    """Keep only the initial reading of the counter that does not reset."""
    rows, grid = counter_reset_streams()
    markers = [row for row in rows if row["agoge_run_id"] == run_id]
    for row in markers:
        if row["monotonic_ns"] > 0:
            row.pop(f"{missing}_accepted", None)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        marker_path, sample_path = root / "markers.jsonl", root / "samples.jsonl"
        marker_path.write_text("".join(json.dumps(row) + "\n" for row in markers), encoding="utf-8")
        sample_path.write_text("".join(json.dumps(row) + "\n" for row in grid), encoding="utf-8")
        out, report = root / "efficiency.json", root / "efficiency.md"
        argv = ["summarize_f0_efficiency.py", "--markers", str(marker_path), "--samples", str(sample_path),
                "--run-id", run_id, "--out", str(out), "--report", str(report)]
        with redirect_stdout(StringIO()):
            require(f0eff.main(argv) == 0, f"CLI failed for {run_id}")
        summary = json.loads(out.read_text())
        markdown = report.read_text()
    return summary, markdown


def check_counter_cli_reports() -> None:
    """Contrast a reset and an insufficient counter in the same pair of output files."""
    for run_id, reset, missing in (("token-reset", "tokens", "examples"), ("example-reset", "examples", "tokens")):
        summary, markdown = run_counter_cli(run_id, missing)
        thr = summary["throughput"]
        reason = thr[f"{reset}_per_s_omitted_reason"]
        require(reason == f"{reset}_accepted_reset", "identify the reset counter")
        require(thr.get(f"{missing}_per_s_omitted_reason") is None, "one reading is not a reset")
        require(thr[f"{reset}_per_s"] is None and thr[f"{missing}_per_s"] is None, "both rates unavailable")
        require(f"| {reset}/s | n/a (`{reason}`) |" in markdown, "render the JSON reset reason")
        require(f"| {missing}/s | n/a |" in markdown, "leave insufficient readings unannotated")
        token_value = f"n/a (`{reason}`)" if reset == "tokens" else "n/a"
        require(thr["tokens_accepted_delta"] is None, "no usable token delta")
        require(summary["energy"]["approximate_joules_per_token"] is None, "no token denominator")
        for label in ("tokens delta", "approximate J/token"):
            require(f"| {label} | {token_value} |" in markdown, f"{run_id}: wrong omission for {label}")


def check_token_window_reset() -> None:
    rows, grid = counter_reset_streams()
    markers = [row for row in rows if row["agoge_run_id"] == "token-reset"]
    samples = [row for row in grid if row["agoge_run_id"] == "token-reset"]
    # Power covers the final step at 3 s, but the last counter arrives at 5 s.
    markers.append(clone(markers[0], event="train_end", global_step=3, monotonic_ns=5_000_000_000,
                         tokens_accepted=200, examples_accepted=None))
    summary = f0eff.summarize_run(markers, samples, max_gap_factor=3.0, profile_rows=[], train_fit_ref=None)
    report = f0eff.write_report(None, summary)
    require("| approximate J/step | 100.0 J/step |" in report, "step energy still has full coverage")
    require("energy_window_mismatch" in report, "explain the short token energy window")
    require("| approximate J/token | n/a (`tokens_accepted_reset`) |" in report, "retain the reset reason")


def check_agoge_profile_identity_and_bounds() -> None:
    from f0_efficiency_compare import load_profile_rows, profile_window_summaries

    _, samples = load_minicpm5()
    first, last = samples
    ref = "fixture:train:2-2"
    window = dict(first, record_kind="agoge_profile_window", profile_window_id=ref,
                  end_step=4, actual_end_step=3, complete=False,
                  kernel_duration={"status": "ok", "count": 2, "sum": 8000.0},
                  monotonic_ns_start=first["monotonic_ns"], monotonic_ns_end=first["monotonic_ns"])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profile-window.json"
        path.write_text(json.dumps(window, indent=2), encoding="utf-8")
        rows = load_profile_rows(path)
    grid = [
        clone(first, profile_window_ref=None),
        clone(last, profile_window_ref=ref),
        clone(first, profile_window_ref=ref, host={"hostname": "other"}),
        clone(first, profile_window_ref=None, gpu={"uuid": "GPU-other"}),
    ]
    result, = profile_window_summaries(grid, [], rows, first["agoge_run_id"])
    compact = result["compact_summary"]
    require(compact["actual_end_step"] == 3 and compact["end_step"] == 4, "preserve partial capture")
    require(compact["cuda_event_count"] == 2 and compact["cuda_event_time_ms"] == 8.0, "CUDA event totals")
    require(result["sample_count"] == 1, "Agoge samples must match identity and interval, including explicit refs")


def check_duplicate_profile_window_refs() -> None:
    from f0_efficiency_compare import profile_window_summaries

    _, samples = load_minicpm5()
    first = {"agoge_run_id": "run-A", "profile_window_ref": "slot1", "runtime_ms": 1}
    second = dict(first, runtime_ms=2)
    foreign = dict(first, agoge_run_id="run-B", runtime_ms=3)

    for row in (first, foreign):
        run_id = row["agoge_run_id"]
        sample = clone(samples[0], agoge_run_id=run_id, profile_window_ref="slot1")
        unique = profile_window_summaries([sample], [], [row], run_id)
        window, = unique
        require(window["sample_count"] == 1, f"{run_id}: the unique window should join")
        require(window["compact_summary"]["runtime_ms"] == row["runtime_ms"], f"{run_id}: wrong runtime")
        mixed = profile_window_summaries([sample], [], [foreign, first], run_id)
        require(mixed == unique, f"{run_id}: the same reference on another run must leave the summary unchanged")

    for name, left, right in (
        ("forward", first, second),
        ("reversed", second, first),
        ("identical", first, dict(first)),
    ):
        try:
            profile_window_summaries([], [], [foreign, left, right], "run-A")
        except f0eff.SummaryError as error:
            require(
                str(error) == "duplicate profile_window_ref 'slot1' at input rows 2 and 3",
                f"{name}: unexpected diagnostic: {error}",
            )
        else:
            raise CheckError(f"{name}: duplicate profile window should be rejected")


def check_train_fit_rejects_nan() -> None:
    bad = TRAIN_FIT.read_text().replace("2549", "NaN", 1)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        handle.write(bad)
        path = Path(handle.name)
    try:
        try:
            f0eff.summarize_paths(
                MARKERS,
                SAMPLES,
                profile_windows_path=PROFILE,
                train_fit_ref_path=path,
            )
        except f0eff.SummaryError:
            return
        raise CheckError("train-fit JSON with NaN must be rejected")
    finally:
        path.unlink(missing_ok=True)


def check_compare_extrema_rejects_invalid() -> None:
    from f0_efficiency_compare import compare_extrema

    result = compare_extrema(True, 100.0, 1.0)
    require(result["agreement"] is None, "bool derived must not compare")
    require(result["reason"] == "one_or_both_values_missing", "invalid operands are missing")


def check_cli_minicpm5() -> None:
    argv = [
        "summarize_f0_efficiency.py",
        "--markers",
        str(MARKERS),
        "--samples",
        str(SAMPLES),
        "--profile-windows",
        str(PROFILE),
        "--train-fit-ref",
        str(TRAIN_FIT),
        "--print-json",
    ]
    # Capture via summarize_paths; CLI wiring is covered by parse + summarize_paths.
    summary = f0eff.summarize_paths(
        MARKERS, SAMPLES, profile_windows_path=PROFILE, train_fit_ref_path=TRAIN_FIT
    )
    require(summary["coverage"]["marker_count"] == 2, "CLI path should see both markers")
    args = f0eff.parse_args(argv)
    require(args.print_json is True, "parse --print-json")
    require(args.train_fit_ref == TRAIN_FIT, "parse train-fit ref")


def check_permission_denied_counts_as_invalid() -> None:
    """NVML permission/lost/transient readings stay out of peaks (missing ≠ zero)."""
    for status in ("permission_denied", "device_lost", "transient_failure"):
        sample = {"power": {"value": None, "unit": "W", "status": status}}
        block = field_block([sample], "power", avg_key="avg_w", peak_key="peak_w", min_key=None, unit="W")
        require(block["peak_w"] is None, f"{status} power must not become a peak")
        require(block["avg_w"] is None, f"{status} power must not become an average")
        require(block["ok_count"] == 0, f"{status} is not an ok reading")
        require(block["invalid_count"] == 1, f"{status} counts as invalid")


CASES = (
    ("minicpm5_machine_readable", check_minicpm5_machine_readable),
    ("peak_vram_matches_samples", check_peak_vram_matches_samples),
    ("tokens_from_agoge_not_gpu", check_tokens_from_agoge_not_gpu),
    ("energy_skips_long_gap", check_energy_skips_long_gap),
    ("energy_trapezoid_regular", check_energy_trapezoid_regular),
    ("missing_power_is_not_zero", check_missing_power_is_not_zero),
    ("permission_denied_counts_as_invalid", check_permission_denied_counts_as_invalid),
    ("missing_counts", check_missing_counts),
    ("granite_same_formulas", check_granite_same_formulas),
    ("train_fit_not_overwritten", check_train_fit_not_overwritten),
    ("vram_free_compares_min_free", check_vram_free_compares_min_free),
    ("foreign_gpu_excluded", check_foreign_gpu_excluded),
    ("partial_headroom_cannot_hide_floor", check_partial_headroom_cannot_hide_floor),
    ("energy_rates_require_aligned_window", check_energy_rates_require_aligned_window),
    ("long_gap_recorded_when_power_missing", check_long_gap_recorded_when_power_missing),
    ("fractional_cadence_median", check_fractional_cadence_median),
    ("max_gap_factor_rejects_inf", check_max_gap_factor_rejects_inf),
    ("global_step_jump_denominator", check_global_step_jump_denominator),
    ("training_event_boundaries", check_training_event_boundaries),
    ("counter_resets", check_counter_resets),
    ("counter_cli_reports", check_counter_cli_reports),
    ("token_window_reset", check_token_window_reset),
    ("agoge_profile_identity_and_bounds", check_agoge_profile_identity_and_bounds),
    ("duplicate_profile_window_refs", check_duplicate_profile_window_refs),
    ("train_fit_rejects_nan", check_train_fit_rejects_nan),
    ("compare_extrema_rejects_invalid", check_compare_extrema_rejects_invalid),
    ("phase_and_profile", check_phase_and_profile),
    ("cli_minicpm5", check_cli_minicpm5),
)


def main(argv: list[str]) -> int:
    del argv
    failed = 0
    for name, fn in CASES:
        try:
            fn()
        except (
            CheckError,
            f0corr.SchemaError,
            f0eff.SummaryError,
            OSError,
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
        ) as error:
            print(f"FAIL {name}: {error}", file=sys.stderr)
            failed += 1
            continue
        print(f"ok  {name}")
    if failed:
        print(f"{failed} F0 efficiency checks failed", file=sys.stderr)
        return 1
    print(f"{len(CASES)} F0 efficiency checks ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
