#!/usr/bin/env python3
"""Validate a bkl_green_ctx_bench report.

The benchmark's own `ok` sentinel only means it produced a structurally valid
result; it does not mean the 10% decision gate passed, and it does not prove the
JSON is internally consistent. This checker is the part that does: it recomputes
the background wave counts, latency medians, and improvement from the recorded
inputs and requires the report to agree with itself.

Used by .github/workflows/ci-gpu.yml and by the local equivalents in
docs/CI.md, so a local run verifies exactly what CI verifies.

Usage:
    kernels/tools/check_green_ctx_report.py results/green-ctx-bench.json
"""

from __future__ import annotations

import json
import math
import struct
import sys
from decimal import Decimal
from pathlib import Path
from statistics import median

SCHEMA = "bkl.green_ctx_bench.v1"
COMPUTE_CAPABILITY = "12.0"
SAMPLES_PER_MODE = 7
INVOCATIONS = 3
REPORT_DECIMALS = 6
REPORT_QUANTUM = Decimal(1).scaleb(-REPORT_DECIMALS)
REQUIRED_IMPROVEMENT_PERCENT = 10.0
REQUIRED_HEADROOM_BYTES = 2 * 1024**3  # kRequiredHeadroomBytes in green_ctx_bench.cu
MODES = ("ordinary", "partitioned")

OUTCOMES = {
    "compile_time_api_unavailable",
    "unsupported",
    "not_permitted",
    "no_legal_split",
    "insufficient_vram_headroom",
    "measured",
}


class ReportError(Exception):
    """A report failed validation."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise ReportError(message)


def finite_number(value: object, label: str) -> float:
    message = f"{label} must be a finite number, got {value!r}"
    require(type(value) in (int, float), message)
    try:
        number = float(value)
    except OverflowError as error:
        raise ReportError(message) from error
    require(math.isfinite(number), message)
    return number


def positive_median(value: object, label: str) -> float:
    number = finite_number(value, label)
    require(number > 0, f"{label} must be positive, got {number}")
    return number


def host_byte_count(host: dict, field: str) -> int:
    value = host[field]
    require(
        isinstance(value, int) and not isinstance(value, bool),
        f"host.{field} must be an integer byte count",
    )
    return value


def check_host_headroom(host: dict) -> None:
    required = host_byte_count(host, "required_headroom_bytes")
    require(
        required == REQUIRED_HEADROOM_BYTES,
        f"host.required_headroom_bytes must be {REQUIRED_HEADROOM_BYTES}",
    )
    for field in ("projected_free_after_bytes", "vram_min_observed_bytes"):
        value = host_byte_count(host, field)
        require(value >= required, f"host.{field} is below the required headroom")


def check_background_waves(capability: dict, workload: dict) -> None:
    per_sm = finite_number(
        workload["background_active_blocks_per_sm"], "workload.background_active_blocks_per_sm"
    )
    blocks = finite_number(workload["background_grid_blocks"], "workload.background_grid_blocks")
    for mode, sm_field in (("ordinary", "sm_total"), ("partitioned", "background_sm_count")):
        sm_count = finite_number(capability[sm_field], f"capability.{sm_field}")
        require(per_sm > 0 and sm_count > 0, f"{mode} background capacity must be positive")
        recomputed = blocks / (per_sm * sm_count)
        field = f"{mode}_background_waves"
        reported = finite_number(workload[field], f"workload.{field}")
        require(
            math.isclose(reported, recomputed, rel_tol=0.0, abs_tol=1e-6),
            f"{field} is {reported}, recomputed {recomputed}",
        )


def report_number(value: float) -> float:
    # The JSON writer formats doubles in fixed-point with six decimal places.
    return float(f"{value:.{REPORT_DECIMALS}f}")


def check_cuda_sample(timing: float, label: str) -> None:
    require(timing == report_number(timing), f"{label} has excess precision")
    # The closest binary32 value must lie inside the decimal rounding interval
    # if any binary32 value can serialize to this sample.
    message = f"{label} cannot be serialized by a CUDA float"
    try:
        closest = struct.unpack(">f", struct.pack(">f", timing))[0]
    except OverflowError as error:
        raise ReportError(message) from error
    require(report_number(closest) == timing, message)


def compatible_invocation_medians(sample_median: float) -> tuple[float, ...]:
    # With an odd sample count, one CUDA float is the input to the median.
    # A float exactly halfway between two decimal ticks may print down
    # (ties-to-even) while std::round used for the median rounds up.
    lower = Decimal(f"{sample_median:.{REPORT_DECIMALS}f}")
    halfway = lower + REPORT_QUANTUM / 2
    raw = float(halfway)
    if Decimal.from_float(raw) != halfway or report_number(raw) != sample_median:
        return (sample_median,)
    try:
        packed = struct.pack(">f", raw)
    except OverflowError:
        return (sample_median,)
    if struct.unpack(">f", packed)[0] != raw:
        return (sample_median,)

    # At larger values the binary32 spacing can exceed the decimal tick. If
    # the next smaller float prints differently, there is no lower median.
    bits = struct.unpack(">I", packed)[0]
    previous = struct.unpack(">f", struct.pack(">I", bits - 1))[0]
    upper_median = float(lower + REPORT_QUANTUM)
    if report_number(previous) == sample_median:
        return (sample_median, upper_median)
    return (upper_median,)


def check_invocation_median(invocation: dict, mode: str, label: str) -> float:
    field = f"{mode}_gpu_latency_ms"
    samples = invocation[field]
    require(isinstance(samples, list), f"{label}.{field} must be an array")
    require(
        len(samples) == SAMPLES_PER_MODE,
        f"{label}.{field} has {len(samples)} samples, expected {SAMPLES_PER_MODE}",
    )
    timings = []
    for index, sample in enumerate(samples):
        sample_label = f"{label}.{field}[{index}]"
        timing = finite_number(sample, sample_label)
        # A sub-resolution sample can serialize as zero; only medians must be > 0.
        require(timing >= 0, f"{sample_label} must not be negative, got {timing}")
        check_cuda_sample(timing, sample_label)
        timings.append(timing)

    # statistics.median uses the sorted middle, or averages the middle pair.
    recomputed = median(timings)
    field = f"{mode}_median_ms"
    reported = positive_median(invocation[field], f"{label}.{field}")
    compatible = compatible_invocation_medians(recomputed)
    require(
        reported in compatible,
        f"{label}.{field} is {reported}, recomputed "
        f"{' or '.join(map(str, compatible))} from {mode} GPU samples",
    )
    # Prefer the producer's validated rounded value when the raw tie is ambiguous.
    return reported


def check_improvement(report: dict, ordinary: float, partitioned: float, label: str) -> float:
    reported = finite_number(report["improvement_percent"], f"{label}.improvement_percent")
    recomputed = 100.0 * (ordinary - partitioned) / ordinary
    require(
        math.isfinite(recomputed),
        f"{label}.improvement_percent recomputes to a non-finite value",
    )
    displayed = report_number(recomputed)
    require(
        reported == displayed,
        f"{label}.improvement_percent is {reported}, recomputed {displayed}",
    )
    # Gates use the unformatted improvement, not the displayed six-decimal value.
    return recomputed


def check_invocations(
    invocations: list, required_improvement: float
) -> tuple[dict[str, list[float]], list[bool]]:
    require(isinstance(invocations, list), "invocations must be an array")
    require(
        len(invocations) == INVOCATIONS,
        f"expected {INVOCATIONS} invocations, got {len(invocations)}",
    )
    medians: dict[str, list[float]] = {mode: [] for mode in MODES}
    recomputed_gates = []
    for index, invocation in enumerate(invocations, start=1):
        label = f"invocation {index}"
        require(invocation["correctness"] is True, f"{label} failed correctness")
        for mode in MODES:
            medians[mode].append(check_invocation_median(invocation, mode, label))
        improvement = check_improvement(
            invocation, medians["ordinary"][-1], medians["partitioned"][-1], label
        )
        recomputed_gate = improvement >= required_improvement
        require(
            invocation["gate_pass"] is recomputed_gate,
            f"{label} reports gate_pass={invocation['gate_pass']},"
            f" recomputed {recomputed_gate} from {improvement:.12g}%",
        )
        recomputed_gates.append(recomputed_gate)
    return medians, recomputed_gates


def check_summary(summary: dict, medians: dict[str, list[float]]) -> None:
    recomputed_medians = {}
    for mode, values in medians.items():
        recomputed = median(values)
        recomputed_medians[mode] = recomputed
        field = f"{mode}_median_ms"
        reported = positive_median(summary[field], f"summary.{field}")
        displayed = report_number(recomputed)
        require(
            reported == displayed,
            f"summary.{field} is {reported}, recomputed {displayed} from invocation medians",
        )
    check_improvement(
        summary, recomputed_medians["ordinary"], recomputed_medians["partitioned"], "summary"
    )


def check_measured(data: dict) -> None:
    require(
        data["measurement_skipped_reason"] is None,
        "outcome=measured must not carry a measurement_skipped_reason",
    )

    check_host_headroom(data["host"])

    capability = data["capability"]
    require(
        capability["created_groups"] == 2,
        f"expected 2 Green Context groups, got {capability['created_groups']}",
    )

    check_background_waves(capability, data["workload"])

    decision = data["decision"]
    required_improvement = finite_number(
        decision["required_improvement_percent"], "decision.required_improvement_percent"
    )
    require(
        required_improvement == REQUIRED_IMPROVEMENT_PERCENT,
        f"decision.required_improvement_percent must be {REQUIRED_IMPROVEMENT_PERCENT}",
    )
    medians, recomputed_gates = check_invocations(data["invocations"], required_improvement)
    check_summary(data["summary"], medians)
    passed_all_three = all(recomputed_gates)
    for field in ("passed_all_three", "follow_up_justified"):
        reported = decision[field]
        require(
            reported is passed_all_three,
            f"{field} is {reported}, recomputed {passed_all_three}",
        )


def check_skipped(data: dict) -> None:
    require(
        data["measurement_skipped_reason"],
        f"outcome={data['outcome']} must carry a measurement_skipped_reason",
    )
    require(data["invocations"] == [], "a skipped run must record no invocations")

    summary = data["summary"]
    for field in ("ordinary_median_ms", "partitioned_median_ms", "improvement_percent"):
        require(summary[field] is None, f"a skipped run must leave summary.{field} null")
    require(
        data["decision"]["passed_all_three"] is None,
        "a skipped run must leave decision.passed_all_three null",
    )
    # The producer emits a boolean false for skipped runs, not null.
    require(
        data["decision"]["follow_up_justified"] is False,
        "a skipped run must set decision.follow_up_justified false",
    )


def check_report(data: dict) -> None:
    require(data["schema"] == SCHEMA, f"unexpected schema: {data['schema']}")
    require(
        data["host"]["compute_capability"] == COMPUTE_CAPABILITY,
        f"expected compute capability {COMPUTE_CAPABILITY},"
        f" got {data['host']['compute_capability']}",
    )
    require(data["outcome"] in OUTCOMES, f"unknown outcome: {data['outcome']}")

    if data["outcome"] == "measured":
        check_measured(data)
    else:
        check_skipped(data)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} REPORT.json", file=sys.stderr)
        return 2

    path = Path(argv[1])
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        print(f"{path}: {error}", file=sys.stderr)
        return 1

    try:
        check_report(data)
    except (ReportError, KeyError, TypeError, ZeroDivisionError) as error:
        print(f"{path}: {error}", file=sys.stderr)
        return 1

    print(f"{path}: outcome={data['outcome']} ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
