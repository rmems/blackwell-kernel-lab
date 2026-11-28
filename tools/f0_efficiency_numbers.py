"""Numeric F0 efficiency derivations: throughput, VRAM, coverage, energy."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any

import check_f0_correlation as f0corr
from f0_measurements import MEASUREMENT_STATUS

SCHEMA_OUT = "bkl.f0_efficiency.v1"
HEADROOM_FLOOR_MIB = 2048
MAX_GAP_FACTOR = 3.0
NS_PER_S = 1_000_000_000
MS_TO_NS = 1_000_000
VRAM_AGREE_MIB = 1.0
PHYSICAL_NAMES = tuple(name for name, _unit in f0corr.PHYSICAL)
TRAIN_FIT_SOT = "docs/TRAIN_FIT_5080.md (#44 / RM-1053)"
ENERGY_NOTE = (
    "APPROXIMATE estimate from sampled board power (W), not laboratory-grade "
    "wall-power. Do not treat as datacenter energy efficiency."
)
ENERGY_WINDOW_MISMATCH = "energy_window_mismatch"
STEP_BOUNDARY_EVENTS = frozenset({"train_start", "step_end"})


class SummaryError(Exception):
    """Inputs could not be summarized."""


def r6(value: float | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return round(numeric, 6)


def comparable_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return numeric


def measurement_status(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return None
    status = obj.get("status")
    if status in MEASUREMENT_STATUS:
        return status
    return None


def ok_value(obj: Any) -> float | None:
    if measurement_status(obj) != "ok":
        return None
    value = obj.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return float(value)


def empty_status_counts() -> dict[str, int]:
    return {"ok": 0, "unavailable": 0, "unsupported": 0, "invalid": 0}


def tally_bucket(status: str) -> str:
    if status in ("ok", "unavailable", "unsupported"):
        return status
    return "invalid"


def tally_status(counts: dict[str, int], obj: Any) -> None:
    status = measurement_status(obj)
    if status is None or (status == "ok" and ok_value(obj) is None):
        counts["invalid"] += 1
        return
    counts[tally_bucket(status)] += 1


def collect_ok_values(samples: list[dict[str, Any]], field: str) -> tuple[list[float], dict[str, int]]:
    values: list[float] = []
    counts = empty_status_counts()
    for sample in samples:
        obj = sample.get(field)
        tally_status(counts, obj)
        value = ok_value(obj)
        if value is not None:
            values.append(value)
    return values, counts


def mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def extreme_or_none(values: list[float], fn: Any) -> float | None:
    if not values:
        return None
    return float(fn(values))


def sample_variance(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return statistics.variance(values)


def missing_total(counts: dict[str, int]) -> int:
    return counts["unavailable"] + counts["unsupported"] + counts["invalid"]


def with_counts(payload: dict[str, Any], counts: dict[str, int]) -> dict[str, Any]:
    payload["ok_count"] = counts["ok"]
    payload["unavailable_count"] = counts["unavailable"]
    payload["unsupported_count"] = counts["unsupported"]
    payload["invalid_count"] = counts["invalid"]
    payload["missing_count"] = missing_total(counts)
    return payload


def counter_or_none(marker: dict[str, Any], key: str) -> int | None:
    value = marker.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def elapsed_s(first: dict[str, Any], last: dict[str, Any]) -> float | None:
    dt_ns = last["monotonic_ns"] - first["monotonic_ns"]
    if dt_ns <= 0:
        return None
    return dt_ns / NS_PER_S


def rate(delta: int | None, seconds: float | None) -> float | None:
    if delta is None or seconds is None or seconds <= 0 or delta < 0:
        return None
    return delta / seconds


def sorted_markers(markers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(markers, key=f0corr.marker_sort_key)


def sorted_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(samples, key=lambda item: (item["monotonic_ns"], item["timestamp_utc"]))


def unique_run_ids(rows: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for row in rows:
        run_id = row.get("agoge_run_id")
        if isinstance(run_id, str) and run_id and run_id not in seen:
            seen.append(run_id)
    return seen


def filter_run(rows: list[dict[str, Any]], run_id: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("agoge_run_id") == run_id]


def cadence_ns(sample: dict[str, Any]) -> int | None:
    cadence_ms = sample.get("cadence_ms")
    if isinstance(cadence_ms, bool) or not isinstance(cadence_ms, int) or cadence_ms <= 0:
        return None
    return cadence_ms * MS_TO_NS


def require_max_gap_factor(value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise SummaryError("--max-gap-factor must be a finite value > 0")


def pair_max_gap_ns(prev: dict[str, Any], cur: dict[str, Any], max_gap_factor: float) -> int | None:
    if not math.isfinite(max_gap_factor) or max_gap_factor <= 0:
        return None
    prev_cadence = cadence_ns(prev)
    cur_cadence = cadence_ns(cur)
    if prev_cadence is None or cur_cadence is None:
        return None
    return int(max_gap_factor * min(prev_cadence, cur_cadence))


def distribution(values: list[float], unit: str) -> dict[str, Any]:
    return {
        "unit": unit,
        "count": len(values),
        "min": r6(extreme_or_none(values, min)),
        "max": r6(extreme_or_none(values, max)),
        "mean": r6(mean_or_none(values)),
        "variance": r6(sample_variance(values)),
        "stdev": r6(None if len(values) < 2 else statistics.stdev(values)),
    }


def step_boundary_markers(markers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agoge emits step_begin(N+1) right after step_end(N), so raw neighbours
    measure the gap between steps. Streams without step_end keep every marker."""
    ordered = sorted_markers(markers)
    if not any(marker.get("event") == "step_end" for marker in ordered):
        return ordered
    boundaries = [marker for marker in ordered if marker.get("event") in STEP_BOUNDARY_EVENTS]
    first = boundaries[0]
    if first.get("event") == "step_end":
        begin = next((m for m in ordered if m.get("event") == "step_begin"
                      and m["global_step"] == first["global_step"]
                      and m["monotonic_ns"] < first["monotonic_ns"]), None)
        if begin is not None:
            boundaries.insert(0, dict(begin, global_step=first["global_step"] - 1))
    return boundaries


def marker_step_intervals(markers: list[dict[str, Any]]) -> list[tuple[int, float]]:
    ordered = step_boundary_markers(markers)
    intervals: list[tuple[int, float]] = []
    for prev, cur in zip(ordered, ordered[1:], strict=False):
        if cur["global_step"] <= prev["global_step"]:
            continue
        step_delta = cur["global_step"] - prev["global_step"]
        seconds = elapsed_s(prev, cur)
        if seconds is not None and step_delta > 0:
            intervals.append((step_delta, seconds))
    return intervals


def global_step_delta_sum(markers: list[dict[str, Any]]) -> int:
    return sum(step_delta for step_delta, _seconds in marker_step_intervals(markers))


def step_durations_s(markers: list[dict[str, Any]]) -> list[float]:
    return [seconds / step_delta for step_delta, seconds in marker_step_intervals(markers)]


def counter_span(ordered: list[dict[str, Any]], key: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """First and last marker carrying the counter. Lifecycle markers may hold null."""
    carrying = [marker for marker in ordered if counter_or_none(marker, key) is not None]
    if len(carrying) < 2:
        return None
    return carrying[0], carrying[-1]


def counter_delta(span: tuple[dict[str, Any], dict[str, Any]] | None, key: str) -> int | None:
    if span is None:
        return None
    start = counter_or_none(span[0], key)
    end = counter_or_none(span[1], key)
    if start is None or end is None or end < start:
        return None
    return end - start


def counter_rate(span: tuple[dict[str, Any], dict[str, Any]] | None, key: str) -> float | None:
    if span is None:
        return None
    return rate(counter_delta(span, key), elapsed_s(span[0], span[1]))


def agoge_reported_throughput(markers: list[dict[str, Any]]) -> dict[str, Any] | None:
    ordered = sorted_markers(markers)
    if not ordered:
        return None
    last = ordered[-1].get("throughput_tokens_per_s")
    if not isinstance(last, dict):
        return None
    return {
        "value": r6(ok_value(last)),
        "unit": last.get("unit"),
        "status": last.get("status"),
        "note": "Agoge-owned optional field; not used to derive tokens/s here",
    }


def throughput_from_markers(markers: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted_markers(markers)
    payload: dict[str, Any] = {
        "source": "agoge_counters_and_monotonic_ns",
        "not_inferred_from_gpu_load": True,
        "marker_count": len(ordered),
        "tokens_accepted_delta": None,
        "examples_accepted_delta": None,
        "elapsed_s": None,
        "token_elapsed_s": None,
        "example_elapsed_s": None,
        "tokens_per_s": None,
        "examples_per_s": None,
        "agoge_reported_tokens_per_s": agoge_reported_throughput(ordered),
    }
    if len(ordered) < 2:
        return payload
    payload["elapsed_s"] = r6(elapsed_s(ordered[0], ordered[-1]))
    tokens = counter_span(ordered, "tokens_accepted")
    examples = counter_span(ordered, "examples_accepted")
    payload["token_elapsed_s"] = r6(elapsed_s(*tokens)) if tokens else None
    payload["example_elapsed_s"] = r6(elapsed_s(*examples)) if examples else None
    payload["tokens_accepted_delta"] = counter_delta(tokens, "tokens_accepted")
    payload["examples_accepted_delta"] = counter_delta(examples, "examples_accepted")
    payload["tokens_per_s"] = r6(counter_rate(tokens, "tokens_accepted"))
    payload["examples_per_s"] = r6(counter_rate(examples, "examples_accepted"))
    return payload


def field_block(
    samples: list[dict[str, Any]],
    field: str,
    *,
    avg_key: str,
    peak_key: str,
    min_key: str | None,
    unit: str,
) -> dict[str, Any]:
    values, counts = collect_ok_values(samples, field)
    payload: dict[str, Any] = {"unit": unit, avg_key: r6(mean_or_none(values)), peak_key: r6(extreme_or_none(values, max))}
    if min_key is not None:
        payload[min_key] = r6(extreme_or_none(values, min))
    return with_counts(payload, counts)


def sample_coalesced_headroom(sample: dict[str, Any]) -> float | None:
    headroom = ok_value(sample.get("headroom"))
    if headroom is not None:
        return headroom
    return ok_value(sample.get("vram_free"))


def coalesced_headroom_values(samples: list[dict[str, Any]]) -> list[float]:
    return [value for sample in samples if (value := sample_coalesced_headroom(sample)) is not None]


def vram_block(samples: list[dict[str, Any]]) -> dict[str, Any]:
    used, used_counts = collect_ok_values(samples, "vram_used")
    free, free_counts = collect_ok_values(samples, "vram_free")
    headroom, headroom_counts = collect_ok_values(samples, "headroom")
    min_free = extreme_or_none(free, min)
    min_headroom = extreme_or_none(headroom, min)
    effective_headroom = extreme_or_none(coalesced_headroom_values(samples), min)
    meets_floor = None
    if effective_headroom is not None:
        meets_floor = effective_headroom >= HEADROOM_FLOOR_MIB
    return {
        "unit": "MiB",
        "peak_used_mib": r6(extreme_or_none(used, max)),
        "min_free_mib": r6(min_free),
        "min_headroom_mib": r6(min_headroom),
        "effective_min_headroom_mib": r6(effective_headroom),
        "headroom_floor_mib": HEADROOM_FLOOR_MIB,
        "meets_host_floor": meets_floor,
        "peak_used_counts": used_counts,
        "min_free_counts": free_counts,
        "min_headroom_counts": headroom_counts,
        "ok_count": used_counts["ok"],
        "unavailable_count": used_counts["unavailable"],
        "unsupported_count": used_counts["unsupported"],
        "invalid_count": used_counts["invalid"],
        "missing_count": missing_total(used_counts),
        "note": (
            "Peak/min are extrema of ok samples only. Missing ≠ zero. "
            "Effective headroom coalesces ok headroom, else ok vram_free, per sample. "
            f"{TRAIN_FIT_SOT} remains the concise train-fit summary."
        ),
    }


def field_inventory(samples: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    inventory: dict[str, dict[str, int]] = {}
    for name in PHYSICAL_NAMES:
        _values, counts = collect_ok_values(samples, name)
        inventory[name] = counts
    return inventory


def observed_intervals_ms(samples: list[dict[str, Any]]) -> list[float]:
    ordered = sorted_samples(samples)
    intervals: list[float] = []
    for prev, cur in zip(ordered, ordered[1:]):
        dt_ns = cur["monotonic_ns"] - prev["monotonic_ns"]
        if dt_ns > 0:
            intervals.append(dt_ns / 1e6)
    return intervals


def planned_cadences_ms(samples: list[dict[str, Any]]) -> list[int]:
    cadences: list[int] = []
    for sample in samples:
        cadence = sample.get("cadence_ms")
        if isinstance(cadence, int) and not isinstance(cadence, bool) and cadence > 0:
            cadences.append(cadence)
    return cadences


def expected_sample_count(samples: list[dict[str, Any]]) -> int | None:
    ordered = sorted_samples(samples)
    if not ordered:
        return None
    if len(ordered) == 1:
        return 1
    cadences = planned_cadences_ms(ordered)
    if not cadences:
        return None
    cadence_med = statistics.median(cadences)
    span_ns = ordered[-1]["monotonic_ns"] - ordered[0]["monotonic_ns"]
    return 1 + math.floor(span_ns / (cadence_med * MS_TO_NS))


def coverage_block(
    markers: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    long_gaps: list[dict[str, Any]],
) -> dict[str, Any]:
    expected = expected_sample_count(samples)
    observed = len(samples)
    ratio = None
    if expected is not None and expected > 0:
        ratio = observed / expected
    cadences = planned_cadences_ms(samples)
    intervals = observed_intervals_ms(samples)
    return {
        "marker_count": len(markers),
        "sample_count": observed,
        "joined_count": len(pairs),
        "unjoined_count": observed - len(pairs),
        "planned_cadence_ms": sorted(set(cadences)),
        "observed_median_interval_ms": r6(None if not intervals else statistics.median(intervals)),
        "expected_samples": expected,
        "coverage_ratio": r6(ratio),
        "long_gap_count": len(long_gaps),
        "long_gaps": long_gaps,
        "missing_sample_policy": (
            "Counts preserve unavailable/unsupported/invalid per field. "
            "Energy does not interpolate across gaps > max_gap_factor × cadence "
            "or pairs with missing power. Missing power is never treated as 0 W. "
            "Cadence gaps are recorded even when a power endpoint is missing."
        ),
    }


def classify_power_pair(
    prev: dict[str, Any],
    cur: dict[str, Any],
    max_gap_factor: float,
) -> tuple[str, int, float | None, float | None]:
    dt_ns = cur["monotonic_ns"] - prev["monotonic_ns"]
    p0 = ok_value(prev.get("power"))
    p1 = ok_value(cur.get("power"))
    if dt_ns <= 0:
        return ("non_increasing", dt_ns, p0, p1)
    allowed = pair_max_gap_ns(prev, cur, max_gap_factor)
    long_gap = allowed is None or dt_ns > allowed
    missing = p0 is None or p1 is None
    if long_gap and missing:
        return ("long_gap_missing_power", dt_ns, p0, p1)
    if missing:
        return ("missing_power", dt_ns, p0, p1)
    if long_gap:
        return ("long_gap", dt_ns, p0, p1)
    return ("integrate", dt_ns, p0, p1)


def long_gap_record(prev: dict[str, Any], cur: dict[str, Any], dt_ns: int, max_gap_factor: float) -> dict[str, Any]:
    allowed = pair_max_gap_ns(prev, cur, max_gap_factor)
    return {
        "from_monotonic_ns": prev["monotonic_ns"],
        "to_monotonic_ns": cur["monotonic_ns"],
        "dt_ms": r6(dt_ns / 1e6),
        "max_allowed_ms": None if allowed is None else r6(allowed / 1e6),
        "reason": "no_cadence" if allowed is None else "dt_exceeds_max_gap_factor",
    }


def integrate_board_power(samples: list[dict[str, Any]], max_gap_factor: float) -> dict[str, Any]:
    require_max_gap_factor(max_gap_factor)
    ordered = sorted_samples(samples)
    joules = 0.0
    span_s = 0.0
    integrated = 0
    skipped_gap = 0
    skipped_power = 0
    skipped_order = 0
    long_gaps: list[dict[str, Any]] = []
    for prev, cur in zip(ordered, ordered[1:]):
        kind, dt_ns, p0, p1 = classify_power_pair(prev, cur, max_gap_factor)
        if kind == "non_increasing":
            skipped_order += 1
            continue
        if "long_gap" in kind:
            skipped_gap += 1
            long_gaps.append(long_gap_record(prev, cur, dt_ns, max_gap_factor))
        if "missing_power" in kind:
            skipped_power += 1
            continue
        if kind == "long_gap":
            continue
        dt_s = dt_ns / NS_PER_S
        joules += 0.5 * (p0 + p1) * dt_s
        span_s += dt_s
        integrated += 1
    total = joules if integrated else None
    return {
        "label": "approximate",
        "method": "trapezoidal_board_power",
        "max_gap_factor": max_gap_factor,
        "pairs_integrated": integrated,
        "pairs_skipped_long_gap": skipped_gap,
        "pairs_skipped_missing_power": skipped_power,
        "pairs_skipped_non_increasing": skipped_order,
        "integrated_span_s": r6(span_s if integrated else None),
        "approximate_joules": r6(total),
        "long_gaps": long_gaps,
        "note": ENERGY_NOTE,
    }


def marker_window_ns(markers: list[dict[str, Any]]) -> tuple[int, int] | None:
    if len(markers) < 2:
        return None
    return markers[0]["monotonic_ns"], markers[-1]["monotonic_ns"]


def energy_has_complete_integral(energy: dict[str, Any]) -> bool:
    if energy.get("approximate_joules") is None:
        return False
    return not (energy.get("pairs_skipped_long_gap") or energy.get("pairs_skipped_missing_power"))


def samples_in_window(samples: list[dict[str, Any]], window: tuple[int, int]) -> list[dict[str, Any]]:
    start_ns, end_ns = window
    return sorted_samples([sample for sample in samples if start_ns <= sample["monotonic_ns"] <= end_ns])


def edges_within_one_cadence(clipped: list[dict[str, Any]], window: tuple[int, int]) -> bool:
    """A sample grid never lands on a marker, so each edge may miss up to one planned interval."""
    start_ns, end_ns = window
    first, last = clipped[0], clipped[-1]
    first_cadence, last_cadence = cadence_ns(first), cadence_ns(last)
    if first_cadence is None or last_cadence is None:
        return False
    return first["monotonic_ns"] - start_ns <= first_cadence and end_ns - last["monotonic_ns"] <= last_cadence


def window_energy(
    samples: list[dict[str, Any]], window: tuple[int, int] | None, max_gap_factor: float
) -> dict[str, Any] | None:
    """Energy inside one Agoge counter window. Samples outside it are not charged to it."""
    if window is None:
        return None
    clipped = samples_in_window(samples, window)
    if len(clipped) < 2:
        energy = integrate_board_power([], max_gap_factor)
        aligned = False
    else:
        energy = integrate_board_power(clipped, max_gap_factor)
        aligned = energy_has_complete_integral(energy) and edges_within_one_cadence(clipped, window)
    return {
        "window_s": r6((window[1] - window[0]) / NS_PER_S),
        "integrated_span_s": energy["integrated_span_s"],
        "approximate_joules": energy["approximate_joules"],
        "aligned": aligned,
    }


def aligned_quotient(window: dict[str, Any] | None, denominator: Any) -> float | None:
    if window is None or not window["aligned"]:
        return None
    if not isinstance(denominator, (int, float)) or isinstance(denominator, bool) or denominator <= 0:
        return None
    return float(window["approximate_joules"]) / float(denominator)


def energy_rates(
    energy: dict[str, Any],
    throughput: dict[str, Any],
    step_count: int,
    *,
    markers: list[dict[str, Any]] | None = None,
    samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ordered = sorted_markers(markers or [])
    factor = energy["max_gap_factor"]
    boundaries = step_boundary_markers(ordered)
    advancing = [(a, b) for a, b in zip(boundaries, boundaries[1:])
                 if b["global_step"] > a["global_step"] and b["monotonic_ns"] > a["monotonic_ns"]]
    continuous = all(a[1]["monotonic_ns"] == b[0]["monotonic_ns"] for a, b in zip(advancing, advancing[1:]))
    bounds = (advancing[0][0]["monotonic_ns"], advancing[-1][1]["monotonic_ns"]) if advancing and continuous else None
    step_window = window_energy(samples or [], bounds, factor)
    tokens = counter_span(ordered, "tokens_accepted")
    token_window = window_energy(samples or [], marker_window_ns(list(tokens)) if tokens else None, factor)
    aligned = step_window is not None and step_window["aligned"] and (token_window is None or token_window["aligned"])
    energy["approximate_joules_per_step"] = r6(aligned_quotient(step_window, step_count))
    energy["approximate_joules_per_token"] = r6(aligned_quotient(token_window, throughput.get("tokens_accepted_delta")))
    energy["step_count_for_energy"] = step_count
    energy["token_count_for_energy"] = throughput.get("tokens_accepted_delta")
    energy["step_energy_window"] = step_window
    energy["token_energy_window"] = token_window
    energy["rates_omitted_reason"] = None if aligned else ENERGY_WINDOW_MISMATCH
    return energy


def samples_by_phase(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for marker, sample in pairs:
        buckets[str(marker["phase"])].append(sample)
    return dict(buckets)


def phase_metrics(samples: list[dict[str, Any]]) -> dict[str, Any]:
    gpu = field_block(samples, "utilization_gpu", avg_key="avg", peak_key="peak", min_key=None, unit="%")
    mem = field_block(samples, "utilization_memory", avg_key="avg", peak_key="peak", min_key=None, unit="%")
    power = field_block(samples, "power", avg_key="avg_w", peak_key="peak_w", min_key=None, unit="W")
    temp = field_block(samples, "temperature_gpu", avg_key="avg_c", peak_key="peak_c", min_key=None, unit="C")
    vram = vram_block(samples)
    return {
        "sample_count": len(samples),
        "utilization_gpu": gpu,
        "utilization_memory": mem,
        "power": power,
        "temperature_gpu": temp,
        "vram": {
            "peak_used_mib": vram["peak_used_mib"],
            "min_free_mib": vram["min_free_mib"],
            "min_headroom_mib": vram["min_headroom_mib"],
            "ok_count": vram["ok_count"],
            "missing_count": vram["missing_count"],
        },
    }
