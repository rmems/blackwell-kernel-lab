"""Read Agoge's ``profile-window.json`` as a compact F0 profile record.

Agoge owns the window and its monotonic bounds. The sampler leaves
``profile_window_ref`` null, so a sample belongs to a window when its
``monotonic_ns`` falls inside those bounds. Nothing here reads GPU load, and
evidence Agoge marked missing stays null.
"""

from __future__ import annotations

from typing import Any

import check_f0_correlation as f0corr
from f0_efficiency_numbers import NS_PER_S, r6

AGOGE_WINDOW_KIND = "agoge_profile_window"
US_PER_MS = 1000.0
MS_PER_S = 1000.0
TOP_KERNELS = 10
INTERVAL_NOTE = (
    "Agoge torch.profiler window. Samples match the run, host, GPU, monotonic "
    "bounds, and any explicit profile_window_ref."
)


def is_agoge_window(row: dict[str, Any]) -> bool:
    return row.get("record_kind") == AGOGE_WINDOW_KIND


def _ok_block(row: dict[str, Any], key: str) -> dict[str, Any]:
    block = row.get(key)
    if isinstance(block, dict) and block.get("status") == "ok":
        return block
    return {}


def _sum_ms(block: Any) -> float | None:
    if not isinstance(block, dict):
        return None
    total = block.get("sum")
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        return None
    return r6(total / US_PER_MS)


def _bound(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _wall_ms(row: dict[str, Any]) -> float | None:
    start_ns = _bound(row, "monotonic_ns_start")
    end_ns = _bound(row, "monotonic_ns_end")
    if start_ns is None or end_ns is None or end_ns < start_ns:
        return None
    return r6((end_ns - start_ns) / NS_PER_S * MS_PER_S)


def _top_kernels(row: dict[str, Any]) -> list[dict[str, Any]]:
    kernels = row.get("kernels")
    if not isinstance(kernels, list):
        return []
    return [
        {"name": kernel.get("name"), "family": kernel.get("family"), "duration_ms": _sum_ms(kernel.get("duration_us"))}
        for kernel in kernels[:TOP_KERNELS]
        if isinstance(kernel, dict)
    ]


def _window_status(row: dict[str, Any]) -> Any:
    if row.get("complete") is False:
        return "incomplete"
    duration = row.get("kernel_duration")
    return duration.get("status") if isinstance(duration, dict) else None


def compact_agoge_window(row: dict[str, Any]) -> dict[str, Any]:
    ref = row.get("profile_window_id")
    f0corr.require_nonempty_str(row.get("agoge_run_id"), "Agoge profile window requires agoge_run_id")
    f0corr.require_nonempty_str(ref, "profile_window_id must be a non-empty string")
    transfers = _ok_block(row, "transfers")
    return {
        "record_kind": AGOGE_WINDOW_KIND,
        "host": row.get("host"),
        "gpu": row.get("gpu"),
        "profile_window_ref": ref,
        "agoge_run_id": row.get("agoge_run_id"),
        "backend": row.get("backend"),
        "status": _window_status(row),
        "runtime_ms": _wall_ms(row),
        "cuda_event_count": _ok_block(row, "kernel_duration").get("count"),
        "cuda_event_time_ms": _sum_ms(_ok_block(row, "kernel_duration")),
        "sync_stall_ms": _sum_ms(_ok_block(row, "sync").get("duration_us")),
        "h2d_ms": _sum_ms(transfers.get("h2d_us")),
        "d2h_ms": _sum_ms(transfers.get("d2h_us")),
        "top_cuda_events": _top_kernels(row),
        "phase": row.get("phase"),
        "start_step": row.get("start_step"),
        "end_step": row.get("end_step"),
        "actual_end_step": row.get("actual_end_step"),
        "complete": row.get("complete"),
        "monotonic_ns_start": _bound(row, "monotonic_ns_start"),
        "monotonic_ns_end": _bound(row, "monotonic_ns_end"),
        "overhead": row.get("overhead"),
        "note": INTERVAL_NOTE,
    }


def same_host(host: Any, sample_host: Any) -> bool:
    if not isinstance(host, dict) or not isinstance(sample_host, dict):
        return False
    return bool(host.get("hostname")) and host["hostname"] == sample_host.get("hostname")


def sample_in_window(record: dict[str, Any], sample: dict[str, Any]) -> bool:
    if not is_agoge_window(record) or record.get("agoge_run_id") != sample["agoge_run_id"]:
        return False
    if not same_host(record.get("host"), sample.get("host")):
        return False
    if not f0corr.gpu_identities_match(record.get("gpu"), sample.get("gpu")):
        return False
    start_ns = record.get("monotonic_ns_start")
    end_ns = record.get("monotonic_ns_end")
    if start_ns is None or end_ns is None:
        return False
    return start_ns <= sample["monotonic_ns"] <= end_ns
