#!/usr/bin/env python3
"""Verify graph-launch timing statistics from the raw CUDA event samples."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return value


def verify_mode(timing, mode, runs):
    samples = timing[f"{mode}_ms"]
    if not isinstance(samples, list) or len(samples) != runs or any(number(x) <= 0 for x in samples):
        raise ValueError(f"{mode}: expected {runs} positive timing samples")
    middle = median(samples)
    spread = max(samples) - min(samples)
    for name, expected in (("median", middle), ("range", spread)):
        actual = number(timing[f"{mode}_{name}_ms"])
        # Samples and statistics are printed from binary32 values.
        if actual < 0 or not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=max(samples) * 1e-8):
            raise ValueError(f"{mode}: reported {name} disagrees with samples")
    return middle


def verify(report):
    runs = report["runs"]
    if report["smoke"] is not False or isinstance(runs, bool) or not isinstance(runs, int) or runs < 3:
        raise ValueError("expected at least three full-scale runs")
    for cell in ("empty", "empty_chain", "saxpy"):
        timing = report["timing"][cell]
        eager = verify_mode(timing, "eager", runs)
        graph = verify_mode(timing, "graph", runs)
        value = number(report["benchmarks"][cell]["speedup"])
        # The report prints speedup to four places after the decimal point.
        if value < 0 or not math.isclose(value, eager / graph, rel_tol=1e-7, abs_tol=0.00005):
            raise ValueError(f"{cell}: reported speedup disagrees with sample medians")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    path = parser.parse_args().report
    try:
        verify(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.exit(1, f"{path}: {error}\n")
    print(f"{path}: graph-launch timing evidence verified")


if __name__ == "__main__":
    main()
