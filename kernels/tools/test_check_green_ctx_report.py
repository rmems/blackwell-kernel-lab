#!/usr/bin/env python3
"""CPU regressions for the Green Context report checker's real CLI."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import product
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


def invocation(ordinary: float, partitioned: float) -> dict:
    ordinary_offsets = (0.5, 1, 0, 3, -0.5, -2, -1)
    partitioned_offsets = (-1, -2, 3, 0.5, 1, -0.5, 0)
    improvement = 100.0 * (ordinary - partitioned) / ordinary
    return {
        "ordinary_gpu_latency_ms": [round(ordinary + delta, 6) for delta in ordinary_offsets],
        "partitioned_gpu_latency_ms": [
            round(partitioned + delta, 6) for delta in partitioned_offsets
        ],
        "ordinary_median_ms": ordinary,
        "partitioned_median_ms": partitioned,
        "improvement_percent": float(f"{improvement:.6f}"),
        "correctness": True,
        "gate_pass": improvement >= 10.0,
    }


def measured_report() -> dict:
    return {
        "schema": "bkl.green_ctx_bench.v1",
        "outcome": "measured",
        "measurement_skipped_reason": None,
        "host": {
            "compute_capability": "12.0",
            "required_headroom_bytes": 2_147_483_648,
            "projected_free_after_bytes": 4_294_967_296,
            "vram_min_observed_bytes": 3_221_225_472,
        },
        "capability": {"created_groups": 2, "sm_total": 84, "background_sm_count": 40},
        "workload": {
            "background_active_blocks_per_sm": 1,
            "background_grid_blocks": 252,
            "ordinary_background_waves": 3.0,
            "partitioned_background_waves": 6.3,
        },
        "invocations": [invocation(10, 8), invocation(11, 9), invocation(12, 9.3)],
        # Partitioned invocation medians are 8, 9, and 9.3; summary improvement
        # is 18.181818%, not the median (20%) of the three improvements.
        "summary": {
            "ordinary_median_ms": 11,
            "partitioned_median_ms": 9,
            "improvement_percent": 18.181818,
        },
        "decision": {
            "required_improvement_percent": 10.0,
            "passed_all_three": True,
            "follow_up_justified": True,
        },
    }


class GreenContextReportTests(unittest.TestCase):
    def run_checker(self, report: dict) -> tuple[int, str, str]:
        stdout, stderr = StringIO(), StringIO()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            script = Path(__file__).with_name("check_green_ctx_report.py")
            with (
                patch.object(sys, "argv", [str(script), str(path)]),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
                self.assertRaises(SystemExit) as result,
            ):
                runpy.run_path(str(script), run_name="__main__")
        return result.exception.code, stdout.getvalue(), stderr.getvalue()

    def assert_accepted(self, report: dict) -> None:
        status, stdout, stderr = self.run_checker(report)
        self.assertEqual(status, 0, stderr)
        self.assertIn(f"outcome={report['outcome']} ok", stdout)

    def assert_rejected(self, report: dict, diagnostic: str) -> None:
        status, stdout, stderr = self.run_checker(report)
        self.assertEqual(status, 1, stdout + stderr)
        self.assertIn(diagnostic, stderr)
        self.assertNotIn("Traceback", stderr)

    def test_consistent_measured_report_passes(self) -> None:
        self.assert_accepted(measured_report())

    def test_identical_gpu_samples_cannot_support_forged_speedup(self) -> None:
        report = measured_report()
        result = invocation(10, 8)
        result["ordinary_gpu_latency_ms"] = result["partitioned_gpu_latency_ms"] = [9.3] * 7
        report["invocations"] = [result] * 3
        report["summary"].update(
            ordinary_median_ms=10, partitioned_median_ms=8, improvement_percent=20,
        )
        self.assert_rejected(report, "invocation 1.ordinary_median_ms is 10.0, recomputed 9.3")

    def test_invocation_median_cannot_differ_by_one_tick_in_general(self) -> None:
        for mode in ("ordinary", "partitioned"):
            with self.subTest(mode=mode):
                report = measured_report()
                field = f"{mode}_median_ms"
                report["invocations"][0][field] += 0.000001
                self.assert_rejected(report, f"invocation 1.{field}")

    def test_invocation_improvement_must_match_serialized_result(self) -> None:
        report = measured_report()
        report["invocations"][1]["improvement_percent"] = 18.181819
        self.assert_rejected(report, "invocation 2.improvement_percent")

    def test_summary_medians_and_improvement_must_match(self) -> None:
        for field in ("ordinary_median_ms", "partitioned_median_ms", "improvement_percent"):
            with self.subTest(field=field):
                report = measured_report()
                report["summary"][field] += 0.000001
                self.assert_rejected(report, f"summary.{field}")

    def test_decision_requires_all_invocation_gates(self) -> None:
        report = measured_report()
        # One invocation misses 10%, although the summary still clears it.
        report["invocations"][1] = invocation(11, 10)
        report["summary"].update(partitioned_median_ms=9.3, improvement_percent=15.454545)
        self.assert_rejected(report, "passed_all_three is True, recomputed False")
        report["decision"]["passed_all_three"] = False
        self.assert_rejected(report, "follow_up_justified is True, recomputed False")
        report["decision"]["follow_up_justified"] = False
        self.assert_accepted(report)

    def test_threshold_cannot_be_redefined_by_report(self) -> None:
        report = measured_report()
        report["decision"]["required_improvement_percent"] = 0.0
        self.assert_rejected(report, "decision.required_improvement_percent must be 10.0")

    def test_gate_uses_unformatted_improvement(self) -> None:
        report = measured_report()
        # 9.9999996875... prints as 10.000000 but fails the threshold.
        result = invocation(32.000031, 28.800028)
        result["ordinary_gpu_latency_ms"] = [32.000031] * 7
        result["partitioned_gpu_latency_ms"] = [28.800028] * 7
        self.assertEqual(result["improvement_percent"], 10.0)
        self.assertFalse(result["gate_pass"])
        result["gate_pass"] = True
        report["invocations"][2] = result
        self.assert_rejected(report, "invocation 3 reports gate_pass=True, recomputed False")
        result["gate_pass"] = False
        report["decision"].update(passed_all_three=False, follow_up_justified=False)
        # Partitioned median remains 9; ordinary remains 11.
        self.assert_accepted(report)

    def test_exact_cuda_float_tie_can_print_sample_and_median_differently(self) -> None:
        report = measured_report()
        # Raw f32 1/128 is 0.0078125. The sample prints 0.007812 (ties-to-even)
        # while the invocation median rounds away from zero to 0.007813.
        # Only the producer's rounded median clears the threshold here.
        result = invocation(0.007813, 0.007031)
        result["ordinary_gpu_latency_ms"] = [0.007812] * 7
        result["partitioned_gpu_latency_ms"] = [0.007031] * 7
        report["invocations"][0] = result
        self.assert_accepted(report)

        # Its predecessor also prints as 0.007812, so the lower median can be
        # valid at this smaller magnitude.
        lower = invocation(0.007812, 0.007031)
        result.update(
            ordinary_median_ms=lower["ordinary_median_ms"],
            improvement_percent=lower["improvement_percent"],
            gate_pass=lower["gate_pass"],
        )
        report["decision"].update(passed_all_three=False, follow_up_justified=False)
        self.assert_accepted(report)

    def test_forced_upward_cuda_float_tie_cannot_flip_gate(self) -> None:
        report = measured_report()
        # The preceding f32 is too far away to print as 16.101562. Only the
        # exact tie 16.1015625 can print as this sample, so the median must go up.
        valid = invocation(17.890625, 16.101563)
        valid["ordinary_gpu_latency_ms"] = [17.890625] * 7
        valid["partitioned_gpu_latency_ms"] = [16.101562] * 7
        self.assertFalse(valid["gate_pass"])
        report["invocations"][2] = valid
        report["decision"].update(passed_all_three=False, follow_up_justified=False)
        self.assert_accepted(report)

        false_pass = invocation(17.890625, 16.101562)
        self.assertTrue(false_pass["gate_pass"])
        valid.update(
            partitioned_median_ms=false_pass["partitioned_median_ms"],
            improvement_percent=false_pass["improvement_percent"],
            gate_pass=false_pass["gate_pass"],
        )
        report["decision"].update(passed_all_three=True, follow_up_justified=True)
        self.assert_rejected(
            report, "invocation 3.partitioned_median_ms is 16.101562, recomputed 16.101563"
        )

    def test_samples_reject_invalid_values_even_away_from_median(self) -> None:
        for invalid in (float("nan"), float("inf"), -0.1, "10", True, None, 10.1234567):
            with self.subTest(invalid=invalid):
                report = measured_report()
                report["invocations"][0]["ordinary_gpu_latency_ms"][0] = invalid
                self.assert_rejected(report, "invocation 1.ordinary_gpu_latency_ms[0]")

    def test_rejects_samples_no_cuda_float_can_serialize(self) -> None:
        report = measured_report()
        samples = report["invocations"][0]["ordinary_gpu_latency_ms"]
        for invalid in (32.000002, 1e40):
            with self.subTest(invalid=invalid):
                samples[0] = invalid
                self.assert_rejected(report, "ordinary_gpu_latency_ms[0] cannot be serialized")
        for valid in (32.0, 32.000004):
            with self.subTest(valid=valid):
                samples[0] = valid
                self.assert_accepted(report)

    def test_median_must_be_positive_but_single_sample_can_print_zero(self) -> None:
        report = measured_report()
        report["invocations"][0]["ordinary_gpu_latency_ms"][5] = 0
        self.assert_accepted(report)
        report["invocations"][0]["ordinary_gpu_latency_ms"] = [0] * 7
        report["invocations"][0]["ordinary_median_ms"] = 0
        self.assert_rejected(report, "invocation 1.ordinary_median_ms must be positive")

    def test_invalid_numeric_statistics_and_threshold_are_rejected(self) -> None:
        report = measured_report()
        for target, field in (
            (report["invocations"][0], "partitioned_median_ms"),
            (report["invocations"][0], "improvement_percent"),
            (report["summary"], "ordinary_median_ms"),
            (report["summary"], "improvement_percent"),
            (report["decision"], "required_improvement_percent"),
        ):
            with self.subTest(field=field):
                original = target[field]
                target[field] = float("inf")
                self.assert_rejected(report, f"{field} must be a finite number")
                target[field] = original

    def test_measured_headroom_matches_producer_floor(self) -> None:
        floor = 2_147_483_648
        report = measured_report()
        host = report["host"]
        host.update(projected_free_after_bytes=floor, vram_min_observed_bytes=floor)
        self.assert_accepted(report)
        invalid_counts = (
            (floor - 1, "below the required headroom"),
            (float(floor), "integer byte count"),
            (True, "integer byte count"),
            (None, "integer byte count"),
        )
        fields = ("projected_free_after_bytes", "vram_min_observed_bytes")
        for field, (value, diagnostic) in product(fields, invalid_counts):
            with self.subTest(field=field, value=value):
                host[field] = value
                self.assert_rejected(report, diagnostic)
                host[field] = floor

    def test_report_cannot_lower_required_headroom(self) -> None:
        for value in (0, 2_147_483_647, 2_147_483_648.0):
            with self.subTest(value=value):
                report = measured_report()
                report["host"].update(
                    required_headroom_bytes=value,
                    projected_free_after_bytes=value,
                    vram_min_observed_bytes=value,
                )
                self.assert_rejected(report, "host.required_headroom_bytes")

    def test_skipped_follow_up_matches_producer_through_cli(self) -> None:
        # Report defaults follow_up_justified to false and render_report
        # always writes that boolean, even when passed_all_three is null.
        for outcome in (
            "compile_time_api_unavailable", "unsupported", "not_permitted",
            "no_legal_split", "insufficient_vram_headroom",
        ):
            with self.subTest(outcome=outcome):
                report = measured_report()
                report.update(
                    outcome=outcome, measurement_skipped_reason="CPU fixture",
                    invocations=[], host={"compute_capability": "12.0"},
                )
                report["summary"] = dict.fromkeys(report["summary"])
                decision = report["decision"]
                decision.update(passed_all_three=None, follow_up_justified=False)
                self.assert_accepted(report)
                for value in (True, None, 0, "false"):
                    with self.subTest(follow_up=value):
                        decision["follow_up_justified"] = value
                        self.assert_rejected(report, "follow_up_justified")
                del decision["follow_up_justified"]
                self.assert_rejected(report, "follow_up_justified")


if __name__ == "__main__":
    unittest.main()
