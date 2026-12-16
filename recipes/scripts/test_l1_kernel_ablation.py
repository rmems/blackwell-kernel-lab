#!/usr/bin/env python3
"""CPU CLI regressions using fake nvidia-smi and Ollama responses."""

from contextlib import chdir, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("l1-kernel-ablation.py")
GPU = "GPU-test, 12.0, 4096\n"


class FakeOllama:
    def __init__(self, output_tokens=16):
        self.loaded = None
        self.generated = []
        self.output_tokens = output_tokens
        self.response_overrides = {}
        self.alternate_duration = 800
        self.tags = [
            {"name": name, "digest": digit * 64,
             "details": {"quantization_level": quant}}
            for name, digit, quant in (("base", "a", "Q4"), ("alt", "b", "Q8"))
        ]

    def request(self, method, path, body, headers):
        payload = json.loads(body) if body else None
        if path == "/api/tags":
            self.response = {"models": self.tags}
        elif path == "/api/version":
            self.response = {"version": "CPU-test"}
        elif path == "/api/ps":
            self.response = {"models": [] if self.loaded is None else [
                dict(self.loaded, size=1024, size_vram=1024)]}
        elif path == "/api/generate":
            self.generate(payload)
        else:
            raise AssertionError(f"unexpected fake request: {method} {path}")

    def generate(self, payload):
        if payload.get("keep_alive") == 0:
            self.loaded = None
            self.response = {}
            return
        self.loaded = next(tag for tag in self.tags if tag["name"] == payload["model"])
        self.generated.append((payload["model"], payload["prompt"]))
        self.response = {
            "done": True, "prompt_eval_count": 8, "eval_count": self.output_tokens,
            "prompt_eval_duration": 100, "load_duration": 50,
            "eval_duration": 1000 if payload["model"] == "base" else self.alternate_duration,
        }
        self.response.update(self.response_overrides)

    def getresponse(self):
        response = BytesIO(json.dumps(self.response).encode())
        response.status = 200
        return response

    def close(self):
        pass


class AblationCliTests(unittest.TestCase):
    def run_cli(self, gpu_output=GPU, alternate=False, output_tokens=16, fake=None, runs=3,
                executable="/test/nvidia-smi"):
        if fake is None:
            fake = FakeOllama(output_tokens)
        stdout, stderr = StringIO(), StringIO()
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            Path("prompt.txt").write_text("CPU fixture", encoding="utf-8")
            argv = [str(SCRIPT), "--model", "base", "--prompt", "prompt.txt",
                    "--prompt-tokens", "8", "--output", "test.jsonl", "--runs", str(runs)]
            if alternate:
                argv += ["--alternate", "alt"]
            with patch.object(sys, "argv", argv), \
                 patch("shutil.which", return_value=executable) as which, \
                 patch("subprocess.check_output", return_value=gpu_output) as smi, \
                 patch("http.client.HTTPConnection", return_value=fake), \
                 redirect_stdout(stdout), redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as exit_result:
                    runpy.run_path(str(SCRIPT), run_name="__main__")
            path = Path("results/test.jsonl")
            rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            for call in which.call_args_list:
                self.assertEqual(call.args, ("nvidia-smi",))
            for call in smi.call_args_list:
                self.assertEqual(call.args[0], [
                    "nvidia-smi", "--query-gpu=uuid,compute_cap,memory.free",
                    "--format=csv,noheader,nounits",
                ])
                self.assertEqual(call.kwargs["executable"], executable)
                self.assertFalse(call.kwargs.get("shell", False))
        return exit_result.exception.code, stdout.getvalue(), stderr.getvalue(), rows, fake

    def test_one_gpu_publishes_baseline_and_deferred_quantization(self):
        code, stdout, stderr, rows, fake = self.run_cli()
        self.assertEqual(code, 0, stderr)
        self.assertIn("test.jsonl", stdout)
        self.assertEqual([row["outcome"] for row in rows[:3]],
                         ["unavailable", "unavailable", "deferred"])
        measured = rows[3:]
        self.assertEqual([row["run"] for row in measured], [1, 2, 3])
        self.assertTrue(all(row["gpu_uuid"] == "GPU-test" for row in measured))
        self.assertEqual(len(fake.generated), 6)
        self.assertIsNone(fake.loaded)

    def test_alternate_quantization_preserves_alternating_order(self):
        code, _, stderr, rows, _ = self.run_cli(alternate=True)
        self.assertEqual(code, 0, stderr)
        self.assertEqual([row["cell"] for row in rows if "run" in row],
                         ["A", "D", "D", "A", "A", "D"])
        self.assertEqual(rows[-1]["outcome"], "pass")
        self.assertAlmostEqual(rows[-1]["median_decode_reduction"], 0.2)

    def test_ten_percent_gate_includes_exact_boundary(self):
        for runs in (3, 4):
            for duration, expected in ((899, "pass"), (900, "pass"), (901, "no-go")):
                with self.subTest(runs=runs, duration=duration):
                    fake = FakeOllama()
                    fake.alternate_duration = duration
                    code, _, stderr, rows, _ = self.run_cli(alternate=True, fake=fake, runs=runs)
                    self.assertEqual(code, 0, stderr)
                    self.assertEqual(rows[-1]["outcome"], expected)
                    self.assertEqual(rows[-1]["median_decode_reduction"], (1000 - duration) / 1000)

    def test_missing_gpu_probe_rejected_before_generation(self):
        code, _, stderr, rows, fake = self.run_cli(executable=None)
        self.assertEqual(code, 1)
        self.assertIn("nvidia-smi is required", stderr)
        self.assertEqual(rows, [])
        self.assertEqual(fake.generated, [])

    def test_gpu_count_rejected_before_generation_or_publication(self):
        for output, count in (("", 0), (" \n", 0),
                              (GPU + "GPU-other, 12.0, 8192\n", 2)):
            with self.subTest(count=count, output=output):
                code, _, stderr, rows, fake = self.run_cli(output)
                self.assertEqual(code, 1)
                self.assertIn(f"requires exactly one GPU; found {count}", stderr)
                self.assertNotIn("Traceback", stderr)
                self.assertEqual(rows, [])
                self.assertEqual(fake.generated, [])

    def test_capability_and_headroom_guards_remain(self):
        for output in ("GPU-test, 9.0, 8192\n", "GPU-test, 12.0, 2047\n"):
            with self.subTest(output=output):
                code, _, stderr, rows, fake = self.run_cli(output)
                self.assertEqual(code, 1)
                self.assertIn("requires one sm_120 GPU with at least 2048 MiB free", stderr)
                self.assertEqual(rows, [])
                self.assertEqual(fake.generated, [])

    def test_exact_headroom_floor_and_csv_whitespace(self):
        code, _, stderr, rows, _ = self.run_cli("  GPU-test , 12.0 , 2048 \r\n")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(rows[-1]["free_mib_after"], 2048)

    def test_invalid_token_count_prevents_publication(self):
        code, _, stderr, rows, fake = self.run_cli(output_tokens=15)
        self.assertEqual(code, 1)
        self.assertIn("unexpected prompt or generated token count", stderr)
        self.assertEqual(rows, [])
        self.assertIsNone(fake.loaded)

    def test_timing_evidence_rejects_boolean_and_invalid_numbers(self):
        for value in (True, False, -1, 0, 1.5, "1000", None):
            with self.subTest(value=value):
                fake = FakeOllama()
                fake.response_overrides["eval_duration"] = value
                code, _, stderr, rows, fake = self.run_cli(fake=fake)
                self.assertEqual(code, 1)
                self.assertIn("invalid Ollama timing evidence", stderr)
                self.assertEqual(rows, [])
                self.assertIsNone(fake.loaded)

    def test_alternate_without_improvement_publishes_no_go(self):
        fake = FakeOllama()
        fake.response_overrides["eval_duration"] = 1000
        code, _, stderr, rows, _ = self.run_cli(alternate=True, fake=fake)
        self.assertEqual(code, 0, stderr)
        self.assertEqual(rows[-1]["outcome"], "no-go")
        self.assertEqual(rows[-1]["median_decode_reduction"], 0)

    def test_invalid_model_selection_prevents_generation(self):
        for field in ("digest", "quantization_level", "missing"):
            with self.subTest(field=field):
                fake = FakeOllama()
                if field == "digest":
                    fake.tags[1]["digest"] = fake.tags[0]["digest"]
                elif field == "quantization_level":
                    fake.tags[1]["details"] = fake.tags[0]["details"]
                else:
                    fake.tags.pop()
                code, _, stderr, rows, fake = self.run_cli(alternate=True, fake=fake)
                self.assertEqual(code, 1)
                self.assertIn("L1 ablation:", stderr)
                self.assertEqual(rows, [])
                self.assertEqual(fake.generated, [])


if __name__ == "__main__":
    unittest.main()
