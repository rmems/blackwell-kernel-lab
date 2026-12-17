#!/usr/bin/env python3
"""CPU CLI regressions using fake nvidia-smi and Ollama responses."""

from contextlib import chdir, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from itertools import product
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import call, patch


SCRIPT = Path(__file__).with_name("l1-kernel-ablation.py")
GPU = "GPU-test, 12.0, 4096\n"


class FakeOllama:
    def __init__(self):
        self.loaded = None
        self.unload_pending = False
        self.pending_polls = 0
        self.generated = []
        self.generation_options = []
        self.requests = []
        self.status = {"cloud": {"disabled": True}}
        self.response_overrides = {}
        self.alternate_duration = 800
        self.contexts = {"base": 2048, "alt": 2048}
        self.tags = [
            {"name": name, "digest": digit * 64,
             "details": {"quantization_level": quant}}
            for name, digit, quant in (("base", "a", "Q4"), ("alt", "b", "Q8"))
        ]

    def request(self, method, path, body, headers):
        self.requests.append(path)
        if path == "/api/generate":
            self.generate(json.loads(body))
            return
        loaded = [dict(self.loaded, size=1024, size_vram=1024,
                       context_length=self.contexts[self.loaded["name"]])] if self.loaded else []
        if path == "/api/ps" and self.unload_pending:
            self.pending_polls += 1
            self.unload_pending = False
            self.loaded = None
        self.response = {
            "/api/tags": {"models": self.tags},
            "/api/status": self.status,
            "/api/version": {"version": "CPU-test"},
            "/api/ps": {"models": loaded},
        }[path]

    def generate(self, payload):
        if payload.get("keep_alive") == 0:
            self.unload_pending = True
            self.response = {}
            return
        self.loaded = next(tag for tag in self.tags if tag["name"] == payload["model"])
        self.generated.append((payload["model"], payload["prompt"]))
        self.generation_options.append(
            (payload["options"].get("num_gpu"), payload.get("truncate"), payload.get("shift"))
        )
        self.response = {
            "done": True, "prompt_eval_count": 8, "eval_count": 16,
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
    def setUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=home))

    def run_cli(self, gpu_output=GPU, alternate=False, fake=None, runs=3,
                executable="/test/nvidia-smi"):
        fake = fake or FakeOllama()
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
                 patch("time.sleep"), \
                 redirect_stdout(stdout), redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as exit_result:
                    runpy.run_path(str(SCRIPT), run_name="__main__")
            path = Path("results/test.jsonl")
            rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            self.assertEqual(which.call_args_list, [call("nvidia-smi")] * which.call_count)
            probe = call([
                "nvidia-smi", "--query-gpu=uuid,compute_cap,memory.free",
                "--format=csv,noheader,nounits",
            ], executable=executable, text=True, timeout=10)
            self.assertEqual(smi.call_args_list, [probe] * smi.call_count)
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
        self.assertEqual(fake.generation_options, [(-1, False, False)] * 6)
        self.assertEqual(fake.pending_polls, 3)
        self.assertIsNone(fake.loaded)

    def test_second_invocation_cannot_use_the_same_server(self):
        lock = runpy.run_path(str(SCRIPT))["server_lock"]
        with tempfile.TemporaryDirectory() as other_temp, lock(11434):
            with patch("tempfile.gettempdir", return_value=other_temp):
                code, _, stderr, rows, fake = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("another ablation run is using Ollama port 11434", stderr)
        self.assertEqual(rows, [])
        self.assertEqual(fake.requests, [])

    def test_alternate_quantization_preserves_alternating_order(self):
        code, _, stderr, rows, _ = self.run_cli(alternate=True)
        self.assertEqual(code, 0, stderr)
        self.assertEqual([row["cell"] for row in rows if "run" in row],
                         ["A", "D", "D", "A", "A", "D"])
        self.assertEqual(rows[-1]["outcome"], "pass")
        self.assertAlmostEqual(rows[-1]["median_decode_reduction"], 0.2)

    def test_records_loaded_context_and_rejects_mixed_contexts(self):
        fake = FakeOllama()
        fake.contexts["base"] = 1024
        code, _, stderr, rows, _ = self.run_cli(fake=fake)
        self.assertEqual(code, 0, stderr)
        self.assertEqual([row["context"] for row in rows[3:]], [1024] * 3)
        code, _, stderr, rows, _ = self.run_cli(fake=fake, alternate=True)
        self.assertEqual(code, 1)
        self.assertIn("matching effective contexts", stderr)
        self.assertEqual(rows, [])

    def test_tokens_must_fit_the_effective_context(self):
        fake = FakeOllama()
        fake.contexts["base"] = 23
        code, _, stderr, rows, _ = self.run_cli(fake=fake)
        self.assertEqual(code, 1)
        self.assertIn("tokens exceed the effective context", stderr)
        self.assertEqual(rows, [])
        self.assertIsNone(fake.loaded)

    def test_ten_percent_gate_includes_exact_boundary(self):
        outcomes = ((899, "pass"), (900, "pass"), (901, "no-go"))
        for runs, (duration, expected) in product((3, 4), outcomes):
            with self.subTest(runs=runs, duration=duration):
                fake = FakeOllama()
                fake.alternate_duration = duration
                code, _, stderr, rows, _ = self.run_cli(alternate=True, fake=fake, runs=runs)
                self.assertEqual(code, 0, stderr)
                self.assertEqual(rows[-1]["outcome"], expected)
                self.assertEqual(rows[-1]["median_decode_reduction"], (1000 - duration) / 1000)

    def test_gpu_preflight_rejects_before_generation_or_publication(self):
        executable = "/test/nvidia-smi"
        rejected = (
            (GPU, None, "nvidia-smi is required"),
            ("", executable, "requires exactly one GPU; found 0"),
            (" \n", executable, "requires exactly one GPU; found 0"),
            (GPU + "GPU-other, 12.0, 8192\n", executable, "requires exactly one GPU; found 2"),
            ("GPU-test, 9.0, 8192\n", executable, "at least 2048 MiB free"),
            ("GPU-test, 12.0, 2047\n", executable, "at least 2048 MiB free"),
        )
        for output, binary, diagnostic in rejected:
            with self.subTest(output=output, executable=binary):
                code, _, stderr, rows, fake = self.run_cli(output, executable=binary)
                self.assertEqual(code, 1)
                self.assertIn(diagnostic, stderr)
                self.assertNotIn("Traceback", stderr)
                self.assertEqual(rows, [])
                self.assertEqual(fake.generated, [])

    def test_exact_headroom_floor_and_csv_whitespace(self):
        code, _, stderr, rows, _ = self.run_cli("  GPU-test , 12.0 , 2048 \r\n")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(rows[-1]["free_mib_after"], 2048)

    def test_invalid_token_count_prevents_publication(self):
        fake = FakeOllama()
        fake.response_overrides["eval_count"] = 15
        code, _, stderr, rows, fake = self.run_cli(fake=fake)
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

    def test_requires_confirmed_cloud_disabled_before_any_generation(self):
        for status in ({}, {"cloud": None}, {"cloud": {"disabled": False}},
                       {"cloud": {"disabled": "true"}}, {"cloud": {"disabled": 1}}):
            with self.subTest(status=status):
                fake = FakeOllama()
                fake.status = status
                code, _, stderr, rows, _ = self.run_cli(fake=fake)
                self.assertEqual(code, 1)
                self.assertIn("cloud", stderr)
                self.assertEqual(rows, [])
                self.assertEqual(fake.requests, ["/api/status"])

    def test_cloud_backed_tags_rejected_before_any_generation(self):
        for index, key, value in (
            (0, "remote_host", "https://ollama.com"),
            (1, "remote_model", "remote-name"),
        ):
            with self.subTest(index=index, field=key):
                fake = FakeOllama()
                fake.tags[index][key] = value
                code, _, stderr, rows, _ = self.run_cli(alternate=bool(index), fake=fake)
                self.assertEqual(code, 1)
                self.assertIn("cloud-backed model tag", stderr)
                self.assertEqual(rows, [])
                self.assertEqual(fake.requests, ["/api/status", "/api/tags"])

    def test_invalid_model_selection_prevents_generation(self):
        missing, same_digest, same_quantization = (FakeOllama() for _ in range(3))
        missing.tags.pop()
        same_digest.tags[1]["digest"] = same_digest.tags[0]["digest"]
        same_quantization.tags[1]["details"] = same_quantization.tags[0]["details"]
        for fake, diagnostic in (
            (missing, "valid local model tag required"),
            (same_digest, "different digest and quantization level"),
            (same_quantization, "different digest and quantization level"),
        ):
            with self.subTest(tags=fake.tags):
                code, _, stderr, rows, _ = self.run_cli(alternate=True, fake=fake)
                self.assertEqual(code, 1)
                self.assertIn(diagnostic, stderr)
                self.assertEqual(rows, [])
                self.assertEqual(fake.generated, [])


if __name__ == "__main__":
    unittest.main()
