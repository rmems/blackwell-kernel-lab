#!/usr/bin/env python3
"""Run the supported cells of the local Ollama L1 ablation."""

import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess  # nosec B404 — only the fixed GPU probe below uses subprocess
import sys
import tempfile
import time


def api(port, path, payload=None, *, timeout=120):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        method, body = ("GET", None) if payload is None else ("POST", json.dumps(payload))
        connection.request(method, "/api/" + path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Ollama {path}: HTTP {response.status}")
        return json.load(response)
    finally:
        connection.close()


def headroom():
    executable = shutil.which("nvidia-smi")
    if not executable:
        raise FileNotFoundError("nvidia-smi is required for GPU preflight")
    # Pin the resolved binary separately so the entire argument list stays literal.
    output = subprocess.check_output(  # nosec B603 B607 — fixed argv, resolved binary, no shell
        ["nvidia-smi", "--query-gpu=uuid,compute_cap,memory.free", "--format=csv,noheader,nounits"],
        executable=executable, text=True, timeout=10,
    )
    lines = output.strip().splitlines()
    if len(lines) != 1:
        raise ValueError(f"requires exactly one GPU; found {len(lines)}")
    gpu, capability, free = (field.strip() for field in lines[0].split(","))
    if capability != "12.0" or int(free) < 2048:
        raise ValueError("requires one sm_120 GPU with at least 2048 MiB free")
    return gpu, int(free)


def residency(port, digest):
    models = api(port, "ps")["models"]
    if len(models) != 1:
        raise ValueError("the selected model must be the only loaded model")
    model = models[0]
    if model["digest"] != digest or model["size"] <= 0 or model["size_vram"] != model["size"]:
        raise ValueError("the pinned local model must be fully GPU resident")
    context = model["context_length"]
    if not isinstance(context, int) or isinstance(context, bool) or context < 1:
        raise ValueError("invalid resident model context length")
    return context


def response_timings(response):
    timings = {key: response[key] for key in ("prompt_eval_duration", "eval_duration", "load_duration")}
    # JSON booleans are not timing evidence, despite bool being an int subclass.
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0
           for value in timings.values()) or not timings["eval_duration"]:
        raise ValueError("invalid Ollama timing evidence")
    return timings


def generate(args, model, digest, prompt):
    gpu, before = headroom()
    response = api(args.port, "generate", {
        "model": model, "prompt": prompt, "raw": True, "stream": False, "keep_alive": "2m",
        "truncate": False, "shift": False,
        "options": {"num_ctx": args.context, "num_predict": args.output_tokens,
                    "num_gpu": -1, "temperature": 0, "seed": 8},
    })
    counts = (response["prompt_eval_count"], response["eval_count"])
    if response["done"] is not True or counts != (args.prompt_tokens, args.output_tokens):
        raise ValueError("unexpected prompt or generated token count")
    context = residency(args.port, digest)
    if sum(counts) > context:
        raise ValueError("prompt and generated tokens exceed the effective context")
    after_gpu, after = headroom()
    if after_gpu != gpu:
        raise ValueError("GPU identity changed during measurement")
    return dict(response_timings(response), gpu_uuid=gpu, free_mib_before=before, free_mib_after=after,
                context=context,
                prompt_tokens=response["prompt_eval_count"], output_tokens=response["eval_count"])


def unload(port, model, digest):
    api(port, "generate", {"model": model, "keep_alive": 0, "stream": False})
    deadline = time.monotonic() + 30
    while (remaining := deadline - time.monotonic()) > 0:
        models = api(port, "ps", timeout=remaining)["models"]
        if all(entry["digest"] != digest for entry in models):
            return
        time.sleep(min(0.2, remaining))
    raise ValueError(f"model did not unload within 30 seconds: {model}")


def measure(args, cell, model, digest, prompt, run):
    headroom()
    if api(args.port, "ps")["models"]:
        raise ValueError("use a dedicated idle Ollama server")
    try:
        generate(args, model, digest, "A\n" + prompt)
        sample = generate(args, model, digest, "B\n" + prompt)
    finally:
        unload(args.port, model, digest)
    return dict(sample, cell=cell, run=run, outcome="measured", model=model, digest=digest)


def publish(path, rows):
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        pending = Path(handle.name)
    try:
        with pending.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def require_local_inference(port):
    try:
        disabled = api(port, "status")["cloud"]["disabled"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("cannot verify Ollama cloud status via /api/status") from error
    if disabled is not True:
        raise ValueError("Ollama cloud must be disabled before sending prompts (OLLAMA_NO_CLOUD=1)")


def local_tag(tags, model):
    tag = tags.get(model, {})
    if not re.fullmatch(r"[0-9a-f]{64}", tag.get("digest", "")):
        raise ValueError(f"valid local model tag required: {model}")
    if tag.get("remote_host") or tag.get("remote_model"):
        raise ValueError(f"cloud-backed model tag is not allowed: {model}")
    return tag


def select_models(args):
    tags = {model["name"]: model for model in api(args.port, "tags")["models"]}
    chosen = [("A", args.model)]
    if args.alternate:
        chosen.append(("D", args.alternate))
    selected = {model: local_tag(tags, model) for _, model in chosen}
    if args.alternate:
        base = selected[args.model]
        alt = selected[args.alternate]
        if (base["digest"] == alt["digest"]
                or base["details"]["quantization_level"] == alt["details"]["quantization_level"]):
            raise ValueError("alternate must have a different digest and quantization level")
    return chosen, selected


# These settings follow the dedicated server's configuration.
UNAVAILABLE_CELLS = (
    {"cell": "B", "outcome": "unavailable", "reason": "Flash Attention follows server configuration"},
    {"cell": "C", "outcome": "unavailable", "reason": "CUDA graphs follows server configuration"},
)
DEFERRED_QUANTIZATION = {
    "cell": "D", "outcome": "deferred", "reason": "no alternate quantization supplied",
}


def comparison(rows):
    if len({row["context"] for row in rows}) != 1:
        raise ValueError("A/D comparison requires matching effective contexts")
    by_cell = {"A": [], "D": []}
    for row in rows:
        by_cell[row["cell"]].append(row["eval_duration"])
    # Twice each median is integral even for an even number of nanosecond samples.
    baseline, alternate = (
        statistics.median_low(values) + statistics.median_high(values)
        for values in (by_cell["A"], by_cell["D"])
    )
    saved = baseline - alternate
    return {"cell": "D", "outcome": "pass" if 10 * saved >= baseline else "no-go",
            "median_decode_reduction": saved / baseline}


def run(args):
    path = Path("results") / args.output
    if path.exists():
        raise ValueError(f"{path} already exists")
    prompt = args.prompt.read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("prompt must contain text")
    require_local_inference(args.port)
    chosen, tags = select_models(args)
    rows = []
    version = api(args.port, "version")["version"]
    prompt_digest = hashlib.sha256(("B\n" + prompt).encode()).hexdigest()
    for index in range(1, args.runs + 1):
        for cell, model in chosen:
            tag = tags[model]
            sample = measure(args, cell, model, tag["digest"], prompt, index)
            rows.append(dict(sample, engine_version=version,
                             quantization=tag["details"]["quantization_level"],
                             prompt_sha256=prompt_digest))
        chosen.reverse()
    if args.alternate:
        evidence = [*UNAVAILABLE_CELLS, *rows, comparison(rows)]
    else:
        evidence = [*UNAVAILABLE_CELLS, DEFERRED_QUANTIZATION, *rows]
    publish(path, evidence)
    print(path)


@contextmanager
def server_lock(port):
    lock_directory = Path.home() / ".blackwell-kernel-lab"
    lock_directory.mkdir(mode=0o700, exist_ok=True)
    lock_path = lock_directory / f"l1-ablation-{port}.lock"
    # Keep the file in place so every process locks the same file. The OS
    # releases the lock when the handle closes, including on process exit.
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"another ablation run is using Ollama port {port}") from error
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--alternate")
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--output", default="l1-kernel-ablation.jsonl")
    args = parser.parse_args()
    if args.runs < 3 or min(args.prompt_tokens, args.output_tokens) < 1:
        parser.error("at least three runs and positive token counts are required")
    if args.prompt_tokens + args.output_tokens > args.context or not 1 <= args.port <= 65535:
        parser.error("token counts must fit the context and port must be in 1–65535")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.jsonl", args.output):
        parser.error("output must be a JSONL basename")
    try:
        with server_lock(args.port):
            run(args)
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException, subprocess.SubprocessError) as error:
        print(f"L1 ablation: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
