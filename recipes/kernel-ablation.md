# Recipe: local kernel ablation (RM-1432)

**L1 kernel campaign:** measure engine CUDA flags and paths — Flash Attention,
CUDA graphs, and quantization — on **sm_120**.

## What L1 measures

| Lever | Engine CUDA primitive | Measurement focus |
|---|---|---|
| Quant (Q4 / MXFP4 / NVFP4) | Quantized weight/GEMM path | Fit and decode-bandwidth tradeoff |
| Flash Attention | Fused attention kernels | Prefill and KV-memory behavior |
| CUDA graphs | CUDA runtime capture/replay | Launch and short-decode behavior |

**Not:** writing new `.cu` yet. **Not:** FA4/B200/TMEM recipes. **sm_120 ≠
sm_100**; do not assume MIG or datacenter-only features.

## Cells

| Cell | Intent |
|---|---|
| A | Baseline engine defaults |
| B | FlashAttn on; if no independent flag exists, mark unavailable and record the engine default |
| C | CUDA graphs on; if no independent flag exists, mark unavailable and record the engine default |
| D | Alternate quant (MXFP4/NVFP4); if unavailable, mark deferred |

## Run with a local Ollama server

Use a dedicated, idle Ollama server on loopback with the model tags already
installed. Use Ollama with GGUF automatic fitting enabled. Set
`LLAMA_ARG_FIT_TARGET=2048` for the llama.cpp runner's free VRAM target
in MiB, alongside the scheduler reserve `OLLAMA_GPU_OVERHEAD=2147483648`
in bytes. Set these variables in the server's environment before it starts.

```bash
OLLAMA_NO_CLOUD=1 OLLAMA_GPU_OVERHEAD=2147483648 \
  LLAMA_ARG_FIT=on LLAMA_ARG_FIT_TARGET=2048 \
  LLAMA_ARG_N_GPU_LAYERS=auto ollama serve
```

The runner requires
`GET /api/status` to confirm that cloud access is disabled and rejects selected
tags that advertise a remote host or model before any generation request.
Pause GPU CI and schedule the benchmark outside training. The runner checks
for one sm_120 device and at least 2048 MiB free before and
after each generation request. It verifies the loaded digest and full GPU
residency through Ollama's running-model endpoint.
It requests automatic GPU-layer placement and disables prompt truncation and
context shifting so a sample must fit entirely in the loaded context.

Use a raw prompt file and set the expected prompt token count for the chosen
model, including the runner's two-character prefix. Choose a prompt and
output length that produce the same counts across both variants. Run from
the repository root with the following environment variables set.

```bash
python3 recipes/scripts/l1-kernel-ablation.py \
  --model "$BASE_TAG" --prompt "$PROMPT_FILE" \
  --prompt-tokens "$PROMPT_TOKENS" --output-tokens 16 \
  --output l1-kernel-ablation.jsonl
```

Add `--alternate "$ALT_TAG"` for cell D. Use another quantization of the same
source checkpoint and record that checkpoint and the Ollama server settings
alongside the run. The runner checks for distinct digests and quantization
levels. The runner records the loaded context reported by Ollama and requires
all A/D samples to share that effective context before issuing a verdict.
Cell D is `deferred` when omitted. Cells B and C are `unavailable`
through this runner because it uses the server's Flash Attention and CUDA
graph configuration for all requests.

Each model sample starts with a warmup request using an `A` prefix, then
measures the request with a `B` prefix. The runner waits for the model to
unload before moving on. Within one CLI invocation, the A/D order alternates
between measurement rounds, with three rounds by default. The runner uses a
per-port lock under `~/.blackwell-kernel-lab` to prevent concurrent ablation
runs by the same user even when they use different temporary directories.
Use a dedicated server to keep other clients from interfering. The runner
records raw engine durations in nanoseconds and requires a 10% median decode
time reduction for cell D to pass. A completed comparison with `no-go` still
writes its evidence and exits successfully. Check the last D row for the
decision. Invalid counts or failed preflight checks exit nonzero.

The runner atomically publishes `results/l1-kernel-ablation.jsonl` and rejects
an existing destination. Use a new basename for a repeat. See the
[Ollama generate API](https://docs.ollama.com/api/generate) for the timing fields.

CPU-only CLI regressions use fake GPU and Ollama responses and run in CPU CI:

```bash
python3 recipes/scripts/test_l1_kernel_ablation.py
```
