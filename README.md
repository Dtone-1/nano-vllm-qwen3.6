# Nano-vLLM Qwen3.5/Qwen3.6

A compact, readable inference engine based on `nano-vllm`, extended for Qwen3.5 hybrid
models and Qwen3.6 FP8 text-only inference experiments.

This repository is intended for learning how LLM inference engines work: tensor
parallelism, KV cache allocation, CUDA Graph decode, hybrid linear-attention state,
and quantized checkpoint loading are all implemented in a small codebase.

## What Works

- Qwen3 dense text models through the original Nano-vLLM path.
- Qwen3.5-9B BF16 text inference.
- Qwen3.5-9B multimodal smoke test through the local vision encoder path.
- Qwen3.6-27B-FP8 text-only inference on 4 x RTX 4090.
- Tensor parallelism for attention, MLP, vocabulary embedding/head, and GatedDeltaNet.
- CUDA Graph decode when `enforce_eager=False`.
- Optional decode-time dynamic sparse KV-cache compression with periodic
  top-k selection, GQA/MQA-aware SnapKV and paged block release.
- Rank-local FP8 checkpoint loading: each TP rank slices its shard and dequantizes only
  the shard it owns.
- Experimental Qwen3.6 MTP weight loading, single-step forward probe, and MTP-1
  draft/verify prototype.

## Current Limitations

- Qwen3.6-27B-FP8 is loaded as BF16 weights after FP8 block dequantization. Native FP8
  matmul kernels are not implemented here yet.
- Qwen3.6-27B-FP8 currently targets text-only inference. Use `enable_vision=False`.
- Qwen3.6-27B-FP8 was verified with `tensor_parallel_size=4` on 4 x RTX 4090. TP=2
  does not fit in 24GB cards with the current BF16-resident implementation.
- Loading Qwen3.6-27B-FP8 is slow because the original FP8 checkpoint is converted at
  startup. A pre-converted TP-sharded checkpoint would start faster.
- MTP is currently a prototype for weight loading, one-step draft-token probing, and
  MTP-1 accept-rate measurement. It does not provide decode speedup yet.
- KV compression is decode-only, disables prefix sharing, and is mutually
  exclusive with MTP.
- A preempted compressed request must re-prefill its complete logical history;
  this can fail if that uncompressed history exceeds total raw KV capacity.
- Split vision-token Chunked Prefill is unsupported. The multimodal smoke
  entry requires the processed prompt to fit one prefill batch.
- KV compression has CPU state/metadata coverage here, but no local real-model
  CUDA/TP/performance result because the installed PyTorch build is CPU-only.
- This is not a production serving stack. It is a research/learning implementation.

## Repository Layout

```text
nanovllm/
  engine/          scheduler, model runner, block/state managers
  kv_compression/  policy, events, metadata, SnapKV and paged compaction
  layers/          attention, linear layers, GatedDeltaNet, sampler
  models/          Qwen3 and Qwen3.5 model definitions
  utils/           checkpoint loader, FP8 dequant helpers, context utilities
examples/          original examples
run_text_qwen35_v2.py
run_text_qwen36_fp8.py
test_mtp_forward.py
test_mtp1_verify.py
test_mtp1_spec_decode.py
test_mtp_spec_decode.py
test_state_rollback.py
bench_qwen35_fixed.py
run_kv_compression_smoke.py
bench_kv_compression.py
docs/kv_compression_*.md
```

## Installation

Use Python 3.10-3.12 with CUDA-capable PyTorch. Real inference requires GPUs plus
`torch`, `triton`, and `flash-attn`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

If your environment already has PyTorch, Triton, and FlashAttention installed, the
editable install is enough.

## Model Download

Keep model weights outside the repository. The examples assume `~/huggingface`.

```bash
hf download Qwen/Qwen3.5-9B \
  --local-dir ~/huggingface/Qwen3.5-9B \
  --max-workers 8

hf download Qwen/Qwen3.6-27B-FP8 \
  --local-dir ~/huggingface/Qwen3.6-27B-FP8 \
  --max-workers 8
```

Do not commit model weights, generated caches, local images, or benchmark logs.

## Quick Start

Qwen3.5-9B text smoke test:

```bash
python run_text_qwen35_v2.py \
  --model ~/huggingface/Qwen3.5-9B \
  --tp 1
```

Qwen3.5-9B with 4-way tensor parallelism:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python run_text_qwen35_v2.py \
  --model ~/huggingface/Qwen3.5-9B \
  --tp 4
```

Qwen3.6-27B-FP8 text-only on 4 x RTX 4090:

```bash
python run_text_qwen36_fp8.py \
  --model ~/huggingface/Qwen3.6-27B-FP8 \
  --devices 0,1,2,3 \
  --tp 4
```

Disable CUDA Graph for debugging:

```bash
python run_text_qwen36_fp8.py --eager
```

Customize the prompt:

```bash
python run_text_qwen36_fp8.py \
  --prompt "你好，请用三句话介绍你自己。然后讲一个简短笑话。"
```

Qwen3.6 MTP single-step forward probe:

```bash
python test_mtp_forward.py \
  --model ~/huggingface/Qwen3.6-27B-FP8 \
  --devices 0,1,2,3 \
  --tp 4 \
  --top-k 5
```

Qwen3.6 MTP-1 draft/verify prototype:

```bash
python test_mtp1_verify.py \
  --model ~/huggingface/Qwen3.6-27B-FP8 \
  --devices 0,1,2,3 \
  --tp 4 \
  --max-tokens 64
```

Qwen3.6 MTP-1 speculative decode prototype with accept/reject state control:

```bash
python test_mtp1_spec_decode.py \
  --model ~/huggingface/Qwen3.6-27B-FP8 \
  --devices 0,1,2,3 \
  --tp 4 \
  --max-tokens 64
```

Use `--force-reject-attempt 1` to force one reject path and verify state rollback.

Qwen3.6 multi-token MTP speculative decode prototype with batch verify, greedy alignment, and overhead stats:

```bash
python test_mtp_spec_decode.py \
  --model ~/huggingface/Qwen3.6-27B-FP8 \
  --devices 0,1,2,3 \
  --tp 4 \
  --draft-len 4 \
  --verify-mode graph \
  --max-tokens 64
```

This prototype groups draft verification into batch-level accept/reject accounting. `--verify-mode graph` captures verify-length buckets 1-4 as CUDA graphs, so each verify call replays the internal sequential decode steps through one graph. This reduces Python/launch overhead, but it is not a fused parallel GDN verify kernel.

`--verify-mode chunk` is an experimental continuation-prefill verifier. It runs a chunk probe first, then restores the decode state and uses the trusted graph/eager verify path to make accept/reject and state-commit decisions so greedy output stays aligned. Chunk verify-length buckets 1-4 are captured as CUDA graphs when CUDA Graph is enabled. The raw chunk logits are still compared against the trusted path and may differ, so this mode is for studying chunk-verify semantics and overhead before a fused GDN chunk kernel.

Fast-path MTP decode benchmark without top-k/logit-diff probes:

```bash
python run_mtp_fast_decode.py \
  --model ~/huggingface/Qwen3.6-27B-FP8 \
  --devices 0,1,2,3 \
  --tp 4 \
  --draft-len 2 \
  --verify-mode graph \
  --max-tokens 128 \
  --compare-greedy
```

Draft length sweep:

```bash
python bench_mtp_draft_sweep.py \
  --model ~/huggingface/Qwen3.6-27B-FP8 \
  --devices 0,1,2,3 \
  --tp 4 \
  --draft-lens 1,2,3,4 \
  --verify-mode graph \
  --max-tokens 128
```

Decode-state rollback smoke test:

```bash
python test_state_rollback.py \
  --model ~/huggingface/Qwen3.6-27B-FP8 \
  --devices 0,1,2,3 \
  --tp 4
```

## API Example

```python
from nanovllm import LLM, SamplingParams

llm = LLM(
    "/path/to/model",
    tensor_parallel_size=1,
    enforce_eager=True,
)
params = SamplingParams(temperature=0.7, max_tokens=128)
outputs = llm.generate(["Hello, Nano-vLLM."], params)
print(outputs[0]["text"])
```

## Dynamic KV Cache Compression

Compression is disabled by default. Enable it through the normal `LLM`
constructor:

```python
from nanovllm import LLM, SamplingParams

llm = LLM(
    '/path/to/model',
    tensor_parallel_size=1,
    enforce_eager=False,
    kv_compress_enabled=True,
    kv_compress_period=16,
    kv_compress_topk=4,
    kv_compress_window_blocks=1,
    kv_compress_keep_ratio=0.5,
    kv_compress_smoothing_window=5,
    kv_compress_sink_tokens=1,
)
params = SamplingParams(temperature=0.0, max_tokens=512)
outputs = llm.generate(['Explain paged KV caching.'], params)
```

`kv_compress_period` is measured in decode scheduling steps.
`kv_compress_topk` limits selected rows per eligible batch. The fixed window is
`kv_compress_window_blocks * kvcache_block_size`; the keep count is the floor
of that window times `kv_compress_keep_ratio`. The smoothing window must be
positive and odd. `kv_compress_min_tokens=0` selects the safe default of sink
tokens plus one full window.

Compression-bearing batches run eagerly; a later ordinary decode may return
to CUDA Graph replay. Prefix sharing is disabled, and enabling MTP at the same
time raises a configuration error.

Text smoke test:

```bash
python run_kv_compression_smoke.py \
  --model ~/huggingface/Qwen3.5-9B --devices 0 --tp 1 \
  --disable-vision --kv-compress --expect-compression \
  --kv-compress-period 16 --kv-compress-window-blocks 1 \
  --max-model-len 1024 --max-tokens 512
```

Paired disabled/enabled benchmark:

```bash
python bench_kv_compression.py \
  --model ~/huggingface/Qwen3.5-9B --devices 0 --tp 1 \
  --mode both --repeats 3 --max-model-len 1024 \
  --max-output-tokens 512 --kv-compress-period 16 \
  --kv-compress-window-blocks 1 \
  --json-output artifacts/qwen35_kv_benchmark.json
```

See the [implementation report](docs/kv_compression_implementation_report.md),
[test report](docs/kv_compression_test_report.md), and
[known limitations](docs/kv_compression_known_limitations.md).

## Benchmarks

Qwen3.5 single-prompt timing helper:

```bash
python bench_qwen35_fixed.py \
  --model ~/huggingface/Qwen3.5-9B \
  --tp 4 \
  --max-tokens 256 \
  --repeats 3
```

Recent local smoke-test results on RTX 4090 hardware:

```text
Qwen3.6-27B-FP8, TP=4, CUDA Graph decode: Decode ~= 41 tok/s
Qwen3.5-9B, TP=4, CUDA Graph decode:       Decode ~= 98 tok/s
```

These are simple single-request smoke tests, not full serving benchmarks.

## Development Checks

Syntax check without model weights:

```bash
python -m unittest discover -s tests -v
python -m compileall -q nanovllm tests examples bench_kv_compression.py run_kv_compression_smoke.py
git diff --check
```

Useful runtime checks:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

## Open Source Notes

- The project is licensed under MIT. Keep the existing `LICENSE` file.
- `pyproject.toml` points at this fork and keeps a link to the original upstream
  project.
- Keep large artifacts outside git. `.gitignore` excludes common model/checkpoint files.
- Hardware assumptions should be included in issues/PRs when reporting inference results.

## Acknowledgements

This work builds on the original Nano-vLLM project by Xingkai Yu and keeps the MIT
license. The Qwen model weights are distributed separately by Qwen under their own
model terms.
