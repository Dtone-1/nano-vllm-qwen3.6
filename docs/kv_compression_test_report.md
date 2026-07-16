# Dynamic KV Cache Compression Test Report

Date: 2026-07-16

## Verdict

All tests and regressions executable in the current CPU environment pass.
Three CUDA-specific tests are present and explicitly skipped. No GPU/model,
multi-rank TP, FlashAttention, Triton, CUDA Graph replay, multimodal forward or
performance result is claimed from this machine.

## Environment

```text
Shell/OS:      Windows PowerShell
Python:        3.11.9
PyTorch:       2.9.1+cpu
torch CUDA:    unavailable, device_count == 0
Visible GPU:   NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12227 MiB
Driver:        581.57
Model weights: documented Qwen3.5/Qwen3.6 paths absent
```

The driver can see the GPU, but the installed PyTorch build is CPU-only.

## Commands actually run

### Full CPU suite

```powershell
D:\software\python3.11.9\python.exe -m unittest discover -s tests -v
```

Result:

```text
PASS: 168 tests
OK (skipped=3)
```

The skipped tests are:

- `test_cuda_gqa_selection_matches_cpu`
- `test_cuda_noncontiguous_compaction_matches_cpu`
- `test_cuda_layer_runtime_compacts_and_emits_event`

Each skip reason is `CUDA is unavailable`.

### Static and CLI checks

```powershell
D:\software\python3.11.9\python.exe -m compileall -q nanovllm tests examples bench_kv_compression.py run_kv_compression_smoke.py test_mtp_spec_decode.py run_mtp_fast_decode.py test_state_rollback.py
D:\software\python3.11.9\python.exe run_kv_compression_smoke.py --help
D:\software\python3.11.9\python.exe bench_kv_compression.py --help
D:\software\python3.11.9\python.exe test_mtp_spec_decode.py --help
D:\software\python3.11.9\python.exe run_mtp_fast_decode.py --help
D:\software\python3.11.9\python.exe test_state_rollback.py --help
git diff --check
```

Result: all commands exited 0. Git reported only local LF/CRLF conversion
advisories, not whitespace errors.

### Environment probes

```powershell
D:\software\python3.11.9\python.exe -c 'import platform, torch; print(platform.python_version()); print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.device_count())'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
```

Result: the values recorded above.

## CPU coverage

The suite covers configuration validation, disabled behavior, logical/physical
length separation, TP serialization, rollback, Chunked Prefill, re-prefill,
one-time GDN slot reset, physical block allocation/release, shared-prefix
protection, non-contiguous blocks, periodic top-k, GQA/MQA SnapKV, per-layer
indices, Context metadata, MRoPE/vision routing, eager/graph selection logic,
rank return behavior, atomic event application, MTP precomputed batch commit,
capacity-failure atomicity, chunk rollback re-expansion, smoke/benchmark CLI,
JSON metrics and per-event token/block deltas.

These are CPU harnesses around unavailable kernel/model boundaries.

## CUDA unit tests not run here

Prerequisites: CUDA PyTorch, a working device, Triton and FlashAttention.

```bash
python -m unittest \
  tests.test_kv_compression_snapkv.SnapKVTests.test_cuda_gqa_selection_matches_cpu \
  tests.test_kv_compression_slots.PagedKVSlotTests.test_cuda_noncontiguous_compaction_matches_cpu \
  tests.test_kv_compression_runtime.KVCompressionRuntimeTests.test_cuda_layer_runtime_compacts_and_emits_event \
  -v
```

Acceptance: all three run without skips and pass.

## Real-model commands not run here

Use an ignored `artifacts/` directory or another external output path.

### Qwen3.5 text, compression disabled

```bash
CUDA_VISIBLE_DEVICES=0 python run_kv_compression_smoke.py \
  --model ~/huggingface/Qwen3.5-9B --devices 0 --tp 1 \
  --disable-vision --max-model-len 1024 \
  --max-batched-tokens 1024 --max-tokens 512 \
  --json-output artifacts/qwen35_kv_disabled.json
```

Acceptance: generation completes, compression is false and event count is 0.
Compare token IDs with the same pre-integration weights/runtime.

### Qwen3.5 text, compression enabled

```bash
CUDA_VISIBLE_DEVICES=0 python run_kv_compression_smoke.py \
  --model ~/huggingface/Qwen3.5-9B --devices 0 --tp 1 \
  --disable-vision --kv-compress --expect-compression \
  --kv-compress-period 16 --kv-compress-window-blocks 1 \
  --kv-compress-keep-ratio 0.5 --max-model-len 1024 \
  --max-batched-tokens 1024 --max-tokens 512 \
  --json-output artifacts/qwen35_kv_enabled.json
```

Acceptance: at least one event, strict token reduction per transition,
non-negative block release, continued decode after compression, and normal
completion.

### Text Chunked Prefill

```bash
LONG_PROMPT=$(python -c 'print(chr(120) * 1600)')
CUDA_VISIBLE_DEVICES=0 python run_kv_compression_smoke.py \
  --model ~/huggingface/Qwen3.5-9B --devices 0 --tp 1 \
  --disable-vision --prompt $LONG_PROMPT \
  --max-model-len 2048 --max-batched-tokens 128 --max-tokens 64 \
  --json-output artifacts/qwen35_chunked_prefill.json
```

Acceptance: prompt token count exceeds 128, multiple prefill steps complete,
then decode completes without logical/physical drift.

### Qwen3.5 multimodal

```bash
CUDA_VISIBLE_DEVICES=0 python run_kv_compression_smoke.py \
  --model ~/huggingface/Qwen3.5-9B --devices 0 --tp 1 \
  --image ~/image_demo.jpg --prompt 'Describe this image precisely.' \
  --kv-compress --expect-compression \
  --kv-compress-period 16 --kv-compress-window-blocks 1 \
  --max-model-len 4096 --max-batched-tokens 4096 --max-tokens 512 \
  --json-output artifacts/qwen35_mm_kv_enabled.json
```

The smoke script rejects the run with a clear required token count if the
processed multimodal prompt does not fit one prefill batch. Split vision-token
prefill is not claimed.

### Qwen3.6 TP=4 and graph recovery

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python run_kv_compression_smoke.py \
  --model ~/huggingface/Qwen3.6-27B-FP8 \
  --devices 0,1,2,3 --tp 4 --disable-vision \
  --kv-compress --expect-compression \
  --kv-compress-period 16 --kv-compress-window-blocks 1 \
  --max-model-len 2048 --max-batched-tokens 1024 --max-tokens 512 \
  --gpu-memory-utilization 0.85 \
  --json-output artifacts/qwen36_tp4_kv_enabled.json
```

Do not pass `--eager`: compression steps must bypass graphs; later ordinary
steps remain graph-eligible. The current BF16-resident dequantized checkpoint
path requires the multi-GPU memory class documented by the project.

### Existing MTP path with compression off

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python run_mtp_fast_decode.py \
  --model ~/huggingface/Qwen3.6-27B-FP8 \
  --devices 0,1,2,3 --tp 4 --draft-len 2 \
  --verify-mode graph --max-tokens 128 --compare-greedy
```

Acceptance: no scheduler/block invariant failure, rollback paths complete and
`greedy_match` is true under the project's existing tolerance.

### Reproducible paired benchmark

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python bench_kv_compression.py \
  --model ~/huggingface/Qwen3.6-27B-FP8 \
  --devices 0,1,2,3 --tp 4 --mode both --repeats 3 \
  --max-model-len 2048 --max-batched-tokens 1024 \
  --max-output-tokens 512 --gpu-memory-utilization 0.85 \
  --kv-compress-period 16 --kv-compress-window-blocks 1 \
  --kv-compress-keep-ratio 0.5 \
  --json-output artifacts/qwen36_kv_benchmark.json
```

It runs disabled/enabled engines sequentially with `max_num_seqs=1`, seed 0,
greedy sampling and EOS ignored. Output includes latency, TTFT, TPOT,
throughput, prefill/decode timing, physical KV tokens/blocks, peak used blocks,
event counts, per-event source/target/released values, and token equality/common
prefix. Compression-step time is synchronized end-to-end step time, not an
isolated kernel measurement.

## Unexecuted items and reasons

| Item | Status | Reason |
| --- | --- | --- |
| CUDA parity tests | Not run | Installed PyTorch is CPU-only |
| Triton store and FlashAttention runtime | Not run | CUDA kernel stack unavailable |
| Qwen3.5 text/multimodal | Not run | Weights absent; local memory unsuitable for documented runs |
| Qwen3.6 TP=4 | Not run | Four suitable GPUs and weights absent |
| Real NCCL event synchronization | Not run | Multi-GPU CUDA environment absent |
| Real CUDA Graph bypass/recovery | Not run | CUDA runtime and weights absent |
| Quality/performance benchmark | Not run | Same hardware/weight limitations |

No numerical GPU/model result is inferred from CPU tests.
