# Dynamic KV Cache Compression Known Limitations

Date: 2026-07-16

## Functional scope

- This is sparse KV-token retention, not KV quantization or FP8 KV storage.
- Compression is decode-only. Prefill first materializes the original context.
- Only full-attention K/V caches are compacted. GatedDeltaNet recurrent and
  convolution state is intentionally unchanged.

## Compatibility restrictions

- Prefix-cache hits and sharing are disabled while compression is enabled.
  Copy-on-write is not implemented.
- `enable_mtp=True` and `kv_compress_enabled=True` are mutually exclusive.
- A compression-bearing decode step is eager. Ordinary later decode steps may
  use CUDA Graph replay; compression itself is not captured in a graph.
- Qwen3.6 FP8 weights are dequantized to BF16-resident shards. KV compression
  does not reduce model-weight memory and does not make the model fit the local
  12GB GPU.

## Preemption and capacity

- Preemption discards compressed physical KV and reconstructs the complete
  logical history. Per-layer selected-token maps are not persisted and there
  is no prefill-time recompression.
- Therefore, if logical history has grown beyond the raw KV capacity of all
  available blocks, a sequence that currently fits only because of compression
  may not be able to reallocate and re-prefill after preemption. The scheduler
  reports capacity failure; it does not silently truncate logical history.
- Multimodal smoke requires the processed image/text prompt to fit one prefill
  batch. Splitting one contiguous vision-token span across prefill chunks is an
  existing unsupported path and is explicitly rejected by the smoke entry.
  Text-only Chunked Prefill is covered separately.

## Memory behavior

- A successful event always reduces physical KV tokens, but the allocator can
  release only complete tail blocks. Same-block shrink returns zero blocks.
- Per-layer keep indices may differ; only the resulting request-level length
  is shared across layers.
- Compaction gathers temporary K/V tensors before overlapping writes. This is
  safe for paged/non-contiguous layouts but adds transient memory traffic.

## Performance and quality

- The layer runtime uses Python control flow and scalar `.item()` reads around
  dynamic selection. These may introduce GPU synchronization overhead; no
  fused compression kernel is implemented.
- Benchmark compression-step time is synchronized end-to-end model-step wall
  time, not isolated SnapKV/compaction kernel time.
- Sparse retention intentionally changes attention context. Greedy output may
  diverge from disabled output; token equality/common prefix is reported as an
  observation, not required for enabled mode.
- The benchmark is text-only and deliberately single-request
  (`max_num_seqs=1`) for reproducible paired runs. The smoke script supplies a
  separate multimodal entry.
- One keep ratio is measured per benchmark invocation; repeat the command for
  a ratio sweep.

## Current validation limits

- Installed PyTorch is `2.9.1+cpu`; CUDA, Triton and FlashAttention execution
  were unavailable.
- Qwen3.5/Qwen3.6 weights and a multi-GPU NCCL environment are absent.
- Real kernel parity, model output, multimodal forward, TP, CUDA Graph recovery
  and performance remain unverified here. Exact executable commands are in
  `kv_compression_test_report.md`.

## Operational status

This remains a research/learning inference engine, not a production serving
stack. Deployment should wait for the documented GPU/model regression matrix
on the intended hardware and software versions.
