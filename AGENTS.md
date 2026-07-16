# Qwen3.6 KV Compression Integration Contract

This repository is the only writable repository for the KV compression
integration. The sibling `nano-vllm` and `nano-kvllm` repositories are
read-only references.

## Scope

- Integrate dynamic sparse KV-cache compression into this Qwen3.5/Qwen3.6
  fork without replacing its core files wholesale.
- Preserve dense Qwen3, Qwen3.5/Qwen3.6 hybrid attention, chunked prefill,
  Gated DeltaNet state, MRoPE and multimodal positions, tensor parallelism,
  CUDA Graph decode, and the existing MTP prototype when compression is off.
- Implement sparse token retention only. FP8 KV-cache quantization is out of
  scope.

## Required invariants

1. `Sequence.num_tokens` is the logical token timeline and never shrinks.
2. `Sequence.kv_num_tokens` is the number of physically stored full-attention
   KV tokens. It may shrink only after a completed compression event.
3. RoPE/MRoPE, EOS, maximum generation length, token history, vision
   positions, and GDN state use the logical timeline.
4. FlashAttention cache lengths and decode KV write slots use the physical KV
   timeline.
5. Every logical KV position is mapped through the request block table. Never
   derive a cross-block destination by incrementing an absolute physical slot.
6. Compression touches only full-attention KV layers. GDN recurrent and
   convolution state is never compacted.
7. Full-attention modules have explicit `kv_layer_index` and
   `num_kv_layers`; the last model layer is not assumed to be the last KV
   layer.
8. A request-level event is emitted only after every full-attention KV layer
   has compacted successfully. Blocks are released only after that event
   reaches the scheduler.
9. Shared prefix blocks are never modified in place. Prefix-cache
   hits/sharing are disabled while compression is enabled, and block
   exclusivity is checked before compaction.
10. MTP and KV compression are explicitly mutually exclusive in the first
    implementation.
11. A decode batch containing a real compression request runs eagerly. A
    later ordinary decode batch may return to the existing CUDA Graph path.
12. Compression is disabled by default and the disabled fast path must retain
    existing behavior.
13. Attention never mutates scheduler-owned `Sequence` objects. State crosses
    the boundary through explicit request and event dataclasses.
14. Per-layer keep indices may differ, but every layer for one request must
    produce the same new physical length.

## Change discipline

- Make the smallest local changes needed in `nanovllm/`, tests, benchmarks,
  README, and `docs/`.
- Do not modify sibling repositories, model weights, generated artifacts, or
  unrelated Qwen3.6/MTP code.
- Keep each milestone reviewable and commit it only after its focused tests,
  `git diff --check`, and `compileall` pass.
- Do not claim GPU, model, tensor-parallel, or quality validation that was not
  actually executed.

## Validation commands

Use the compatible local interpreter for CPU/static checks:

```powershell
D:\software\python3.11.9\python.exe -m unittest discover -s tests -v
D:\software\python3.11.9\python.exe -m compileall -q nanovllm tests examples
git diff --check
```

GPU/model commands and their prerequisites are maintained in
`docs/kv_compression_test_report.md` and
`docs/kv_compression_implementation_log.md`.
