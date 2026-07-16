# KV Compression Integration Specification

Status: design source of truth, initialized for milestone A.

## Repository baselines

| Role | Repository | Branch | Commit | Initial state |
| --- | --- | --- | --- | --- |
| Writable target | `nano-vllm-qwen3.6` | `feat/qwen36-kv-compression` | `c468d63a3d742478e10be38b4c4fb33bd745fb77` | clean |
| Read-only upstream baseline | `nano-vllm` | `main` | `bb823b3e06983d71485a8e1f23715ebd87d98ef8` | clean |
| Read-only compression reference | `nano-kvllm` | `main` | `a7d8069af1f4d575168f3a870046692de9e0034e` | clean |

The target fork adds Qwen3.5/Qwen3.6 hybrid model support, Gated DeltaNet state
allocation, MRoPE and multimodal handling, rank-local FP8 checkpoint loading,
CUDA Graph decode and MTP verification prototypes. These are target
architecture, not code to replace.

The compression reference adds periodic candidate selection, current-query
SnapKV scoring, per-layer KV compaction and scheduler-side block release. Its
architecture is informative, but its core files are not copied because it
shortens `Sequence.num_tokens`, treats the last model layer as the last KV
layer, does not safely integrate MTP/prefix sharing, and contains a physical
slot continuity assumption in tail movement. Its periodic path also records
selected requests without reliably setting the flag used to force eager
execution, so a captured graph can bypass compression.

## State model

The target state model separates three counts:

- `num_tokens`: complete logical token history, including the current sampled
  token. It is monotonic.
- `num_cached_tokens`: logical tokens that do not require ordinary prefill.
  Existing chunked-prefill semantics remain intact.
- `kv_num_tokens`: full-attention KV entries physically materialized before
  the next model invocation. It is increased only after successful model
  computation and decreased only by an applied compression event.

A sampled token extends `num_tokens` but has no KV entry until it is consumed
by the next decode model call. Therefore decode metadata uses:

```text
logical RoPE/MRoPE position = num_tokens - 1
decode source token         = last_token
new KV logical slot         = kv_num_tokens
attention cache length      = kv_num_tokens + 1
```

If the decode step compresses after storing that token, the event's
`new_kv_num_tokens` already includes every retained entry from the just-run
step. Ordinary decode instead commits `kv_num_tokens += 1` after the model
call succeeds.

On preemption, physical KV and GDN state are released and
`kv_num_tokens/num_cached_tokens` reset. The full logical token history is
retained and re-prefilled. A compressed cache is never treated as a complete
uncompressed prefix for recomputation.

## Compression policy

Compression is decode-only and disabled by default. At configured decode
periods, the scheduler:

1. projects each request's post-store physical length;
2. filters running requests with sufficient total context and newly grown
   uncompressed tail;
3. rejects any request whose blocks are not exclusive;
4. ranks eligible requests deterministically and selects at most `topk`;
5. attaches an immutable request containing a unique ID, source length,
   compression window, keep budget, target length, and post-event tail length.

The compression window is a fixed number of physical KV tokens derived from
whole blocks. Global sink tokens before the window are preserved. The current
decode token is required when it falls inside the window. Tokens after the
window are preserved and moved immediately after the kept tokens.

SnapKV scoring is layer-local:

```text
current rotated Q [batch, query_heads, head_dim]
window K          [batch, window_tokens, kv_heads, head_dim]
GQA grouping      query_heads -> kv_heads
attention score   current Q against window K
head reduction    one importance value per token
optional smoothing
required indices + top-scoring indices
chronological sort
```

Different KV layers may select different positions, but the keep budget and
resulting physical length are request-level invariants.

## Paged slot mapping and compaction

All source and destination positions use:

```text
logical physical-context position
  -> logical block index
  -> offset within block
  -> block_table[logical block index]
  -> physical cache slot
```

Compaction first gathers K and V into temporary tensors, then writes the
gathered values to mapped destinations. This makes overlapping source and
destination ranges safe and supports non-contiguous physical block IDs.

## Decode compression timeline

1. Scheduler allocates space for the pending decode KV and attaches selected
   compression requests.
2. ModelRunner prepares logical positions, physical write slots, projected
   FlashAttention lengths, block tables, and request metadata.
3. The batch is forced to eager execution if any request is present.
4. Each full-attention layer stores the current K/V, scores its own window,
   compacts its own cache, and records layer completion.
5. The final actual KV layer emits one structured event per request after all
   KV layers have completed.
6. ModelRunner returns sampled token IDs and events after TP synchronization.
7. Scheduler validates and applies each event exactly once.
8. BlockManager trims only unused tail blocks and invalidates stale prefix
   hashes.
9. Scheduler appends sampled output tokens to the logical timeline.
10. The next ordinary decode uses the new physical length and may use CUDA
    Graph replay again.

## Compatibility decisions

- **Prefix cache:** prefix hits/sharing are disabled while compression is
  enabled. Before compression, every referenced block must have
  `ref_count == 1`. Copy-on-write is not implemented.
- **MTP:** `enable_mtp=True` with compression is a configuration error.
- **Hybrid/GDN:** only modules with full-attention K/V caches receive KV layer
  indices or compression calls. GDN state slots and rollback state are
  unchanged.
- **Chunked prefill:** only scheduled and successfully computed prefill tokens
  increase `kv_num_tokens`; unscheduled logical tokens do not.
- **MRoPE/vision:** positions continue to derive from the logical token
  timeline. Compression changes neither token IDs nor image position data.
- **Tensor parallelism:** every rank receives the same immutable request
  metadata and compacts its local KV-head shard. Only rank 0 returns events to
  the engine, after existing collectives have synchronized model execution.
- **CUDA Graph:** requests imply eager execution for exactly that decode
  batch. No dynamic compaction is expected to occur inside a previously
  captured graph.

## Planned file changes

- `nanovllm/config.py`: options, validation, prefix/MTP compatibility.
- `nanovllm/engine/sequence.py`: dual lengths and serialized transient state.
- `nanovllm/engine/block_manager.py`: physical allocation/release and
  exclusivity checks.
- `nanovllm/engine/scheduler.py`: periodic selection and event application.
- `nanovllm/engine/model_runner.py`: decode metadata, KV layer indexing,
  eager selection, structured return.
- `nanovllm/engine/llm_engine.py`: event handoff.
- `nanovllm/utils/context.py`: per-batch compression metadata and progress.
- `nanovllm/layers/attention.py`: full-attention-only compaction hook.
- `nanovllm/kv_compression/`: policy, SnapKV, slot mapping/compaction, events.
- `tests/`: CPU unit and regression coverage plus CUDA skips.
- `README.md`, benchmark entry point, implementation/test/final reports.

## Known validation limits at baseline

- The compatible Python 3.11 installation has no project runtime dependencies
  or test runner installed.
- The local machine exposes one RTX 5070 Ti Laptop GPU with 12 GB VRAM, but
  PyTorch/CUDA, Triton, FlashAttention and `nvcc` are absent.
- Qwen3.5/Qwen3.6 model weights are absent.
- The target README's Qwen3.6 validation requires four 24 GB GPUs while this
  implementation dequantizes FP8 weights into BF16.

CPU tests will avoid model weights and GPU-only imports where possible. Every
unexecuted hardware validation will have an exact command in the test report.
