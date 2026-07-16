# Dynamic KV Cache Compression Implementation Report

Status: implementation complete and CPU-regression verified. CUDA kernels,
real-model inference, TP execution and performance remain pending the hardware
and weights listed in the test report.

Date: 2026-07-16

## Scope and baselines

All writes were made in `nano-vllm-qwen3.6` on
`feat/qwen36-kv-compression`. The sibling repositories remained read-only.

| Role | Repository | Baseline commit |
| --- | --- | --- |
| Writable target | `nano-vllm-qwen3.6` | `c468d63a3d742478e10be38b4c4fb33bd745fb77` |
| Upstream behavior reference | `nano-vllm` | `bb823b3e06983d71485a8e1f23715ebd87d98ef8` |
| Compression reference | `nano-kvllm` | `a7d8069af1f4d575168f3a870046692de9e0034e` |

The feature implements sparse KV-token retention only. KV quantization is out
of scope.

## Result

The target now has a disabled-by-default dynamic compression path that:

- periodically selects eligible decode rows with a deterministic top-k policy;
- performs current-query, GQA/MQA-aware SnapKV scoring independently in every
  real full-attention layer;
- compacts K/V through each row's paged block table without assuming
  contiguous physical block IDs;
- emits one immutable event only after every real KV layer completes;
- validates the entire batch, updates physical state, releases only unused
  tail blocks, then appends sampled logical tokens;
- forces compression-bearing batches to eager execution while allowing later
  ordinary decode batches to return to CUDA Graph replay.

## Complete call chain

```text
Scheduler
  periodic candidate selection -> KVCompressionRequest
    -> ModelRunner.prepare_decode
       logical positions + physical slots/lengths + block tables
      -> Context
         immutable per-request/layer progress
        -> full-attention layer
           store current K/V -> SnapKV score -> paged compaction
          -> ModelRunnerOutput on rank 0
             sampled token IDs + completed KVCompressionEvent values
            -> Scheduler.postprocess
               whole-batch validation
              -> Sequence physical state update
              -> BlockManager tail release
              -> sampled logical token append
```

Attention never mutates scheduler-owned `Sequence` objects. State crosses the
boundary only through frozen request, progress and event records.

## Dual-length state model

| State | Meaning | Rule |
| --- | --- | --- |
| `num_tokens` | Complete logical token history | Monotonic; compression never decreases it |
| `num_cached_tokens` | Logical tokens not requiring ordinary prefill | Preserves chunked-prefill/re-prefill control flow |
| `kv_num_tokens` | Materialized full-attention KV entries | Grows after successful compute; shrinks only after a completed event |
| `kv_uncompressed_start` | Oldest position eligible for a future window | Advances after compression; resets when physical state is discarded |

The latest sampled token is logical but has no KV until its next decode call:

```text
RoPE/MRoPE position      = num_tokens - 1
physical KV write index = kv_num_tokens
FlashAttention length   = kv_num_tokens + 1
```

EOS, generation length, token history, MRoPE, vision positions and GDN state
use the logical timeline. Cache writes and attention lengths use the physical
timeline.

## One compression decode step

1. Scheduler projects post-store physical lengths, checks ownership, selects
   eligible rows and attaches monotonic request IDs.
2. ModelRunner maps logical positions and every physical ordinal separately.
   Any attached request forces the batch to eager execution.
3. Each full-attention layer stores the current K/V, selects its own keep
   indices, gathers before overlapping writes, then scatters retained window
   tokens and the untouched tail through the block table.
4. GDN recurrent/convolution state is not part of compaction.
5. After all explicit `kv_layer_index` values complete, rank 0 returns the
   request-level event.
6. Scheduler prevalidates all rows and immutable release plans.
7. It updates `kv_num_tokens`/frontier, releases complete unused tail blocks,
   and appends the sampled logical token.
8. The next ordinary decode uses the reduced physical length and may replay a
   captured graph.

## Preserved architecture and restrictions

| Area | Treatment |
| --- | --- |
| Dense Qwen3 | Existing path remains default with compression off |
| Qwen3.5/Qwen3.6 hybrid | Model-layer indices remain intact; only real full-attention modules receive contiguous KV indices |
| GatedDeltaNet | Never compacted; newly allocated/reused state slots are reset once on every TP rank before the first prefill chunk |
| Chunked prefill | Only scheduled, successfully computed tokens materialize; re-prefill excludes the pending completion token |
| MRoPE/vision | Positions use the logical history; Qwen3.5-family vision configuration routing is preserved |
| TP | Immutable metadata reaches every rank; each rank compacts its local head shard; only rank 0 returns events |
| CUDA Graph | Compression step is eager; later request-free decode remains graph-eligible |
| MTP | Preserved when compression is off; MTP and compression together are rejected |
| Prefix cache | Original path remains when compression is off; disabled under compression; the last materialized prefix block stays private |

The existing MTP manual-verify path was adapted to the dual-length contract:
precomputed batches commit through an explicit scheduler method, capacity
failure is block/state atomic, rollback snapshots include all new fields, and
chunk comparison re-allocates verify capacity after restoring a pre-expansion
snapshot.

## Major files

- `nanovllm/config.py`: options, derived budgets and compatibility checks.
- `nanovllm/engine/{sequence,block_manager,scheduler,model_runner,llm_engine}.py`:
  state, allocation, selection, metadata, TP/graph routing and event handoff.
- `nanovllm/utils/context.py`, `nanovllm/layers/attention.py`: explicit
  per-batch progress and store-compress-attend ordering.
- `nanovllm/kv_compression/`: events, policy, metadata, SnapKV, slots and
  layer-local runtime.
- `run_kv_compression_smoke.py`: text/multimodal state-transition smoke entry.
- `bench_kv_compression.py`: paired greedy benchmark with JSON output.
- `tests/test_kv_compression_*.py`: CPU regressions and conditional CUDA tests.

## Safety properties

- Shared, duplicate, unknown or cross-row-overlapping blocks fail before
  compaction/event application.
- Missing, duplicate, stale or mismatched events fail before batch mutation.
- Release plans execute only after Sequence physical state equals their target.
- Same-block shrink is valid and releases zero blocks.
- Preemption resets physical KV and GDN state, then reconstructs logical
  history without processing the pending completion token twice.
- EOS/max-token completion releases retained KV blocks and hybrid state slots.
- Disabled decode avoids linear membership scans over the free-block deque.

## Milestone history

```text
42172c6 docs: define qwen36 kv compression integration contract
4fa993a feat(kv-compress): add configuration and dual-length sequence state
af494e2 feat(kv-compress): make block management use physical kv length
b3783cb feat(kv-compress): add snapkv policy and paged slot compaction
8c1c01b feat(kv-compress): prepare decode metadata for compressed contexts
90fa5c1 feat(kv-compress): integrate per-layer compression into full attention
4906b34 feat(kv-compress): close compression event loop and release blocks
39d1f46 test(kv-compress): add executable model smoke runner
```

The final regression/documentation and benchmark commits are the last two
entries in the branch log.

## Verification status

All locally executable tests and static checks pass. Exact results and
unexecuted GPU/model commands are in `kv_compression_test_report.md`; operational
limits are in `kv_compression_known_limitations.md`.
