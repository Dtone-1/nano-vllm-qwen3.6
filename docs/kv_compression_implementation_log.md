# KV Compression Implementation Log

## Milestone A - 2026-07-16

### Completed

- Located and classified the writable target and two read-only reference
  repositories.
- Confirmed the target branch is `feat/qwen36-kv-compression` at `c468d63`.
- Confirmed all three initial worktrees were clean.
- Compared the target fork against upstream and identified its hybrid GDN,
  MRoPE, multimodal, TP, FP8 loading, CUDA Graph and MTP extensions.
- Traced the reference compression flow through configuration, scheduling,
  decode metadata, attention compaction, events and block release.
- Created the permanent repository contract, design source, execution plan and
  this log.

### Key decisions

- Use a strict logical/physical dual-length state; never copy the reference
  behavior that shrinks `num_tokens`.
- Treat sampled output tokens as logical but not physically cached until their
  next model invocation succeeds.
- Use immutable request/event dataclasses rather than context dictionaries or
  scheduler mutation from attention.
- Map every source and destination through the block table and gather before
  writing, because physical block IDs are not contiguous.
- Disable prefix sharing under compression and reject MTP plus compression.
- Force eager from the presence of real request metadata, not from a separate
  flag that can be left unset.
- Count and index only real full-attention KV layers.

### Reference defects explicitly not ported

- Compression shortens `Sequence.num_tokens`, mixing logical time with
  physical cache length.
- A tail destination is derived from `last_absolute_slot + 1`, which fails
  across non-contiguous physical blocks.
- The periodic selector does not reliably set the flag consulted by
  `run_model()` to force eager execution, allowing graph replay to bypass
  dynamic compaction.
- Event emission compares against total model layers instead of real KV
  layers.
- Prefix sharing, hybrid GDN state and MTP rollback are not integrated safely.

### Commands and real results

```text
git status --short --branch; git rev-parse HEAD
  PASS: target feat/qwen36-kv-compression, c468d63, clean
  PASS: upstream nano-vllm main, bb823b3, clean
  PASS: reference nano-kvllm main, a7d8069, clean

D:\software\python3.11.9\python.exe -m compileall -q ...
  PASS: nanovllm, examples and all tracked root Python entry points

git diff --check
  PASS: no whitespace errors

python <each existing test_*.py> --help
  PASS: all five CLI parsers

D:\software\python3.11.9\python.exe -m pytest -q
  NOT RUNNABLE: pytest is not installed

D:\software\python3.11.9\python.exe -m unittest discover -v
  NOT RUNNABLE AT BASELINE: importing the package requires missing tqdm
  (torch, transformers, triton, flash-attn, numpy and xxhash are also absent)
```

### Environment and unverified items

- Windows host, compatible Python 3.11.9 available; default Python 3.13.9 is
  outside the project's declared range.
- One RTX 5070 Ti Laptop GPU with 12 GB VRAM is visible through `nvidia-smi`.
- PyTorch CUDA runtime, Triton, FlashAttention and `nvcc` are absent.
- Qwen3.5 and Qwen3.6 weights are absent.
- GPU/model, multi-rank TP, CUDA Graph replay, multimodal inference and output
  quality remain unexecuted at this milestone. Exact commands will be kept in
  the final test report.

## Milestone B - 2026-07-16

### Completed

- Added disabled-by-default KV compression configuration fields:
  `kv_compress_enabled`, `kv_compress_period`, `kv_compress_topk`,
  `kv_compress_window_blocks`, `kv_compress_keep_ratio`,
  `kv_compress_smoothing_window`, `kv_compress_sink_tokens` and
  `kv_compress_min_tokens`.
- Added derived `kv_compress_window_tokens`, `kv_compress_keep_tokens`,
  `prefix_cache_enabled` and `num_kv_layers` state, and propagated the
  compression contract into the model text configuration.
- Validated option types and ranges, odd smoothing-window size, minimum
  compressible length, real full-attention KV-layer availability, and the
  mutual exclusion of MTP and compression. Prefix sharing is disabled for
  hybrid or compression-enabled configurations.
- Split logical sequence length from physical full-attention KV length with
  `kv_num_tokens`, `kv_uncompressed_start`, pending request state, exactly-once
  compression progress, physical KV block properties, commit/apply helpers and
  physical-state reset behavior.
- Replaced the active Sequence wire state with a versioned dictionary while
  retaining compatibility with legacy seven- and eight-item tuple states.
  Logical length, physical KV length and transient compression fields survive
  serialization without conflation.
- Updated Scheduler prefill/decode accounting so chunked prefill commits only
  KV entries actually computed, sampled tokens remain logical until the next
  successful decode call, and physical state is reset on preemption or finish.
- Added a re-prefill pending-token boundary test: after preemption and
  recomputation, physical KV remains at logical length minus one, and the next
  decode safely commits that pending token without exceeding logical length.
- Moved prefill-work calculation after block allocation so prefix-cache hits
  recompute the remaining work and physical KV length correctly. Compression
  configurations explicitly request allocation without prefix sharing.

### CPU environment

- Installed the CPU-only test dependencies for Python 3.11.9, including
  PyTorch `2.9.1+cpu`, Transformers `4.57.6`, pytest `9.1.1`, tqdm `4.68.4`,
  NumPy `2.4.6` and xxhash `3.8.1`.

### Commands and real results

```text
D:\software\python3.11.9\python.exe -m unittest discover -s tests -v
  PASS: 23/23 tests

D:\software\python3.11.9\python.exe -m compileall -q ...
  PASS: target Python sources and tests compile

git diff --check
  PASS: no whitespace errors
```

### Environment and unverified items

- These results cover the Milestone B CPU configuration, serialization,
  Sequence invariants and Scheduler state-accounting tests only.
- No GPU/model inference, CUDA Graph replay, FlashAttention, Triton,
  multi-rank TP, multimodal inference or output-quality result is claimed for
  this milestone. Those validations still require the CUDA runtime and model
  weights described in the final test plan.

## Milestone C - 2026-07-16

### Completed

- Reworked decode capacity checks and block allocation around the projected
  physical append length instead of logical sequence length. Crossing a block
  boundary after compression now allocates exactly the physical blocks needed
  for the scheduled work or pending decode token.
- Preserved the prefix-cache path while keeping the last allocated prefix block
  request-private. Full-block hashes are published only after the corresponding
  model computation succeeds, so an uncomputed append can never become a
  reusable prefix.
- Made prefix-disabled allocation create no hash entries. This is the path used
  by compression, and its post-compute hashing hook is a no-op.
- Added request-exclusive block validation and mutation-atomic capacity,
  block-table, ownership and hash-consistency checks. Validation failures leave
  the block table, free/used sets, reference counts and hash map unchanged.
- Added event-time tail release by explicit block-table IDs, including
  non-contiguous physical IDs, exact boundaries, same-block shrink and
  zero-length results. No contiguous-ID arithmetic is used.
- Invalidated hashes for every compaction source/destination block, including
  retained blocks, because compacted physical contents no longer represent the
  old logical prefix.
- Added clear allocation and scheduler errors when projected physical append
  capacity is unavailable, including the lone-request decode case.
- Tightened the `Sequence` compression-source contract: the source length must
  include every scheduled KV token, specifically the pending decode token.
  Committed-only and off-by-one source lengths are rejected before mutation.
- Added focused CPU regression coverage for physical append projection,
  successful-compute hash publication, disabled-prefix behavior, exclusivity,
  atomic failures, non-contiguous release, hash invalidation and boundary
  cases.

### Commands and real results

```text
D:\software\python3.11.9\python.exe -m unittest discover -s tests -v
  PASS: 43/43 tests

D:\software\python3.11.9\python.exe -m compileall -q ...
  PASS: target Python sources and tests compile

git diff --check
  PASS: no whitespace errors
```

### Environment and unverified items

- These results cover Milestone C CPU block-management, Sequence validation and
  Scheduler regression tests only.
- No GPU/model inference, CUDA Graph replay, FlashAttention, Triton,
  multi-rank TP, multimodal inference or output-quality result is claimed for
  this milestone. Those validations remain pending until the required CUDA
  runtime and model weights are available.

## Milestone D - 2026-07-16

### Completed

- Added immutable, slotted and pickle-safe `KVCompressionRequest`,
  `KVCompressionEvent` and `KVCompressionProgress` records. Request geometry,
  required-token coverage, strict shrink semantics and layer masks are
  validated at construction time.
- Added pure, idempotent progress transitions. A request-level event becomes
  available only after every real KV layer bit is complete and can be taken
  exactly once, without module-global mutable state.
- Added a deterministic decode-period/top-k policy. It filters shared or
  already-pending requests, uses the oldest eligible uncompressed frontier,
  preserves configured sink tokens and the post-window tail, requires the
  current decode token when it lies in the window, and allocates request IDs
  only for selected candidates.
- Added GQA/MQA-aware SnapKV scoring. Softmax is evaluated independently for
  each query head before query groups and KV heads are reduced, optional odd
  smoothing preserves score length, required indices consume the keep budget,
  stable ties prefer earlier tokens and output indices are chronological.
- Added physical-KV-ordinal to paged-cache-slot mapping for scalar and batched
  inputs. Every source and destination position is mapped independently through
  the block table; no contiguous physical block-ID assumption remains.
- Added overlap-safe K/V compaction by gather-and-clone before scatter. Prefix
  positions remain untouched, kept window tokens are followed by the complete
  tail, and non-contiguous block tables such as `[7, 23, 2, 41, 9]` are covered.
- Hardened the low-level compactor to reject missing required tokens, duplicate
  logical destinations and duplicate physical source/destination mappings.
  These checks prevent a caller error from silently discarding the current
  decode KV or aliasing two logical blocks.
- Added focused CPU coverage for request/event lifecycle, policy ordering,
  GQA/MQA math, stable selection, smoothing, non-contiguous slot mapping,
  same-block and exact-boundary layouts, overlap safety and K/V synchronization.
  Added conditional CUDA parity tests for GQA selection and non-contiguous
  compaction.

### Files added

```text
nanovllm/kv_compression/__init__.py
nanovllm/kv_compression/events.py
nanovllm/kv_compression/policy.py
nanovllm/kv_compression/snapkv.py
nanovllm/kv_compression/slots.py
tests/test_kv_compression_events.py
tests/test_kv_compression_policy.py
tests/test_kv_compression_snapkv.py
tests/test_kv_compression_slots.py
```

### Commands and real results

```text
D:\software\python3.11.9\python.exe -m unittest \
  tests.test_kv_compression_events tests.test_kv_compression_policy \
  tests.test_kv_compression_snapkv tests.test_kv_compression_slots -v
  PASS: 35 tests, 2 CUDA tests skipped because CUDA is unavailable

D:\software\python3.11.9\python.exe -m unittest discover -s tests -v
  PASS: 78 tests, 2 CUDA tests skipped because CUDA is unavailable

D:\software\python3.11.9\python.exe -m compileall -q nanovllm tests examples
  PASS

git diff --check
  PASS: no whitespace errors
```

### Environment and unverified items

- The two CUDA parity tests are present and executable but were skipped by
  `torch.cuda.is_available() == False` under the installed CPU-only PyTorch.
- This milestone validates pure selection and cache-movement mechanics. It does
  not yet claim that ModelRunner metadata, FlashAttention execution, CUDA Graph
  gating, TP synchronization or the scheduler event loop are integrated; those
  are the next milestones.
- No GPU/model, multi-rank TP, multimodal inference or output-quality result is
  claimed.

## Milestone E - 2026-07-16

### Completed

- Added frozen/slotted pure prefill and decode metadata records. Decode rows
  carry the logical RoPE/MRoPE position, physical KV write ordinal, projected
  FlashAttention cache length, mapped paged-cache slot, block table, hybrid
  state slot and optional immutable compression progress as distinct values.
- Added strict compression-enabled staging validation: exactly one scheduled
  decode token, projected physical length within the logical timeline, exact
  and unique block-table ownership, request/sequence/batch/source identity,
  monotonic request IDs and a request window no earlier than the sequence's
  current uncompressed frontier.
- Preserved the original compression-disabled decode calculations and staging
  path. A named regression test confirms the same logical position, context
  length, block table and last-token slot behavior.
- Updated `ModelRunner.prepare_decode()` so compression-enabled sequences write
  the new KV at `kv_num_tokens`, while model positions remain `len(seq) - 1`
  and FlashAttention sees `kv_num_tokens + 1`. Non-contiguous block IDs are
  mapped before staging.
- Extended `Context` with a tuple of immutable progress records and a cloned
  base-context-length tensor. Layer-local length updates cannot overwrite the
  request's source lengths, and reset removes all transient progress.
- Kept TP metadata deterministic through the existing `Sequence` pickle wire
  format. The scheduler-side and restored worker-side sequence produce equal
  batch metadata, including the request and real KV-layer count.
- Preserved hybrid state indexing and added a hard failure when a compression-
  enabled hybrid decode reaches ModelRunner without an allocated GDN state
  slot; `-1` can no longer silently alias the final state entry.
- Corrected Chunked Prefill key metadata. `cu_seqlens_k` now stops at the end
  of the scheduled/recomputed chunk instead of the full logical sequence, so
  FlashAttention cannot read allocated but uncomputed future KV entries.
- Kept old positional `set_context()` call sites compatible while validating
  decode-only compression metadata shape, dtype, device and batch indices.

### Files added or changed

```text
nanovllm/kv_compression/metadata.py
nanovllm/kv_compression/__init__.py
nanovllm/utils/context.py
nanovllm/engine/model_runner.py
tests/test_kv_compression_metadata.py
tests/test_kv_compression_context.py
```

### Commands and real results

```text
D:\software\python3.11.9\python.exe -m unittest \
  tests.test_kv_compression_metadata \
  tests.test_kv_compression_context -v
  PASS: 15/15 tests

D:\software\python3.11.9\python.exe -m unittest discover -s tests -v
  PASS: 93 tests, 2 CUDA tests skipped because CUDA is unavailable

D:\software\python3.11.9\python.exe -m compileall -q nanovllm tests examples
  PASS

git diff --check
  PASS: no whitespace errors
```

### Review findings fixed before commit

- Rejected a stale request whose window began before
  `kv_uncompressed_start`; matching source length and request ID alone were not
  sufficient to prevent recompressing an already-compressed prefix.
- Rejected missing hybrid state allocation before staging, preventing GDN
  state index `-1` from addressing the last state slot.

### Environment and unverified items

- Pure CPU tests verify the staging tensors and Context contents with a
  CPU-backed `ModelRunner` harness. No CUDA copy, FlashAttention kernel or
  model forward was executed.
- CUDA Graph eager bypass, layer-local cache compaction, structured event
  return and scheduler application remain intentionally assigned to Milestones
  F and G.
- No GPU/model, multi-rank TP, multimodal inference or output-quality result is
  claimed.

## Milestone F - 2026-07-16

### Completed

- Bound every allocated K/V cache tensor while indexing only the main language
  model's real full-attention layers. Dense Qwen layers receive contiguous
  indices; hybrid Qwen3.5/Qwen3.6 omits GDN layers; auxiliary MTP attention
  caches remain allocated for the disabled path but receive no compression
  index.
- Verified the configured main KV-layer count against the instantiated model
  before inference. Each bound attention module also receives the total real
  KV-layer count, compression enable flag and smoothing-window configuration.
- Added the layer-local compression runtime. After the existing Triton store,
  it gathers that layer's paged K window, scores the current rotated Q with
  GQA/MQA-aware SnapKV, enforces required indices, gathers K/V before writing,
  maps all positions through the request block table and updates only selected
  rows' physical cache lengths.
- Wired the full-attention order as `store K/V -> score/compact ->
  FlashAttention`. A CPU integration test uses the real compactor with a store
  stub and confirms the just-stored required current K/V is retained and the
  FlashAttention call observes the reduced `cache_seqlens`.
- Kept per-layer token choices independent while preserving the request-level
  target length. Tests use different queries in two real KV layers and confirm
  different kept positions followed by the same untouched tail.
- Replaced list-style event side effects with immutable Context tuples. Layer
  progress is idempotent, and an event is appended exactly once only when all
  real KV-layer bits are complete. Two requests across two KV layers emit two
  events only after the second layer.
- Preserved mixed batches: an unequal-length, unselected row remains byte-for-
  byte unchanged while another row with a non-contiguous block table compacts.
- Preserved the disabled Attention path and GDN state. Compression metadata
  reaching an unbound or auxiliary attention layer is a hard invariant error
  rather than silently skipping a real KV layer.
- Added a conditional CUDA test for the combined layer runtime in addition to
  the existing SnapKV and paged-compaction CUDA parity tests.

### Files added or changed

```text
nanovllm/kv_compression/runtime.py
nanovllm/engine/model_runner.py
nanovllm/layers/attention.py
nanovllm/utils/context.py
tests/test_kv_compression_attention.py
tests/test_kv_compression_runtime.py
tests/test_kv_compression_context.py
```

### Commands and real results

```text
D:\software\python3.11.9\python.exe -m unittest \
  tests.test_kv_compression_attention \
  tests.test_kv_compression_runtime -v
  PASS: 12 tests, 1 CUDA test skipped because CUDA is unavailable

D:\software\python3.11.9\python.exe -m unittest discover -s tests -v
  PASS: 105 tests, 3 CUDA tests skipped because CUDA is unavailable

D:\software\python3.11.9\python.exe -m compileall -q nanovllm tests examples
  PASS

git diff --check
  PASS: no whitespace errors
```

### Independent review

- No F-local tensor, shape, mapping, GQA/MQA, TP-head grouping or event-order
  blocker remained after review.
- The review confirmed that graph replay still bypasses Python compression and
  that `run()` does not yet extract events. Those are intentional Milestone G
  blockers and are not presented as completed behavior in this milestone.

### Environment and unverified items

- The real Triton store kernel, FlashAttention call chain and CUDA runtime were
  not executed. The Attention ordering test substitutes only unavailable GPU
  boundaries while exercising the real compression runtime between them.
- The combined CUDA layer test is present but skipped under CPU-only PyTorch.
- Full-loop scheduler selection, eager gating, TP control-rank event return,
  scheduler application and block release remain Milestone G work.
- No GPU/model, multi-rank TP, multimodal inference or output-quality result is
  claimed.

## Milestone G - 2026-07-16

### Completed

- Integrated periodic scheduler selection with projected post-store KV
  lengths, deterministic top-k ranking, request-exclusive block filtering and
  monotonic request IDs. Selected immutable requests remain part of the
  versioned Sequence wire state and therefore reach every TP worker unchanged.
- Added request-driven eager routing. Any decode batch containing real
  compression progress bypasses CUDA Graph replay, while the following
  ordinary batch may use the captured graph again. Graph block-table buffers
  are cleared before copying shorter post-compression tables so stale tail
  columns cannot survive replay.
- Added validated structured model output containing sampled token IDs and
  immutable completion events. Rank 0 returns this structure only when
  compression is enabled; TP workers retain their existing `None` return, and
  compression-disabled rank 0 retains the original token-list return type.
- Updated `LLMEngine.step()` to accept both the legacy list and structured
  output. Compression-enabled prefill carries an empty event tuple, and decode
  events are forwarded to Scheduler without changing existing throughput or
  finished-output accounting.
- Closed the scheduler transaction in two phases. It first validates the full
  token batch, every pending request/event field, unique IDs/rows, stale IDs,
  block ownership, exact source/target/frontier values, cross-row block
  overlap and every ordinary decode commit. It builds immutable block-release
  plans for every compressed row before any state is changed.
- Enforced the apply order `Sequence physical update -> block release ->
  sampled logical append`. A release plan is rejected unless
  `kv_num_tokens` already equals its target. The earlier low-level convenience
  path that could trim a block table while retaining the old physical length
  was removed.
- Made multi-row application atomic for all validated scheduler inputs.
  Missing, duplicate, unexpected, stale or mismatched events, invalid ordinary
  rows, shared/overlapping blocks and stale release plans fail before any
  Sequence or BlockManager mutation.
- Preserved lifecycle behavior around compression. EOS and `max_tokens`
  completion release retained KV blocks and hybrid state slots; preemption
  resets physical state, re-prefill reconstructs the logical history, and a
  later request receives a newer compression ID.

### Files added or changed

```text
nanovllm/engine/block_manager.py
nanovllm/engine/llm_engine.py
nanovllm/engine/model_runner.py
nanovllm/engine/scheduler.py
nanovllm/engine/sequence.py
nanovllm/kv_compression/__init__.py
nanovllm/kv_compression/events.py
tests/test_kv_compression_block_manager.py
tests/test_kv_compression_event_loop.py
tests/test_kv_compression_llm_engine.py
tests/test_kv_compression_model_runner.py
tests/test_kv_compression_scheduler_state.py
tests/test_kv_compression_sequence.py
```

### Commands and real results

```text
D:\software\python3.11.9\python.exe -m unittest discover -s tests -v
  PASS: 139 tests, 3 CUDA tests skipped because CUDA is unavailable

D:\software\python3.11.9\python.exe -m compileall -q nanovllm tests examples
  PASS

git diff --check
  PASS: no whitespace errors

git -C ..\nano-vllm status --short --branch
git -C ..\nano-kvllm status --short --branch
  PASS: both read-only reference repositories remain clean
```

### Independent review

- Graph/TP review found no blocker in eager routing, later graph replay,
  structured rank-0 return, TP-worker behavior or disabled compatibility.
  Additional CPU tests were added for disabled list return, rank-1 `None`
  return and structured prefill handoff.
- Transaction review initially found two blockers: an unsafe direct release
  wrapper and missing ordinary-row preflight in mixed batches. Both were fixed
  and independently re-audited. Focused tests prove release ordering and that
  an invalid ordinary row cannot partially commit an earlier compressed row.

### Environment and unverified items

- CPU tests exercise the complete request/event/block state machine, but the
  real CUDA eager compression step followed by CUDA Graph replay has not run.
- TP request serialization and worker return behavior are covered with CPU
  harnesses; an actual multi-process NCCL compression run remains unexecuted.
- No real Triton store, FlashAttention kernel, model weights, multimodal model
  forward, performance measurement or output-quality comparison is claimed.
  Exact executable commands are assigned to Milestones H and I.

## Milestone H - 2026-07-16

### Completed

- Added executable architecture regressions for hybrid model-layer versus KV-
  layer indices, Qwen3.5-family vision routing and logical MRoPE positions
  after physical compression.
- Added final disabled-path regressions for prefix behavior, graph selection,
  TP serialization, MTP manual verification, rollback and state-slot reuse.
- Corrected re-prefill so the pending completion token is excluded from
  prefill and consumed exactly once by decode. The last materialized prefix
  block remains private even when a pending token occupies a later block.
- Added a serialized one-shot GDN state-slot reset. Every TP rank clears a
  newly allocated/reused slot before the first prefill chunk; later chunks keep
  accumulated state.
- Replaced the MTP prototype's unscheduled repeated `postprocess()` calls with
  an explicit precomputed-decode commit boundary. Token/capacity validation,
  extra-block trimming and insufficient-capacity failure are atomic.
- Restored chunk-verify capacity after rollback to a pre-expansion scheduler
  snapshot, including cross-block verification ranges.
- Removed disabled decode's linear membership scan over the free-block deque.
- Hardened the multimodal smoke entry to reject unsupported split vision-token
  prefill rather than reporting an unsafe run as validation.
- Added the implementation report, test report, known-limitations report and
  README configuration/command documentation.

### Independent audit findings fixed

- MTP precomputed token commits had lost the new scheduled/physical contract.
- Rollback snapshots omitted physical/compression state.
- Re-prefill processed the pending completion token twice, which would advance
  GDN state twice.
- Reused GDN slots retained stale recurrent/convolution state.
- MTP capacity errors could partially mutate block geometry.
- Chunk comparison restored block state without restoring verify capacity.
- A fully cached re-prefill could rewrite the last shared prefix block.
- Disabled block validation performed repeated linear scans of the free deque.
- Finishing-step smoke metrics observed post-deallocation zero rather than the
  event's compressed target.

### Commands and real results

```text
D:\software\python3.11.9\python.exe -m unittest discover -s tests -v
  PASS: 168 tests, 3 CUDA tests skipped because CUDA is unavailable

D:\software\python3.11.9\python.exe -m compileall -q ...
  PASS

run_kv_compression_smoke.py --help
test_mtp_spec_decode.py --help
run_mtp_fast_decode.py --help
test_state_rollback.py --help
  PASS

git diff --check
  PASS: no whitespace errors; Windows line-ending advisories only
```

### Environment and unverified items

- Installed PyTorch is `2.9.1+cpu`; real CUDA kernels, TP, graph replay and
  model forward remain unexecuted.
- Multimodal static routing is covered, but split vision-token prefill is an
  explicit known limitation. The smoke command requires one-batch vision
  prefill.
- Exact model/GPU commands and acceptance criteria are in the test report.

## Milestone I - 2026-07-16

### Completed

- Added `bench_kv_compression.py`, a CPU-safe lazy-import benchmark that runs
  compression-disabled and enabled engines sequentially.
- Fixed seed 0, greedy temperature 0, ignored EOS and `max_num_seqs=1` make
  paired output comparison reproducible.
- Added latency, TTFT, TPOT, throughput, prefill/decode timing, physical KV
  token/block min/max/final values, peak used blocks, event/step counts and
  synchronized compression-step time.
- Added exact per-event source/target/discarded KV tokens, source/target/
  released blocks and new frontier records.
- Added pairwise exact-token, common-prefix, first-mismatch and metric-delta
  output plus JSON persistence and repeat summaries.
- Added parser, aggregation, transition, cleanup and output regression tests.
- Performed a final independent code audit over logical/physical state,
  non-contiguous block mapping, sharing, KV-layer completion, graph/TP event
  routing, release order, GDN, MRoPE, MTP and disabled performance. No code
  blocker remains.
- Confirmed both read-only reference repositories remain clean.

### Known final limitation

If a compressed sequence's logical history grows beyond total raw KV-block
capacity, preemption can make it impossible to reallocate and re-prefill the
full uncompressed history. The implementation preserves logical history and
reports capacity failure; it does not persist per-layer selections or compress
during prefill. This is documented rather than hidden.

### Commands and real results

```text
bench_kv_compression.py --help
  PASS

D:\software\python3.11.9\python.exe -m unittest discover -s tests -v
  PASS: 168 tests, 3 CUDA tests skipped

compileall and git diff --check
  PASS

git status on nano-vllm and nano-kvllm
  PASS: both references clean
```

No benchmark number was generated because CUDA-capable PyTorch, model weights
and suitable multi-GPU memory are absent. The executable command and expected
JSON fields are in the test report.
