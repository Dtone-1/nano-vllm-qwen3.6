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
