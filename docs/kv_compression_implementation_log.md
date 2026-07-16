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
