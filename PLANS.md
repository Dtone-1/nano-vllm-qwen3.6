# KV Compression Integration Plan

Branch: `feat/qwen36-kv-compression`

Legend: `[x]` complete, `[>]` active, `[ ]` pending.

## Milestone A - baseline, difference map, and contract

- [x] Record all three repository commits and clean worktree state.
- [x] Identify target-only Qwen3.5/Qwen3.6, hybrid, vision, TP, graph and MTP
  architecture.
- [x] Audit the reference compression control flow and non-portable defects.
- [x] Run available baseline static checks and CLI parser checks.
- [x] Create and review the four engineering control documents.
- [x] Pass `git diff --check` and `compileall`, then commit:
  `docs: define qwen36 kv compression integration contract`.

## Milestone B - configuration and dual-length sequence state

- [x] Add disabled-by-default compression options and validation.
- [x] Reject MTP plus compression and explicitly disable prefix sharing.
- [x] Add serialized logical/physical KV length and transient request state.
- [x] Cover chunked-prefill and logical-length invariants.
- [x] Commit:
  `feat(kv-compress): add configuration and dual-length sequence state`.

## Milestone C - physical KV block management

- [>] Allocate decode blocks from projected physical KV length.
- [ ] Add exclusivity validation and event-time tail release.
- [ ] Preserve the original prefix-cache path while compression is disabled.
- [ ] Cover block boundaries, same-block shrink, and non-contiguous IDs.
- [ ] Commit:
  `feat(kv-compress): make block management use physical kv length`.

## Milestone D - policy, SnapKV, slots, and events

- [ ] Add immutable request/event dataclasses and exactly-once progress state.
- [ ] Add deterministic periodic/top-k pure policy.
- [ ] Add GQA/MQA-aware SnapKV selection with required tokens.
- [ ] Add block-table-based slot mapping and overlap-safe K/V compaction.
- [ ] Add CPU tests and CUDA-specific conditional tests.
- [ ] Commit:
  `feat(kv-compress): add snapkv policy and paged slot compaction`.

## Milestone E - context and decode metadata

- [ ] Carry projected physical lengths, block tables and requests in Context.
- [ ] Keep logical positions separate from physical slots/cache lengths.
- [ ] Keep TP request serialization identical across ranks.
- [ ] Add pure metadata construction tests.
- [ ] Commit:
  `feat(kv-compress): prepare decode metadata for compressed contexts`.

## Milestone F - full-attention integration

- [ ] Assign explicit indices to real KV layers.
- [ ] Store, score and compact only full-attention KV caches.
- [ ] Emit events only after all real KV layers complete.
- [ ] Preserve the disabled fast path and GDN state.
- [ ] Commit:
  `feat(kv-compress): integrate per-layer compression into full attention`.

## Milestone G - scheduler/model/engine event loop

- [ ] Schedule periodic eligible requests and propagate them to workers.
- [ ] Force eager for compression batches and restore graph eligibility.
- [ ] Return and apply events once on the control rank.
- [ ] Update physical state, then release tail blocks, then append logical
  sampled tokens.
- [ ] Cover duplicate, stale, failed, and multi-request event cases.
- [ ] Commit:
  `feat(kv-compress): close compression event loop and release blocks`.

## Milestone H - regression, restrictions, and documentation

- [ ] Run all CPU unit/regression tests.
- [ ] Verify disabled behavior, chunked prefill, hybrid metadata, vision/MRoPE
  metadata, graph-path selection, prefix rejection, and MTP rejection.
- [ ] Add executable CUDA/model regression commands with explicit skips.
- [ ] Update README, design source, implementation log, test report and known
  limits.
- [ ] Commit:
  `test(kv-compress): add integration regression coverage and docs`.

## Milestone I - reproducible benchmark and final audit

- [ ] Add disabled/enabled comparison benchmark with structured output.
- [ ] Report blocks/KV lengths, compression timing/events, TTFT, TPOT,
  throughput, latency and greedy quality comparison.
- [ ] Run every locally executable check without inventing model results.
- [ ] Independently audit the final diff for all invariants in `AGENTS.md`.
- [ ] Produce the final implementation report and clean-worktree evidence.
- [ ] Commit: `bench: add reproducible kv compression evaluation`.

## Baseline command matrix

```text
PASS  D:\software\python3.11.9\python.exe -m compileall -q <tracked Python paths>
PASS  default Python 3.13 compileall over the same 38 tracked Python files
PASS  each existing test_*.py command with --help
PASS  git diff --check
FAIL  D:\software\python3.11.9\python.exe -m pytest -q
      reason: pytest is not installed
FAIL  D:\software\python3.11.9\python.exe -m unittest discover -v
      reason: runtime dependency tqdm is not installed
FAIL  model smoke test with a deliberately missing path
      reason: transformers is not installed before model validation begins
```

The implementation will use `unittest` for new CPU coverage so pytest itself
is not a required project dependency.
