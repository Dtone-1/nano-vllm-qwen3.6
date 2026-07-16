from dataclasses import dataclass

import torch

from nanovllm.kv_compression.events import (
    KVCompressionEvent,
    KVCompressionProgress,
)


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    state_indices: torch.Tensor | None = None
    kv_compression_progress: tuple[KVCompressionProgress, ...] = ()
    kv_compression_base_context_lens: torch.Tensor | None = None
    kv_compression_events: tuple[KVCompressionEvent, ...] = ()

    @property
    def has_kv_compression(self) -> bool:
        return bool(self.kv_compression_progress)

_CONTEXT = Context()


def get_context():
    return _CONTEXT


def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
    state_indices=None,
    kv_compression_progress=(),
    kv_compression_base_context_lens=None,
):
    global _CONTEXT
    if not isinstance(kv_compression_progress, tuple) or not all(
        isinstance(progress, KVCompressionProgress)
        for progress in kv_compression_progress
    ):
        raise TypeError(
            'kv_compression_progress must be a tuple of '
            'KVCompressionProgress values'
        )
    if is_prefill and kv_compression_progress:
        raise ValueError('KV compression progress is decode-only')
    if kv_compression_progress and kv_compression_base_context_lens is None:
        raise ValueError(
            'compression progress requires immutable base context lengths'
        )
    if (
        not kv_compression_progress
        and kv_compression_base_context_lens is not None
    ):
        raise ValueError(
            'base context lengths require compression progress'
        )
    if kv_compression_progress:
        if not isinstance(context_lens, torch.Tensor) or context_lens.ndim != 1:
            raise ValueError(
                'compression progress requires one-dimensional context_lens'
            )
        if (
            not isinstance(
                kv_compression_base_context_lens, torch.Tensor
            )
            or kv_compression_base_context_lens.ndim != 1
            or kv_compression_base_context_lens.shape != context_lens.shape
            or kv_compression_base_context_lens.dtype != context_lens.dtype
            or kv_compression_base_context_lens.device != context_lens.device
        ):
            raise ValueError(
                'base context lengths must match context_lens shape, dtype '
                'and device'
            )
        batch_indices = tuple(
            progress.request.batch_index
            for progress in kv_compression_progress
        )
        if len(set(batch_indices)) != len(batch_indices):
            raise ValueError(
                'compression progress contains duplicate batch indices'
            )
        if any(
            batch_index < 0 or batch_index >= context_lens.numel()
            for batch_index in batch_indices
        ):
            raise ValueError(
                'compression progress batch index exceeds context_lens'
            )
    _CONTEXT = Context(
        is_prefill=is_prefill,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        slot_mapping=slot_mapping,
        context_lens=context_lens,
        block_tables=block_tables,
        state_indices=state_indices,
        kv_compression_progress=kv_compression_progress,
        kv_compression_base_context_lens=(
            kv_compression_base_context_lens
        ),
    )


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
