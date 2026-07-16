import math

import torch
import torch.nn.functional as F


def gqa_attention_logits(
    query: torch.Tensor,
    window_keys: torch.Tensor,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    '''Return per-query-head logits as [batch, kv_heads, groups, tokens].'''
    if query.ndim != 3:
        raise ValueError('query must have shape [batch, query_heads, head_dim]')
    if window_keys.ndim != 4:
        raise ValueError(
            'window_keys must have shape [batch, tokens, kv_heads, head_dim]'
        )
    if not query.is_floating_point() or not window_keys.is_floating_point():
        raise TypeError('query and window_keys must use floating-point dtypes')
    batch, num_query_heads, head_dim = query.shape
    key_batch, num_tokens, num_kv_heads, key_head_dim = window_keys.shape
    if batch != key_batch or head_dim != key_head_dim:
        raise ValueError('query and key batch/head dimensions must match')
    if (
        batch <= 0
        or num_query_heads <= 0
        or num_tokens <= 0
        or num_kv_heads <= 0
        or head_dim <= 0
    ):
        raise ValueError('SnapKV requires non-empty batch, tokens and heads')
    if num_query_heads % num_kv_heads != 0:
        raise ValueError(
            'GQA requires query heads to be divisible by KV heads: '
            f'{num_query_heads} % {num_kv_heads} != 0'
        )
    if scale is None:
        scale = head_dim ** -0.5
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError('attention scale must be positive and finite')

    groups = num_query_heads // num_kv_heads
    grouped_query = query.float().reshape(
        batch, num_kv_heads, groups, head_dim
    )
    keys_by_head = window_keys.float().permute(0, 2, 1, 3)
    return torch.einsum(
        'bhgd,bhld->bhgl', grouped_query, keys_by_head
    ) * float(scale)


def snapkv_token_scores(
    query: torch.Tensor,
    window_keys: torch.Tensor,
    *,
    smoothing_window: int = 1,
    scale: float | None = None,
) -> torch.Tensor:
    '''Return one current-query importance score per window token.'''
    if (
        not isinstance(smoothing_window, int)
        or isinstance(smoothing_window, bool)
        or smoothing_window <= 0
        or smoothing_window % 2 == 0
    ):
        raise ValueError('smoothing_window must be a positive odd integer')
    logits = gqa_attention_logits(query, window_keys, scale=scale)
    num_tokens = logits.size(-1)
    if smoothing_window > num_tokens:
        raise ValueError('smoothing_window cannot exceed the token window')

    # Softmax is intentionally evaluated independently for every query head
    # before GQA groups and KV heads are reduced.
    scores = torch.softmax(logits, dim=-1).mean(dim=(1, 2))
    if smoothing_window > 1:
        padding = smoothing_window // 2
        padded = F.pad(
            scores.unsqueeze(1),
            (padding, padding),
            mode='replicate',
        )
        scores = F.avg_pool1d(
            padded,
            kernel_size=smoothing_window,
            stride=1,
        ).squeeze(1)
    return scores


def _normalize_required_mask(
    required_mask: torch.Tensor | None,
    *,
    batch: int,
    num_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    if required_mask is None:
        return torch.zeros(
            (batch, num_tokens), dtype=torch.bool, device=device
        )
    if required_mask.dtype != torch.bool:
        raise TypeError('required_mask must have boolean dtype')
    if required_mask.ndim == 1:
        if required_mask.numel() != num_tokens:
            raise ValueError('one-dimensional required_mask has wrong length')
        required_mask = required_mask.unsqueeze(0).expand(batch, -1)
    elif required_mask.ndim == 2:
        if tuple(required_mask.shape) != (batch, num_tokens):
            raise ValueError('required_mask shape must match scores')
    else:
        raise ValueError('required_mask must be one- or two-dimensional')
    return required_mask.to(device=device)


def select_indices_from_scores(
    scores: torch.Tensor,
    *,
    keep_tokens: int,
    required_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    '''Select a stable chronological token subset from [batch, tokens].'''
    if scores.ndim != 2:
        raise ValueError('scores must have shape [batch, tokens]')
    batch, num_tokens = scores.shape
    if not scores.is_floating_point():
        raise TypeError('scores must use a floating-point dtype')
    if batch <= 0:
        raise ValueError('scores must contain at least one batch row')
    if (
        not isinstance(keep_tokens, int)
        or isinstance(keep_tokens, bool)
        or not 0 < keep_tokens <= num_tokens
    ):
        raise ValueError('keep_tokens must be in [1, num_tokens]')
    if not torch.isfinite(scores).all():
        raise ValueError('scores must be finite')
    required = _normalize_required_mask(
        required_mask,
        batch=batch,
        num_tokens=num_tokens,
        device=scores.device,
    )

    selected_rows = []
    all_indices = torch.arange(num_tokens, device=scores.device)
    for batch_index in range(batch):
        required_indices = all_indices[required[batch_index]]
        if required_indices.numel() > keep_tokens:
            raise ValueError('required tokens exceed the keep budget')
        remaining_indices = all_indices[~required[batch_index]]
        remaining_budget = keep_tokens - required_indices.numel()
        if remaining_budget:
            remaining_scores = scores[batch_index, remaining_indices]
            order = torch.argsort(
                remaining_scores,
                descending=True,
                stable=True,
            )
            chosen = remaining_indices[order[:remaining_budget]]
            selected = torch.cat((required_indices, chosen))
        else:
            selected = required_indices
        selected_rows.append(torch.sort(selected).values)
    return torch.stack(selected_rows, dim=0).to(dtype=torch.long)


def select_snapkv_indices(
    query: torch.Tensor,
    window_keys: torch.Tensor,
    *,
    keep_tokens: int,
    required_mask: torch.Tensor | None = None,
    smoothing_window: int = 1,
    scale: float | None = None,
) -> torch.Tensor:
    scores = snapkv_token_scores(
        query,
        window_keys,
        smoothing_window=smoothing_window,
        scale=scale,
    )
    return select_indices_from_scores(
        scores,
        keep_tokens=keep_tokens,
        required_mask=required_mask,
    )
