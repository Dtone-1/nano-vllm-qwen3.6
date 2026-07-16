from collections.abc import Sequence

import torch

from nanovllm.kv_compression.events import KVCompressionRequest


def _validate_block_size(block_size: int):
    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size <= 0
    ):
        raise ValueError('block_size must be a positive integer')


def logical_position_to_slot(
    block_table: Sequence[int],
    logical_position: int,
    block_size: int,
) -> int:
    '''Map a physical-KV ordinal through a paged block table.'''
    _validate_block_size(block_size)
    if (
        not isinstance(logical_position, int)
        or isinstance(logical_position, bool)
        or logical_position < 0
    ):
        raise ValueError('logical_position must be a non-negative integer')
    logical_block = logical_position // block_size
    if logical_block >= len(block_table):
        raise IndexError('logical_position exceeds the block table')
    block_id = block_table[logical_block]
    if not isinstance(block_id, int) or isinstance(block_id, bool) or block_id < 0:
        raise ValueError('block table contains an invalid physical block ID')
    return block_id * block_size + logical_position % block_size


def logical_positions_to_slots(
    block_tables: torch.Tensor,
    logical_positions: torch.Tensor,
    *,
    block_size: int,
) -> torch.Tensor:
    '''Vectorized physical-KV ordinal to paged-cache slot mapping.'''
    _validate_block_size(block_size)
    if block_tables.ndim != 2 or logical_positions.ndim != 2:
        raise ValueError('block_tables and logical_positions must be 2-D')
    if block_tables.size(0) != logical_positions.size(0):
        raise ValueError('block table and position batch sizes must match')
    if block_tables.device != logical_positions.device:
        raise ValueError('block tables and positions must use the same device')
    if block_tables.dtype == torch.bool or logical_positions.dtype == torch.bool:
        raise TypeError('block tables and positions must use integer dtypes')
    if torch.is_floating_point(block_tables) or torch.is_floating_point(logical_positions):
        raise TypeError('block tables and positions must use integer dtypes')
    positions = logical_positions.to(dtype=torch.long)
    if positions.numel() == 0:
        return positions
    if torch.any(positions < 0):
        raise ValueError('logical positions must be non-negative')
    logical_blocks = torch.div(positions, block_size, rounding_mode='floor')
    if torch.any(logical_blocks >= block_tables.size(1)):
        raise IndexError('logical position exceeds the block table width')
    block_ids = block_tables.to(dtype=torch.long).gather(1, logical_blocks)
    if torch.any(block_ids < 0):
        raise ValueError('logical position maps to an invalid physical block')
    return block_ids * block_size + torch.remainder(positions, block_size)


def gather_paged_rows(
    cache: torch.Tensor,
    block_tables: torch.Tensor,
    logical_positions: torch.Tensor,
    *,
    block_size: int,
) -> torch.Tensor:
    if cache.ndim != 4:
        raise ValueError('cache must have shape [blocks, block_size, heads, dim]')
    if cache.size(1) != block_size:
        raise ValueError('cache block dimension does not match block_size')
    if cache.device != block_tables.device:
        raise ValueError('cache and block tables must use the same device')
    slots = logical_positions_to_slots(
        block_tables,
        logical_positions,
        block_size=block_size,
    )
    total_slots = cache.size(0) * block_size
    if slots.numel() and torch.any(slots >= total_slots):
        raise IndexError('physical slot exceeds the cache allocation')
    flat_cache = cache.reshape(total_slots, cache.size(2), cache.size(3))
    return flat_cache[slots]


def build_compaction_positions(
    request: KVCompressionRequest,
    keep_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(request, KVCompressionRequest):
        raise TypeError('request must be a KVCompressionRequest')
    if keep_indices.ndim != 1:
        raise ValueError('keep_indices must be one-dimensional')
    if keep_indices.dtype == torch.bool or torch.is_floating_point(keep_indices):
        raise TypeError('keep_indices must use an integer dtype')
    keep_indices = keep_indices.to(dtype=torch.long)
    if keep_indices.numel() != request.keep_tokens:
        raise ValueError('keep index count does not match the request budget')
    if keep_indices.numel():
        if torch.any(keep_indices < 0) or torch.any(
            keep_indices >= request.window_tokens
        ):
            raise ValueError('keep index lies outside the compression window')
        if not torch.equal(keep_indices, torch.sort(keep_indices).values):
            raise ValueError('keep_indices must be chronological')
        if torch.unique(keep_indices).numel() != keep_indices.numel():
            raise ValueError('keep_indices must be unique')
    if request.required_window_indices:
        required = torch.tensor(
            request.required_window_indices,
            dtype=torch.long,
            device=keep_indices.device,
        )
        if not torch.isin(required, keep_indices).all():
            raise ValueError('keep_indices must contain every required token')
    source_keep = keep_indices + request.window_start
    source_tail = torch.arange(
        request.window_end,
        request.source_kv_num_tokens,
        dtype=torch.long,
        device=keep_indices.device,
    )
    source_positions = torch.cat((source_keep, source_tail))
    destination_positions = torch.arange(
        request.window_start,
        request.new_kv_num_tokens,
        dtype=torch.long,
        device=keep_indices.device,
    )
    if source_positions.numel() != destination_positions.numel():
        raise RuntimeError('compaction source and destination lengths differ')
    return source_positions, destination_positions


def compact_paged_kv_(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    source_positions: torch.Tensor,
    destination_positions: torch.Tensor,
    *,
    block_size: int,
) -> None:
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError('K/V caches must have identical 4-D shapes')
    if k_cache.size(1) != block_size:
        raise ValueError('K/V cache block dimension does not match block_size')
    if block_table.ndim != 1:
        raise ValueError('block_table must be one-dimensional')
    if source_positions.ndim != 1 or destination_positions.ndim != 1:
        raise ValueError('source and destination positions must be 1-D')
    if source_positions.numel() != destination_positions.numel():
        raise ValueError('source and destination lengths must match')
    device = k_cache.device
    tensors = (v_cache, block_table, source_positions, destination_positions)
    if any(tensor.device != device for tensor in tensors):
        raise ValueError('all compaction tensors must use the cache device')
    if destination_positions.numel() != torch.unique(destination_positions).numel():
        raise ValueError('destination positions must be unique')
    if source_positions.numel() == 0:
        return

    source_slots = logical_positions_to_slots(
        block_table.unsqueeze(0),
        source_positions.unsqueeze(0),
        block_size=block_size,
    ).squeeze(0)
    destination_slots = logical_positions_to_slots(
        block_table.unsqueeze(0),
        destination_positions.unsqueeze(0),
        block_size=block_size,
    ).squeeze(0)
    if torch.unique(source_slots).numel() != source_slots.numel():
        raise ValueError('source positions map to duplicate physical slots')
    if torch.unique(destination_slots).numel() != destination_slots.numel():
        raise ValueError(
            'destination positions map to duplicate physical slots'
        )
    total_slots = k_cache.size(0) * block_size
    if torch.any(source_slots >= total_slots) or torch.any(
        destination_slots >= total_slots
    ):
        raise IndexError('compaction slot exceeds the cache allocation')

    flat_k = k_cache.reshape(total_slots, k_cache.size(2), k_cache.size(3))
    flat_v = v_cache.reshape(total_slots, v_cache.size(2), v_cache.size(3))
    gathered_k = flat_k.index_select(0, source_slots).clone()
    gathered_v = flat_v.index_select(0, source_slots).clone()
    flat_k.index_copy_(0, destination_slots, gathered_k)
    flat_v.index_copy_(0, destination_slots, gathered_v)


def compact_request_kv_(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    request: KVCompressionRequest,
    keep_indices: torch.Tensor,
    *,
    block_size: int,
) -> None:
    source_positions, destination_positions = build_compaction_positions(
        request, keep_indices
    )
    compact_paged_kv_(
        k_cache,
        v_cache,
        block_table,
        source_positions,
        destination_positions,
        block_size=block_size,
    )
