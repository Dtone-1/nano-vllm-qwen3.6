import torch

from nanovllm.kv_compression.events import (
    KVCompressionEvent,
    KVCompressionProgress,
    mark_kv_layer_complete,
    take_completed_event,
)
from nanovllm.kv_compression.slots import (
    compact_request_kv_,
    gather_paged_rows,
)
from nanovllm.kv_compression.snapkv import select_snapkv_indices


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'{name} must be an integer')
    if value < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return value


def _kv_cache_modules(module) -> tuple[object, ...]:
    return tuple(
        child
        for child in module.modules()
        if hasattr(child, 'k_cache') and hasattr(child, 'v_cache')
    )


def bind_kv_cache_layers(
    model,
    kv_cache: torch.Tensor,
    *,
    expected_num_kv_layers: int,
    compression_enabled: bool,
    smoothing_window: int,
) -> tuple[int, int]:
    '''Bind cache tensors and identify only main-model full-attention layers.'''
    _require_int(
        'expected_num_kv_layers', expected_num_kv_layers, minimum=1
    )
    _require_int('smoothing_window', smoothing_window, minimum=1)
    if smoothing_window % 2 == 0:
        raise ValueError('smoothing_window must be odd')
    if not isinstance(compression_enabled, bool):
        raise TypeError('compression_enabled must be a boolean')
    if not isinstance(kv_cache, torch.Tensor) or kv_cache.ndim != 6:
        raise ValueError(
            'kv_cache must have shape [2, layers, blocks, block, heads, dim]'
        )
    if kv_cache.size(0) != 2:
        raise ValueError('kv_cache first dimension must contain K and V')

    all_modules = _kv_cache_modules(model)
    main_root = getattr(model, 'model', model)
    main_modules = _kv_cache_modules(main_root)
    if len(main_modules) != expected_num_kv_layers:
        raise RuntimeError(
            'configured KV-layer count does not match the main model: '
            f'{expected_num_kv_layers} != {len(main_modules)}'
        )
    if kv_cache.size(1) != len(all_modules):
        raise ValueError(
            'allocated KV cache layer count does not match cache modules: '
            f'{kv_cache.size(1)} != {len(all_modules)}'
        )

    main_indices = {
        id(module): layer_index
        for layer_index, module in enumerate(main_modules)
    }
    for cache_index, module in enumerate(all_modules):
        kv_layer_index = main_indices.get(id(module))
        module.k_cache = kv_cache[0, cache_index]
        module.v_cache = kv_cache[1, cache_index]
        module.kv_layer_index = kv_layer_index
        module.num_kv_layers = len(main_modules)
        module.kv_compress_enabled = (
            compression_enabled and kv_layer_index is not None
        )
        module.kv_compress_smoothing_window = smoothing_window
    return len(main_modules), len(all_modules)


def _required_mask(
    progress: KVCompressionProgress,
    *,
    device: torch.device,
) -> torch.Tensor:
    request = progress.request
    mask = torch.zeros(
        request.window_tokens,
        dtype=torch.bool,
        device=device,
    )
    if request.required_window_indices:
        indices = torch.tensor(
            request.required_window_indices,
            dtype=torch.long,
            device=device,
        )
        mask[indices] = True
    return mask


def _append_event(context, event: KVCompressionEvent):
    existing_events = context.kv_compression_events
    if not isinstance(existing_events, tuple) or not all(
        isinstance(value, KVCompressionEvent) for value in existing_events
    ):
        raise TypeError(
            'Context.kv_compression_events must be a tuple of events'
        )
    if any(value.request_id == event.request_id for value in existing_events):
        raise RuntimeError('compression event was emitted more than once')
    context.kv_compression_events = existing_events + (event,)


def compress_attention_kv_layer_(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    context,
    kv_layer_index: int,
    num_kv_layers: int,
    smoothing_window: int,
    scale: float,
) -> int:
    '''Compress selected requests in one real full-attention KV layer.'''
    _require_int('kv_layer_index', kv_layer_index)
    _require_int('num_kv_layers', num_kv_layers, minimum=1)
    _require_int('smoothing_window', smoothing_window, minimum=1)
    if kv_layer_index >= num_kv_layers:
        raise ValueError('kv_layer_index exceeds the real KV-layer count')
    if context.is_prefill:
        if context.kv_compression_progress:
            raise RuntimeError('KV compression progress is decode-only')
        return 0
    progress_values = context.kv_compression_progress
    if not progress_values:
        return 0
    if not isinstance(progress_values, tuple) or not all(
        isinstance(progress, KVCompressionProgress)
        for progress in progress_values
    ):
        raise TypeError('Context contains invalid compression progress')
    if query.ndim != 3:
        raise ValueError('decode query must have shape [batch, heads, dim]')
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError('K/V caches must have identical 4-D shapes')
    if query.device != k_cache.device or v_cache.device != k_cache.device:
        raise ValueError('query and K/V caches must use the same device')
    if context.context_lens is None or context.block_tables is None:
        raise RuntimeError('compression requires decode cache metadata')
    if context.kv_compression_base_context_lens is None:
        raise RuntimeError('compression requires immutable base context lengths')
    if any(
        tensor.device != k_cache.device
        for tensor in (
            context.context_lens,
            context.block_tables,
            context.kv_compression_base_context_lens,
        )
    ):
        raise ValueError(
            'query, caches and compression metadata must use one device'
        )
    if query.size(0) != context.context_lens.numel():
        raise ValueError('query batch size does not match context lengths')
    if context.block_tables.size(0) != query.size(0):
        raise ValueError('block-table batch size does not match query')
    if k_cache.size(1) <= 0:
        raise ValueError('KV cache block size must be positive')

    progress_list = list(progress_values)
    compressed = 0
    layer_bit = 1 << kv_layer_index
    for progress_index, progress in enumerate(progress_values):
        if progress.num_kv_layers != num_kv_layers:
            raise ValueError(
                'progress KV-layer count does not match the attention module'
            )
        if progress.completed_layer_mask & layer_bit:
            continue
        request = progress.request
        batch_index = request.batch_index
        if not 0 <= batch_index < query.size(0):
            raise ValueError('compression request batch index is invalid')
        base_context_len = int(
            context.kv_compression_base_context_lens[batch_index].item()
        )
        if base_context_len != request.source_kv_num_tokens:
            raise ValueError(
                'compression request source does not match base context length'
            )

        block_table = context.block_tables[batch_index]
        window_positions = torch.arange(
            request.window_start,
            request.window_end,
            dtype=torch.long,
            device=k_cache.device,
        )
        window_keys = gather_paged_rows(
            k_cache,
            block_table.unsqueeze(0),
            window_positions.unsqueeze(0),
            block_size=k_cache.size(1),
        )
        keep_indices = select_snapkv_indices(
            query[batch_index:batch_index + 1],
            window_keys,
            keep_tokens=request.keep_tokens,
            required_mask=_required_mask(
                progress,
                device=query.device,
            ),
            smoothing_window=smoothing_window,
            scale=scale,
        ).squeeze(0)
        compact_request_kv_(
            k_cache,
            v_cache,
            block_table,
            request,
            keep_indices,
            block_size=k_cache.size(1),
        )
        context.context_lens[batch_index] = request.new_kv_num_tokens
        updated_progress = mark_kv_layer_complete(
            progress,
            kv_layer_index,
        )
        updated_progress, event = take_completed_event(updated_progress)
        progress_list[progress_index] = updated_progress
        context.kv_compression_progress = tuple(progress_list)
        if event is not None:
            _append_event(context, event)
        compressed += 1
    return compressed
