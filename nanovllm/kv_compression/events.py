from dataclasses import dataclass, replace


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'{name} must be an integer')
    if value < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return value


@dataclass(frozen=True, slots=True)
class KVCompressionRequest:
    request_id: int
    seq_id: int
    batch_index: int
    source_kv_num_tokens: int
    window_start: int
    window_end: int
    keep_tokens: int
    required_window_indices: tuple[int, ...]
    new_kv_num_tokens: int
    new_kv_uncompressed_start: int

    @property
    def window_tokens(self) -> int:
        return self.window_end - self.window_start

    def __post_init__(self):
        _require_int('request_id', self.request_id)
        _require_int('seq_id', self.seq_id)
        _require_int('batch_index', self.batch_index)
        _require_int(
            'source_kv_num_tokens',
            self.source_kv_num_tokens,
            minimum=1,
        )
        _require_int('window_start', self.window_start)
        _require_int('window_end', self.window_end)
        _require_int('keep_tokens', self.keep_tokens, minimum=1)
        _require_int('new_kv_num_tokens', self.new_kv_num_tokens)
        _require_int(
            'new_kv_uncompressed_start',
            self.new_kv_uncompressed_start,
        )

        if not self.window_start < self.window_end:
            raise ValueError('compression window must be non-empty')
        if self.window_end > self.source_kv_num_tokens:
            raise ValueError(
                'compression window must be within the source KV context'
            )
        if self.keep_tokens >= self.window_tokens:
            raise ValueError(
                'keep_tokens must strictly shorten the compression window'
            )
        if not isinstance(self.required_window_indices, tuple):
            raise TypeError('required_window_indices must be a tuple')
        previous_index = -1
        for index in self.required_window_indices:
            _require_int('required_window_indices item', index)
            if index >= self.window_tokens:
                raise ValueError(
                    'required_window_indices must be within the window'
                )
            if index <= previous_index:
                raise ValueError(
                    'required_window_indices must be strictly increasing'
                )
            previous_index = index
        if len(self.required_window_indices) > self.keep_tokens:
            raise ValueError(
                'keep_tokens must cover every required window index'
            )

        current_position = self.source_kv_num_tokens - 1
        if self.window_start <= current_position < self.window_end:
            current_window_index = current_position - self.window_start
            if current_window_index not in self.required_window_indices:
                raise ValueError(
                    'the current decode token must be required when it is '
                    'inside the compression window'
                )

        expected_new_kv_num_tokens = (
            self.source_kv_num_tokens - self.window_tokens + self.keep_tokens
        )
        if self.new_kv_num_tokens != expected_new_kv_num_tokens:
            raise ValueError(
                'new_kv_num_tokens must equal source minus the discarded '
                'window tokens'
            )
        expected_frontier = self.window_start + self.keep_tokens
        if self.new_kv_uncompressed_start != expected_frontier:
            raise ValueError(
                'new_kv_uncompressed_start must begin at the preserved tail'
            )
        if self.new_kv_uncompressed_start > self.new_kv_num_tokens:
            raise ValueError(
                'new_kv_uncompressed_start must be within the new KV context'
            )


@dataclass(frozen=True, slots=True)
class KVCompressionEvent:
    request_id: int
    seq_id: int
    batch_index: int
    source_kv_num_tokens: int
    new_kv_num_tokens: int
    kv_uncompressed_start: int

    def __post_init__(self):
        _require_int('request_id', self.request_id)
        _require_int('seq_id', self.seq_id)
        _require_int('batch_index', self.batch_index)
        _require_int(
            'source_kv_num_tokens',
            self.source_kv_num_tokens,
            minimum=1,
        )
        _require_int('new_kv_num_tokens', self.new_kv_num_tokens)
        _require_int(
            'kv_uncompressed_start',
            self.kv_uncompressed_start,
        )
        if self.new_kv_num_tokens >= self.source_kv_num_tokens:
            raise ValueError(
                'compression event must strictly shorten the physical KV '
                'context'
            )
        if self.kv_uncompressed_start > self.new_kv_num_tokens:
            raise ValueError(
                'kv_uncompressed_start must be within the new KV context'
            )


@dataclass(frozen=True, slots=True)
class ModelRunnerOutput:
    token_ids: tuple[int, ...]
    compression_events: tuple[KVCompressionEvent, ...] = ()

    def __post_init__(self):
        if not isinstance(self.token_ids, tuple):
            raise TypeError('token_ids must be a tuple')
        for token_id in self.token_ids:
            _require_int('token ID', token_id)
        if not isinstance(self.compression_events, tuple) or not all(
            isinstance(event, KVCompressionEvent)
            for event in self.compression_events
        ):
            raise TypeError(
                'compression_events must be a tuple of KVCompressionEvent '
                'values'
            )
        request_ids = [
            event.request_id for event in self.compression_events
        ]
        if len(set(request_ids)) != len(request_ids):
            raise ValueError('compression_events contain duplicate request IDs')


@dataclass(frozen=True, slots=True)
class KVCompressionProgress:
    request: KVCompressionRequest
    num_kv_layers: int
    completed_layer_mask: int = 0
    event_emitted: bool = False

    def __post_init__(self):
        if not isinstance(self.request, KVCompressionRequest):
            raise TypeError('request must be a KVCompressionRequest')
        _require_int('num_kv_layers', self.num_kv_layers, minimum=1)
        _require_int('completed_layer_mask', self.completed_layer_mask)
        if not isinstance(self.event_emitted, bool):
            raise TypeError('event_emitted must be a boolean')
        if self.completed_layer_mask & ~self.full_layer_mask:
            raise ValueError(
                'completed_layer_mask contains an invalid KV layer'
            )
        if self.event_emitted and not self.is_complete:
            raise ValueError(
                'an event cannot be emitted before every KV layer completes'
            )

    @property
    def full_layer_mask(self) -> int:
        return (1 << self.num_kv_layers) - 1

    @property
    def is_complete(self) -> bool:
        return self.completed_layer_mask == self.full_layer_mask


def mark_kv_layer_complete(
    progress: KVCompressionProgress,
    kv_layer_index: int,
) -> KVCompressionProgress:
    if not isinstance(progress, KVCompressionProgress):
        raise TypeError('progress must be a KVCompressionProgress')
    _require_int('kv_layer_index', kv_layer_index)
    if kv_layer_index >= progress.num_kv_layers:
        raise ValueError(
            f'kv_layer_index {kv_layer_index} is outside '
            f'[0, {progress.num_kv_layers})'
        )
    layer_bit = 1 << kv_layer_index
    if progress.completed_layer_mask & layer_bit:
        return progress
    return replace(
        progress,
        completed_layer_mask=progress.completed_layer_mask | layer_bit,
    )


def take_completed_event(
    progress: KVCompressionProgress,
) -> tuple[KVCompressionProgress, KVCompressionEvent | None]:
    if not isinstance(progress, KVCompressionProgress):
        raise TypeError('progress must be a KVCompressionProgress')
    if not progress.is_complete or progress.event_emitted:
        return progress, None
    request = progress.request
    event = KVCompressionEvent(
        request_id=request.request_id,
        seq_id=request.seq_id,
        batch_index=request.batch_index,
        source_kv_num_tokens=request.source_kv_num_tokens,
        new_kv_num_tokens=request.new_kv_num_tokens,
        kv_uncompressed_start=request.new_kv_uncompressed_start,
    )
    return replace(progress, event_emitted=True), event
