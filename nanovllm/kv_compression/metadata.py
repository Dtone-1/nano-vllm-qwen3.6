from dataclasses import dataclass
from typing import Iterable

from nanovllm.engine.sequence import Sequence
from nanovllm.kv_compression.events import (
    KVCompressionProgress,
    KVCompressionRequest,
)
from nanovllm.kv_compression.slots import logical_position_to_slot


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'{name} must be an integer')
    if value < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return value


def prefill_materialization_limit(seq: Sequence) -> int:
    '''Return the exclusive logical end that prefill may materialize.

    After generation has started, the last logical token is the sampled token
    awaiting its decode call. Re-prefill reconstructs KV/GDN state only up to
    the token before it so the pending token is not processed twice.
    '''
    if not isinstance(seq, Sequence):
        raise TypeError('seq must be a Sequence')
    logical_num_tokens = len(seq)
    _require_int('logical_num_tokens', logical_num_tokens, minimum=1)
    limit = logical_num_tokens - int(seq.num_completion_tokens > 0)
    return _require_int('prefill materialization limit', limit, minimum=1)


@dataclass(frozen=True, slots=True)
class PrefillSequenceMetadata:
    start: int
    end: int
    query_length: int
    key_length: int

    def __post_init__(self):
        _require_int('start', self.start)
        _require_int('end', self.end, minimum=1)
        _require_int('query_length', self.query_length, minimum=1)
        _require_int('key_length', self.key_length, minimum=1)
        if self.end != self.start + self.query_length:
            raise ValueError('prefill end must equal start plus query length')
        if self.key_length != self.end:
            raise ValueError('prefill key length must end at computed KV')


def build_prefill_span(seq: Sequence) -> PrefillSequenceMetadata:
    if not isinstance(seq, Sequence):
        raise TypeError('seq must be a Sequence')
    logical_num_tokens = len(seq)
    _require_int('logical_num_tokens', logical_num_tokens, minimum=1)
    _require_int('num_cached_tokens', seq.num_cached_tokens)
    _require_int(
        'num_scheduled_tokens', seq.num_scheduled_tokens, minimum=1
    )
    if seq.num_cached_tokens > logical_num_tokens:
        raise ValueError('cached token count exceeds the logical sequence')
    materialization_limit = prefill_materialization_limit(seq)
    start = min(seq.num_cached_tokens, materialization_limit - 1)
    end = start + seq.num_scheduled_tokens
    if end > materialization_limit:
        raise ValueError(
            'scheduled prefill span exceeds the materialization limit: '
            f'{end} > {materialization_limit}'
        )
    return PrefillSequenceMetadata(
        start=start,
        end=end,
        query_length=seq.num_scheduled_tokens,
        key_length=end,
    )


@dataclass(frozen=True, slots=True)
class DecodeSequenceMetadata:
    seq_id: int
    batch_index: int
    input_token_id: int
    logical_position: int
    physical_write_position: int
    projected_kv_num_tokens: int
    slot: int
    block_table: tuple[int, ...]
    state_slot_id: int
    compression_progress: KVCompressionProgress | None = None

    def __post_init__(self):
        _require_int('seq_id', self.seq_id)
        _require_int('batch_index', self.batch_index)
        _require_int('input_token_id', self.input_token_id)
        _require_int('logical_position', self.logical_position)
        _require_int('physical_write_position', self.physical_write_position)
        _require_int(
            'projected_kv_num_tokens',
            self.projected_kv_num_tokens,
            minimum=1,
        )
        _require_int('slot', self.slot)
        if not isinstance(self.block_table, tuple):
            raise TypeError('block_table must be a tuple')
        if not self.block_table:
            raise ValueError('decode block table must not be empty')
        for block_id in self.block_table:
            _require_int('block ID', block_id)
        if len(set(self.block_table)) != len(self.block_table):
            raise ValueError(
                'block table contains duplicate physical block IDs'
            )
        _require_int('state_slot_id', self.state_slot_id, minimum=-1)
        if self.physical_write_position > self.logical_position:
            raise ValueError(
                'physical write position cannot exceed logical position'
            )
        if self.physical_write_position + 1 != self.projected_kv_num_tokens:
            raise ValueError(
                'projected KV length must end after the physical write'
            )
        if (
            self.compression_progress is not None
            and not isinstance(
                self.compression_progress, KVCompressionProgress
            )
        ):
            raise TypeError(
                'compression_progress must be KVCompressionProgress or None'
            )


@dataclass(frozen=True, slots=True)
class DecodeBatchMetadata:
    rows: tuple[DecodeSequenceMetadata, ...]

    def __post_init__(self):
        if not isinstance(self.rows, tuple) or not self.rows:
            raise ValueError('decode metadata requires at least one row')
        if not all(isinstance(row, DecodeSequenceMetadata) for row in self.rows):
            raise TypeError('rows must contain DecodeSequenceMetadata values')
        seq_ids = [row.seq_id for row in self.rows]
        if len(set(seq_ids)) != len(seq_ids):
            raise ValueError('decode batch contains duplicate sequence IDs')
        if tuple(row.batch_index for row in self.rows) != tuple(
            range(len(self.rows))
        ):
            raise ValueError('decode row batch indices must be contiguous')
        request_ids = [
            row.compression_progress.request.request_id
            for row in self.rows
            if row.compression_progress is not None
        ]
        if len(set(request_ids)) != len(request_ids):
            raise ValueError('decode batch contains duplicate compression IDs')

    @property
    def compression_progress(self) -> tuple[KVCompressionProgress, ...]:
        return tuple(
            row.compression_progress
            for row in self.rows
            if row.compression_progress is not None
        )

    @property
    def has_compression(self) -> bool:
        return bool(self.compression_progress)

    @property
    def max_blocks(self) -> int:
        return max(len(row.block_table) for row in self.rows)


def _validated_block_table(seq: Sequence) -> tuple[int, ...]:
    if not isinstance(seq.block_table, list):
        raise TypeError('Sequence.block_table must be a list')
    block_table = tuple(seq.block_table)
    for block_id in block_table:
        _require_int('block ID', block_id)
    if len(set(block_table)) != len(block_table):
        raise ValueError('block table contains duplicate physical block IDs')
    return block_table


def _build_decode_row(
    seq: Sequence,
    *,
    batch_index: int,
    block_size: int,
    num_kv_layers: int,
    compression_enabled: bool,
) -> DecodeSequenceMetadata:
    if not isinstance(seq, Sequence):
        raise TypeError('decode metadata inputs must be Sequence values')
    _require_int('batch_index', batch_index)
    _require_int('block_size', block_size, minimum=1)
    if not isinstance(compression_enabled, bool):
        raise TypeError('compression_enabled must be a boolean')
    _require_int('seq_id', seq.seq_id)
    _require_int('last_token', seq.last_token)
    logical_num_tokens = len(seq)
    _require_int('logical_num_tokens', logical_num_tokens, minimum=1)
    logical_position = logical_num_tokens - 1
    block_table = _validated_block_table(seq)

    pending = seq.pending_compression
    if not compression_enabled:
        if pending is not None:
            raise RuntimeError(
                'disabled KV compression cannot carry a pending request'
            )
        physical_write_position = logical_position
        projected_kv_num_tokens = logical_num_tokens
        progress = None
    else:
        _require_int('num_kv_layers', num_kv_layers, minimum=1)
        _require_int('kv_num_tokens', seq.kv_num_tokens)
        _require_int(
            'kv_uncompressed_start', seq.kv_uncompressed_start
        )
        if seq.kv_uncompressed_start > seq.kv_num_tokens:
            raise ValueError(
                'uncompressed KV frontier exceeds the physical KV length'
            )
        _require_int('num_scheduled_tokens', seq.num_scheduled_tokens)
        if seq.num_scheduled_tokens != 1:
            raise ValueError(
                'compression-enabled decode must schedule exactly one token'
            )
        physical_write_position = seq.kv_num_tokens
        projected_kv_num_tokens = seq.kv_num_tokens + 1
        if projected_kv_num_tokens > logical_num_tokens:
            raise ValueError(
                'projected physical KV length exceeds the logical timeline'
            )
        required_blocks = (
            projected_kv_num_tokens + block_size - 1
        ) // block_size
        if len(block_table) != required_blocks:
            raise ValueError(
                'block table length must match projected physical KV length: '
                f'{len(block_table)} != {required_blocks}'
            )
        if pending is None:
            progress = None
        else:
            if not isinstance(pending, KVCompressionRequest):
                raise TypeError(
                    'pending_compression must be a KVCompressionRequest'
                )
            if pending.seq_id != seq.seq_id:
                raise ValueError('compression request sequence ID mismatch')
            if pending.batch_index != batch_index:
                raise ValueError('compression request batch index mismatch')
            if pending.source_kv_num_tokens != projected_kv_num_tokens:
                raise ValueError(
                    'compression request source length must equal projected '
                    'decode KV length'
                )
            if pending.window_start < seq.kv_uncompressed_start:
                raise ValueError(
                    'compression request window precedes the current '
                    'uncompressed KV frontier'
                )
            _require_int(
                'last_applied_compression_id',
                seq.last_applied_compression_id,
                minimum=-1,
            )
            if pending.request_id <= seq.last_applied_compression_id:
                raise ValueError('compression request ID is stale')
            progress = KVCompressionProgress(pending, num_kv_layers)

    slot = logical_position_to_slot(
        block_table,
        physical_write_position,
        block_size,
    )
    return DecodeSequenceMetadata(
        seq_id=seq.seq_id,
        batch_index=batch_index,
        input_token_id=seq.last_token,
        logical_position=logical_position,
        physical_write_position=physical_write_position,
        projected_kv_num_tokens=projected_kv_num_tokens,
        slot=slot,
        block_table=block_table,
        state_slot_id=seq.state_slot_id,
        compression_progress=progress,
    )


def build_decode_batch_metadata(
    seqs: Iterable[Sequence],
    *,
    block_size: int,
    num_kv_layers: int,
    compression_enabled: bool,
) -> DecodeBatchMetadata:
    seq_tuple = tuple(seqs)
    rows = tuple(
        _build_decode_row(
            seq,
            batch_index=batch_index,
            block_size=block_size,
            num_kv_layers=num_kv_layers,
            compression_enabled=compression_enabled,
        )
        for batch_index, seq in enumerate(seq_tuple)
    )
    return DecodeBatchMetadata(rows)
