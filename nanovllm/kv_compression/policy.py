from dataclasses import dataclass
from typing import Iterable

from nanovllm.kv_compression.events import KVCompressionRequest


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'{name} must be an integer')
    if value < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return value


@dataclass(frozen=True, slots=True)
class KVCompressionCandidate:
    seq_id: int
    batch_index: int
    source_kv_num_tokens: int
    kv_uncompressed_start: int
    blocks_exclusive: bool
    pending_request_id: int | None = None

    def __post_init__(self):
        _require_int('seq_id', self.seq_id)
        _require_int('batch_index', self.batch_index)
        _require_int(
            'source_kv_num_tokens',
            self.source_kv_num_tokens,
        )
        _require_int(
            'kv_uncompressed_start',
            self.kv_uncompressed_start,
        )
        if self.kv_uncompressed_start > self.source_kv_num_tokens:
            raise ValueError(
                'kv_uncompressed_start must be within the source KV context'
            )
        if not isinstance(self.blocks_exclusive, bool):
            raise TypeError('blocks_exclusive must be a boolean')
        if self.pending_request_id is not None:
            _require_int('pending_request_id', self.pending_request_id)


def is_periodic_compression_step(decode_step: int, period: int) -> bool:
    _require_int('decode_step', decode_step)
    _require_int('period', period, minimum=1)
    return decode_step > 0 and decode_step % period == 0


def _validate_policy_options(
    *,
    window_tokens: int,
    keep_tokens: int,
    sink_tokens: int,
    min_tokens: int,
):
    _require_int('window_tokens', window_tokens, minimum=1)
    _require_int('keep_tokens', keep_tokens, minimum=1)
    _require_int('sink_tokens', sink_tokens)
    _require_int('min_tokens', min_tokens)
    if keep_tokens >= window_tokens:
        raise ValueError(
            'keep_tokens must strictly shorten the compression window'
        )


def _window_start(
    candidate: KVCompressionCandidate,
    sink_tokens: int,
) -> int:
    return max(candidate.kv_uncompressed_start, sink_tokens)


def _is_eligible(
    candidate: KVCompressionCandidate,
    *,
    window_tokens: int,
    sink_tokens: int,
    min_tokens: int,
) -> bool:
    if not candidate.blocks_exclusive:
        return False
    if candidate.pending_request_id is not None:
        return False
    if candidate.source_kv_num_tokens < min_tokens:
        return False
    start = _window_start(candidate, sink_tokens)
    return start + window_tokens <= candidate.source_kv_num_tokens


def plan_frontier_request(
    candidate: KVCompressionCandidate,
    *,
    request_id: int,
    window_tokens: int,
    keep_tokens: int,
    sink_tokens: int,
    min_tokens: int,
) -> KVCompressionRequest | None:
    if not isinstance(candidate, KVCompressionCandidate):
        raise TypeError('candidate must be a KVCompressionCandidate')
    _require_int('request_id', request_id)
    _validate_policy_options(
        window_tokens=window_tokens,
        keep_tokens=keep_tokens,
        sink_tokens=sink_tokens,
        min_tokens=min_tokens,
    )
    if not _is_eligible(
        candidate,
        window_tokens=window_tokens,
        sink_tokens=sink_tokens,
        min_tokens=min_tokens,
    ):
        return None

    window_start = _window_start(candidate, sink_tokens)
    window_end = window_start + window_tokens
    current_position = candidate.source_kv_num_tokens - 1
    if window_start <= current_position < window_end:
        required_window_indices = (
            current_position - window_start,
        )
    else:
        required_window_indices = ()
    return KVCompressionRequest(
        request_id=request_id,
        seq_id=candidate.seq_id,
        batch_index=candidate.batch_index,
        source_kv_num_tokens=candidate.source_kv_num_tokens,
        window_start=window_start,
        window_end=window_end,
        keep_tokens=keep_tokens,
        required_window_indices=required_window_indices,
        new_kv_num_tokens=(
            candidate.source_kv_num_tokens - window_tokens + keep_tokens
        ),
        new_kv_uncompressed_start=window_start + keep_tokens,
    )


def select_compression_requests(
    candidates: Iterable[KVCompressionCandidate],
    *,
    decode_step: int,
    period: int,
    topk: int,
    first_request_id: int,
    window_tokens: int,
    keep_tokens: int,
    sink_tokens: int,
    min_tokens: int,
) -> tuple[tuple[KVCompressionRequest, ...], int]:
    _require_int('topk', topk, minimum=1)
    _require_int('first_request_id', first_request_id)
    _validate_policy_options(
        window_tokens=window_tokens,
        keep_tokens=keep_tokens,
        sink_tokens=sink_tokens,
        min_tokens=min_tokens,
    )
    candidate_tuple = tuple(candidates)
    for candidate in candidate_tuple:
        if not isinstance(candidate, KVCompressionCandidate):
            raise TypeError(
                'candidates must contain only KVCompressionCandidate values'
            )
    if not is_periodic_compression_step(decode_step, period):
        return (), first_request_id

    eligible = [
        candidate
        for candidate in candidate_tuple
        if _is_eligible(
            candidate,
            window_tokens=window_tokens,
            sink_tokens=sink_tokens,
            min_tokens=min_tokens,
        )
    ]
    eligible.sort(
        key=lambda candidate: (
            -(
                candidate.source_kv_num_tokens
                - _window_start(candidate, sink_tokens)
            ),
            -candidate.source_kv_num_tokens,
            candidate.seq_id,
            candidate.batch_index,
        )
    )

    requests = []
    next_request_id = first_request_id
    for candidate in eligible[:topk]:
        request = plan_frontier_request(
            candidate,
            request_id=next_request_id,
            window_tokens=window_tokens,
            keep_tokens=keep_tokens,
            sink_tokens=sink_tokens,
            min_tokens=min_tokens,
        )
        if request is None:
            raise AssertionError('eligible candidate did not produce a request')
        requests.append(request)
        next_request_id += 1
    return tuple(requests), next_request_id
