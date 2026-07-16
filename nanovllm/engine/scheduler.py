from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.kv_compression.events import (
    KVCompressionEvent,
    KVCompressionRequest,
)
from nanovllm.kv_compression.policy import (
    KVCompressionCandidate,
    is_periodic_compression_step,
    select_compression_requests,
)
from nanovllm.kv_compression.metadata import (
    prefill_materialization_limit,
)


class StateSlotManager:
    """Simple free-list allocator for GDN recurrent/conv state slots."""

    def __init__(self, num_slots: int):
        self.free_slots: deque[int] = deque(range(num_slots))

    def can_allocate(self) -> bool:
        return len(self.free_slots) > 0

    def allocate(self) -> int:
        return self.free_slots.popleft()

    def deallocate(self, slot_id: int):
        self.free_slots.append(slot_id)


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.is_hybrid = config.is_hybrid
        self.prefix_cache_enabled = config.prefix_cache_enabled
        self.kv_compress_enabled = config.kv_compress_enabled
        self.kv_compress_period = config.kv_compress_period
        self.kv_compress_topk = config.kv_compress_topk
        self.kv_compress_window_tokens = config.kv_compress_window_tokens
        self.kv_compress_keep_tokens = config.kv_compress_keep_tokens
        self.kv_compress_sink_tokens = config.kv_compress_sink_tokens
        self.kv_compress_min_tokens = config.kv_compress_min_tokens
        self.decode_step = 0
        self.next_compression_request_id = 0
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            prefix_cache_enabled=self.prefix_cache_enabled,
        )
        self.state_slot_manager = StateSlotManager(config.max_state_slots) if config.max_state_slots > 0 else None
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0 or (
                not seq.block_table
                and not self.block_manager.can_allocate(
                    seq,
                    disable_prefix_cache=not self.prefix_cache_enabled,
                )
            ):    # no budget
                break
            # Check state slot availability for hybrid models
            if self.state_slot_manager is not None and seq.state_slot_id == -1:
                if not self.state_slot_manager.can_allocate():
                    break
            if not seq.block_table:
                self.block_manager.allocate(seq, disable_prefix_cache=not self.prefix_cache_enabled)
                prefix_kv_end = min(
                    seq.num_cached_tokens,
                    prefill_materialization_limit(seq),
                )
                if prefix_kv_end > seq.kv_num_tokens:
                    seq.commit_kv_tokens(prefix_kv_end - seq.kv_num_tokens)
            # Prefix allocation may advance num_cached_tokens, so derive the
            # actual prefill work only after allocation.
            materialization_limit = prefill_materialization_limit(seq)
            cached_physical_tokens = min(
                seq.num_cached_tokens,
                materialization_limit,
            )
            num_tokens = max(
                materialization_limit - cached_physical_tokens,
                1,
            )
            if remaining < num_tokens and scheduled_seqs:    # only allow chunked prefill for the first seq
                break
            # Allocate state slot if needed
            if self.state_slot_manager is not None and seq.state_slot_id == -1:
                seq.state_slot_id = self.state_slot_manager.allocate()
                seq.state_slot_needs_reset = True
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            if seq.num_scheduled_tokens == num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)
            num_batched_tokens += seq.num_scheduled_tokens
        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        if not scheduled_seqs:
            raise RuntimeError(
                'unable to schedule decode after preemption: the request '
                'requires more KV blocks than are currently available'
            )
        self._schedule_kv_compression(scheduled_seqs)
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def _schedule_kv_compression(self, seqs: list[Sequence]):
        if not self.kv_compress_enabled:
            return
        self.decode_step += 1
        if not is_periodic_compression_step(
            self.decode_step,
            self.kv_compress_period,
        ):
            return

        candidates = []
        for batch_index, seq in enumerate(seqs):
            pending = seq.pending_compression
            if pending is not None and not isinstance(
                pending, KVCompressionRequest
            ):
                raise TypeError(
                    'pending_compression must be a KVCompressionRequest'
                )
            candidates.append(
                KVCompressionCandidate(
                    seq_id=seq.seq_id,
                    batch_index=batch_index,
                    source_kv_num_tokens=(
                        seq.kv_num_tokens + seq.num_scheduled_tokens
                    ),
                    kv_uncompressed_start=seq.kv_uncompressed_start,
                    blocks_exclusive=(
                        self.block_manager.are_blocks_exclusive(seq)
                    ),
                    pending_request_id=(
                        pending.request_id if pending is not None else None
                    ),
                )
            )
        requests, next_request_id = select_compression_requests(
            candidates,
            decode_step=self.decode_step,
            period=self.kv_compress_period,
            topk=self.kv_compress_topk,
            first_request_id=self.next_compression_request_id,
            window_tokens=self.kv_compress_window_tokens,
            keep_tokens=self.kv_compress_keep_tokens,
            sink_tokens=self.kv_compress_sink_tokens,
            min_tokens=self.kv_compress_min_tokens,
        )
        for request in requests:
            seq = seqs[request.batch_index]
            if seq.pending_compression is not None:
                raise RuntimeError(
                    'compression policy selected an already-pending request'
                )
            seq.pending_compression = request
        self.next_compression_request_id = next_request_id

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        # Free state slot on preemption (state will be recomputed on re-prefill)
        if self.state_slot_manager is not None and seq.state_slot_id != -1:
            self.state_slot_manager.deallocate(seq.state_slot_id)
            seq.state_slot_id = -1
            seq.state_slot_needs_reset = False
        self.waiting.appendleft(seq)

    def _validate_compression_events(
        self,
        seqs: list[Sequence],
        compression_events: tuple[KVCompressionEvent, ...],
    ):
        if not isinstance(compression_events, tuple):
            raise TypeError('compression_events must be a tuple')
        if not all(
            isinstance(event, KVCompressionEvent)
            for event in compression_events
        ):
            raise TypeError(
                'compression_events must contain KVCompressionEvent values'
            )
        if compression_events and not self.kv_compress_enabled:
            raise RuntimeError(
                'compression events are invalid when KV compression is disabled'
            )
        if (
            not self.kv_compress_enabled
            and any(seq.pending_compression is not None for seq in seqs)
        ):
            raise RuntimeError(
                'pending compression requests are invalid when KV '
                'compression is disabled'
            )

        event_by_batch_index = {}
        event_request_ids = set()
        event_seq_ids = set()
        for event in compression_events:
            if event.request_id in event_request_ids:
                raise ValueError(
                    'compression events contain duplicate request IDs'
                )
            if event.batch_index in event_by_batch_index:
                raise ValueError(
                    'compression events contain duplicate batch indices'
                )
            if event.seq_id in event_seq_ids:
                raise ValueError(
                    'compression events contain duplicate sequence IDs'
                )
            if event.batch_index >= len(seqs):
                raise ValueError(
                    'compression event batch index is outside the decode batch'
                )
            seq = seqs[event.batch_index]
            if event.seq_id != seq.seq_id:
                raise ValueError(
                    'compression event sequence ID does not match its batch row'
                )
            event_request_ids.add(event.request_id)
            event_seq_ids.add(event.seq_id)
            event_by_batch_index[event.batch_index] = event

        validated = {}
        pending_request_ids = set()
        for batch_index, seq in enumerate(seqs):
            pending = seq.pending_compression
            event = event_by_batch_index.get(batch_index)
            if pending is None:
                if event is not None:
                    raise RuntimeError(
                        'compression event has no pending scheduler request'
                    )
                continue
            if not isinstance(pending, KVCompressionRequest):
                raise TypeError(
                    'pending_compression must be a KVCompressionRequest'
                )
            if pending.request_id in pending_request_ids:
                raise ValueError(
                    'pending compression requests contain duplicate IDs'
                )
            pending_request_ids.add(pending.request_id)
            if pending.seq_id != seq.seq_id:
                raise ValueError(
                    'pending compression request sequence ID mismatch'
                )
            if pending.batch_index != batch_index:
                raise ValueError(
                    'pending compression request batch index mismatch'
                )
            if event is None:
                raise RuntimeError(
                    'pending compression request has no completion event'
                )
            request_state = (
                pending.request_id,
                pending.seq_id,
                pending.batch_index,
                pending.source_kv_num_tokens,
                pending.new_kv_num_tokens,
                pending.new_kv_uncompressed_start,
            )
            event_state = (
                event.request_id,
                event.seq_id,
                event.batch_index,
                event.source_kv_num_tokens,
                event.new_kv_num_tokens,
                event.kv_uncompressed_start,
            )
            if event_state != request_state:
                raise ValueError(
                    'compression event does not match its pending request: '
                    f'{event_state} != {request_state}'
                )
            if not seq.validate_kv_compression(
                request_id=event.request_id,
                source_kv_num_tokens=event.source_kv_num_tokens,
                new_kv_num_tokens=event.new_kv_num_tokens,
                kv_uncompressed_start=event.kv_uncompressed_start,
            ):
                raise RuntimeError(
                    'compression event is stale or was already applied'
                )
            plan = self.block_manager.validate_release_unused_tail_blocks(
                seq,
                source_kv_num_tokens=event.source_kv_num_tokens,
                new_kv_num_tokens=event.new_kv_num_tokens,
            )
            validated[batch_index] = (event, plan)

        if len(validated) != len(compression_events):
            raise RuntimeError(
                'compression events and pending requests are inconsistent'
            )
        for batch_index, (_, plan) in validated.items():
            plan_block_ids = set(plan.block_table)
            for other_index, other_seq in enumerate(seqs):
                if other_index == batch_index:
                    continue
                overlap = plan_block_ids.intersection(other_seq.block_table)
                if overlap:
                    raise RuntimeError(
                        'compressed KV block ownership overlaps another '
                        f'batch row: {sorted(overlap)}'
                    )
        return validated

    def commit_precomputed_decode_tokens(
        self,
        seq: Sequence,
        token_ids: list[int] | tuple[int, ...],
    ) -> list[int]:
        '''Commit outputs whose decode KV entries were computed in a batch.

        This is the explicit scheduler boundary used by the existing MTP
        verify prototypes. It is intentionally unavailable with KV
        compression because MTP and compression are mutually exclusive.
        '''
        if self.kv_compress_enabled:
            raise RuntimeError(
                'precomputed MTP commits are unavailable with KV compression'
            )
        if self.prefix_cache_enabled:
            raise RuntimeError(
                'precomputed MTP commits require prefix cache disabled'
            )
        if seq.status != SequenceStatus.RUNNING or seq not in self.running:
            raise RuntimeError(
                'precomputed decode commit requires a running sequence'
            )
        if seq.pending_compression is not None:
            raise RuntimeError(
                'precomputed decode commit cannot carry compression state'
            )
        if (
            isinstance(seq.num_cached_tokens, bool)
            or not isinstance(seq.num_cached_tokens, int)
            or seq.num_cached_tokens != seq.num_tokens
        ):
            raise ValueError(
                'precomputed decode commit requires a fully staged logical '
                'timeline'
            )
        if not isinstance(token_ids, (list, tuple)) or not token_ids:
            raise ValueError('precomputed token_ids must be a non-empty list')
        committed = list(token_ids)
        for token_id in committed:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError(
                    'precomputed model output token IDs must be integers'
                )
        remaining = seq.max_tokens - seq.num_completion_tokens
        if len(committed) > remaining:
            raise ValueError(
                'precomputed token batch exceeds remaining generation length'
            )
        if not seq.ignore_eos:
            eos_indices = [
                index
                for index, token_id in enumerate(committed)
                if token_id == self.eos
            ]
            if eos_indices and eos_indices != [len(committed) - 1]:
                raise ValueError(
                    'EOS must be the final precomputed token in the batch'
                )

        projected_kv_num_tokens = (
            self.block_manager.prepare_precomputed_decode_commit(
                seq,
                len(committed),
            )
        )
        for token_id in committed:
            seq.append_token(token_id)
        seq.commit_kv_tokens(len(committed))
        seq.num_cached_tokens += len(committed)
        seq.num_scheduled_tokens = 0

        is_finished = (
            (not seq.ignore_eos and committed[-1] == self.eos)
            or seq.num_completion_tokens == seq.max_tokens
        )
        if is_finished:
            seq.status = SequenceStatus.FINISHED
            self.block_manager.deallocate(seq)
            if (
                self.state_slot_manager is not None
                and seq.state_slot_id != -1
            ):
                self.state_slot_manager.deallocate(seq.state_slot_id)
                seq.state_slot_id = -1
                seq.state_slot_needs_reset = False
            self.running.remove(seq)
        else:
            self.block_manager.hash_computed_blocks(
                seq,
                projected_kv_num_tokens,
            )
        return committed

    def postprocess(
        self,
        seqs: list[Sequence],
        token_ids: list[int],
        is_prefill: bool,
        compression_events: tuple[KVCompressionEvent, ...] = (),
    ):
        if not isinstance(is_prefill, bool):
            raise TypeError('is_prefill must be a boolean')
        if not isinstance(compression_events, tuple):
            raise TypeError('compression_events must be a tuple')
        if not all(
            isinstance(event, KVCompressionEvent)
            for event in compression_events
        ):
            raise TypeError(
                'compression_events must contain KVCompressionEvent values'
            )
        if len(seqs) != len(token_ids):
            raise ValueError(
                'model output token count must match the scheduled batch'
            )
        if len({id(seq) for seq in seqs}) != len(seqs):
            raise ValueError('postprocess batch contains duplicate sequences')
        if len({seq.seq_id for seq in seqs}) != len(seqs):
            raise ValueError(
                'postprocess batch contains duplicate sequence IDs'
            )
        for token_id in token_ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError('model output token IDs must be integers')
        if is_prefill:
            if compression_events:
                raise RuntimeError(
                    'KV compression events are invalid during prefill'
                )
            if any(seq.pending_compression is not None for seq in seqs):
                raise RuntimeError(
                    'pending KV compression requests are invalid during prefill'
                )
        else:
            for seq in seqs:
                if (
                    not isinstance(seq.num_scheduled_tokens, int)
                    or isinstance(seq.num_scheduled_tokens, bool)
                    or seq.num_scheduled_tokens != 1
                ):
                    raise ValueError(
                        'decode postprocess requires exactly one scheduled token'
                    )
            validated_compressions = self._validate_compression_events(
                seqs,
                compression_events,
            )
            for batch_index, seq in enumerate(seqs):
                if batch_index not in validated_compressions:
                    self.block_manager.validate_decode_commit(seq)

        if is_prefill:
            for seq, token_id in zip(seqs, token_ids):
                physical_limit = prefill_materialization_limit(seq)
                start = min(
                    seq.num_cached_tokens,
                    physical_limit - 1,
                )
                physical_end = start + seq.num_scheduled_tokens
                if physical_end > physical_limit:
                    raise RuntimeError(
                        'completed prefill span exceeds the physical '
                        f'materialization limit: {physical_end} > '
                        f'{physical_limit}'
                    )
                if physical_end > seq.kv_num_tokens:
                    seq.commit_kv_tokens(physical_end - seq.kv_num_tokens)
                self.block_manager.hash_computed_blocks(seq, physical_end)
                seq.num_cached_tokens = min(
                    seq.num_cached_tokens + seq.num_scheduled_tokens,
                    physical_limit,
                )
                if (
                    seq.num_completion_tokens > 0
                    and seq.num_cached_tokens == physical_limit
                ):
                    seq.num_cached_tokens = seq.num_tokens
                if seq.num_cached_tokens < seq.num_tokens or seq.num_completion_tokens > 0:    # chunked prefill or re prefill after preemption
                    seq.num_scheduled_tokens = 0
                    continue
                seq.append_token(token_id)
                seq.num_cached_tokens += 1
                seq.num_scheduled_tokens = 0
                if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.deallocate(seq)
                    if self.state_slot_manager is not None and seq.state_slot_id != -1:
                        self.state_slot_manager.deallocate(seq.state_slot_id)
                        seq.state_slot_id = -1
                        seq.state_slot_needs_reset = False
                    self.running.remove(seq)
            return

        for batch_index, seq in enumerate(seqs):
            compression = validated_compressions.get(batch_index)
            if compression is None:
                seq.commit_kv_tokens(1)
                self.block_manager.hash_computed_blocks(
                    seq, seq.kv_num_tokens
                )
                continue
            event, release_plan = compression
            applied = seq.apply_kv_compression(
                request_id=event.request_id,
                source_kv_num_tokens=event.source_kv_num_tokens,
                new_kv_num_tokens=event.new_kv_num_tokens,
                kv_uncompressed_start=event.kv_uncompressed_start,
            )
            if not applied:
                raise RuntimeError(
                    'validated compression event was not applied'
                )
            self.block_manager.apply_release_plan(
                seq,
                release_plan,
            )

        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)
            seq.num_cached_tokens += 1
            seq.num_scheduled_tokens = 0
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                if self.state_slot_manager is not None and seq.state_slot_id != -1:
                    self.state_slot_manager.deallocate(seq.state_slot_id)
                    seq.state_slot_id = -1
                    seq.state_slot_needs_reset = False
                self.running.remove(seq)
