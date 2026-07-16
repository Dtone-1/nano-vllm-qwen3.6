from dataclasses import replace
import pickle
from types import SimpleNamespace
import unittest

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.kv_compression.events import (
    KVCompressionEvent,
    KVCompressionRequest,
)
from nanovllm.sampling_params import SamplingParams


class KVCompressionEventLoopTests(unittest.TestCase):

    def setUp(self):
        self.original_block_size = Sequence.block_size
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = self.original_block_size

    @staticmethod
    def make_config(
        *,
        enabled=True,
        period=1,
        topk=2,
        window_tokens=4,
        keep_tokens=2,
        sink_tokens=0,
        min_tokens=4,
        num_blocks=64,
        eos=-1,
        is_hybrid=False,
        max_state_slots=0,
    ):
        return SimpleNamespace(
            max_num_seqs=8,
            max_num_batched_tokens=128,
            eos=eos,
            is_hybrid=is_hybrid,
            prefix_cache_enabled=False,
            kv_compress_enabled=enabled,
            kv_compress_period=period,
            kv_compress_topk=topk,
            kv_compress_window_tokens=window_tokens,
            kv_compress_keep_tokens=keep_tokens,
            kv_compress_sink_tokens=sink_tokens,
            kv_compress_min_tokens=min_tokens,
            num_kvcache_blocks=num_blocks,
            kvcache_block_size=4,
            max_state_slots=max_state_slots,
        )

    @staticmethod
    def make_sequence(num_tokens, *, max_tokens=64, ignore_eos=True):
        seq = Sequence(
            list(range(num_tokens)),
            SamplingParams(
                max_tokens=max_tokens,
                ignore_eos=ignore_eos,
            ),
        )
        seq.num_cached_tokens = num_tokens
        seq.status = SequenceStatus.RUNNING
        return seq

    @staticmethod
    def assign_blocks(manager, seq, block_ids):
        for block_id in block_ids:
            manager._allocate_block(block_id)
            seq.block_table.append(block_id)

    def prepare_decode_row(
        self,
        scheduler,
        *,
        source_kv_num_tokens,
        block_ids,
        request_id=None,
        batch_index=0,
        window_start=0,
        window_tokens=8,
        keep_tokens=1,
        max_tokens=64,
        ignore_eos=True,
    ):
        seq = self.make_sequence(
            source_kv_num_tokens,
            max_tokens=max_tokens,
            ignore_eos=ignore_eos,
        )
        seq.commit_kv_tokens(source_kv_num_tokens - 1)
        seq.num_scheduled_tokens = 1
        expected_blocks = (
            source_kv_num_tokens + Sequence.block_size - 1
        ) // Sequence.block_size
        self.assertEqual(len(block_ids), expected_blocks)
        self.assign_blocks(scheduler.block_manager, seq, block_ids)
        if request_id is not None:
            seq.pending_compression = self.make_request(
                seq,
                request_id=request_id,
                batch_index=batch_index,
                source_kv_num_tokens=source_kv_num_tokens,
                window_start=window_start,
                window_tokens=window_tokens,
                keep_tokens=keep_tokens,
            )
        return seq

    @staticmethod
    def make_request(
        seq,
        *,
        request_id,
        batch_index,
        source_kv_num_tokens,
        window_start=0,
        window_tokens=8,
        keep_tokens=1,
    ):
        window_end = window_start + window_tokens
        current_position = source_kv_num_tokens - 1
        if window_start <= current_position < window_end:
            required_window_indices = (
                current_position - window_start,
            )
        else:
            required_window_indices = ()
        return KVCompressionRequest(
            request_id=request_id,
            seq_id=seq.seq_id,
            batch_index=batch_index,
            source_kv_num_tokens=source_kv_num_tokens,
            window_start=window_start,
            window_end=window_end,
            keep_tokens=keep_tokens,
            required_window_indices=required_window_indices,
            new_kv_num_tokens=(
                source_kv_num_tokens - window_tokens + keep_tokens
            ),
            new_kv_uncompressed_start=window_start + keep_tokens,
        )

    @staticmethod
    def make_event(request):
        return KVCompressionEvent(
            request_id=request.request_id,
            seq_id=request.seq_id,
            batch_index=request.batch_index,
            source_kv_num_tokens=request.source_kv_num_tokens,
            new_kv_num_tokens=request.new_kv_num_tokens,
            kv_uncompressed_start=request.new_kv_uncompressed_start,
        )

    @staticmethod
    def snapshot(scheduler, seqs):
        sequence_state = tuple(
            (
                seq.seq_id,
                seq.status,
                tuple(seq.token_ids),
                seq.last_token,
                seq.num_tokens,
                seq.num_cached_tokens,
                seq.num_scheduled_tokens,
                seq.kv_num_tokens,
                seq.kv_uncompressed_start,
                seq.pending_compression,
                seq.last_applied_compression_id,
                seq.compression_count,
                tuple(seq.block_table),
            )
            for seq in seqs
        )
        manager = scheduler.block_manager
        manager_state = (
            frozenset(manager.used_block_ids),
            tuple(manager.free_block_ids),
            frozenset(manager.hash_to_block_id.items()),
            tuple(
                (
                    block.ref_count,
                    block.hash,
                    tuple(block.token_ids),
                )
                for block in manager.blocks
            ),
        )
        return sequence_state, manager_state

    def prepare_running_sequence(
        self,
        scheduler,
        *,
        logical_num_tokens,
        block_ids,
    ):
        seq = self.make_sequence(logical_num_tokens)
        seq.commit_kv_tokens(logical_num_tokens - 1)
        current_blocks = (
            seq.kv_num_tokens + Sequence.block_size - 1
        ) // Sequence.block_size
        self.assertEqual(len(block_ids), current_blocks)
        self.assign_blocks(scheduler.block_manager, seq, block_ids)
        scheduler.running.append(seq)
        return seq

    def test_scheduler_selects_periodic_topk_with_projected_source_and_ids(self):
        scheduler = Scheduler(self.make_config(period=2, topk=2))
        longest = self.prepare_running_sequence(
            scheduler,
            logical_num_tokens=12,
            block_ids=[19, 3, 27],
        )
        middle = self.prepare_running_sequence(
            scheduler,
            logical_num_tokens=9,
            block_ids=[8, 31],
        )
        shortest = self.prepare_running_sequence(
            scheduler,
            logical_num_tokens=6,
            block_ids=[14, 22],
        )

        first_batch, is_prefill = scheduler.schedule()

        self.assertFalse(is_prefill)
        self.assertEqual(first_batch, [longest, middle, shortest])
        self.assertEqual(scheduler.decode_step, 1)
        self.assertTrue(all(seq.pending_compression is None for seq in first_batch))
        scheduler.postprocess(first_batch, [101, 102, 103], is_prefill=False)

        kv_before_second = [seq.kv_num_tokens for seq in scheduler.running]
        second_batch, is_prefill = scheduler.schedule()

        self.assertFalse(is_prefill)
        self.assertEqual(second_batch, [longest, middle, shortest])
        self.assertEqual(scheduler.decode_step, 2)
        self.assertIsInstance(longest.pending_compression, KVCompressionRequest)
        self.assertIsInstance(middle.pending_compression, KVCompressionRequest)
        self.assertIsNone(shortest.pending_compression)
        self.assertEqual(longest.pending_compression.request_id, 0)
        self.assertEqual(middle.pending_compression.request_id, 1)
        self.assertEqual(longest.pending_compression.batch_index, 0)
        self.assertEqual(middle.pending_compression.batch_index, 1)
        self.assertEqual(
            [
                longest.pending_compression.source_kv_num_tokens,
                middle.pending_compression.source_kv_num_tokens,
            ],
            [kv_before_second[0] + 1, kv_before_second[1] + 1],
        )
        self.assertEqual(scheduler.next_compression_request_id, 2)

    def test_policy_excludes_nonexclusive_candidate_without_consuming_id(self):
        scheduler = Scheduler(self.make_config(period=1, topk=2))
        shared = self.prepare_decode_row(
            scheduler,
            source_kv_num_tokens=8,
            block_ids=[5, 7],
        )
        exclusive = self.prepare_decode_row(
            scheduler,
            source_kv_num_tokens=8,
            block_ids=[9, 11],
            batch_index=1,
        )
        scheduler.block_manager.blocks[5].ref_count = 2

        scheduler._schedule_kv_compression([shared, exclusive])

        self.assertIsNone(shared.pending_compression)
        self.assertIsInstance(exclusive.pending_compression, KVCompressionRequest)
        self.assertEqual(exclusive.pending_compression.request_id, 0)
        self.assertEqual(exclusive.pending_compression.batch_index, 1)
        self.assertEqual(exclusive.pending_compression.source_kv_num_tokens, 8)
        self.assertEqual(scheduler.next_compression_request_id, 1)

    def test_successful_postprocess_shrinks_physical_not_logical_state(self):
        scheduler = Scheduler(self.make_config())
        seq = self.prepare_decode_row(
            scheduler,
            source_kv_num_tokens=12,
            block_ids=[17, 4, 29],
            request_id=10,
        )
        logical_before = tuple(seq.token_ids)
        event = self.make_event(seq.pending_compression)

        scheduler.postprocess(
            [seq],
            [120],
            is_prefill=False,
            compression_events=(event,),
        )

        self.assertEqual(seq.token_ids, [*logical_before, 120])
        self.assertEqual(seq.num_tokens, 13)
        self.assertEqual(seq.num_cached_tokens, 13)
        self.assertEqual(seq.kv_num_tokens, 5)
        self.assertEqual(seq.kv_uncompressed_start, 1)
        self.assertEqual(seq.block_table, [17, 4])
        self.assertIsNone(seq.pending_compression)
        self.assertEqual(seq.last_applied_compression_id, 10)
        self.assertEqual(seq.compression_count, 1)
        self.assertEqual(seq.num_scheduled_tokens, 0)
        self.assertNotIn(29, scheduler.block_manager.used_block_ids)
        self.assertIn(29, scheduler.block_manager.free_block_ids)

    def test_inverse_event_order_supports_two_compressed_and_one_ordinary_row(self):
        scheduler = Scheduler(self.make_config())
        first = self.prepare_decode_row(
            scheduler,
            source_kv_num_tokens=12,
            block_ids=[17, 4, 29],
            request_id=20,
            batch_index=0,
        )
        ordinary = self.prepare_decode_row(
            scheduler,
            source_kv_num_tokens=8,
            block_ids=[7, 20],
            batch_index=1,
        )
        last = self.prepare_decode_row(
            scheduler,
            source_kv_num_tokens=12,
            block_ids=[11, 26, 2],
            request_id=21,
            batch_index=2,
        )
        first_event = self.make_event(first.pending_compression)
        last_event = self.make_event(last.pending_compression)

        scheduler.postprocess(
            [first, ordinary, last],
            [130, 131, 132],
            is_prefill=False,
            compression_events=(last_event, first_event),
        )

        self.assertEqual((first.kv_num_tokens, last.kv_num_tokens), (5, 5))
        self.assertEqual(ordinary.kv_num_tokens, 8)
        self.assertEqual(first.block_table, [17, 4])
        self.assertEqual(ordinary.block_table, [7, 20])
        self.assertEqual(last.block_table, [11, 26])
        self.assertEqual(
            [first.last_applied_compression_id, last.last_applied_compression_id],
            [20, 21],
        )
        self.assertEqual(
            [first.num_tokens, ordinary.num_tokens, last.num_tokens],
            [13, 9, 13],
        )
        self.assertEqual(
            [first.last_token, ordinary.last_token, last.last_token],
            [130, 131, 132],
        )
        self.assertNotIn(29, scheduler.block_manager.used_block_ids)
        self.assertNotIn(2, scheduler.block_manager.used_block_ids)

    def test_compressed_finish_deallocates_blocks_and_hybrid_state_slot(self):
        cases = (
            ('eos', 99, 64, False),
            ('max_tokens', 100, 1, True),
        )
        for reason, token_id, max_tokens, ignore_eos in cases:
            with self.subTest(reason=reason):
                scheduler = Scheduler(self.make_config(
                    eos=99,
                    is_hybrid=True,
                    max_state_slots=2,
                ))
                seq = self.prepare_decode_row(
                    scheduler,
                    source_kv_num_tokens=12,
                    block_ids=[17, 4, 29],
                    request_id=25,
                    max_tokens=max_tokens,
                    ignore_eos=ignore_eos,
                )
                seq.state_slot_id = scheduler.state_slot_manager.allocate()
                allocated_slot = seq.state_slot_id
                scheduler.running.append(seq)

                scheduler.postprocess(
                    [seq],
                    [token_id],
                    is_prefill=False,
                    compression_events=(
                        self.make_event(seq.pending_compression),
                    ),
                )

                self.assertTrue(seq.is_finished)
                self.assertEqual(seq.last_token, token_id)
                self.assertEqual(seq.kv_num_tokens, 0)
                self.assertEqual(seq.block_table, [])
                self.assertEqual(seq.state_slot_id, -1)
                self.assertIn(
                    allocated_slot,
                    scheduler.state_slot_manager.free_slots,
                )
                self.assertEqual(seq.compression_count, 1)
                self.assertEqual(seq.last_applied_compression_id, 25)
                self.assertNotIn(seq, scheduler.running)
                self.assertEqual(
                    scheduler.block_manager.used_block_ids,
                    set(),
                )

    def test_compression_preemption_reprefill_and_later_request(self):
        scheduler = Scheduler(self.make_config(period=1, topk=1))
        seq = Sequence(
            list(range(12)),
            SamplingParams(max_tokens=64, ignore_eos=True),
        )
        scheduler.add(seq)

        prefill_batch, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        scheduler.postprocess(prefill_batch, [100], is_prefill=True)

        decode_batch, is_prefill = scheduler.schedule()
        self.assertFalse(is_prefill)
        first_request = seq.pending_compression
        self.assertEqual(first_request.request_id, 0)
        scheduler.postprocess(
            decode_batch,
            [101],
            is_prefill=False,
            compression_events=(self.make_event(first_request),),
        )
        self.assertEqual(seq.compression_count, 1)
        self.assertLess(seq.kv_num_tokens, seq.num_tokens)

        self.assertIs(scheduler.running.popleft(), seq)
        scheduler.preempt(seq)
        self.assertEqual(seq.kv_num_tokens, 0)
        self.assertEqual(seq.block_table, [])
        self.assertEqual(seq.kv_uncompressed_start, 0)

        reprefill_batch, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        scheduler.postprocess(reprefill_batch, [999], is_prefill=True)
        self.assertEqual(seq.kv_num_tokens, seq.num_tokens - 1)

        later_batch, is_prefill = scheduler.schedule()
        self.assertFalse(is_prefill)
        later_request = seq.pending_compression
        self.assertEqual(later_batch, [seq])
        self.assertEqual(later_request.request_id, 1)
        self.assertEqual(later_request.seq_id, seq.seq_id)
        self.assertEqual(
            later_request.source_kv_num_tokens,
            seq.kv_num_tokens + seq.num_scheduled_tokens,
        )
        self.assertGreater(
            later_request.request_id,
            seq.last_applied_compression_id,
        )

    def make_two_pending_rows(self):
        scheduler = Scheduler(self.make_config())
        first = self.prepare_decode_row(
            scheduler,
            source_kv_num_tokens=12,
            block_ids=[3, 19, 7],
            request_id=30,
            batch_index=0,
        )
        second = self.prepare_decode_row(
            scheduler,
            source_kv_num_tokens=12,
            block_ids=[22, 5, 31],
            request_id=31,
            batch_index=1,
        )
        return scheduler, first, second

    def test_missing_second_event_is_atomic_across_all_rows_and_blocks(self):
        scheduler, first, second = self.make_two_pending_rows()
        before = self.snapshot(scheduler, [first, second])

        with self.assertRaisesRegex(RuntimeError, 'no completion event'):
            scheduler.postprocess(
                [first, second],
                [140, 141],
                is_prefill=False,
                compression_events=(
                    self.make_event(first.pending_compression),
                ),
            )

        self.assertEqual(self.snapshot(scheduler, [first, second]), before)

    def test_invalid_second_event_is_atomic_across_all_rows_and_blocks(self):
        scheduler, first, second = self.make_two_pending_rows()
        invalid_second = replace(
            self.make_event(second.pending_compression),
            kv_uncompressed_start=2,
        )
        before = self.snapshot(scheduler, [first, second])

        with self.assertRaisesRegex(ValueError, 'does not match'):
            scheduler.postprocess(
                [first, second],
                [150, 151],
                is_prefill=False,
                compression_events=(
                    self.make_event(first.pending_compression),
                    invalid_second,
                ),
            )

        self.assertEqual(self.snapshot(scheduler, [first, second]), before)

    def test_invalid_ordinary_row_cannot_partially_apply_compressed_row(self):
        scheduler = Scheduler(self.make_config())
        compressed = self.prepare_decode_row(
            scheduler,
            source_kv_num_tokens=12,
            block_ids=[3, 19, 7],
            request_id=35,
            batch_index=0,
        )
        ordinary = self.prepare_decode_row(
            scheduler,
            source_kv_num_tokens=8,
            block_ids=[22, 5],
            batch_index=1,
        )
        ordinary.kv_num_tokens = ordinary.num_tokens
        before = self.snapshot(scheduler, [compressed, ordinary])

        with self.assertRaisesRegex(ValueError, 'exceed'):
            scheduler.postprocess(
                [compressed, ordinary],
                [155, 156],
                is_prefill=False,
                compression_events=(
                    self.make_event(compressed.pending_compression),
                ),
            )

        self.assertEqual(
            self.snapshot(scheduler, [compressed, ordinary]),
            before,
        )

    def test_duplicate_out_of_range_and_unexpected_events_are_atomic(self):
        cases = (
            (
                'duplicate request IDs',
                lambda first, second: (
                    KVCompressionEvent(40, first.seq_id, 0, 8, 4, 1),
                    KVCompressionEvent(40, second.seq_id, 1, 8, 4, 1),
                ),
            ),
            (
                'duplicate batch indices',
                lambda first, second: (
                    KVCompressionEvent(40, first.seq_id, 0, 8, 4, 1),
                    KVCompressionEvent(41, second.seq_id, 0, 8, 4, 1),
                ),
            ),
            (
                'duplicate sequence IDs',
                lambda first, second: (
                    KVCompressionEvent(40, first.seq_id, 0, 8, 4, 1),
                    KVCompressionEvent(41, first.seq_id, 1, 8, 4, 1),
                ),
            ),
            (
                'outside the decode batch',
                lambda first, second: (
                    KVCompressionEvent(40, first.seq_id, 2, 8, 4, 1),
                ),
            ),
            (
                'no pending scheduler request',
                lambda first, second: (
                    KVCompressionEvent(40, first.seq_id, 0, 8, 4, 1),
                ),
            ),
        )
        for error, event_factory in cases:
            with self.subTest(error=error):
                scheduler = Scheduler(self.make_config())
                first = self.prepare_decode_row(
                    scheduler,
                    source_kv_num_tokens=8,
                    block_ids=[1, 9],
                    batch_index=0,
                )
                second = self.prepare_decode_row(
                    scheduler,
                    source_kv_num_tokens=8,
                    block_ids=[17, 25],
                    batch_index=1,
                )
                before = self.snapshot(scheduler, [first, second])

                with self.assertRaisesRegex((ValueError, RuntimeError), error):
                    scheduler.postprocess(
                        [first, second],
                        [160, 161],
                        is_prefill=False,
                        compression_events=event_factory(first, second),
                    )

                self.assertEqual(
                    self.snapshot(scheduler, [first, second]),
                    before,
                )

    def test_stale_and_mismatched_events_are_rejected_atomically(self):
        for case in ('stale', 'mismatch'):
            with self.subTest(case=case):
                scheduler = Scheduler(self.make_config())
                seq = self.prepare_decode_row(
                    scheduler,
                    source_kv_num_tokens=12,
                    block_ids=[4, 18, 30],
                    request_id=50,
                )
                event = self.make_event(seq.pending_compression)
                if case == 'stale':
                    seq.last_applied_compression_id = event.request_id
                    error = 'stale or was already applied'
                else:
                    event = replace(event, request_id=51)
                    error = 'does not match'
                before = self.snapshot(scheduler, [seq])

                with self.assertRaisesRegex((ValueError, RuntimeError), error):
                    scheduler.postprocess(
                        [seq],
                        [170],
                        is_prefill=False,
                        compression_events=(event,),
                    )

                self.assertEqual(self.snapshot(scheduler, [seq]), before)

    def test_prefill_rejects_events_and_pending_requests_without_mutation(self):
        for case in ('event', 'pending'):
            with self.subTest(case=case):
                scheduler = Scheduler(self.make_config())
                seq = self.prepare_decode_row(
                    scheduler,
                    source_kv_num_tokens=8,
                    block_ids=[6, 21],
                    request_id=60 if case == 'pending' else None,
                )
                events = ()
                if case == 'event':
                    events = (
                        KVCompressionEvent(
                            60, seq.seq_id, 0, 8, 4, 1
                        ),
                    )
                before = self.snapshot(scheduler, [seq])

                with self.assertRaisesRegex(RuntimeError, 'prefill'):
                    scheduler.postprocess(
                        [seq],
                        [180],
                        is_prefill=True,
                        compression_events=events,
                    )

                self.assertEqual(self.snapshot(scheduler, [seq]), before)

    def test_disabled_mode_rejects_events_and_pending_requests_atomically(self):
        for case in ('event', 'pending'):
            with self.subTest(case=case):
                scheduler = Scheduler(self.make_config(enabled=False))
                seq = self.prepare_decode_row(
                    scheduler,
                    source_kv_num_tokens=8,
                    block_ids=[10, 24],
                    request_id=70,
                )
                events = (
                    (self.make_event(seq.pending_compression),)
                    if case == 'event'
                    else ()
                )
                before = self.snapshot(scheduler, [seq])

                with self.assertRaisesRegex(RuntimeError, 'disabled|no completion'):
                    scheduler.postprocess(
                        [seq],
                        [190],
                        is_prefill=False,
                        compression_events=events,
                    )

                self.assertEqual(self.snapshot(scheduler, [seq]), before)

    def test_cross_row_block_overlap_is_rejected_before_any_mutation(self):
        scheduler = Scheduler(self.make_config())
        first = self.make_sequence(8)
        second = self.make_sequence(8)
        for seq in (first, second):
            seq.commit_kv_tokens(7)
            seq.num_scheduled_tokens = 1
        for block_id in (1, 2, 3):
            scheduler.block_manager._allocate_block(block_id)
        first.block_table = [1, 2]
        second.block_table = [2, 3]
        first.pending_compression = self.make_request(
            first,
            request_id=80,
            batch_index=0,
            source_kv_num_tokens=8,
        )
        second.pending_compression = self.make_request(
            second,
            request_id=81,
            batch_index=1,
            source_kv_num_tokens=8,
        )
        before = self.snapshot(scheduler, [first, second])

        with self.assertRaisesRegex(RuntimeError, 'overlaps another batch row'):
            scheduler.postprocess(
                [first, second],
                [200, 201],
                is_prefill=False,
                compression_events=(
                    self.make_event(first.pending_compression),
                    self.make_event(second.pending_compression),
                ),
            )

        self.assertEqual(self.snapshot(scheduler, [first, second]), before)

    def test_disabled_no_request_decode_preserves_legacy_behavior(self):
        scheduler = Scheduler(self.make_config(enabled=False))
        seq = self.prepare_decode_row(
            scheduler,
            source_kv_num_tokens=8,
            block_ids=[7, 2],
        )
        logical_before = tuple(seq.token_ids)

        scheduler.postprocess([seq], [210], is_prefill=False)

        self.assertEqual(seq.token_ids, [*logical_before, 210])
        self.assertEqual(seq.num_tokens, 9)
        self.assertEqual(seq.num_cached_tokens, 9)
        self.assertEqual(seq.kv_num_tokens, 8)
        self.assertEqual(seq.kv_uncompressed_start, 0)
        self.assertEqual(seq.block_table, [7, 2])
        self.assertEqual(seq.num_scheduled_tokens, 0)
        self.assertIsNone(seq.pending_compression)
        self.assertEqual(seq.last_applied_compression_id, -1)
        self.assertEqual(seq.compression_count, 0)

    def test_pending_request_survives_sequence_pickle_for_tp_workers(self):
        seq = self.make_sequence(12)
        seq.commit_kv_tokens(11)
        seq.num_scheduled_tokens = 1
        request = self.make_request(
            seq,
            request_id=90,
            batch_index=3,
            source_kv_num_tokens=12,
        )
        seq.pending_compression = request

        restored = pickle.loads(pickle.dumps([seq]))[0]

        self.assertEqual(restored.seq_id, seq.seq_id)
        self.assertIsInstance(
            restored.pending_compression,
            KVCompressionRequest,
        )
        self.assertEqual(restored.pending_compression, request)
        self.assertEqual(restored.pending_compression.batch_index, 3)
        self.assertEqual(restored.kv_num_tokens, 11)
        self.assertEqual(restored.num_scheduled_tokens, 1)


if __name__ == '__main__':
    unittest.main()
