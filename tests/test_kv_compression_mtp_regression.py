import unittest
from collections import deque
from types import SimpleNamespace

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams
from test_mtp_spec_decode import (
    commit_tokens,
    ensure_block_capacity,
    restore_scheduler_with_capacity,
)
from test_state_rollback import restore_scheduler, snapshot_scheduler


class NoMembershipDeque(deque):

    def __contains__(self, value):
        raise AssertionError('ordinary decode scanned the free-block deque')


class KVCompressionMTPRegressionTests(unittest.TestCase):

    def setUp(self):
        self.original_block_size = Sequence.block_size
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = self.original_block_size

    @staticmethod
    def make_config(
        *,
        eos=99,
        max_state_slots=1,
        num_kvcache_blocks=16,
    ):
        return SimpleNamespace(
            max_num_seqs=1,
            max_num_batched_tokens=32,
            eos=eos,
            is_hybrid=True,
            prefix_cache_enabled=False,
            kv_compress_enabled=False,
            kv_compress_period=1024,
            kv_compress_topk=20,
            kv_compress_window_tokens=16,
            kv_compress_keep_tokens=8,
            kv_compress_sink_tokens=1,
            kv_compress_min_tokens=17,
            num_kvcache_blocks=num_kvcache_blocks,
            kvcache_block_size=4,
            max_state_slots=max_state_slots,
        )

    @staticmethod
    def make_llm(
        *,
        eos=99,
        ignore_eos=True,
        num_kvcache_blocks=16,
    ):
        scheduler = Scheduler(
            KVCompressionMTPRegressionTests.make_config(
                eos=eos,
                num_kvcache_blocks=num_kvcache_blocks,
            )
        )
        seq = Sequence(
            [1, 2, 3],
            SamplingParams(
                temperature=0.0,
                max_tokens=16,
                ignore_eos=ignore_eos,
            ),
        )
        scheduler.add(seq)
        seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seqs, [10], is_prefill)
        seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seqs, [11], is_prefill)
        llm = SimpleNamespace(
            scheduler=scheduler,
            is_finished=scheduler.is_finished,
        )
        return llm, seq

    def test_precomputed_mtp_batch_commits_physical_and_logical_state(self):
        llm, seq = self.make_llm()
        self.assertEqual(
            (seq.num_tokens, seq.kv_num_tokens, seq.num_scheduled_tokens),
            (5, 4, 0),
        )

        committed = commit_tokens(llm, seq, [12, 13, 14])

        self.assertEqual(committed, [12, 13, 14])
        self.assertEqual(seq.completion_token_ids, [10, 11, 12, 13, 14])
        self.assertEqual(
            (seq.num_tokens, seq.kv_num_tokens, seq.num_cached_tokens),
            (8, 7, 8),
        )
        self.assertEqual(seq.num_scheduled_tokens, 0)
        self.assertEqual(len(seq.block_table), 2)
        self.assertEqual(seq.status, SequenceStatus.RUNNING)

    def test_precomputed_mtp_batch_stops_at_eos_and_deallocates(self):
        llm, seq = self.make_llm(eos=13, ignore_eos=False)

        committed = commit_tokens(llm, seq, [12, 13, 14])

        self.assertEqual(committed, [12, 13])
        self.assertEqual(seq.completion_token_ids, [10, 11, 12, 13])
        self.assertEqual(seq.status, SequenceStatus.FINISHED)
        self.assertEqual(seq.kv_num_tokens, 0)
        self.assertEqual(seq.block_table, [])
        self.assertEqual(seq.state_slot_id, -1)
        self.assertFalse(seq.state_slot_needs_reset)
        self.assertTrue(llm.is_finished())

    def test_scheduler_snapshot_restores_dual_kv_and_request_counters(self):
        llm, seq = self.make_llm()
        seq.kv_uncompressed_start = 2
        seq.pending_compression = ('pending', 7)
        seq.last_applied_compression_id = 5
        seq.compression_count = 3
        seq.state_slot_needs_reset = True
        llm.scheduler.decode_step = 11
        llm.scheduler.next_compression_request_id = 19
        snapshot = snapshot_scheduler(llm, seq)

        seq.kv_num_tokens = 1
        seq.kv_uncompressed_start = 0
        seq.pending_compression = None
        seq.last_applied_compression_id = -1
        seq.compression_count = 0
        seq.state_slot_needs_reset = False
        llm.scheduler.decode_step = 0
        llm.scheduler.next_compression_request_id = 0
        restore_scheduler(llm, seq, snapshot)

        self.assertEqual(seq.kv_num_tokens, 4)
        self.assertEqual(seq.kv_uncompressed_start, 2)
        self.assertEqual(seq.pending_compression, ('pending', 7))
        self.assertEqual(seq.last_applied_compression_id, 5)
        self.assertEqual(seq.compression_count, 3)
        self.assertTrue(seq.state_slot_needs_reset)
        self.assertEqual(llm.scheduler.decode_step, 11)
        self.assertEqual(llm.scheduler.next_compression_request_id, 19)

    def test_disabled_decode_does_not_scan_the_free_block_deque(self):
        llm, seq = self.make_llm()
        manager = llm.scheduler.block_manager
        manager.free_block_ids = NoMembershipDeque(manager.free_block_ids)
        seq.num_scheduled_tokens = 1

        self.assertTrue(manager.can_append(seq))
        manager.may_append(seq)
        self.assertEqual(manager.validate_decode_commit(seq), 5)

    def test_precomputed_commit_failures_do_not_mutate_block_geometry(self):
        llm, seq = self.make_llm(num_kvcache_blocks=2)
        before = (
            list(seq.block_table),
            list(llm.scheduler.block_manager.free_block_ids),
            set(llm.scheduler.block_manager.used_block_ids),
            seq.num_tokens,
            seq.kv_num_tokens,
        )

        with self.assertRaisesRegex(RuntimeError, 'insufficient free'):
            commit_tokens(llm, seq, [12, 13, 14, 15, 16])
        self.assertEqual((
            list(seq.block_table),
            list(llm.scheduler.block_manager.free_block_ids),
            set(llm.scheduler.block_manager.used_block_ids),
            seq.num_tokens,
            seq.kv_num_tokens,
        ), before)

        with self.assertRaisesRegex(TypeError, 'token IDs'):
            commit_tokens(llm, seq, [12, 'invalid'])
        self.assertEqual((
            list(seq.block_table),
            list(llm.scheduler.block_manager.free_block_ids),
            set(llm.scheduler.block_manager.used_block_ids),
            seq.num_tokens,
            seq.kv_num_tokens,
        ), before)

    def test_chunk_restore_reallocates_verify_boundary_capacity(self):
        llm, seq = self.make_llm()
        snapshot = snapshot_scheduler(llm, seq)
        ensure_block_capacity(llm, seq, 6)
        expanded_table = list(seq.block_table)
        self.assertEqual(len(expanded_table), 2)

        restore_scheduler_with_capacity(llm, seq, snapshot, 6)

        self.assertEqual(seq.block_table, expanded_table)
        self.assertEqual(len(seq.block_table), 2)

    def test_precomputed_commit_trims_only_exclusive_extra_blocks(self):
        llm, seq = self.make_llm()
        manager = llm.scheduler.block_manager
        ensure_block_capacity(llm, seq, 9)
        self.assertEqual(len(seq.block_table), 3)
        released_block = seq.block_table[-1]

        committed = commit_tokens(llm, seq, [12])

        self.assertEqual(committed, [12])
        self.assertEqual(len(seq.block_table), 2)
        self.assertIn(released_block, manager.free_block_ids)

        llm, seq = self.make_llm()
        manager = llm.scheduler.block_manager
        ensure_block_capacity(llm, seq, 9)
        shared_block = seq.block_table[-1]
        manager.blocks[shared_block].ref_count = 2
        before = (
            list(seq.block_table),
            list(manager.free_block_ids),
            set(manager.used_block_ids),
            seq.num_tokens,
            seq.kv_num_tokens,
        )

        with self.assertRaisesRegex(RuntimeError, 'non-exclusive'):
            commit_tokens(llm, seq, [12])
        self.assertEqual((
            list(seq.block_table),
            list(manager.free_block_ids),
            set(manager.used_block_ids),
            seq.num_tokens,
            seq.kv_num_tokens,
        ), before)

    def test_gdn_state_slot_reset_is_consumed_once_per_allocation(self):
        scheduler = Scheduler(self.make_config())
        seq = Sequence([1, 2, 3])
        scheduler.add(seq)
        seqs, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertTrue(seq.state_slot_needs_reset)

        runner = ModelRunner.__new__(ModelRunner)
        runner.config = SimpleNamespace(is_hybrid=True)
        reset_calls = []
        runner.reset_gdn_state_slots = reset_calls.append

        self.assertEqual(runner.reset_prefill_state_slots(seqs), (0,))
        self.assertEqual(reset_calls, [[0]])
        self.assertFalse(seq.state_slot_needs_reset)
        self.assertEqual(runner.reset_prefill_state_slots(seqs), ())
        self.assertEqual(reset_calls, [[0]])

        scheduler.postprocess(seqs, [10], is_prefill)
        scheduler.running.remove(seq)
        scheduler.preempt(seq)
        self.assertEqual(seq.state_slot_id, -1)
        self.assertFalse(seq.state_slot_needs_reset)
        scheduler.schedule()
        self.assertTrue(seq.state_slot_needs_reset)


if __name__ == '__main__':
    unittest.main()
