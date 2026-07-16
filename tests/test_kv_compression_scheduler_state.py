import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.kv_compression.metadata import build_prefill_span
from nanovllm.sampling_params import SamplingParams


class TrackingSequence(Sequence):

    def __init__(self, token_ids, sampling_params):
        super().__init__(token_ids, sampling_params)
        self.commit_observations = []

    def commit_kv_tokens(self, num_tokens: int):
        self.commit_observations.append((num_tokens, self.num_tokens))
        super().commit_kv_tokens(num_tokens)


class SchedulerKVCompressionStateTests(unittest.TestCase):

    def setUp(self):
        self.original_block_size = Sequence.block_size
        Sequence.block_size = 2

    def tearDown(self):
        Sequence.block_size = self.original_block_size

    @staticmethod
    def make_config(
        *,
        max_num_batched_tokens=8,
        prefix_cache_enabled=True,
        eos=-1,
        block_size=2,
        num_kvcache_blocks=16,
        kv_compress_period=1024,
        kv_compress_topk=20,
        kv_compress_window_tokens=None,
        kv_compress_keep_tokens=None,
        kv_compress_sink_tokens=1,
        kv_compress_min_tokens=None,
    ):
        if kv_compress_window_tokens is None:
            kv_compress_window_tokens = 4 * block_size
        if kv_compress_keep_tokens is None:
            kv_compress_keep_tokens = 2 * block_size
        if kv_compress_min_tokens is None:
            kv_compress_min_tokens = (
                kv_compress_sink_tokens + kv_compress_window_tokens
            )
        return SimpleNamespace(
            max_num_seqs=4,
            max_num_batched_tokens=max_num_batched_tokens,
            eos=eos,
            is_hybrid=False,
            prefix_cache_enabled=prefix_cache_enabled,
            kv_compress_enabled=not prefix_cache_enabled,
            kv_compress_period=kv_compress_period,
            kv_compress_topk=kv_compress_topk,
            kv_compress_window_tokens=kv_compress_window_tokens,
            kv_compress_keep_tokens=kv_compress_keep_tokens,
            kv_compress_sink_tokens=kv_compress_sink_tokens,
            kv_compress_min_tokens=kv_compress_min_tokens,
            num_kvcache_blocks=num_kvcache_blocks,
            kvcache_block_size=block_size,
            max_state_slots=0,
        )

    @staticmethod
    def make_sequence(token_ids, *, ignore_eos=True):
        return TrackingSequence(
            token_ids,
            SamplingParams(max_tokens=16, ignore_eos=ignore_eos),
        )

    def test_two_chunked_prefills_commit_only_computed_tokens(self):
        scheduler = Scheduler(self.make_config(max_num_batched_tokens=3))
        seq = self.make_sequence([1, 2, 3, 4, 5, 6])
        scheduler.add(seq)

        seqs, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual(seqs, [seq])
        self.assertEqual(seq.num_scheduled_tokens, 3)
        scheduler.postprocess(seqs, [90], is_prefill=True)

        self.assertEqual(seq.kv_num_tokens, 3)
        self.assertEqual(seq.num_cached_tokens, 3)
        self.assertEqual(seq.num_tokens, 6)
        self.assertEqual(seq.status, SequenceStatus.WAITING)

        seqs, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual(seq.num_scheduled_tokens, 3)
        scheduler.postprocess(seqs, [91], is_prefill=True)

        self.assertEqual(seq.commit_observations, [(3, 6), (3, 6)])
        self.assertEqual(seq.kv_num_tokens, 6)
        self.assertEqual(seq.num_tokens, 7)
        self.assertEqual(seq.num_cached_tokens, 7)
        self.assertEqual(seq.last_token, 91)
        self.assertEqual(seq.status, SequenceStatus.RUNNING)

    def test_prefill_sample_remains_logical_until_next_decode(self):
        scheduler = Scheduler(self.make_config(max_num_batched_tokens=2))
        seq = self.make_sequence([1, 2])
        scheduler.add(seq)

        seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seqs, [10], is_prefill=is_prefill)

        self.assertEqual(seq.num_tokens, 3)
        self.assertEqual(seq.num_cached_tokens, 3)
        self.assertEqual(seq.kv_num_tokens, 2)

        seq.commit_observations.clear()
        seqs, is_prefill = scheduler.schedule()
        self.assertFalse(is_prefill)
        scheduler.postprocess(seqs, [11], is_prefill=False)

        self.assertEqual(seq.commit_observations, [(1, 3)])
        self.assertEqual(seq.kv_num_tokens, 3)
        self.assertEqual(seq.num_tokens, 4)
        self.assertEqual(seq.num_cached_tokens, 4)
        self.assertEqual(seq.last_token, 11)

    def test_preempt_resets_physical_kv_state(self):
        scheduler = Scheduler(self.make_config(max_num_batched_tokens=2))
        seq = self.make_sequence([1, 2])
        scheduler.add(seq)
        seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seqs, [10], is_prefill=is_prefill)

        self.assertEqual(scheduler.running.popleft(), seq)
        scheduler.preempt(seq)

        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(seq.kv_num_tokens, 0)
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertEqual(seq.block_table, [])
        self.assertEqual(scheduler.waiting[0], seq)

    def test_reprefill_keeps_last_completion_pending_for_decode(self):
        Sequence.block_size = 3
        scheduler = Scheduler(self.make_config(block_size=3))
        seq = self.make_sequence([1])
        scheduler.add(seq)

        seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seqs, [10], is_prefill=is_prefill)
        self.assertEqual((seq.kv_num_tokens, seq.num_tokens), (1, 2))

        self.assertEqual(scheduler.running.popleft(), seq)
        scheduler.preempt(seq)
        seq.commit_observations.clear()

        seqs, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual(seq.num_scheduled_tokens, 1)
        scheduler.postprocess(seqs, [99], is_prefill=True)

        self.assertEqual(seq.commit_observations, [(1, 2)])
        self.assertEqual(seq.kv_num_tokens, seq.num_tokens - 1)
        self.assertEqual(seq.num_cached_tokens, seq.num_tokens)
        self.assertEqual(seq.last_token, 10)

        seq.commit_observations.clear()
        seqs, is_prefill = scheduler.schedule()
        self.assertFalse(is_prefill)
        scheduler.postprocess(seqs, [11], is_prefill=False)

        self.assertEqual(seq.commit_observations, [(1, 2)])
        self.assertEqual(seq.kv_num_tokens, 2)
        self.assertEqual(seq.num_tokens, 3)
        self.assertEqual(seq.last_token, 11)

    def test_reprefill_pending_token_crosses_exact_block_boundary_once(self):
        Sequence.block_size = 3
        scheduler = Scheduler(self.make_config(
            block_size=3,
            prefix_cache_enabled=False,
            num_kvcache_blocks=4,
        ))
        seq = self.make_sequence([1, 2])
        scheduler.add(seq)

        seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seqs, [10], is_prefill=is_prefill)
        self.assertEqual((seq.kv_num_tokens, seq.num_tokens), (2, 3))

        self.assertEqual(scheduler.running.popleft(), seq)
        scheduler.preempt(seq)
        seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seqs, [99], is_prefill=is_prefill)
        self.assertEqual(seq.kv_num_tokens, 2)
        self.assertEqual(seq.num_cached_tokens, 3)
        self.assertEqual(len(seq.block_table), 1)

        seqs, is_prefill = scheduler.schedule()
        self.assertFalse(is_prefill)
        self.assertEqual(len(seq.block_table), 1)
        scheduler.postprocess(seqs, [11], is_prefill=False)
        self.assertEqual((seq.kv_num_tokens, seq.num_tokens), (3, 4))

        seqs, is_prefill = scheduler.schedule()
        self.assertFalse(is_prefill)
        self.assertEqual(len(seq.block_table), 2)

    def test_finished_deallocation_resets_physical_kv_state(self):
        scheduler = Scheduler(self.make_config(max_num_batched_tokens=2, eos=99))
        seq = self.make_sequence([1, 2], ignore_eos=False)
        scheduler.add(seq)

        seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seqs, [99], is_prefill=is_prefill)

        self.assertEqual(seq.status, SequenceStatus.FINISHED)
        self.assertEqual(seq.kv_num_tokens, 0)
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertEqual(seq.block_table, [])
        self.assertNotIn(seq, scheduler.running)

    def test_lone_decode_capacity_failure_reports_clear_error(self):
        scheduler = Scheduler(self.make_config(
            max_num_batched_tokens=2,
            prefix_cache_enabled=False,
            num_kvcache_blocks=1,
        ))
        seq = self.make_sequence([1, 2])
        scheduler.add(seq)
        seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seqs, [10], is_prefill=is_prefill)

        with self.assertRaisesRegex(RuntimeError, 'unable to schedule decode'):
            scheduler.schedule()

        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(seq.kv_num_tokens, 0)
        self.assertEqual(seq.block_table, [])

    def test_compression_configuration_disables_prefix_cache_allocation(self):
        scheduler = Scheduler(self.make_config(prefix_cache_enabled=False))
        seq = self.make_sequence([1, 2, 3])
        scheduler.add(seq)

        with patch.object(
            scheduler.block_manager,
            'allocate',
            wraps=scheduler.block_manager.allocate,
        ) as allocate:
            scheduler.schedule()

        self.assertFalse(scheduler.prefix_cache_enabled)
        allocate.assert_called_once_with(seq, disable_prefix_cache=True)

    def test_prefix_hit_recomputes_work_and_keeps_last_block_private(self):
        scheduler = Scheduler(self.make_config(prefix_cache_enabled=True))
        seed = self.make_sequence([1, 2, 3, 4])
        scheduler.add(seed)
        seed_seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seed_seqs, [9], is_prefill=is_prefill)

        hit = self.make_sequence([1, 2, 3, 4])
        scheduler.add(hit)
        hit_seqs, is_prefill = scheduler.schedule()

        self.assertTrue(is_prefill)
        self.assertEqual(hit_seqs, [hit])
        self.assertEqual(hit.num_cached_tokens, 2)
        self.assertEqual(hit.kv_num_tokens, 2)
        self.assertEqual(hit.num_scheduled_tokens, 2)
        self.assertEqual(hit.commit_observations, [(2, 4)])

        scheduler.postprocess(hit_seqs, [10], is_prefill=True)

        self.assertEqual(hit.commit_observations, [(2, 4), (2, 4)])
        self.assertEqual(hit.kv_num_tokens, 4)
        self.assertEqual(hit.num_tokens, 5)
        self.assertEqual(hit.num_cached_tokens, 5)

    def test_reprefill_keeps_last_materialized_prefix_block_private(self):
        Sequence.block_size = 2
        scheduler = Scheduler(self.make_config(
            block_size=2,
            prefix_cache_enabled=True,
            num_kvcache_blocks=16,
        ))
        seed = self.make_sequence([1, 2, 3, 4])
        scheduler.add(seed)
        seed_seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seed_seqs, [10], is_prefill)

        holder = self.make_sequence([1, 2, 3, 4])
        scheduler.add(holder)
        holder_seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(holder_seqs, [20], is_prefill)

        scheduler.running.remove(seed)
        scheduler.preempt(seed)
        reprefill_seqs, is_prefill = scheduler.schedule()
        span = build_prefill_span(seed)

        self.assertTrue(is_prefill)
        self.assertEqual(reprefill_seqs, [seed])
        self.assertEqual(seed.num_cached_tokens, 2)
        self.assertEqual(seed.num_scheduled_tokens, 2)
        self.assertEqual((span.start, span.end), (2, 4))
        self.assertEqual(
            scheduler.block_manager.blocks[seed.block_table[0]].ref_count,
            2,
        )
        self.assertEqual(
            scheduler.block_manager.blocks[seed.block_table[1]].ref_count,
            1,
        )


if __name__ == '__main__':
    unittest.main()
