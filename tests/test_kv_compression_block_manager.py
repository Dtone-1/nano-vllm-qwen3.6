from dataclasses import FrozenInstanceError
import unittest

from nanovllm.engine.block_manager import BlockManager, BlockReleasePlan
from nanovllm.engine.sequence import Sequence


class BlockManagerKVCompressionTests(unittest.TestCase):

    def setUp(self):
        self.original_block_size = Sequence.block_size
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = self.original_block_size

    @staticmethod
    def assign_blocks(manager, seq, block_ids, with_hashes=False):
        for block_id in block_ids:
            block = manager._allocate_block(block_id)
            seq.block_table.append(block_id)
            if with_hashes:
                block_hash = 1000 + block_id
                block.update(block_hash, [block_id] * manager.block_size)
                manager.hash_to_block_id[block_hash] = block_id

    @staticmethod
    def snapshot(manager, seq):
        return (
            tuple(seq.block_table),
            seq.kv_num_tokens,
            seq.kv_uncompressed_start,
            seq.pending_compression,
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

    def apply_compression(
        self,
        manager,
        seq,
        *,
        source_kv_num_tokens,
        new_kv_num_tokens,
        request_id=0,
        kv_uncompressed_start=0,
    ):
        plan = manager.validate_release_unused_tail_blocks(
            seq,
            source_kv_num_tokens=source_kv_num_tokens,
            new_kv_num_tokens=new_kv_num_tokens,
        )
        self.assertTrue(seq.apply_kv_compression(
            request_id=request_id,
            source_kv_num_tokens=source_kv_num_tokens,
            new_kv_num_tokens=new_kv_num_tokens,
            kv_uncompressed_start=kv_uncompressed_start,
        ))
        return manager.apply_release_plan(seq, plan)

    def test_block_manager_releases_only_unused_tail_blocks(self):
        manager = BlockManager(50, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(20)))
        seq.commit_kv_tokens(20)
        seq.num_cached_tokens = 20
        self.assign_blocks(
            manager,
            seq,
            [7, 23, 2, 41, 9],
            with_hashes=True,
        )
        logical_tokens = list(seq.token_ids)

        released = self.apply_compression(
            manager,
            seq,
            source_kv_num_tokens=20,
            new_kv_num_tokens=7,
        )

        self.assertEqual(released, [2, 41, 9])
        self.assertEqual(seq.block_table, [7, 23])
        self.assertEqual(seq.num_tokens, 20)
        self.assertEqual(seq.token_ids, logical_tokens)
        self.assertEqual(seq.kv_num_tokens, 7)
        self.assertEqual(seq.num_cached_tokens, 20)
        self.assertEqual(manager.used_block_ids, {7, 23})
        for block_id in released:
            self.assertEqual(manager.blocks[block_id].ref_count, 0)
            self.assertIn(block_id, manager.free_block_ids)
        for block_id in seq.block_table:
            self.assertEqual(manager.blocks[block_id].ref_count, 1)
            self.assertEqual(manager.blocks[block_id].hash, -1)
            self.assertEqual(manager.blocks[block_id].token_ids, [])
        self.assertEqual(manager.hash_to_block_id, {})

    def test_release_validation_plan_is_frozen_slotted_and_non_mutating(self):
        manager = BlockManager(12, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(12)))
        seq.commit_kv_tokens(12)
        self.assign_blocks(manager, seq, [7, 3, 10], with_hashes=True)
        before = self.snapshot(manager, seq)

        plan = manager.validate_release_unused_tail_blocks(
            seq,
            source_kv_num_tokens=12,
            new_kv_num_tokens=5,
        )

        self.assertIsInstance(plan, BlockReleasePlan)
        self.assertEqual(plan.keep_block_ids, (7, 3))
        self.assertEqual(plan.released_block_ids, (10,))
        self.assertFalse(hasattr(plan, '__dict__'))
        with self.assertRaises(FrozenInstanceError):
            plan.new_kv_num_tokens = 4
        self.assertEqual(self.snapshot(manager, seq), before)

    def test_release_plan_applies_after_sequence_physical_state_updates(self):
        manager = BlockManager(10, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(7)
        seq.num_scheduled_tokens = 1
        seq.pending_compression = {'request_id': 41}
        self.assign_blocks(manager, seq, [7, 2], with_hashes=True)
        plan = manager.validate_release_unused_tail_blocks(
            seq,
            source_kv_num_tokens=8,
            new_kv_num_tokens=3,
        )

        self.assertTrue(seq.apply_kv_compression(41, 8, 3, 2))
        released = manager.apply_release_plan(seq, plan)

        self.assertEqual(released, [2])
        self.assertEqual(seq.kv_num_tokens, 3)
        self.assertEqual(seq.block_table, [7])
        self.assertEqual(manager.used_block_ids, {7})
        self.assertEqual(manager.blocks[7].hash, -1)
        self.assertEqual(manager.blocks[2].ref_count, 0)

    def test_release_plan_requires_sequence_physical_state_update(self):
        manager = BlockManager(10, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(7)
        seq.num_scheduled_tokens = 1
        self.assign_blocks(manager, seq, [7, 2], with_hashes=True)
        plan = manager.validate_release_unused_tail_blocks(
            seq,
            source_kv_num_tokens=8,
            new_kv_num_tokens=3,
        )
        before = self.snapshot(manager, seq)

        with self.assertRaisesRegex(RuntimeError, 'must be updated'):
            manager.apply_release_plan(seq, plan)

        self.assertEqual(self.snapshot(manager, seq), before)

    def test_decode_commit_validation_is_pure_and_checks_staged_length(self):
        manager = BlockManager(10, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(7)
        seq.num_scheduled_tokens = 1
        self.assign_blocks(manager, seq, [7, 2])
        before = self.snapshot(manager, seq)

        self.assertEqual(manager.validate_decode_commit(seq), 8)
        self.assertEqual(self.snapshot(manager, seq), before)

        seq.kv_num_tokens = seq.num_tokens
        invalid_before = self.snapshot(manager, seq)
        with self.assertRaisesRegex(ValueError, 'exceed'):
            manager.validate_decode_commit(seq)
        self.assertEqual(self.snapshot(manager, seq), invalid_before)

    def test_independent_validated_plans_can_apply_in_sequence(self):
        manager = BlockManager(12, 4, prefix_cache_enabled=False)
        first = Sequence(list(range(8)))
        second = Sequence(list(range(8)))
        first.commit_kv_tokens(7)
        second.commit_kv_tokens(7)
        first.num_scheduled_tokens = 1
        second.num_scheduled_tokens = 1
        self.assign_blocks(manager, first, [7, 2], with_hashes=True)
        self.assign_blocks(manager, second, [9, 4], with_hashes=True)
        first_plan = manager.validate_release_unused_tail_blocks(
            first,
            source_kv_num_tokens=8,
            new_kv_num_tokens=3,
        )
        second_plan = manager.validate_release_unused_tail_blocks(
            second,
            source_kv_num_tokens=8,
            new_kv_num_tokens=3,
        )

        first.apply_kv_compression(51, 8, 3, 2)
        self.assertEqual(manager.apply_release_plan(first, first_plan), [2])
        second.apply_kv_compression(52, 8, 3, 2)
        self.assertEqual(manager.apply_release_plan(second, second_plan), [4])

        self.assertEqual(first.block_table, [7])
        self.assertEqual(second.block_table, [9])
        self.assertEqual(manager.used_block_ids, {7, 9})

    def test_table_changed_release_plan_is_rejected_without_partial_mutation(self):
        manager = BlockManager(10, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(8)
        self.assign_blocks(manager, seq, [7, 2], with_hashes=True)
        plan = manager.validate_release_unused_tail_blocks(
            seq,
            source_kv_num_tokens=8,
            new_kv_num_tokens=3,
        )
        seq.apply_kv_compression(61, 8, 3, 2)
        seq.block_table.reverse()
        before_apply = self.snapshot(manager, seq)

        with self.assertRaisesRegex(RuntimeError, 'block table changed'):
            manager.apply_release_plan(seq, plan)

        self.assertEqual(self.snapshot(manager, seq), before_apply)

    def test_stale_release_plan_is_rejected_without_partial_mutation(self):
        manager = BlockManager(10, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(8)
        self.assign_blocks(manager, seq, [7, 2], with_hashes=True)
        plan = manager.validate_release_unused_tail_blocks(
            seq,
            source_kv_num_tokens=8,
            new_kv_num_tokens=3,
        )
        seq.apply_kv_compression(62, 8, 3, 2)
        manager.blocks[2].ref_count = 2
        before_apply = self.snapshot(manager, seq)

        with self.assertRaisesRegex(RuntimeError, 'ownership changed'):
            manager.apply_release_plan(seq, plan)

        self.assertEqual(self.snapshot(manager, seq), before_apply)

    def test_multiple_release_validation_failures_are_atomic(self):
        manager = BlockManager(8, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(8)
        self.assign_blocks(manager, seq, [1, 6], with_hashes=True)
        seq.block_table[1] = 1
        manager.blocks[1].ref_count = 2
        manager.hash_to_block_id[999] = 1
        before = self.snapshot(manager, seq)

        with self.assertRaisesRegex(RuntimeError, 'duplicate IDs'):
            manager.validate_release_unused_tail_blocks(
                seq,
                source_kv_num_tokens=8,
                new_kv_num_tokens=4,
            )

        self.assertEqual(self.snapshot(manager, seq), before)

    def test_compression_rejects_shared_prefix_blocks(self):
        manager = BlockManager(12, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(12)))
        seq.commit_kv_tokens(12)
        self.assign_blocks(manager, seq, [7, 3, 10], with_hashes=True)
        manager.blocks[3].ref_count = 2
        before_table = list(seq.block_table)
        before_used = set(manager.used_block_ids)
        before_free = list(manager.free_block_ids)
        before_hashes = dict(manager.hash_to_block_id)

        with self.assertRaisesRegex(RuntimeError, 'request-exclusive'):
            manager.validate_release_unused_tail_blocks(
                seq,
                source_kv_num_tokens=12,
                new_kv_num_tokens=4,
            )

        self.assertEqual(seq.block_table, before_table)
        self.assertEqual(manager.used_block_ids, before_used)
        self.assertEqual(list(manager.free_block_ids), before_free)
        self.assertEqual(manager.hash_to_block_id, before_hashes)
        self.assertEqual(manager.blocks[3].ref_count, 2)

    def test_compression_source_includes_pending_decode_token_even_within_same_block(self):
        manager = BlockManager(8, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(5)
        seq.num_scheduled_tokens = 1
        self.assign_blocks(manager, seq, [7, 2])
        before_table = list(seq.block_table)
        before_used = set(manager.used_block_ids)

        with self.assertRaisesRegex(
            ValueError, 'include every scheduled KV token'
        ):
            manager.validate_release_unused_tail_blocks(
                seq,
                source_kv_num_tokens=5,
                new_kv_num_tokens=4,
            )

        self.assertEqual(seq.block_table, before_table)
        self.assertEqual(manager.used_block_ids, before_used)

    def test_same_block_shrink_releases_nothing_but_invalidates_hashes(self):
        manager = BlockManager(8, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(6)
        self.assign_blocks(manager, seq, [5, 1], with_hashes=True)

        released = self.apply_compression(
            manager,
            seq,
            source_kv_num_tokens=6,
            new_kv_num_tokens=5,
        )

        self.assertEqual(released, [])
        self.assertEqual(seq.block_table, [5, 1])
        self.assertEqual(manager.used_block_ids, {5, 1})
        self.assertEqual(manager.hash_to_block_id, {})

    def test_single_block_shrink_releases_nothing(self):
        manager = BlockManager(4, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(4)))
        seq.commit_kv_tokens(3)
        self.assign_blocks(manager, seq, [2], with_hashes=True)

        released = self.apply_compression(
            manager,
            seq,
            source_kv_num_tokens=3,
            new_kv_num_tokens=2,
        )

        self.assertEqual(released, [])
        self.assertEqual(seq.block_table, [2])
        self.assertEqual(manager.blocks[2].hash, -1)

    def test_exact_block_boundary_releases_the_next_block(self):
        manager = BlockManager(10, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(12)))
        seq.commit_kv_tokens(12)
        self.assign_blocks(manager, seq, [8, 2, 6])

        released = self.apply_compression(
            manager,
            seq,
            source_kv_num_tokens=12,
            new_kv_num_tokens=8,
        )

        self.assertEqual(released, [6])
        self.assertEqual(seq.block_table, [8, 2])
        self.assertEqual(manager.blocks[6].ref_count, 0)

    def test_zero_length_release_is_supported(self):
        manager = BlockManager(6, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(5)))
        seq.commit_kv_tokens(5)
        self.assign_blocks(manager, seq, [4, 1])

        released = self.apply_compression(
            manager,
            seq,
            source_kv_num_tokens=5,
            new_kv_num_tokens=0,
        )

        self.assertEqual(released, [4, 1])
        self.assertEqual(seq.block_table, [])
        self.assertEqual(manager.used_block_ids, set())

    def test_can_append_uses_physical_not_logical_length(self):
        manager = BlockManager(1, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(100)))
        seq.commit_kv_tokens(3)
        self.assign_blocks(manager, seq, [0])

        self.assertTrue(manager.can_append(seq))
        seq.commit_kv_tokens(1)
        self.assertFalse(manager.can_append(seq))

    def test_may_append_after_compressed_block_boundary_needs_no_hash(self):
        manager = BlockManager(8, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(4)
        self.assign_blocks(manager, seq, [7])
        seq.num_scheduled_tokens = 1

        manager.may_append(seq)

        self.assertEqual(len(seq.block_table), 2)
        self.assertEqual(manager.blocks[seq.block_table[0]].hash, -1)
        self.assertEqual(manager.blocks[seq.block_table[1]].hash, -1)

    def test_prefix_reprefill_exact_boundary_hashes_only_after_success(self):
        manager = BlockManager(4, 2, prefix_cache_enabled=True)
        seq = Sequence([1, 2])
        seq.block_size = 2
        seq.commit_kv_tokens(1)
        self.assign_blocks(manager, seq, [3])
        seq.num_scheduled_tokens = 1

        manager.may_append(seq)

        self.assertEqual(seq.block_table, [3])
        self.assertEqual(manager.blocks[3].hash, -1)
        seq.commit_kv_tokens(1)
        manager.hash_computed_blocks(seq, seq.kv_num_tokens)
        self.assertNotEqual(manager.blocks[3].hash, -1)
        self.assertEqual(manager.blocks[3].token_ids, [1, 2])

    def test_disabled_prefix_allocation_creates_no_hash_entries(self):
        manager = BlockManager(6, 4, prefix_cache_enabled=True)
        seq = Sequence(list(range(8)))

        manager.allocate(seq, disable_prefix_cache=True)

        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertEqual(manager.hash_to_block_id, {})
        self.assertTrue(all(manager.blocks[i].hash == -1 for i in seq.block_table))

    def test_disabled_prefix_capacity_check_matches_allocation(self):
        manager = BlockManager(3, 4, prefix_cache_enabled=True)
        first = Sequence(list(range(8)))
        manager.allocate(first)
        manager.hash_computed_blocks(first, 8)
        second = Sequence(list(range(8)))

        self.assertTrue(manager.can_allocate(second))
        self.assertFalse(manager.can_allocate(
            second, disable_prefix_cache=True
        ))
        with self.assertRaisesRegex(RuntimeError, 'insufficient free'):
            manager.allocate(second, disable_prefix_cache=True)
        self.assertEqual(second.block_table, [])

    def test_release_rejects_prefix_enabled_manager_without_mutation(self):
        manager = BlockManager(4, 4, prefix_cache_enabled=True)
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(8)
        self.assign_blocks(manager, seq, [1, 3])
        before_table = list(seq.block_table)
        before_used = set(manager.used_block_ids)

        with self.assertRaisesRegex(RuntimeError, 'prefix cache disabled'):
            manager.validate_release_unused_tail_blocks(
                seq,
                source_kv_num_tokens=8,
                new_kv_num_tokens=4,
            )

        self.assertEqual(seq.block_table, before_table)
        self.assertEqual(manager.used_block_ids, before_used)

    def test_chunked_prefill_does_not_publish_uncomputed_future_blocks(self):
        manager = BlockManager(8, 4, prefix_cache_enabled=True)
        first = Sequence(list(range(8)))
        manager.allocate(first)

        manager.hash_computed_blocks(first, 4)

        self.assertEqual(len(manager.hash_to_block_id), 1)
        second = Sequence(list(range(8)))
        manager.allocate(second)
        self.assertEqual(second.num_cached_tokens, 4)
        self.assertEqual(second.block_table[0], first.block_table[0])
        self.assertNotEqual(second.block_table[1], first.block_table[1])

    def test_used_prefix_hits_need_only_one_private_tail_block(self):
        manager = BlockManager(4, 4, prefix_cache_enabled=True)
        first = Sequence(list(range(12)))
        manager.allocate(first)
        manager.hash_computed_blocks(first, 12)
        self.assertEqual(len(manager.free_block_ids), 1)

        second = Sequence(list(range(12)))

        self.assertTrue(manager.can_allocate(second))
        manager.allocate(second)
        self.assertEqual(second.num_cached_tokens, 8)
        self.assertEqual(second.block_table[:2], first.block_table[:2])
        self.assertNotEqual(second.block_table[2], first.block_table[2])

    def test_may_append_capacity_failure_is_atomic(self):
        manager = BlockManager(2, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(12)))
        seq.commit_kv_tokens(4)
        self.assign_blocks(manager, seq, [1])
        seq.num_scheduled_tokens = 8
        before_table = list(seq.block_table)
        before_used = set(manager.used_block_ids)
        before_free = list(manager.free_block_ids)

        self.assertFalse(manager.can_append(seq))
        with self.assertRaisesRegex(RuntimeError, 'insufficient free'):
            manager.may_append(seq)

        self.assertEqual(seq.block_table, before_table)
        self.assertEqual(manager.used_block_ids, before_used)
        self.assertEqual(list(manager.free_block_ids), before_free)

    def test_prefix_cache_hit_behavior_is_preserved_when_enabled(self):
        manager = BlockManager(6, 4, prefix_cache_enabled=True)
        first = Sequence(list(range(8)))
        manager.allocate(first)
        manager.hash_computed_blocks(first, 8)
        original_table = list(first.block_table)
        self.assertEqual(len(manager.hash_to_block_id), 2)
        manager.deallocate(first)

        second = Sequence(list(range(8)))
        manager.allocate(second)

        self.assertEqual(second.block_table[0], original_table[0])
        self.assertNotEqual(second.block_table[1], original_table[1])
        self.assertEqual(second.num_cached_tokens, 4)
        self.assertEqual(len(manager.hash_to_block_id), 2)

    def test_release_rejects_invalid_table_without_partial_mutation(self):
        manager = BlockManager(8, 4, prefix_cache_enabled=False)
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(8)
        self.assign_blocks(manager, seq, [1, 6])
        seq.block_table[1] = 1
        before_used = set(manager.used_block_ids)
        before_free = list(manager.free_block_ids)

        with self.assertRaisesRegex(RuntimeError, 'duplicate IDs'):
            manager.validate_release_unused_tail_blocks(
                seq,
                source_kv_num_tokens=8,
                new_kv_num_tokens=4,
            )

        self.assertEqual(seq.block_table, [1, 1])
        self.assertEqual(manager.used_block_ids, before_used)
        self.assertEqual(list(manager.free_block_ids), before_free)


if __name__ == '__main__':
    unittest.main()
