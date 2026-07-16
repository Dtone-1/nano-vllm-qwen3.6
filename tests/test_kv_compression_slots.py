import unittest

import torch

from nanovllm.kv_compression.events import KVCompressionRequest
from nanovllm.kv_compression.slots import (
    build_compaction_positions,
    compact_request_kv_,
    gather_paged_rows,
    logical_position_to_slot,
    logical_positions_to_slots,
)


class PagedKVSlotTests(unittest.TestCase):

    def test_logical_positions_map_through_noncontiguous_block_table(self):
        block_table = [7, 23, 2, 41, 9]
        positions = [0, 3, 4, 7, 8, 16, 19]
        expected = [28, 31, 92, 95, 8, 36, 39]
        actual = [
            logical_position_to_slot(block_table, position, 4)
            for position in positions
        ]
        self.assertEqual(actual, expected)

    def test_batched_slot_mapping_and_gather(self):
        tables = torch.tensor([[7, 23, 2], [5, 1, 8]], dtype=torch.int32)
        positions = torch.tensor([[0, 4, 9], [3, 5, 8]], dtype=torch.int64)
        slots = logical_positions_to_slots(tables, positions, block_size=4)
        self.assertEqual(slots.tolist(), [[28, 92, 9], [23, 5, 32]])

        cache = torch.arange(40 * 4, dtype=torch.float32).reshape(40, 4, 1, 1)
        gathered = gather_paged_rows(
            cache, tables, positions, block_size=4
        )
        self.assertEqual(gathered[..., 0, 0].tolist(), slots.float().tolist())

    def test_slot_mapping_rejects_negative_oob_and_invalid_blocks(self):
        with self.assertRaisesRegex(ValueError, 'non-negative'):
            logical_position_to_slot([1], -1, 4)
        with self.assertRaisesRegex(IndexError, 'exceeds'):
            logical_position_to_slot([1], 4, 4)
        with self.assertRaisesRegex(ValueError, 'invalid'):
            logical_position_to_slot([-1], 0, 4)
        with self.assertRaisesRegex(ValueError, 'invalid'):
            logical_positions_to_slots(
                torch.tensor([[2, -1]]),
                torch.tensor([[4]]),
                block_size=4,
            )

    @staticmethod
    def make_request():
        return KVCompressionRequest(
            request_id=1,
            seq_id=2,
            batch_index=0,
            source_kv_num_tokens=13,
            window_start=1,
            window_end=9,
            keep_tokens=3,
            required_window_indices=(7,),
            new_kv_num_tokens=8,
            new_kv_uncompressed_start=4,
        )

    def test_build_positions_preserves_prefix_and_tail(self):
        source, destination = build_compaction_positions(
            self.make_request(), torch.tensor([0, 3, 7])
        )
        self.assertEqual(source.tolist(), [1, 4, 8, 9, 10, 11, 12])
        self.assertEqual(destination.tolist(), [1, 2, 3, 4, 5, 6, 7])

    def test_build_positions_rejects_missing_required_token(self):
        with self.assertRaisesRegex(ValueError, 'every required token'):
            build_compaction_positions(
                self.make_request(), torch.tensor([0, 1, 2])
            )

    def test_noncontiguous_overlap_compaction_is_gather_then_scatter(self):
        block_size = 4
        block_table = torch.tensor([7, 23, 2, 41], dtype=torch.int64)
        total_blocks = 50
        flat_values = torch.arange(
            total_blocks * block_size, dtype=torch.float32
        )
        k_cache = flat_values.reshape(total_blocks, block_size, 1, 1).clone()
        v_cache = (-flat_values).reshape(total_blocks, block_size, 1, 1).clone()
        original_k = k_cache.clone()
        original_v = v_cache.clone()
        request = self.make_request()
        keep = torch.tensor([0, 3, 7])
        source, destination = build_compaction_positions(request, keep)
        source_slots = logical_positions_to_slots(
            block_table.unsqueeze(0),
            source.unsqueeze(0),
            block_size=block_size,
        ).squeeze(0)
        destination_slots = logical_positions_to_slots(
            block_table.unsqueeze(0),
            destination.unsqueeze(0),
            block_size=block_size,
        ).squeeze(0)

        compact_request_kv_(
            k_cache,
            v_cache,
            block_table,
            request,
            keep,
            block_size=block_size,
        )

        flat_original_k = original_k.reshape(-1, 1, 1)
        flat_original_v = original_v.reshape(-1, 1, 1)
        flat_k = k_cache.reshape(-1, 1, 1)
        flat_v = v_cache.reshape(-1, 1, 1)
        torch.testing.assert_close(
            flat_k[destination_slots], flat_original_k[source_slots]
        )
        torch.testing.assert_close(
            flat_v[destination_slots], flat_original_v[source_slots]
        )
        prefix_slot = logical_position_to_slot(block_table.tolist(), 0, block_size)
        torch.testing.assert_close(flat_k[prefix_slot], flat_original_k[prefix_slot])

    def test_same_block_and_exact_boundary_positions(self):
        request = KVCompressionRequest(
            request_id=3,
            seq_id=4,
            batch_index=0,
            source_kv_num_tokens=5,
            window_start=1,
            window_end=4,
            keep_tokens=2,
            required_window_indices=(2,),
            new_kv_num_tokens=4,
            new_kv_uncompressed_start=3,
        )
        source, destination = build_compaction_positions(
            request, torch.tensor([0, 2])
        )
        self.assertEqual(source.tolist(), [1, 3, 4])
        self.assertEqual(destination.tolist(), [1, 2, 3])

    def test_compaction_rejects_duplicate_destinations(self):
        cache = torch.zeros(2, 4, 1, 1)
        with self.assertRaisesRegex(ValueError, 'unique'):
            from nanovllm.kv_compression.slots import compact_paged_kv_
            compact_paged_kv_(
                cache,
                cache.clone(),
                torch.tensor([0, 1]),
                torch.tensor([0, 1]),
                torch.tensor([0, 0]),
                block_size=4,
            )

    def test_compaction_rejects_duplicate_physical_block_mapping(self):
        cache = torch.zeros(2, 4, 1, 1)
        with self.assertRaisesRegex(ValueError, 'duplicate physical slots'):
            from nanovllm.kv_compression.slots import compact_paged_kv_
            compact_paged_kv_(
                cache,
                cache.clone(),
                torch.tensor([0, 0]),
                torch.tensor([0, 4]),
                torch.tensor([0, 1]),
                block_size=4,
            )

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_noncontiguous_compaction_matches_cpu(self):
        block_table = torch.tensor([3, 0, 5], dtype=torch.long)
        request = self.make_request()
        keep = torch.tensor([0, 3, 7], dtype=torch.long)
        values = torch.arange(24, dtype=torch.float32).reshape(6, 4, 1, 1)
        cpu_k = values.clone()
        cpu_v = -values.clone()
        compact_request_kv_(
            cpu_k,
            cpu_v,
            block_table,
            request,
            keep,
            block_size=4,
        )
        cuda_k = values.cuda()
        cuda_v = -values.cuda()
        compact_request_kv_(
            cuda_k,
            cuda_v,
            block_table.cuda(),
            request,
            keep.cuda(),
            block_size=4,
        )
        torch.testing.assert_close(cuda_k.cpu(), cpu_k)
        torch.testing.assert_close(cuda_v.cpu(), cpu_v)


if __name__ == '__main__':
    unittest.main()
