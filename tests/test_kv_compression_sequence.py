import pickle
import unittest

from nanovllm.engine.sequence import Sequence


class TestKVCompressionSequence(unittest.TestCase):
    def test_sequence_logical_length_never_shrinks_after_compression(self):
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(7)
        seq.num_scheduled_tokens = 1

        applied = seq.apply_kv_compression(
            request_id=11,
            source_kv_num_tokens=8,
            new_kv_num_tokens=4,
            kv_uncompressed_start=3,
        )

        self.assertTrue(applied)
        self.assertEqual(seq.num_tokens, 8)
        self.assertEqual(seq.token_ids, list(range(8)))
        self.assertEqual(seq.kv_num_tokens, 4)

    def test_kv_length_shrinks_and_append_grows_physical_tail(self):
        seq = Sequence(list(range(6)))
        seq.commit_kv_tokens(6)
        seq.append_token(6)
        self.assertEqual(seq.num_tokens, 7)
        self.assertEqual(seq.kv_num_tokens, 6)

        seq.num_scheduled_tokens = 1
        seq.apply_kv_compression(
            request_id=1,
            source_kv_num_tokens=7,
            new_kv_num_tokens=4,
            kv_uncompressed_start=3,
        )
        self.assertEqual(seq.num_uncompressed_kv_tokens, 1)

        seq.num_scheduled_tokens = 0
        seq.append_token(7)
        self.assertEqual(seq.kv_num_tokens, 4)
        seq.commit_kv_tokens(1)
        self.assertEqual(seq.kv_num_tokens, 5)
        self.assertEqual(seq.num_uncompressed_kv_tokens, 2)

    def test_chunked_prefill_commits_only_scheduled_tokens(self):
        seq = Sequence(list(range(10)))

        seq.num_scheduled_tokens = 3
        seq.commit_kv_tokens(seq.num_scheduled_tokens)
        self.assertEqual(seq.kv_num_tokens, 3)
        self.assertEqual(seq.num_tokens, 10)

        seq.num_scheduled_tokens = 4
        seq.commit_kv_tokens(seq.num_scheduled_tokens)
        self.assertEqual(seq.kv_num_tokens, 7)
        self.assertEqual(seq.num_tokens, 10)

        with self.assertRaisesRegex(
            ValueError, 'cannot exceed the logical token length'
        ):
            seq.commit_kv_tokens(4)
        self.assertEqual(seq.kv_num_tokens, 7)

    def test_kv_block_properties_use_physical_length(self):
        seq = Sequence(list(range(11)))
        seq.block_size = 4
        self.assertEqual(seq.num_kv_blocks, 0)
        self.assertEqual(seq.last_kv_block_num_tokens, 0)

        seq.commit_kv_tokens(9)
        self.assertEqual(seq.num_blocks, 3)
        self.assertEqual(seq.num_kv_blocks, 3)
        self.assertEqual(seq.last_kv_block_num_tokens, 1)

    def test_pickle_preserves_seq_id_and_compression_fields(self):
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(7)
        seq.kv_uncompressed_start = 5
        seq.pending_compression = {'request_id': 19}
        seq.last_applied_compression_id = 17
        seq.compression_count = 3
        seq.state_slot_needs_reset = True

        state = seq.__getstate__()
        restored = pickle.loads(pickle.dumps(seq))

        self.assertEqual(state['version'], Sequence.serialization_version)
        self.assertEqual(restored.seq_id, seq.seq_id)
        self.assertEqual(restored.kv_num_tokens, 7)
        self.assertEqual(restored.kv_uncompressed_start, 5)
        self.assertEqual(
            restored.pending_compression, {'request_id': 19}
        )
        self.assertEqual(restored.last_applied_compression_id, 17)
        self.assertEqual(restored.compression_count, 3)
        self.assertTrue(restored.state_slot_needs_reset)

    def test_compression_event_is_applied_exactly_once(self):
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(7)
        seq.num_scheduled_tokens = 1
        seq.pending_compression = {'request_id': 23}

        first = seq.apply_kv_compression(23, 8, 5, 4)
        second = seq.apply_kv_compression(23, 8, 5, 4)
        stale = seq.apply_kv_compression(22, 8, 5, 4)

        self.assertTrue(first)
        self.assertFalse(second)
        self.assertFalse(stale)
        self.assertEqual(seq.kv_num_tokens, 5)
        self.assertEqual(seq.kv_uncompressed_start, 4)
        self.assertIsNone(seq.pending_compression)
        self.assertEqual(seq.last_applied_compression_id, 23)
        self.assertEqual(seq.compression_count, 1)

    def test_compression_validation_is_non_mutating(self):
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(7)
        seq.num_scheduled_tokens = 1
        seq.pending_compression = {'request_id': 31}
        before = (
            list(seq.token_ids),
            seq.num_tokens,
            seq.kv_num_tokens,
            seq.kv_uncompressed_start,
            seq.pending_compression,
            seq.last_applied_compression_id,
            seq.compression_count,
        )

        self.assertTrue(seq.validate_kv_compression(31, 8, 5, 4))
        self.assertEqual(
            (
                list(seq.token_ids),
                seq.num_tokens,
                seq.kv_num_tokens,
                seq.kv_uncompressed_start,
                seq.pending_compression,
                seq.last_applied_compression_id,
                seq.compression_count,
            ),
            before,
        )

        with self.assertRaisesRegex(ValueError, 'frontier'):
            seq.validate_kv_compression(31, 8, 5, 6)
        self.assertEqual(
            (
                list(seq.token_ids),
                seq.num_tokens,
                seq.kv_num_tokens,
                seq.kv_uncompressed_start,
                seq.pending_compression,
                seq.last_applied_compression_id,
                seq.compression_count,
            ),
            before,
        )

    def test_compression_requires_matching_source_and_strict_shrink(self):
        seq = Sequence(list(range(8)))
        seq.commit_kv_tokens(7)
        seq.num_scheduled_tokens = 1

        with self.assertRaisesRegex(
            ValueError, 'include every scheduled KV token'
        ):
            seq.apply_kv_compression(1, 6, 5, 4)
        with self.assertRaisesRegex(
            ValueError, 'include every scheduled KV token'
        ):
            seq.apply_kv_compression(1, 7, 5, 4)
        with self.assertRaisesRegex(ValueError, 'strictly shorten'):
            seq.apply_kv_compression(1, 8, 8, 4)
        with self.assertRaisesRegex(ValueError, 'frontier'):
            seq.apply_kv_compression(1, 8, 5, 6)

    def test_reset_kv_state_preserves_logical_and_compression_history(self):
        seq = Sequence(list(range(6)))
        seq.commit_kv_tokens(6)
        seq.kv_uncompressed_start = 4
        seq.pending_compression = {'request_id': 29}
        seq.last_applied_compression_id = 17
        seq.compression_count = 2
        logical_ids = list(seq.token_ids)

        seq.reset_kv_state()

        self.assertEqual(seq.num_tokens, 6)
        self.assertEqual(seq.token_ids, logical_ids)
        self.assertEqual(seq.kv_num_tokens, 0)
        self.assertEqual(seq.kv_uncompressed_start, 0)
        self.assertEqual(seq.num_uncompressed_kv_tokens, 0)
        self.assertIsNone(seq.pending_compression)
        self.assertEqual(seq.last_applied_compression_id, 17)
        self.assertEqual(seq.compression_count, 2)

    def test_legacy_tuple_states_are_supported(self):
        seven_item = (
            5,
            5,
            3,
            2,
            [7],
            -1,
            [0, 1, 2, 3, 4],
        )
        restored_prefill = Sequence.__new__(Sequence)
        restored_prefill.__setstate__(seven_item)
        self.assertEqual(restored_prefill.temperature, 1.0)
        self.assertEqual(restored_prefill.kv_num_tokens, 3)
        self.assertEqual(restored_prefill.token_ids, list(range(5)))

        eight_item = (6, 5, 6, 1, [7], 2, 9, 0.5)
        restored_decode = Sequence.__new__(Sequence)
        restored_decode.__setstate__(eight_item)
        self.assertEqual(restored_decode.temperature, 0.5)
        self.assertEqual(restored_decode.kv_num_tokens, 5)
        self.assertEqual(restored_decode.last_token, 9)
        self.assertEqual(restored_decode.token_ids, [])


if __name__ == '__main__':
    unittest.main()
