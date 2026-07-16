import pickle
import unittest
from types import SimpleNamespace

import torch

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.kv_compression.events import KVCompressionRequest
from nanovllm.kv_compression.metadata import (
    build_decode_batch_metadata,
    build_prefill_span,
)
from nanovllm.utils.context import get_context, reset_context


def make_compressed_decode_seq(seq_id=17):
    seq = Sequence(list(range(13)))
    seq.seq_id = seq_id
    seq.kv_num_tokens = 8
    seq.kv_uncompressed_start = 1
    seq.num_scheduled_tokens = 1
    seq.block_table = [7, 23, 2]
    seq.state_slot_id = 4
    return seq


def make_request(seq_id=17, batch_index=0, request_id=9):
    return KVCompressionRequest(
        request_id=request_id,
        seq_id=seq_id,
        batch_index=batch_index,
        source_kv_num_tokens=9,
        window_start=1,
        window_end=9,
        keep_tokens=4,
        required_window_indices=(7,),
        new_kv_num_tokens=5,
        new_kv_uncompressed_start=5,
    )


class KVCompressionMetadataTests(unittest.TestCase):

    def setUp(self):
        self.original_block_size = Sequence.block_size
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = self.original_block_size
        reset_context()

    @staticmethod
    def make_runner(*, compression_enabled, is_hybrid=False):
        runner = ModelRunner.__new__(ModelRunner)
        runner.config = SimpleNamespace(
            kv_compress_enabled=compression_enabled,
            num_kv_layers=2,
            is_hybrid=is_hybrid,
        )
        runner.block_size = 4
        max_seqs = 4
        max_blocks = 8
        runner.decode_cpu_input_ids = torch.empty(
            max_seqs, dtype=torch.int64
        )
        runner.decode_cpu_positions = torch.empty(
            max_seqs, dtype=torch.int64
        )
        runner.decode_cpu_slot_mapping = torch.empty(
            max_seqs, dtype=torch.int32
        )
        runner.decode_cpu_context_lens = torch.empty(
            max_seqs, dtype=torch.int32
        )
        runner.decode_cpu_block_tables = torch.full(
            (max_seqs, max_blocks), 99, dtype=torch.int32
        )
        runner.decode_gpu_input_ids = torch.empty(
            max_seqs, dtype=torch.int64
        )
        runner.decode_gpu_positions = torch.empty(
            max_seqs, dtype=torch.int64
        )
        runner.decode_gpu_slot_mapping = torch.empty(
            max_seqs, dtype=torch.int32
        )
        runner.decode_gpu_context_lens = torch.empty(
            max_seqs, dtype=torch.int32
        )
        runner.decode_gpu_block_tables = torch.full(
            (max_seqs, max_blocks), 77, dtype=torch.int32
        )
        if is_hybrid:
            runner.decode_cpu_state_indices = torch.empty(
                max_seqs, dtype=torch.int32
            )
            runner.decode_gpu_state_indices = torch.empty(
                max_seqs, dtype=torch.int32
            )
        return runner

    def test_prefill_key_length_stops_at_scheduled_chunk_end(self):
        seq = Sequence(list(range(10)))
        seq.num_scheduled_tokens = 4
        first = build_prefill_span(seq)
        self.assertEqual(
            (first.start, first.end, first.query_length, first.key_length),
            (0, 4, 4, 4),
        )

        seq.num_cached_tokens = 4
        seq.num_scheduled_tokens = 3
        second = build_prefill_span(seq)
        self.assertEqual(
            (second.start, second.end, second.query_length,
             second.key_length),
            (4, 7, 3, 7),
        )

    def test_reprefill_excludes_the_pending_completion_token(self):
        seq = Sequence([10, 11, 12])
        seq.append_token(13)
        seq.num_scheduled_tokens = 3

        span = build_prefill_span(seq)

        self.assertEqual(
            (span.start, span.end, span.query_length, span.key_length),
            (0, 3, 3, 3),
        )
        self.assertEqual(seq[span.start:span.end], [10, 11, 12])
        seq.num_scheduled_tokens = 4
        with self.assertRaisesRegex(ValueError, 'materialization limit'):
            build_prefill_span(seq)

    def test_decode_separates_logical_position_from_physical_slot(self):
        seq = make_compressed_decode_seq()
        metadata = build_decode_batch_metadata(
            [seq],
            block_size=4,
            num_kv_layers=2,
            compression_enabled=True,
        )
        row = metadata.rows[0]

        self.assertEqual(row.logical_position, 12)
        self.assertEqual(row.physical_write_position, 8)
        self.assertEqual(row.projected_kv_num_tokens, 9)
        self.assertEqual(row.slot, 8)
        self.assertEqual(row.block_table, (7, 23, 2))
        self.assertFalse(metadata.has_compression)

    def test_pending_request_becomes_progress_with_matching_source(self):
        seq = make_compressed_decode_seq()
        seq.pending_compression = make_request()

        metadata = build_decode_batch_metadata(
            [seq],
            block_size=4,
            num_kv_layers=3,
            compression_enabled=True,
        )

        self.assertTrue(metadata.has_compression)
        self.assertEqual(len(metadata.compression_progress), 1)
        progress = metadata.compression_progress[0]
        self.assertEqual(progress.request, seq.pending_compression)
        self.assertEqual(progress.num_kv_layers, 3)

    def test_prepare_decode_wires_compressed_context_metadata(self):
        runner = self.make_runner(
            compression_enabled=True, is_hybrid=True
        )
        seq = make_compressed_decode_seq()
        seq.pending_compression = make_request()

        input_ids, positions = runner.prepare_decode([seq])
        context = get_context()

        self.assertEqual(input_ids.tolist(), [12])
        self.assertEqual(positions.tolist(), [12])
        self.assertEqual(context.slot_mapping.tolist(), [8])
        self.assertEqual(context.context_lens.tolist(), [9])
        self.assertEqual(context.block_tables.tolist(), [[7, 23, 2]])
        self.assertEqual(context.state_indices.tolist(), [4])
        self.assertTrue(context.has_kv_compression)
        self.assertEqual(
            context.kv_compression_progress[0].request,
            seq.pending_compression,
        )
        self.assertEqual(
            context.kv_compression_base_context_lens.tolist(), [9]
        )
        self.assertIsNot(
            context.context_lens,
            context.kv_compression_base_context_lens,
        )

    def test_disabled_compression_preserves_existing_decode_metadata(self):
        seq = make_compressed_decode_seq()
        seq.block_table = [7, 23, 2, 41]

        row = build_decode_batch_metadata(
            [seq],
            block_size=4,
            num_kv_layers=0,
            compression_enabled=False,
        ).rows[0]

        self.assertEqual(row.logical_position, len(seq) - 1)
        self.assertEqual(row.physical_write_position, len(seq) - 1)
        self.assertEqual(row.projected_kv_num_tokens, len(seq))
        self.assertEqual(row.slot, 41 * 4)

    def test_disabled_compression_preserves_existing_behavior(self):
        runner = self.make_runner(compression_enabled=False)
        seq = make_compressed_decode_seq()
        seq.block_table = [7, 23, 2, 41]

        input_ids, positions = runner.prepare_decode([seq])
        context = get_context()

        self.assertEqual(input_ids.tolist(), [12])
        self.assertEqual(positions.tolist(), [12])
        self.assertEqual(context.context_lens.tolist(), [13])
        self.assertEqual(context.slot_mapping.tolist(), [41 * 4])
        self.assertEqual(
            context.block_tables.tolist(), [[7, 23, 2, 41]]
        )
        self.assertFalse(context.has_kv_compression)

    def test_tp_pickle_builds_identical_metadata(self):
        seq = make_compressed_decode_seq()
        seq.pending_compression = make_request()
        restored = pickle.loads(pickle.dumps(seq))

        expected = build_decode_batch_metadata(
            [seq],
            block_size=4,
            num_kv_layers=2,
            compression_enabled=True,
        )
        actual = build_decode_batch_metadata(
            [restored],
            block_size=4,
            num_kv_layers=2,
            compression_enabled=True,
        )

        self.assertEqual(actual, expected)

    def test_request_identity_source_and_batch_are_validated(self):
        cases = (
            make_request(seq_id=99),
            make_request(batch_index=1),
            KVCompressionRequest(
                request_id=9,
                seq_id=17,
                batch_index=0,
                source_kv_num_tokens=10,
                window_start=1,
                window_end=9,
                keep_tokens=4,
                required_window_indices=(),
                new_kv_num_tokens=6,
                new_kv_uncompressed_start=5,
            ),
        )
        for request in cases:
            seq = make_compressed_decode_seq()
            seq.pending_compression = request
            with self.subTest(request=request):
                with self.assertRaisesRegex(ValueError, 'mismatch|source'):
                    build_decode_batch_metadata(
                        [seq],
                        block_size=4,
                        num_kv_layers=2,
                        compression_enabled=True,
                    )

        seq = make_compressed_decode_seq()
        seq.kv_uncompressed_start = 7
        seq.pending_compression = make_request()
        with self.assertRaisesRegex(ValueError, 'frontier'):
            build_decode_batch_metadata(
                [seq],
                block_size=4,
                num_kv_layers=2,
                compression_enabled=True,
            )

    def test_decode_invariants_reject_invalid_staging_state(self):
        seq = make_compressed_decode_seq()
        seq.num_scheduled_tokens = 0
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            build_decode_batch_metadata(
                [seq],
                block_size=4,
                num_kv_layers=2,
                compression_enabled=True,
            )

        seq = make_compressed_decode_seq()
        seq.num_scheduled_tokens = True
        with self.assertRaisesRegex(TypeError, 'integer'):
            build_decode_batch_metadata(
                [seq],
                block_size=4,
                num_kv_layers=2,
                compression_enabled=True,
            )

        seq = make_compressed_decode_seq()
        seq.block_table = [7, 7, 2]
        with self.assertRaisesRegex(ValueError, 'duplicate physical'):
            build_decode_batch_metadata(
                [seq],
                block_size=4,
                num_kv_layers=2,
                compression_enabled=True,
            )

        seq = make_compressed_decode_seq()
        seq.pending_compression = make_request()
        with self.assertRaisesRegex(RuntimeError, 'disabled'):
            build_decode_batch_metadata(
                [seq],
                block_size=4,
                num_kv_layers=0,
                compression_enabled=False,
            )

    def test_hybrid_decode_requires_allocated_state_slot(self):
        runner = self.make_runner(
            compression_enabled=True, is_hybrid=True
        )
        seq = make_compressed_decode_seq()
        seq.state_slot_id = -1
        with self.assertRaisesRegex(RuntimeError, 'GDN state slot'):
            runner.prepare_decode([seq])

    def test_duplicate_request_ids_are_rejected(self):
        first = make_compressed_decode_seq(seq_id=17)
        second = make_compressed_decode_seq(seq_id=18)
        first.pending_compression = make_request(
            seq_id=17, batch_index=0, request_id=9
        )
        second.pending_compression = make_request(
            seq_id=18, batch_index=1, request_id=9
        )
        with self.assertRaisesRegex(ValueError, 'duplicate compression'):
            build_decode_batch_metadata(
                [first, second],
                block_size=4,
                num_kv_layers=2,
                compression_enabled=True,
            )


if __name__ == '__main__':
    unittest.main()
