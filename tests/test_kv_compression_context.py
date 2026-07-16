import unittest

import torch

from nanovllm.kv_compression.events import (
    KVCompressionProgress,
    KVCompressionRequest,
)
from nanovllm.utils.context import get_context, reset_context, set_context


def make_progress():
    request = KVCompressionRequest(
        request_id=3,
        seq_id=7,
        batch_index=0,
        source_kv_num_tokens=9,
        window_start=1,
        window_end=9,
        keep_tokens=4,
        required_window_indices=(7,),
        new_kv_num_tokens=5,
        new_kv_uncompressed_start=5,
    )
    return KVCompressionProgress(request, num_kv_layers=2)


class KVCompressionContextTests(unittest.TestCase):

    def tearDown(self):
        reset_context()

    def test_existing_positional_context_contract_is_preserved(self):
        slot_mapping = torch.tensor([4], dtype=torch.int32)
        state_indices = torch.tensor([2], dtype=torch.int32)
        set_context(
            False,
            None,
            None,
            0,
            0,
            slot_mapping,
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([[1]], dtype=torch.int32),
            state_indices,
        )

        context = get_context()
        self.assertIs(context.slot_mapping, slot_mapping)
        self.assertIs(context.state_indices, state_indices)
        self.assertFalse(context.has_kv_compression)

    def test_decode_context_carries_progress_and_base_lengths(self):
        progress = make_progress()
        context_lens = torch.tensor([9], dtype=torch.int32)
        base_lens = context_lens.clone()

        set_context(
            False,
            context_lens=context_lens,
            kv_compression_progress=(progress,),
            kv_compression_base_context_lens=base_lens,
        )

        context = get_context()
        self.assertTrue(context.has_kv_compression)
        self.assertEqual(context.kv_compression_progress, (progress,))
        self.assertIs(context.kv_compression_base_context_lens, base_lens)
        context.context_lens[0] = 5
        self.assertEqual(base_lens.tolist(), [9])

    def test_invalid_or_prefill_progress_is_rejected(self):
        progress = make_progress()
        with self.assertRaisesRegex(TypeError, 'tuple'):
            set_context(False, kv_compression_progress=[progress])
        with self.assertRaisesRegex(ValueError, 'decode-only'):
            set_context(
                True,
                kv_compression_progress=(progress,),
                kv_compression_base_context_lens=torch.tensor([9]),
            )
        with self.assertRaisesRegex(ValueError, 'base context'):
            set_context(False, kv_compression_progress=(progress,))
        with self.assertRaisesRegex(ValueError, 'shape, dtype and device'):
            set_context(
                False,
                context_lens=torch.tensor([9], dtype=torch.int32),
                kv_compression_progress=(progress,),
                kv_compression_base_context_lens=torch.tensor(
                    [9], dtype=torch.int64
                ),
            )

    def test_reset_removes_transient_progress(self):
        progress = make_progress()
        set_context(
            False,
            context_lens=torch.tensor([9]),
            kv_compression_progress=(progress,),
            kv_compression_base_context_lens=torch.tensor([9]),
        )
        reset_context()
        self.assertFalse(get_context().has_kv_compression)
        self.assertEqual(get_context().kv_compression_progress, ())
        self.assertEqual(get_context().kv_compression_events, ())


if __name__ == '__main__':
    unittest.main()
