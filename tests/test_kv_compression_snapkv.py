import unittest

import torch

from nanovllm.kv_compression.snapkv import (
    gqa_attention_logits,
    select_indices_from_scores,
    select_snapkv_indices,
    snapkv_token_scores,
)


class SnapKVTests(unittest.TestCase):

    def test_gqa_query_heads_reduce_to_kv_heads_correctly(self):
        query = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 2.0]]])
        keys = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]])

        logits = gqa_attention_logits(query, keys, scale=1.0)

        self.assertEqual(tuple(logits.shape), (1, 2, 2, 2))
        expected = torch.tensor([[[[1.0, 0.0], [2.0, 0.0]], [[1.0, 0.0], [2.0, 0.0]]]])
        torch.testing.assert_close(logits, expected)
        expected_scores = torch.softmax(expected, dim=-1).mean(dim=(1, 2))
        torch.testing.assert_close(
            snapkv_token_scores(query, keys, scale=1.0),
            expected_scores,
        )

    def test_snapkv_keep_budget_and_required_tokens(self):
        scores = torch.tensor([[0.9, 0.8, 0.01, 0.7]])
        required = torch.tensor([False, False, True, False])

        selected = select_indices_from_scores(
            scores, keep_tokens=2, required_mask=required
        )

        self.assertEqual(selected.tolist(), [[0, 2]])

    def test_stable_ties_prefer_earlier_positions(self):
        scores = torch.ones(1, 5)
        selected = select_indices_from_scores(scores, keep_tokens=3)
        self.assertEqual(selected.tolist(), [[0, 1, 2]])

    def test_mha_and_mqa_shapes(self):
        mha_query = torch.randn(2, 3, 4)
        mha_keys = torch.randn(2, 6, 3, 4)
        mqa_query = torch.randn(2, 4, 4)
        mqa_keys = torch.randn(2, 6, 1, 4)

        self.assertEqual(
            tuple(gqa_attention_logits(mha_query, mha_keys).shape),
            (2, 3, 1, 6),
        )
        self.assertEqual(
            tuple(gqa_attention_logits(mqa_query, mqa_keys).shape),
            (2, 1, 4, 6),
        )

    def test_invalid_gqa_divisibility_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'divisible'):
            gqa_attention_logits(
                torch.randn(1, 3, 4),
                torch.randn(1, 5, 2, 4),
            )
        with self.assertRaisesRegex(ValueError, 'positive and finite'):
            gqa_attention_logits(
                torch.randn(1, 2, 4),
                torch.randn(1, 5, 1, 4),
                scale=True,
            )
        with self.assertRaisesRegex(TypeError, 'floating-point'):
            gqa_attention_logits(
                torch.ones(1, 2, 4, dtype=torch.int64),
                torch.randn(1, 5, 1, 4),
            )

    def test_required_budget_and_mask_shape_are_validated(self):
        scores = torch.arange(5, dtype=torch.float32).unsqueeze(0)
        with self.assertRaisesRegex(ValueError, 'exceed'):
            select_indices_from_scores(
                scores,
                keep_tokens=1,
                required_mask=torch.tensor([True, True, False, False, False]),
            )
        with self.assertRaisesRegex(ValueError, 'wrong length'):
            select_indices_from_scores(
                scores,
                keep_tokens=2,
                required_mask=torch.tensor([True, False]),
            )

    def test_smoothing_preserves_score_length(self):
        query = torch.randn(2, 4, 3)
        keys = torch.randn(2, 7, 2, 3)
        raw = snapkv_token_scores(query, keys, smoothing_window=1)
        smoothed = snapkv_token_scores(query, keys, smoothing_window=3)
        self.assertEqual(tuple(raw.shape), (2, 7))
        self.assertEqual(tuple(smoothed.shape), (2, 7))

    def test_each_kv_layer_may_keep_different_positions_with_same_length(self):
        keys = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]], [[-1.0, 0.0]], [[0.0, -1.0]]]])
        first = select_snapkv_indices(
            torch.tensor([[[4.0, 0.0]]]),
            keys,
            keep_tokens=1,
            scale=1.0,
        )
        second = select_snapkv_indices(
            torch.tensor([[[0.0, 4.0]]]),
            keys,
            keep_tokens=1,
            scale=1.0,
        )

        self.assertEqual(tuple(first.shape), tuple(second.shape))
        self.assertNotEqual(first.tolist(), second.tolist())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_gqa_selection_matches_cpu(self):
        query = torch.tensor(
            [[[4.0, 0.0], [2.0, 0.0], [0.0, 4.0], [0.0, 2.0]]]
        )
        keys = torch.tensor(
            [[
                [[1.0, 0.0], [0.0, 1.0]],
                [[0.5, 0.0], [0.0, 0.5]],
                [[-1.0, 0.0], [0.0, -1.0]],
                [[0.0, 1.0], [1.0, 0.0]],
            ]]
        )
        required = torch.tensor([False, False, True, False])
        cpu = select_snapkv_indices(
            query,
            keys,
            keep_tokens=2,
            required_mask=required,
            scale=1.0,
        )
        cuda = select_snapkv_indices(
            query.cuda(),
            keys.cuda(),
            keep_tokens=2,
            required_mask=required.cuda(),
            scale=1.0,
        ).cpu()
        self.assertEqual(cuda.tolist(), cpu.tolist())


if __name__ == '__main__':
    unittest.main()
