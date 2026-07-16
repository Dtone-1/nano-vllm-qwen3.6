import unittest

import torch
from torch import nn

from nanovllm.kv_compression.events import (
    KVCompressionProgress,
    KVCompressionRequest,
)
from nanovllm.kv_compression.runtime import (
    bind_kv_cache_layers,
    compress_attention_kv_layer_,
)
from nanovllm.kv_compression.slots import gather_paged_rows
from nanovllm.utils.context import get_context, reset_context, set_context


class FakeCacheLayer(nn.Module):

    def __init__(self):
        super().__init__()
        self.k_cache = torch.tensor([])
        self.v_cache = torch.tensor([])


class FakeCausalLM(nn.Module):

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [FakeCacheLayer(), FakeCacheLayer()]
        )
        self.mtp = nn.Module()
        self.mtp.layers = nn.ModuleList([FakeCacheLayer()])


def make_cache(block_table, *, num_blocks=4):
    cache = torch.zeros(num_blocks, 4, 1, 2, dtype=torch.float32)
    values = (
        (3.0, 0.0),
        (0.0, 3.0),
        (-3.0, 0.0),
        (0.0, -3.0),
        (0.25, 0.25),
    )
    for logical_position, value in enumerate(values):
        logical_block = logical_position // 4
        offset = logical_position % 4
        cache[block_table[logical_block], offset, 0] = torch.tensor(value)
    return cache


def make_request(**overrides):
    values = {
        'request_id': 11,
        'seq_id': 5,
        'batch_index': 0,
        'source_kv_num_tokens': 5,
        'window_start': 0,
        'window_end': 4,
        'keep_tokens': 1,
        'required_window_indices': (),
        'new_kv_num_tokens': 2,
        'new_kv_uncompressed_start': 1,
    }
    values.update(overrides)
    return KVCompressionRequest(**values)


class KVCompressionRuntimeTests(unittest.TestCase):

    def tearDown(self):
        reset_context()

    def test_binding_indexes_only_main_model_kv_layers(self):
        model = FakeCausalLM()
        kv_cache = torch.zeros(2, 3, 4, 4, 1, 2)

        main_count, cache_count = bind_kv_cache_layers(
            model,
            kv_cache,
            expected_num_kv_layers=2,
            compression_enabled=True,
            smoothing_window=3,
        )

        self.assertEqual((main_count, cache_count), (2, 3))
        first, second = model.model.layers
        auxiliary = model.mtp.layers[0]
        self.assertEqual(first.kv_layer_index, 0)
        self.assertEqual(second.kv_layer_index, 1)
        self.assertEqual(first.num_kv_layers, 2)
        self.assertTrue(first.kv_compress_enabled)
        self.assertIsNone(auxiliary.kv_layer_index)
        self.assertFalse(auxiliary.kv_compress_enabled)
        self.assertEqual(first.k_cache.data_ptr(), kv_cache[0, 0].data_ptr())
        self.assertEqual(second.k_cache.data_ptr(), kv_cache[0, 1].data_ptr())
        self.assertEqual(
            auxiliary.k_cache.data_ptr(), kv_cache[0, 2].data_ptr()
        )

    def test_binding_rejects_configured_layer_count_mismatch(self):
        with self.assertRaisesRegex(RuntimeError, 'configured KV-layer'):
            bind_kv_cache_layers(
                FakeCausalLM(),
                torch.zeros(2, 3, 4, 4, 1, 2),
                expected_num_kv_layers=3,
                compression_enabled=True,
                smoothing_window=1,
            )

    def test_event_waits_for_every_real_kv_layer(self):
        request = make_request()
        progress = KVCompressionProgress(request, num_kv_layers=2)
        context_lens = torch.tensor([5], dtype=torch.int32)
        block_tables = torch.tensor([[3, 0]], dtype=torch.int32)
        set_context(
            False,
            context_lens=context_lens,
            block_tables=block_tables,
            kv_compression_progress=(progress,),
            kv_compression_base_context_lens=context_lens.clone(),
        )
        first_k = make_cache([3, 0])
        first_v = -make_cache([3, 0])
        second_k = make_cache([3, 0])
        second_v = -make_cache([3, 0])

        first_count = compress_attention_kv_layer_(
            torch.tensor([[[4.0, 0.0]]]),
            first_k,
            first_v,
            context=get_context(),
            kv_layer_index=0,
            num_kv_layers=2,
            smoothing_window=1,
            scale=1.0,
        )

        self.assertEqual(first_count, 1)
        self.assertEqual(get_context().context_lens.tolist(), [2])
        self.assertEqual(
            get_context().kv_compression_progress[0].completed_layer_mask,
            0b01,
        )
        self.assertEqual(get_context().kv_compression_events, ())

        second_count = compress_attention_kv_layer_(
            torch.tensor([[[0.0, 4.0]]]),
            second_k,
            second_v,
            context=get_context(),
            kv_layer_index=1,
            num_kv_layers=2,
            smoothing_window=1,
            scale=1.0,
        )

        self.assertEqual(second_count, 1)
        completed = get_context().kv_compression_progress[0]
        self.assertEqual(completed.completed_layer_mask, 0b11)
        self.assertTrue(completed.event_emitted)
        self.assertEqual(len(get_context().kv_compression_events), 1)
        self.assertEqual(
            get_context().kv_compression_events[0].request_id,
            request.request_id,
        )

        first_rows = gather_paged_rows(
            first_k,
            block_tables,
            torch.tensor([[0, 1]]),
            block_size=4,
        )
        second_rows = gather_paged_rows(
            second_k,
            block_tables,
            torch.tensor([[0, 1]]),
            block_size=4,
        )
        self.assertEqual(first_rows[0, 0, 0].tolist(), [3.0, 0.0])
        self.assertEqual(second_rows[0, 0, 0].tolist(), [0.0, 3.0])
        self.assertEqual(first_rows[0, 1, 0].tolist(), [0.25, 0.25])
        self.assertEqual(second_rows[0, 1, 0].tolist(), [0.25, 0.25])

        snapshot = second_k.clone()
        duplicate_count = compress_attention_kv_layer_(
            torch.tensor([[[0.0, 4.0]]]),
            second_k,
            second_v,
            context=get_context(),
            kv_layer_index=1,
            num_kv_layers=2,
            smoothing_window=1,
            scale=1.0,
        )
        self.assertEqual(duplicate_count, 0)
        torch.testing.assert_close(second_k, snapshot)
        self.assertEqual(len(get_context().kv_compression_events), 1)

    def test_required_current_token_cannot_be_dropped(self):
        request = make_request(
            source_kv_num_tokens=4,
            required_window_indices=(3,),
            new_kv_num_tokens=1,
        )
        progress = KVCompressionProgress(request, num_kv_layers=1)
        context_lens = torch.tensor([4], dtype=torch.int32)
        block_tables = torch.tensor([[2]], dtype=torch.int32)
        set_context(
            False,
            context_lens=context_lens,
            block_tables=block_tables,
            kv_compression_progress=(progress,),
            kv_compression_base_context_lens=context_lens.clone(),
        )
        k_cache = make_cache([2, 0])
        v_cache = -make_cache([2, 0])

        compress_attention_kv_layer_(
            torch.tensor([[[8.0, 0.0]]]),
            k_cache,
            v_cache,
            context=get_context(),
            kv_layer_index=0,
            num_kv_layers=1,
            smoothing_window=1,
            scale=1.0,
        )

        kept = gather_paged_rows(
            k_cache,
            block_tables,
            torch.tensor([[0]]),
            block_size=4,
        )
        self.assertEqual(kept[0, 0, 0].tolist(), [0.0, -3.0])
        self.assertEqual(get_context().context_lens.tolist(), [1])
        self.assertEqual(len(get_context().kv_compression_events), 1)

    def test_mixed_batch_compacts_only_explicit_requests(self):
        second_request = make_request(
            request_id=12,
            seq_id=6,
            batch_index=1,
        )
        progress = (
            KVCompressionProgress(second_request, num_kv_layers=1),
        )
        context_lens = torch.tensor([7, 5], dtype=torch.int32)
        block_tables = torch.tensor(
            [[4, 5], [1, 2]], dtype=torch.int32
        )
        set_context(
            False,
            context_lens=context_lens,
            block_tables=block_tables,
            kv_compression_progress=progress,
            kv_compression_base_context_lens=context_lens.clone(),
        )
        first_cache = make_cache([4, 5], num_blocks=6)
        second_cache = make_cache([1, 2], num_blocks=6) * 10
        k_cache = first_cache + second_cache
        v_cache = -k_cache.clone()
        untouched_before = gather_paged_rows(
            k_cache,
            block_tables[:1],
            torch.tensor([[0, 1, 2, 3, 4]]),
            block_size=4,
        ).clone()

        count = compress_attention_kv_layer_(
            torch.tensor([[[4.0, 0.0]], [[0.0, 4.0]]]),
            k_cache,
            v_cache,
            context=get_context(),
            kv_layer_index=0,
            num_kv_layers=1,
            smoothing_window=1,
            scale=1.0,
        )

        self.assertEqual(count, 1)
        self.assertEqual(get_context().context_lens.tolist(), [7, 2])
        self.assertEqual(
            [event.request_id for event in get_context().kv_compression_events],
            [12],
        )
        untouched_after = gather_paged_rows(
            k_cache,
            block_tables[:1],
            torch.tensor([[0, 1, 2, 3, 4]]),
            block_size=4,
        )
        torch.testing.assert_close(untouched_after, untouched_before)
        rows = gather_paged_rows(
            k_cache,
            block_tables[1:],
            torch.tensor([[0, 1]]),
            block_size=4,
        )
        self.assertEqual(rows[0, 0, 0].tolist(), [0.0, 30.0])
        self.assertEqual(rows[0, 1, 0].tolist(), [2.5, 2.5])

    def test_two_requests_emit_once_after_two_kv_layers(self):
        first_request = make_request()
        second_request = make_request(
            request_id=12,
            seq_id=6,
            batch_index=1,
        )
        progress = (
            KVCompressionProgress(first_request, num_kv_layers=2),
            KVCompressionProgress(second_request, num_kv_layers=2),
        )
        context_lens = torch.tensor([5, 5], dtype=torch.int32)
        block_tables = torch.tensor(
            [[3, 0], [1, 2]], dtype=torch.int32
        )
        set_context(
            False,
            context_lens=context_lens,
            block_tables=block_tables,
            kv_compression_progress=progress,
            kv_compression_base_context_lens=context_lens.clone(),
        )
        first_layer_k = make_cache([3, 0]) + make_cache([1, 2]) * 10
        first_layer_v = -first_layer_k.clone()
        second_layer_k = first_layer_k.clone()
        second_layer_v = first_layer_v.clone()
        query = torch.tensor([[[4.0, 0.0]], [[0.0, 4.0]]])

        compress_attention_kv_layer_(
            query,
            first_layer_k,
            first_layer_v,
            context=get_context(),
            kv_layer_index=0,
            num_kv_layers=2,
            smoothing_window=1,
            scale=1.0,
        )
        self.assertEqual(get_context().kv_compression_events, ())

        compress_attention_kv_layer_(
            query,
            second_layer_k,
            second_layer_v,
            context=get_context(),
            kv_layer_index=1,
            num_kv_layers=2,
            smoothing_window=1,
            scale=1.0,
        )
        self.assertEqual(
            [event.request_id for event in get_context().kv_compression_events],
            [11, 12],
        )
        self.assertTrue(
            all(
                value.event_emitted
                for value in get_context().kv_compression_progress
            )
        )

    def test_layer_runtime_is_noop_without_requests(self):
        set_context(
            False,
            context_lens=torch.tensor([1], dtype=torch.int32),
            block_tables=torch.tensor([[0]], dtype=torch.int32),
        )
        cache = torch.zeros(1, 4, 1, 2)
        count = compress_attention_kv_layer_(
            torch.zeros(1, 1, 2),
            cache,
            cache.clone(),
            context=get_context(),
            kv_layer_index=0,
            num_kv_layers=1,
            smoothing_window=1,
            scale=1.0,
        )
        self.assertEqual(count, 0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_layer_runtime_compacts_and_emits_event(self):
        request = make_request()
        progress = KVCompressionProgress(request, num_kv_layers=1)
        context_lens = torch.tensor(
            [5], dtype=torch.int32, device='cuda'
        )
        block_tables = torch.tensor(
            [[3, 0]], dtype=torch.int32, device='cuda'
        )
        set_context(
            False,
            context_lens=context_lens,
            block_tables=block_tables,
            kv_compression_progress=(progress,),
            kv_compression_base_context_lens=context_lens.clone(),
        )
        k_cache = make_cache([3, 0]).cuda()
        v_cache = -make_cache([3, 0]).cuda()

        count = compress_attention_kv_layer_(
            torch.tensor([[[4.0, 0.0]]], device='cuda'),
            k_cache,
            v_cache,
            context=get_context(),
            kv_layer_index=0,
            num_kv_layers=1,
            smoothing_window=1,
            scale=1.0,
        )

        self.assertEqual(count, 1)
        self.assertEqual(get_context().context_lens.cpu().tolist(), [2])
        self.assertEqual(len(get_context().kv_compression_events), 1)


if __name__ == '__main__':
    unittest.main()
