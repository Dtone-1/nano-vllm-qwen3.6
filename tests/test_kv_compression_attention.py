import importlib
import sys
import types
import unittest
from unittest import mock

import torch

from nanovllm.kv_compression.events import (
    KVCompressionProgress,
    KVCompressionRequest,
)
from nanovllm.utils.context import reset_context, set_context


def import_attention_with_cpu_fakes():
    fake_triton = types.ModuleType('triton')
    fake_triton.__path__ = []
    fake_triton.jit = lambda function: function
    fake_tl = types.ModuleType('triton.language')
    fake_tl.constexpr = object()
    fake_triton.language = fake_tl
    fake_flash = types.ModuleType('flash_attn')
    fake_flash.flash_attn_varlen_func = lambda *args, **kwargs: None
    fake_flash.flash_attn_with_kvcache = lambda *args, **kwargs: None
    sys.modules.pop('nanovllm.layers.attention', None)
    with mock.patch.dict(
        sys.modules,
        {
            'triton': fake_triton,
            'triton.language': fake_tl,
            'flash_attn': fake_flash,
        },
    ):
        return importlib.import_module('nanovllm.layers.attention')


def make_progress():
    request = KVCompressionRequest(
        request_id=1,
        seq_id=2,
        batch_index=0,
        source_kv_num_tokens=3,
        window_start=0,
        window_end=3,
        keep_tokens=1,
        required_window_indices=(2,),
        new_kv_num_tokens=1,
        new_kv_uncompressed_start=1,
    )
    return KVCompressionProgress(request, num_kv_layers=1)


class KVCompressionAttentionIntegrationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.attention_module = import_attention_with_cpu_fakes()

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop('nanovllm.layers.attention', None)

    def tearDown(self):
        reset_context()

    def make_attention(self):
        attention = self.attention_module.Attention(1, 2, 1.0, 1)
        attention.k_cache = torch.zeros(1, 4, 1, 2)
        attention.v_cache = torch.zeros(1, 4, 1, 2)
        attention.kv_layer_index = 0
        attention.num_kv_layers = 1
        attention.kv_compress_enabled = True
        attention.kv_compress_smoothing_window = 1
        return attention

    def test_attention_stores_then_compresses_then_reads_flash_cache(self):
        context_lens = torch.tensor([3], dtype=torch.int32)
        set_context(
            False,
            slot_mapping=torch.tensor([2], dtype=torch.int32),
            context_lens=context_lens,
            block_tables=torch.tensor([[0]], dtype=torch.int32),
            kv_compression_progress=(make_progress(),),
            kv_compression_base_context_lens=context_lens.clone(),
        )
        calls = []

        def fake_store(*args, **kwargs):
            calls.append('store')

        def fake_compress(*args, **kwargs):
            calls.append('compress')
            return 1

        def fake_flash(*args, **kwargs):
            calls.append('flash')
            return args[0]

        q = torch.ones(1, 1, 2)
        with (
            mock.patch.object(
                self.attention_module, 'store_kvcache', fake_store
            ),
            mock.patch.object(
                self.attention_module,
                'compress_attention_kv_layer_',
                fake_compress,
            ),
            mock.patch.object(
                self.attention_module,
                'flash_attn_with_kvcache',
                fake_flash,
            ),
        ):
            output = self.make_attention()(q, q, q)

        self.assertEqual(calls, ['store', 'compress', 'flash'])
        self.assertEqual(tuple(output.shape), (1, 1, 1, 2))

    def test_attention_disabled_path_does_not_call_compression(self):
        set_context(
            False,
            slot_mapping=torch.tensor([0], dtype=torch.int32),
            context_lens=torch.tensor([1], dtype=torch.int32),
            block_tables=torch.tensor([[0]], dtype=torch.int32),
        )
        calls = []

        def fake_store(*args, **kwargs):
            calls.append('store')

        def fail_compress(*args, **kwargs):
            raise AssertionError('disabled path called compression')

        def fake_flash(*args, **kwargs):
            calls.append('flash')
            return args[0]

        q = torch.ones(1, 1, 2)
        attention = self.make_attention()
        attention.kv_compress_enabled = False
        with (
            mock.patch.object(
                self.attention_module, 'store_kvcache', fake_store
            ),
            mock.patch.object(
                self.attention_module,
                'compress_attention_kv_layer_',
                fail_compress,
            ),
            mock.patch.object(
                self.attention_module,
                'flash_attn_with_kvcache',
                fake_flash,
            ),
        ):
            attention(q, q, q)

        self.assertEqual(calls, ['store', 'flash'])

    def test_attention_uses_just_stored_current_key_before_flash(self):
        context_lens = torch.tensor([3], dtype=torch.int32)
        set_context(
            False,
            slot_mapping=torch.tensor([2], dtype=torch.int32),
            context_lens=context_lens,
            block_tables=torch.tensor([[0]], dtype=torch.int32),
            kv_compression_progress=(make_progress(),),
            kv_compression_base_context_lens=context_lens.clone(),
        )
        attention = self.make_attention()
        attention.k_cache[0, 0, 0] = torch.tensor([3.0, 0.0])
        attention.k_cache[0, 1, 0] = torch.tensor([1.0, 0.0])
        seen_cache_lens = []

        def cpu_store(key, value, k_cache, v_cache, slot_mapping):
            slot = int(slot_mapping[0].item())
            flat_k = k_cache.reshape(-1, 1, 2)
            flat_v = v_cache.reshape(-1, 1, 2)
            flat_k[slot] = key[0]
            flat_v[slot] = value[0]

        def fake_flash(*args, **kwargs):
            seen_cache_lens.append(kwargs['cache_seqlens'].tolist())
            return args[0]

        q = torch.tensor([[[8.0, 0.0]]])
        current_k = torch.tensor([[[0.0, -3.0]]])
        current_v = torch.tensor([[[7.0, 9.0]]])
        with (
            mock.patch.object(
                self.attention_module, 'store_kvcache', cpu_store
            ),
            mock.patch.object(
                self.attention_module,
                'flash_attn_with_kvcache',
                fake_flash,
            ),
        ):
            attention(q, current_k, current_v)

        self.assertEqual(seen_cache_lens, [[1]])
        self.assertEqual(
            attention.k_cache[0, 0, 0].tolist(), [0.0, -3.0]
        )
        self.assertEqual(
            attention.v_cache[0, 0, 0].tolist(), [7.0, 9.0]
        )

    def test_compression_metadata_rejects_unbound_attention(self):
        context_lens = torch.tensor([3], dtype=torch.int32)
        set_context(
            False,
            slot_mapping=torch.tensor([2], dtype=torch.int32),
            context_lens=context_lens,
            block_tables=torch.tensor([[0]], dtype=torch.int32),
            kv_compression_progress=(make_progress(),),
            kv_compression_base_context_lens=context_lens.clone(),
        )
        attention = self.make_attention()
        attention.kv_layer_index = None
        with mock.patch.object(
            self.attention_module, 'store_kvcache', lambda *args: None
        ):
            with self.assertRaisesRegex(RuntimeError, 'unbound'):
                attention(
                    torch.ones(1, 1, 2),
                    torch.ones(1, 1, 2),
                    torch.ones(1, 1, 2),
                )


if __name__ == '__main__':
    unittest.main()
