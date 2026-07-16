import ast
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from nanovllm.engine.model_runner import ModelRunner, _create_model
from nanovllm.engine.sequence import Sequence
from nanovllm.kv_compression.runtime import bind_kv_cache_layers
from nanovllm.utils.context import get_context, reset_context


REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeFullAttention(nn.Module):

    def __init__(self, model_layer_index):
        super().__init__()
        self.model_layer_index = model_layer_index
        self.k_cache = torch.tensor([])
        self.v_cache = torch.tensor([])


class FakeGatedDeltaNet(nn.Module):

    def __init__(self, model_layer_index):
        super().__init__()
        self.model_layer_index = model_layer_index


class FakeHybridLayer(nn.Module):

    def __init__(self, layer_type, model_layer_index):
        super().__init__()
        if layer_type == 'full_attention':
            self.self_attn = FakeFullAttention(model_layer_index)
            self.linear_attn = None
        else:
            self.self_attn = None
            self.linear_attn = FakeGatedDeltaNet(model_layer_index)


class FakeHybridModel(nn.Module):

    def __init__(self, layer_types):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            FakeHybridLayer(layer_type, layer_index)
            for layer_index, layer_type in enumerate(layer_types)
        )


class KVCompressionArchitectureRegressionTests(unittest.TestCase):

    def setUp(self):
        self.original_block_size = Sequence.block_size
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = self.original_block_size
        reset_context()

    @staticmethod
    def make_decode_runner():
        runner = ModelRunner.__new__(ModelRunner)
        runner.config = SimpleNamespace(
            kv_compress_enabled=True,
            num_kv_layers=2,
            is_hybrid=False,
        )
        runner.block_size = 4
        max_seqs = 2
        max_blocks = 4
        for prefix, dtype in (
            ('input_ids', torch.int64),
            ('positions', torch.int64),
            ('slot_mapping', torch.int32),
            ('context_lens', torch.int32),
        ):
            setattr(
                runner,
                f'decode_cpu_{prefix}',
                torch.empty(max_seqs, dtype=dtype),
            )
            setattr(
                runner,
                f'decode_gpu_{prefix}',
                torch.empty(max_seqs, dtype=dtype),
            )
        runner.decode_cpu_block_tables = torch.empty(
            max_seqs, max_blocks, dtype=torch.int32
        )
        runner.decode_gpu_block_tables = torch.empty(
            max_seqs, max_blocks, dtype=torch.int32
        )
        return runner

    def test_hybrid_model_indices_remain_distinct_from_kv_indices(self):
        source = (
            REPO_ROOT / 'nanovllm' / 'models' / 'qwen3_5.py'
        ).read_text(encoding='utf-8')
        tree = ast.parse(source)
        decoder = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == 'Qwen3_5DecoderLayer'
        )
        decoder_source = ast.unparse(decoder)
        self.assertIn('config.layer_types[layer_idx]', decoder_source)
        for constructor in ('Qwen3_5Attention', 'GatedDeltaNet'):
            call = next(
                node
                for node in ast.walk(decoder)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == constructor
            )
            self.assertEqual(ast.unparse(call.args[1]), 'layer_idx')

        model = FakeHybridModel((
            'linear_attention',
            'full_attention',
            'linear_attention',
            'full_attention',
        ))
        kv_cache = torch.zeros(2, 2, 3, 4, 1, 2)
        main_count, cache_count = bind_kv_cache_layers(
            model,
            kv_cache,
            expected_num_kv_layers=2,
            compression_enabled=True,
            smoothing_window=3,
        )

        full_attention = [
            layer.self_attn
            for layer in model.model.layers
            if layer.self_attn is not None
        ]
        gdn_layers = [
            layer.linear_attn
            for layer in model.model.layers
            if layer.linear_attn is not None
        ]
        self.assertEqual((main_count, cache_count), (2, 2))
        self.assertEqual(
            [layer.model_layer_index for layer in full_attention],
            [1, 3],
        )
        self.assertEqual(
            [layer.kv_layer_index for layer in full_attention],
            [0, 1],
        )
        self.assertTrue(
            all(layer.kv_compress_enabled for layer in full_attention)
        )
        self.assertTrue(
            all(not hasattr(layer, 'kv_layer_index') for layer in gdn_layers)
        )

    def test_qwen35_family_routing_preserves_vision_configuration(self):
        calls = []

        class FakeQwen35:

            def __init__(self, config, vision_config=None):
                calls.append((config, vision_config))

        module = types.ModuleType('nanovllm.models.qwen3_5')
        module.Qwen3_5ForCausalLM = FakeQwen35
        config = SimpleNamespace(model_type='qwen3_5_moe')
        vision_config = SimpleNamespace(spatial_merge_size=2)
        with mock.patch.dict(
            sys.modules,
            {'nanovllm.models.qwen3_5': module},
        ):
            model = _create_model(config, vision_config=vision_config)

        self.assertIsInstance(model, FakeQwen35)
        self.assertEqual(calls, [(config, vision_config)])

    def test_mrope_and_compressed_decode_keep_logical_positions(self):
        runner = self.make_decode_runner()
        runner.image_token_id = 99
        runner.spatial_merge_size = 2
        token_ids = [10, 99, 99, 99, 99, 11, 12, 13]

        positions = runner._compute_mrope_positions(
            token_ids,
            torch.tensor([[1, 4, 4]], dtype=torch.int64),
        )
        self.assertEqual(
            positions.tolist(),
            [
                [0, 1, 1, 1, 1, 3, 4, 5],
                [0, 1, 1, 2, 2, 3, 4, 5],
                [0, 1, 2, 1, 2, 3, 4, 5],
            ],
        )

        seq = Sequence(token_ids)
        seq.kv_num_tokens = 4
        seq.kv_uncompressed_start = 1
        seq.num_scheduled_tokens = 1
        seq.block_table = [7, 3]
        _, decode_positions = runner.prepare_decode([seq])
        context = get_context()

        self.assertEqual(decode_positions.tolist(), [len(token_ids) - 1])
        self.assertEqual(context.context_lens.tolist(), [5])
        self.assertEqual(context.slot_mapping.tolist(), [3 * 4])
        self.assertNotEqual(
            decode_positions.item(),
            context.context_lens.item() - 1,
        )


if __name__ == '__main__':
    unittest.main()
