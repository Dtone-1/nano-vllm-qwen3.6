import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nanovllm.config import Config


class TestKVCompressionConfig(unittest.TestCase):

    def setUp(self):
        self.model_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.model_dir.cleanup)

    @staticmethod
    def text_config(*, layer_types=None, max_position_embeddings=8192):
        values = {
            'dtype': 'test-dtype',
            'max_position_embeddings': max_position_embeddings,
            'num_hidden_layers': 6,
        }
        if layer_types is not None:
            values['layer_types'] = layer_types
        return SimpleNamespace(**values)

    def make_config(self, hf_config=None, **kwargs):
        hf_config = hf_config or self.text_config()
        with patch(
            'nanovllm.config.AutoConfig.from_pretrained',
            return_value=hf_config,
        ) as from_pretrained:
            config = Config(self.model_dir.name, **kwargs)
        from_pretrained.assert_called_once_with(self.model_dir.name)
        return config

    def test_compression_is_disabled_by_default(self):
        config = self.make_config()

        self.assertFalse(config.kv_compress_enabled)
        self.assertEqual(config.kv_compress_period, 1024)
        self.assertEqual(config.kv_compress_topk, 20)
        self.assertEqual(config.kv_compress_window_blocks, 4)
        self.assertEqual(config.kv_compress_keep_ratio, 0.5)
        self.assertEqual(config.kv_compress_smoothing_window, 5)
        self.assertEqual(config.kv_compress_sink_tokens, 1)
        self.assertEqual(config.kv_compress_window_tokens, 1024)
        self.assertEqual(config.kv_compress_keep_tokens, 512)
        self.assertEqual(config.kv_compress_min_tokens, 1025)
        self.assertTrue(config.prefix_cache_enabled)
        self.assertEqual(config.num_kv_layers, 6)

    def test_valid_hybrid_multimodal_configuration(self):
        text_config = self.text_config(
            layer_types=[
                'linear_attention',
                'full_attention',
                'linear_attention',
                'full_attention',
            ]
        )
        vision_config = SimpleNamespace(spatial_merge_size=2)
        full_config = SimpleNamespace(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=100,
            vision_start_token_id=101,
            vision_end_token_id=102,
        )

        config = self.make_config(
            full_config,
            kv_compress_enabled=True,
            kv_compress_period=8,
            kv_compress_topk=3,
            kv_compress_window_blocks=2,
            kv_compress_keep_ratio=0.25,
            kv_compress_smoothing_window=3,
            kv_compress_sink_tokens=2,
            kv_compress_min_tokens=600,
        )

        self.assertIs(config.full_config, full_config)
        self.assertIs(config.hf_config, text_config)
        self.assertIs(config.vision_config, vision_config)
        self.assertEqual(config.image_token_id, 100)
        self.assertEqual(config.vision_start_token_id, 101)
        self.assertEqual(config.vision_end_token_id, 102)
        self.assertTrue(config.is_hybrid)
        self.assertFalse(config.prefix_cache_enabled)
        self.assertEqual(config.num_kv_layers, 2)
        self.assertEqual(config.kv_compress_window_tokens, 512)
        self.assertEqual(config.kv_compress_keep_tokens, 128)
        self.assertEqual(config.kv_compress_min_tokens, 600)
        self.assertTrue(text_config.kv_compress_enabled)
        self.assertEqual(text_config.num_kv_layers, 2)

    def test_invalid_compression_option_ranges(self):
        invalid_options = (
            ({'kv_compress_enabled': 1}, 'kv_compress_enabled'),
            ({'kv_compress_period': 0}, 'kv_compress_period'),
            ({'kv_compress_topk': 0}, 'kv_compress_topk'),
            ({'kv_compress_window_blocks': 0}, 'kv_compress_window_blocks'),
            ({'kv_compress_keep_ratio': 0}, 'kv_compress_keep_ratio'),
            ({'kv_compress_keep_ratio': 1}, 'kv_compress_keep_ratio'),
            ({'kv_compress_smoothing_window': 0}, 'kv_compress_smoothing_window'),
            ({'kv_compress_smoothing_window': 4}, 'kv_compress_smoothing_window'),
            ({'kv_compress_sink_tokens': -1}, 'kv_compress_sink_tokens'),
            ({'kv_compress_min_tokens': -1}, 'kv_compress_min_tokens'),
            ({'kv_compress_min_tokens': 1024}, 'kv_compress_min_tokens'),
        )

        for options, option_name in invalid_options:
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, option_name):
                    self.make_config(**options)

    def test_keep_ratio_must_map_to_a_nonempty_budget(self):
        with self.assertRaisesRegex(ValueError, 'retain at least one token'):
            self.make_config(kv_compress_keep_ratio=0.0009)

    def test_enabled_compression_must_fit_model_context(self):
        text_config = self.text_config(max_position_embeddings=1024)

        with self.assertRaisesRegex(ValueError, 'max_model_len'):
            self.make_config(text_config, kv_compress_enabled=True)

    def test_mtp_and_compression_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            self.make_config(kv_compress_enabled=True, enable_mtp=True)

    def test_prefix_cache_and_kv_layer_state(self):
        dense = self.make_config()
        hybrid = self.make_config(
            self.text_config(
                layer_types=[
                    'linear_attention',
                    'full_attention',
                    'linear_attention',
                ]
            )
        )
        compressed = self.make_config(kv_compress_enabled=True)

        self.assertTrue(dense.prefix_cache_enabled)
        self.assertEqual(dense.num_kv_layers, 6)
        self.assertFalse(hybrid.prefix_cache_enabled)
        self.assertEqual(hybrid.num_kv_layers, 1)
        self.assertFalse(compressed.prefix_cache_enabled)
        self.assertEqual(compressed.num_kv_layers, 6)


if __name__ == '__main__':
    unittest.main()
