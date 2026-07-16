import unittest
from types import SimpleNamespace

from run_kv_compression_smoke import (
    build_parser,
    engine_kwargs,
    request_input,
    validate_request_geometry,
)


class KVCompressionSmokeCLITests(unittest.TestCase):

    def test_parser_and_engine_kwargs_cover_compression_options(self):
        args = build_parser().parse_args([
            '--model', '/models/qwen',
            '--tp', '4',
            '--eager',
            '--disable-vision',
            '--kv-compress',
            '--kv-compress-period', '16',
            '--kv-compress-topk', '3',
            '--kv-compress-window-blocks', '2',
            '--kv-compress-keep-ratio', '0.25',
            '--kv-compress-smoothing-window', '3',
            '--kv-compress-sink-tokens', '2',
            '--kv-compress-min-tokens', '600',
        ])

        kwargs = engine_kwargs(args)

        self.assertEqual(kwargs['tensor_parallel_size'], 4)
        self.assertTrue(kwargs['enforce_eager'])
        self.assertFalse(kwargs['enable_vision'])
        self.assertTrue(kwargs['kv_compress_enabled'])
        self.assertEqual(kwargs['kv_compress_period'], 16)
        self.assertEqual(kwargs['kv_compress_topk'], 3)
        self.assertEqual(kwargs['kv_compress_window_blocks'], 2)
        self.assertEqual(kwargs['kv_compress_keep_ratio'], 0.25)
        self.assertEqual(kwargs['kv_compress_smoothing_window'], 3)
        self.assertEqual(kwargs['kv_compress_sink_tokens'], 2)
        self.assertEqual(kwargs['kv_compress_min_tokens'], 600)

    def test_image_argument_builds_multimodal_request(self):
        args = build_parser().parse_args([
            '--model', '/models/qwen',
            '--prompt', 'Describe it.',
            '--image', '/tmp/example.png',
        ])

        request = request_input(args)

        self.assertEqual(request[0]['role'], 'user')
        self.assertEqual(
            request[0]['content'],
            [
                {'type': 'image', 'image': '/tmp/example.png'},
                {'type': 'text', 'text': 'Describe it.'},
            ],
        )

    def test_multimodal_smoke_rejects_split_vision_prefill(self):
        args = SimpleNamespace(image='image.png', max_batched_tokens=8)
        seq = list(range(9))

        with self.assertRaisesRegex(ValueError, 'split vision-token'):
            validate_request_geometry(args, seq)

        args.max_batched_tokens = 9
        validate_request_geometry(args, seq)


if __name__ == '__main__':
    unittest.main()
