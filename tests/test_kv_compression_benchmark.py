import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_kv_compression as benchmark


def make_run(mode, tokens, *, repeat_index=0, latency=10.0):
    run = {
        'mode': mode,
        'repeat_index': repeat_index,
        'output_token_ids': list(tokens),
    }
    for index, field in enumerate(benchmark.METRIC_FIELDS, start=1):
        run[field] = float(index)
    run['prompt_tokens'] = 12
    run['output_tokens'] = len(tokens)
    run['latency_seconds'] = latency
    return run


class KVCompressionBenchmarkTests(unittest.TestCase):

    def test_import_is_cpu_safe_and_does_not_load_engine(self):
        self.assertNotIn('torch', benchmark.__dict__)
        self.assertNotIn('LLM', benchmark.__dict__)
        self.assertNotIn('SamplingParams', benchmark.__dict__)

    def test_parser_supports_runtime_and_compression_options(self):
        args = benchmark.parse_args([
            '--model', 'model-dir',
            '--devices', '0,2',
            '--tp', '2',
            '--prompt', 'hello',
            '--max-model-len', '8192',
            '--max-num-batched-tokens', '2048',
            '--max-output-tokens', '128',
            '--gpu-memory-utilization', '0.85',
            '--eager',
            '--mode', 'enabled',
            '--repeats', '3',
            '--output-json', 'result.json',
            '--kv-compress-period', '16',
            '--kv-compress-topk', '4',
            '--kv-compress-window-blocks', '2',
            '--kv-compress-keep-ratio', '0.25',
            '--kv-compress-smoothing-window', '3',
            '--kv-compress-sink-tokens', '2',
            '--kv-compress-min-tokens', '520',
        ])

        self.assertEqual(args.device_ids, (0, 2))
        self.assertEqual(args.tp, 2)
        self.assertEqual(args.max_batched_tokens, 2048)
        self.assertEqual(args.gpu_memory_utilization, 0.85)
        self.assertTrue(args.eager)
        self.assertEqual(args.mode, 'enabled')
        self.assertEqual(args.repeats, 3)
        self.assertEqual(args.json_output, 'result.json')
        self.assertEqual(args.kv_compress_period, 16)
        self.assertEqual(args.kv_compress_topk, 4)
        self.assertEqual(args.kv_compress_window_blocks, 2)
        self.assertEqual(args.kv_compress_keep_ratio, 0.25)
        self.assertEqual(args.kv_compress_smoothing_window, 3)
        self.assertEqual(args.kv_compress_sink_tokens, 2)
        self.assertEqual(args.kv_compress_min_tokens, 520)

        kwargs = benchmark.engine_config_kwargs(
            args,
            compression_enabled=True,
        )
        self.assertEqual(kwargs['max_num_seqs'], 1)
        self.assertEqual(kwargs['gpu_memory_utilization'], 0.85)
        self.assertTrue(kwargs['kv_compress_enabled'])
        self.assertFalse(kwargs['enable_vision'])
        self.assertFalse(kwargs['enable_mtp'])

    def test_parser_rejects_invalid_devices_tp_and_policy(self):
        invalid_argv = (
            ['--model', 'm', '--devices', '0,0'],
            ['--model', 'm', '--devices', '0', '--tp', '2'],
            ['--model', 'm', '--kv-compress-keep-ratio', '1'],
            ['--model', 'm', '--kv-compress-smoothing-window', '4'],
            ['--model', 'm', '--repeats', '0'],
            ['--model', 'm', '--gpu-memory-utilization', '1.1'],
        )
        for argv in invalid_argv:
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit):
                    benchmark.parse_args(argv)

    def test_step_aggregation_reports_all_requested_metrics(self):
        steps = (
            benchmark.StepSample(1.0, True, 8, 0, 0, 4, 1, 2),
            benchmark.StepSample(2.0, True, 4, 1, 0, 8, 2, 3),
            benchmark.StepSample(0.4, False, 1, 1, 1, 5, 2, 3),
            benchmark.StepSample(0.6, False, 1, 1, 0, 6, 2, 2),
        )

        result = benchmark.aggregate_run_metrics(
            mode='enabled',
            repeat_index=0,
            prompt_tokens=12,
            output_token_ids=[101, 102, 103],
            steps=steps,
        )

        self.assertEqual(result['prompt_tokens'], 12)
        self.assertEqual(result['output_tokens'], 3)
        self.assertAlmostEqual(result['latency_seconds'], 4.0)
        self.assertAlmostEqual(result['ttft_seconds'], 3.0)
        self.assertAlmostEqual(result['tpot_seconds'], 0.5)
        self.assertAlmostEqual(
            result['throughput_tokens_per_second'], 0.75
        )
        self.assertAlmostEqual(result['prefill_time_seconds'], 3.0)
        self.assertEqual(result['prefill_tokens'], 12)
        self.assertAlmostEqual(result['decode_time_seconds'], 1.0)
        self.assertEqual(result['decode_tokens'], 2)
        self.assertEqual(result['compression_event_count'], 1)
        self.assertEqual(result['compression_step_count'], 1)
        self.assertAlmostEqual(
            result['compression_step_time_seconds'], 0.4
        )
        self.assertEqual(result['physical_kv_tokens_min'], 4)
        self.assertEqual(result['physical_kv_tokens_max'], 8)
        self.assertEqual(result['physical_kv_tokens_final_observed'], 6)
        self.assertEqual(result['physical_kv_blocks_min'], 1)
        self.assertEqual(result['physical_kv_blocks_max'], 2)
        self.assertEqual(result['physical_kv_blocks_final_observed'], 2)
        self.assertEqual(result['peak_used_kv_blocks'], 3)

    def test_aggregation_rejects_output_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'output count'):
            benchmark.aggregate_run_metrics(
                mode='disabled',
                repeat_index=0,
                prompt_tokens=4,
                output_token_ids=[1, 2],
                steps=(
                    benchmark.StepSample(
                        1.0, True, 4, 1, 0, 4, 1, 1
                    ),
                ),
            )

    def test_single_output_tpot_is_zero(self):
        result = benchmark.aggregate_run_metrics(
            mode='disabled',
            repeat_index=0,
            prompt_tokens=4,
            output_token_ids=[7],
            steps=(
                benchmark.StepSample(1.0, True, 4, 1, 0, 4, 1, 1),
            ),
        )
        self.assertEqual(result['tpot_seconds'], 0.0)

    def test_token_comparison_reports_exact_prefix_and_first_mismatch(self):
        exact = benchmark.compare_token_ids([1, 2, 3], [1, 2, 3])
        self.assertTrue(exact['exact_token_match'])
        self.assertEqual(exact['common_prefix_tokens'], 3)
        self.assertIsNone(exact['first_mismatch'])

        mismatch = benchmark.compare_token_ids([1, 2, 3], [1, 9])
        self.assertFalse(mismatch['exact_token_match'])
        self.assertEqual(mismatch['common_prefix_tokens'], 1)
        self.assertEqual(mismatch['first_mismatch'], {
            'index': 1,
            'disabled_token': 2,
            'enabled_token': 9,
        })

        length_mismatch = benchmark.compare_token_ids([1], [1, 2])
        self.assertEqual(length_mismatch['first_mismatch'], {
            'index': 1,
            'disabled_token': None,
            'enabled_token': 2,
        })

    def test_run_comparison_includes_metric_absolute_and_percent_delta(self):
        disabled = make_run('disabled', [1, 2], latency=10.0)
        enabled = make_run('enabled', [1, 2], latency=8.0)

        comparison = benchmark.compare_run_metrics(disabled, enabled)

        self.assertTrue(comparison['exact_token_match'])
        latency = comparison['metric_deltas']['latency_seconds']
        self.assertEqual(latency['disabled'], 10.0)
        self.assertEqual(latency['enabled'], 8.0)
        self.assertEqual(latency['absolute_enabled_minus_disabled'], -2.0)
        self.assertEqual(latency['percent_vs_disabled'], -20.0)

    def test_repeat_summary_and_both_mode_comparison(self):
        disabled = [
            make_run('disabled', [1, 2, 3], repeat_index=0, latency=10),
            make_run('disabled', [1, 2, 3], repeat_index=1, latency=12),
        ]
        enabled = [
            make_run('enabled', [1, 2, 3], repeat_index=0, latency=8),
            make_run('enabled', [1, 9, 3], repeat_index=1, latency=9),
        ]

        summary = benchmark.summarize_mode_runs('disabled', disabled)
        self.assertEqual(summary['repeat_count'], 2)
        self.assertTrue(summary['tokens_consistent_across_repeats'])
        self.assertEqual(
            summary['metrics']['latency_seconds']['mean'], 11
        )

        comparison = benchmark.compare_mode_runs(disabled, enabled)
        self.assertFalse(comparison['all_repeats_exact_token_match'])
        self.assertEqual(comparison['minimum_common_prefix_tokens'], 1)
        self.assertEqual(comparison['first_mismatch'], {
            'repeat_index': 1,
            'index': 1,
            'disabled_token': 2,
            'enabled_token': 9,
        })
        self.assertEqual(len(comparison['pairwise']), 2)

    def test_post_model_physical_lengths_use_events_and_prefill_bounds(self):
        prefill = SimpleNamespace(
            num_cached_tokens=3,
            num_tokens=10,
            num_completion_tokens=0,
            num_scheduled_tokens=4,
            kv_num_tokens=3,
        )
        self.assertEqual(
            benchmark._post_model_physical_kv_lengths(
                [prefill], is_prefill=True, compression_events=()
            ),
            (7,),
        )

        first = SimpleNamespace(kv_num_tokens=9, num_scheduled_tokens=1)
        second = SimpleNamespace(kv_num_tokens=7, num_scheduled_tokens=1)
        event = SimpleNamespace(batch_index=0, new_kv_num_tokens=6)
        self.assertEqual(
            benchmark._post_model_physical_kv_lengths(
                [first, second],
                is_prefill=False,
                compression_events=(event,),
            ),
            (6, 8),
        )

    def test_compression_transition_records_exact_token_and_block_deltas(self):
        event = SimpleNamespace(
            request_id=17,
            seq_id=9,
            batch_index=1,
            source_kv_num_tokens=17,
            new_kv_num_tokens=9,
            kv_uncompressed_start=7,
        )

        records = benchmark._compression_transition_records(
            (event,),
            block_size=4,
            step_index=6,
            step_seconds=0.25,
        )

        self.assertEqual(records, [{
            'step_index': 6,
            'step_seconds': 0.25,
            'request_id': 17,
            'seq_id': 9,
            'batch_index': 1,
            'source_kv_tokens': 17,
            'target_kv_tokens': 9,
            'discarded_kv_tokens': 8,
            'source_kv_blocks': 5,
            'target_kv_blocks': 3,
            'released_kv_blocks': 2,
            'new_uncompressed_frontier': 7,
        }])

    def test_json_writer_creates_parent_and_round_trips(self):
        report = {'schema_version': 1, 'modes': {'disabled': {}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'nested' / 'benchmark.json'
            payload = benchmark.write_report(report, str(path))

            self.assertEqual(json.loads(payload), report)
            self.assertEqual(json.loads(path.read_text('utf-8')), report)

    def test_cleanup_exits_unregisters_and_releases_cuda_cache(self):
        calls = []

        class FakeEngine:
            def exit(self):
                calls.append('exit')

        cuda = SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: calls.append('empty_cache'),
            synchronize=lambda: calls.append('synchronize'),
        )
        with patch.object(
            benchmark.atexit,
            'unregister',
            side_effect=lambda callback: calls.append('unregister'),
        ):
            benchmark._cleanup_engine(
                FakeEngine(), SimpleNamespace(cuda=cuda)
            )

        self.assertEqual(
            calls,
            ['exit', 'unregister', 'empty_cache', 'synchronize'],
        )


if __name__ == '__main__':
    unittest.main()
