from __future__ import annotations

import argparse
import atexit
import gc
import json
import math
import os
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Sequence


SCHEMA_VERSION = 1
BENCHMARK_SEED = 0
DEFAULT_PROMPT = (
    'Explain how paged KV caches reduce memory fragmentation in an LLM '
    'inference engine. Give a concise, technical answer.'
)
METRIC_FIELDS = (
    'prompt_tokens',
    'output_tokens',
    'latency_seconds',
    'ttft_seconds',
    'tpot_seconds',
    'throughput_tokens_per_second',
    'prefill_time_seconds',
    'prefill_tokens',
    'decode_time_seconds',
    'decode_tokens',
    'compression_event_count',
    'compression_step_count',
    'compression_step_time_seconds',
    'physical_kv_tokens_min',
    'physical_kv_tokens_max',
    'physical_kv_tokens_final_observed',
    'physical_kv_blocks_min',
    'physical_kv_blocks_max',
    'physical_kv_blocks_final_observed',
    'peak_used_kv_blocks',
)


@dataclass(frozen=True, slots=True)
class StepSample:
    elapsed_seconds: float
    is_prefill: bool
    input_tokens: int
    output_tokens_produced: int
    compression_events: int
    physical_kv_tokens: int
    physical_kv_blocks: int
    used_kv_blocks: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.elapsed_seconds) or self.elapsed_seconds < 0:
            raise ValueError('elapsed_seconds must be finite and non-negative')
        if not isinstance(self.is_prefill, bool):
            raise TypeError('is_prefill must be a boolean')
        for name in (
            'input_tokens',
            'output_tokens_produced',
            'compression_events',
            'physical_kv_tokens',
            'physical_kv_blocks',
            'used_kv_blocks',
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f'{name} must be an integer')
            if value < 0:
                raise ValueError(f'{name} must be non-negative')


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError('value must be a positive integer')
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError('value must be non-negative')
    return parsed


def keep_ratio(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0 < parsed < 1:
        raise argparse.ArgumentTypeError('value must be between 0 and 1')
    return parsed


def utilization(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0 < parsed <= 1:
        raise argparse.ArgumentTypeError('value must be in (0, 1]')
    return parsed


def parse_devices(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    pieces = [piece.strip() for piece in value.split(',')]
    if not pieces or any(not piece for piece in pieces):
        raise ValueError('devices must be a comma-separated list of GPU IDs')
    try:
        devices = tuple(int(piece) for piece in pieces)
    except ValueError as exc:
        raise ValueError('devices must contain integer GPU IDs') from exc
    if any(device < 0 for device in devices):
        raise ValueError('device IDs must be non-negative')
    if len(set(devices)) != len(devices):
        raise ValueError('device IDs must be unique')
    return devices


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Benchmark nano-vLLM dynamic KV-cache compression with greedy '
            'generation and reproducible JSON metrics.'
        )
    )
    parser.add_argument('--model', required=True, help='local model directory')
    parser.add_argument(
        '--devices',
        help='comma-separated CUDA device IDs; preserves the environment if omitted',
    )
    parser.add_argument('--tp', type=positive_int, default=1)
    parser.add_argument('--prompt', default=DEFAULT_PROMPT)
    parser.add_argument('--max-model-len', type=positive_int, default=4096)
    parser.add_argument(
        '--max-batched-tokens',
        '--max-num-batched-tokens',
        dest='max_batched_tokens',
        type=positive_int,
        default=4096,
    )
    parser.add_argument('--max-output-tokens', type=positive_int, default=256)
    parser.add_argument(
        '--gpu-memory-utilization', type=utilization, default=0.9
    )
    parser.add_argument('--eager', action='store_true')
    parser.add_argument(
        '--mode', choices=('disabled', 'enabled', 'both'), default='both'
    )
    parser.add_argument('--repeats', type=positive_int, default=1)
    parser.add_argument(
        '--json-output', '--output-json', dest='json_output'
    )
    parser.add_argument('--kv-compress-period', type=positive_int, default=1024)
    parser.add_argument('--kv-compress-topk', type=positive_int, default=20)
    parser.add_argument(
        '--kv-compress-window-blocks', type=positive_int, default=4
    )
    parser.add_argument(
        '--kv-compress-keep-ratio', type=keep_ratio, default=0.5
    )
    parser.add_argument(
        '--kv-compress-smoothing-window', type=positive_int, default=5
    )
    parser.add_argument(
        '--kv-compress-sink-tokens', type=nonnegative_int, default=1
    )
    parser.add_argument(
        '--kv-compress-min-tokens', type=nonnegative_int, default=0
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        devices = parse_devices(args.devices)
    except ValueError as exc:
        parser.error(str(exc))
    if devices is not None and len(devices) < args.tp:
        parser.error('--devices must expose at least --tp GPUs')
    if not args.prompt:
        parser.error('--prompt must not be empty')
    if args.kv_compress_smoothing_window % 2 == 0:
        parser.error('--kv-compress-smoothing-window must be odd')
    args.device_ids = devices
    return args


def engine_config_kwargs(
    args: argparse.Namespace,
    *,
    compression_enabled: bool,
) -> dict[str, Any]:
    if not isinstance(compression_enabled, bool):
        raise TypeError('compression_enabled must be a boolean')
    return {
        'tensor_parallel_size': args.tp,
        'enforce_eager': args.eager,
        'max_model_len': args.max_model_len,
        'max_num_batched_tokens': args.max_batched_tokens,
        'max_num_seqs': 1,
        'gpu_memory_utilization': args.gpu_memory_utilization,
        'enable_vision': False,
        'enable_mtp': False,
        'kv_compress_enabled': compression_enabled,
        'kv_compress_period': args.kv_compress_period,
        'kv_compress_topk': args.kv_compress_topk,
        'kv_compress_window_blocks': args.kv_compress_window_blocks,
        'kv_compress_keep_ratio': args.kv_compress_keep_ratio,
        'kv_compress_smoothing_window': (
            args.kv_compress_smoothing_window
        ),
        'kv_compress_sink_tokens': args.kv_compress_sink_tokens,
        'kv_compress_min_tokens': args.kv_compress_min_tokens,
    }


def aggregate_run_metrics(
    *,
    mode: str,
    repeat_index: int,
    prompt_tokens: int,
    output_token_ids: Sequence[int],
    steps: Sequence[StepSample],
) -> dict[str, Any]:
    if mode not in ('disabled', 'enabled'):
        raise ValueError('mode must be disabled or enabled')
    if (
        isinstance(repeat_index, bool)
        or not isinstance(repeat_index, int)
        or repeat_index < 0
    ):
        raise ValueError('repeat_index must be a non-negative integer')
    if isinstance(prompt_tokens, bool) or prompt_tokens <= 0:
        raise ValueError('prompt_tokens must be a positive integer')
    if not steps:
        raise ValueError('at least one step sample is required')
    token_ids = [int(token_id) for token_id in output_token_ids]
    produced = sum(step.output_tokens_produced for step in steps)
    if produced != len(token_ids):
        raise ValueError(
            'step output count does not match the output token ID count'
        )

    latency = sum(step.elapsed_seconds for step in steps)
    if latency <= 0:
        raise ValueError('total measured latency must be positive')
    cumulative = 0.0
    ttft = None
    for step in steps:
        cumulative += step.elapsed_seconds
        if ttft is None and step.output_tokens_produced:
            ttft = cumulative
    if ttft is None:
        raise ValueError('the run did not produce an output token')
    output_tokens = len(token_ids)
    tpot = (
        (latency - ttft) / (output_tokens - 1)
        if output_tokens > 1
        else 0.0
    )
    prefill_steps = [step for step in steps if step.is_prefill]
    decode_steps = [step for step in steps if not step.is_prefill]
    compression_steps = [step for step in steps if step.compression_events]
    physical_tokens = [step.physical_kv_tokens for step in steps]
    physical_blocks = [step.physical_kv_blocks for step in steps]

    return {
        'mode': mode,
        'repeat_index': repeat_index,
        'prompt_tokens': prompt_tokens,
        'output_tokens': output_tokens,
        'output_token_ids': token_ids,
        'latency_seconds': latency,
        'ttft_seconds': ttft,
        'tpot_seconds': tpot,
        'throughput_tokens_per_second': output_tokens / latency,
        'prefill_time_seconds': sum(
            step.elapsed_seconds for step in prefill_steps
        ),
        'prefill_tokens': sum(step.input_tokens for step in prefill_steps),
        'decode_time_seconds': sum(
            step.elapsed_seconds for step in decode_steps
        ),
        'decode_tokens': sum(step.input_tokens for step in decode_steps),
        'compression_event_count': sum(
            step.compression_events for step in compression_steps
        ),
        'compression_step_count': len(compression_steps),
        'compression_step_time_seconds': sum(
            step.elapsed_seconds for step in compression_steps
        ),
        'physical_kv_tokens_min': min(physical_tokens),
        'physical_kv_tokens_max': max(physical_tokens),
        'physical_kv_tokens_final_observed': physical_tokens[-1],
        'physical_kv_blocks_min': min(physical_blocks),
        'physical_kv_blocks_max': max(physical_blocks),
        'physical_kv_blocks_final_observed': physical_blocks[-1],
        'peak_used_kv_blocks': max(step.used_kv_blocks for step in steps),
    }


def compare_token_ids(
    disabled: Sequence[int], enabled: Sequence[int]
) -> dict[str, Any]:
    common_prefix = 0
    for disabled_token, enabled_token in zip(disabled, enabled):
        if disabled_token != enabled_token:
            break
        common_prefix += 1
    exact = list(disabled) == list(enabled)
    mismatch = None
    if not exact:
        mismatch = {
            'index': common_prefix,
            'disabled_token': (
                disabled[common_prefix]
                if common_prefix < len(disabled)
                else None
            ),
            'enabled_token': (
                enabled[common_prefix]
                if common_prefix < len(enabled)
                else None
            ),
        }
    return {
        'exact_token_match': exact,
        'common_prefix_tokens': common_prefix,
        'first_mismatch': mismatch,
    }


def _metric_delta(disabled: float, enabled: float) -> dict[str, float | None]:
    absolute = enabled - disabled
    percent = absolute / disabled * 100 if disabled != 0 else None
    return {
        'disabled': disabled,
        'enabled': enabled,
        'absolute_enabled_minus_disabled': absolute,
        'percent_vs_disabled': percent,
    }


def compare_run_metrics(
    disabled: dict[str, Any], enabled: dict[str, Any]
) -> dict[str, Any]:
    if disabled.get('mode') != 'disabled' or enabled.get('mode') != 'enabled':
        raise ValueError('comparison requires disabled and enabled runs')
    token_comparison = compare_token_ids(
        disabled['output_token_ids'], enabled['output_token_ids']
    )
    return {
        'repeat_index': disabled['repeat_index'],
        **token_comparison,
        'metric_deltas': {
            field: _metric_delta(disabled[field], enabled[field])
            for field in METRIC_FIELDS
        },
    }


def summarize_mode_runs(
    mode: str, runs: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    if not runs:
        raise ValueError('cannot summarize an empty mode')
    if any(run.get('mode') != mode for run in runs):
        raise ValueError('run mode does not match summary mode')
    first_tokens = runs[0]['output_token_ids']
    consistency = [
        compare_token_ids(first_tokens, run['output_token_ids'])
        for run in runs[1:]
    ]
    return {
        'mode': mode,
        'repeat_count': len(runs),
        'tokens_consistent_across_repeats': all(
            item['exact_token_match'] for item in consistency
        ),
        'metrics': {
            field: {
                'mean': mean(run[field] for run in runs),
                'min': min(run[field] for run in runs),
                'max': max(run[field] for run in runs),
            }
            for field in METRIC_FIELDS
        },
        'runs': list(runs),
    }


def compare_mode_runs(
    disabled_runs: Sequence[dict[str, Any]],
    enabled_runs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    if len(disabled_runs) != len(enabled_runs) or not disabled_runs:
        raise ValueError('both modes must contain the same non-zero repeats')
    pairwise = []
    for disabled, enabled in zip(disabled_runs, enabled_runs):
        if disabled['repeat_index'] != enabled['repeat_index']:
            raise ValueError('paired run repeat indices do not match')
        pairwise.append(compare_run_metrics(disabled, enabled))
    disabled_means = {
        field: mean(run[field] for run in disabled_runs)
        for field in METRIC_FIELDS
    }
    enabled_means = {
        field: mean(run[field] for run in enabled_runs)
        for field in METRIC_FIELDS
    }
    first_mismatch = next(
        (
            {
                'repeat_index': item['repeat_index'],
                **item['first_mismatch'],
            }
            for item in pairwise
            if item['first_mismatch'] is not None
        ),
        None,
    )
    return {
        'all_repeats_exact_token_match': all(
            item['exact_token_match'] for item in pairwise
        ),
        'minimum_common_prefix_tokens': min(
            item['common_prefix_tokens'] for item in pairwise
        ),
        'first_mismatch': first_mismatch,
        'mean_metric_deltas': {
            field: _metric_delta(disabled_means[field], enabled_means[field])
            for field in METRIC_FIELDS
        },
        'pairwise': pairwise,
    }


def _post_model_physical_kv_lengths(
    seqs: Sequence[Any],
    *,
    is_prefill: bool,
    compression_events: Sequence[Any],
) -> tuple[int, ...]:
    events_by_batch = {
        event.batch_index: event for event in compression_events
    }
    lengths = []
    for batch_index, seq in enumerate(seqs):
        if is_prefill:
            start = min(seq.num_cached_tokens, seq.num_tokens - 1)
            physical_limit = (
                seq.num_tokens - int(seq.num_completion_tokens > 0)
            )
            lengths.append(min(
                start + seq.num_scheduled_tokens,
                physical_limit,
            ))
            continue
        event = events_by_batch.get(batch_index)
        if event is not None:
            lengths.append(event.new_kv_num_tokens)
        else:
            lengths.append(seq.kv_num_tokens + seq.num_scheduled_tokens)
    return tuple(lengths)


def _compression_transition_records(
    compression_events: Sequence[Any],
    *,
    block_size: int,
    step_index: int,
    step_seconds: float,
) -> list[dict[str, Any]]:
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size <= 0
    ):
        raise ValueError('block_size must be a positive integer')
    if (
        isinstance(step_index, bool)
        or not isinstance(step_index, int)
        or step_index < 0
    ):
        raise ValueError('step_index must be a non-negative integer')
    if not math.isfinite(step_seconds) or step_seconds < 0:
        raise ValueError('step_seconds must be finite and non-negative')
    records = []
    for event in compression_events:
        source_blocks = (
            event.source_kv_num_tokens + block_size - 1
        ) // block_size
        target_blocks = (
            event.new_kv_num_tokens + block_size - 1
        ) // block_size
        records.append({
            'step_index': step_index,
            'step_seconds': step_seconds,
            'request_id': event.request_id,
            'seq_id': event.seq_id,
            'batch_index': event.batch_index,
            'source_kv_tokens': event.source_kv_num_tokens,
            'target_kv_tokens': event.new_kv_num_tokens,
            'discarded_kv_tokens': (
                event.source_kv_num_tokens - event.new_kv_num_tokens
            ),
            'source_kv_blocks': source_blocks,
            'target_kv_blocks': target_blocks,
            'released_kv_blocks': source_blocks - target_blocks,
            'new_uncompressed_frontier': event.kv_uncompressed_start,
        })
    return records


def _cleanup_engine(engine: Any, torch_module: Any) -> None:
    try:
        if engine is not None:
            try:
                engine.exit()
            finally:
                atexit.unregister(engine.exit)
    finally:
        gc.collect()
        if torch_module.cuda.is_available():
            torch_module.cuda.empty_cache()
            torch_module.cuda.synchronize()


def run_engine_once(
    args: argparse.Namespace,
    *,
    mode: str,
    repeat_index: int,
) -> dict[str, Any]:
    # Deliberately lazy: importing this module for parser/aggregation tests
    # must not initialize CUDA, Transformers, or the model package.
    import torch

    from nanovllm import LLM, SamplingParams
    from nanovllm.kv_compression.events import ModelRunnerOutput

    enabled = mode == 'enabled'
    engine = None
    torch.manual_seed(BENCHMARK_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(BENCHMARK_SEED)
    initialization_start = perf_counter()
    try:
        engine = LLM(
            os.path.expanduser(args.model),
            **engine_config_kwargs(
                args,
                compression_enabled=enabled,
            ),
        )
        initialization_seconds = perf_counter() - initialization_start
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=args.max_output_tokens,
            ignore_eos=True,
        )
        engine.add_request(args.prompt, sampling_params)
        target_seq = engine.scheduler.waiting[-1]
        prompt_tokens = len(target_seq)
        effective_max_model_len = engine.model_runner.config.max_model_len
        if prompt_tokens + args.max_output_tokens > effective_max_model_len:
            raise ValueError(
                'prompt plus requested output exceeds the effective model '
                f'length: {prompt_tokens} + {args.max_output_tokens} > '
                f'{effective_max_model_len}'
            )
        block_size = engine.scheduler.block_manager.block_size
        steps: list[StepSample] = []
        compression_transitions: list[dict[str, Any]] = []

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        while not engine.is_finished():
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_start = perf_counter()
            seqs, is_prefill = engine.scheduler.schedule()
            input_tokens = (
                sum(seq.num_scheduled_tokens for seq in seqs)
                if is_prefill
                else len(seqs)
            )
            peak_used_blocks = len(
                engine.scheduler.block_manager.used_block_ids
            )
            output_count_before = len(target_seq.completion_token_ids)
            runner_output = engine.model_runner.call(
                'run', seqs, is_prefill
            )
            if isinstance(runner_output, ModelRunnerOutput):
                token_ids = list(runner_output.token_ids)
                compression_events = runner_output.compression_events
            else:
                token_ids = runner_output
                compression_events = ()
            physical_kv_lengths = _post_model_physical_kv_lengths(
                seqs,
                is_prefill=is_prefill,
                compression_events=compression_events,
            )
            physical_kv_tokens = sum(physical_kv_lengths)
            physical_kv_blocks = sum(
                (length + block_size - 1) // block_size
                for length in physical_kv_lengths
            )
            engine.scheduler.postprocess(
                seqs,
                token_ids,
                is_prefill,
                compression_events=compression_events,
            )
            peak_used_blocks = max(
                peak_used_blocks,
                len(engine.scheduler.block_manager.used_block_ids),
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = perf_counter() - step_start
            compression_transitions.extend(
                _compression_transition_records(
                    compression_events,
                    block_size=block_size,
                    step_index=len(steps),
                    step_seconds=elapsed,
                )
            )
            steps.append(
                StepSample(
                    elapsed_seconds=elapsed,
                    is_prefill=is_prefill,
                    input_tokens=input_tokens,
                    output_tokens_produced=(
                        len(target_seq.completion_token_ids)
                        - output_count_before
                    ),
                    compression_events=len(compression_events),
                    physical_kv_tokens=physical_kv_tokens,
                    physical_kv_blocks=physical_kv_blocks,
                    used_kv_blocks=peak_used_blocks,
                )
            )

        metrics = aggregate_run_metrics(
            mode=mode,
            repeat_index=repeat_index,
            prompt_tokens=prompt_tokens,
            output_token_ids=target_seq.completion_token_ids,
            steps=steps,
        )
        metrics.update({
            'engine_initialization_seconds': initialization_seconds,
            'effective_max_model_len': effective_max_model_len,
            'kv_block_size': block_size,
            'compression_transitions': compression_transitions,
            'sampling_temperature': 0.0,
            'ignore_eos': True,
        })
        return metrics
    finally:
        _cleanup_engine(engine, torch)


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    modes = (
        ('disabled', 'enabled')
        if args.mode == 'both'
        else (args.mode,)
    )
    runs_by_mode: dict[str, list[dict[str, Any]]] = {
        mode: [] for mode in modes
    }
    for repeat_index in range(args.repeats):
        for mode in modes:
            print(
                f'Running mode={mode} repeat={repeat_index + 1}/'
                f'{args.repeats}',
                file=sys.stderr,
                flush=True,
            )
            runs_by_mode[mode].append(
                run_engine_once(
                    args,
                    mode=mode,
                    repeat_index=repeat_index,
                )
            )

    report = {
        'schema_version': SCHEMA_VERSION,
        'benchmark': 'nano-vllm-qwen3.6-kv-compression',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'host': {
            'platform': platform.platform(),
            'python': platform.python_version(),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        },
        'arguments': {
            key: value
            for key, value in vars(args).items()
            if key != 'device_ids'
        },
        'seed': BENCHMARK_SEED,
        'timing_note': (
            'Latency, TTFT, TPOT, prefill/decode time, and compression step '
            'time cover the synchronized inference loop after model loading '
            'and prompt tokenization. compression_step_time_seconds is '
            'end-to-end wall time for model steps that emitted at least one '
            'compression event; it is not isolated kernel time.'
        ),
        'modes': {
            mode: summarize_mode_runs(mode, runs)
            for mode, runs in runs_by_mode.items()
        },
        'comparison': None,
    }
    if args.mode == 'both':
        report['comparison'] = compare_mode_runs(
            runs_by_mode['disabled'], runs_by_mode['enabled']
        )
    return report


def write_report(report: dict[str, Any], output_path: str | None) -> str:
    payload = json.dumps(report, indent=2, sort_keys=True)
    if output_path:
        path = Path(output_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload + '\n', encoding='utf-8')
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.device_ids is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(
            str(device) for device in args.device_ids
        )
    report = build_report(args)
    print(write_report(report, args.json_output))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
