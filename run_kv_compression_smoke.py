'''Executable text or multimodal KV-compression model smoke test.'''

import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            'Run one greedy nano-vLLM request and report KV-compression '
            'state transitions.'
        )
    )
    parser.add_argument('--model', required=True)
    parser.add_argument('--devices', default=None)
    parser.add_argument('--tp', type=int, default=1)
    parser.add_argument('--prompt', default='Explain dynamic KV caching.')
    parser.add_argument('--image', default=None)
    parser.add_argument('--max-model-len', type=int, default=2048)
    parser.add_argument('--max-batched-tokens', type=int, default=2048)
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.9)
    parser.add_argument('--eager', action='store_true')
    parser.add_argument('--disable-vision', action='store_true')
    parser.add_argument('--kv-compress', action='store_true')
    parser.add_argument('--expect-compression', action='store_true')
    parser.add_argument('--kv-compress-period', type=int, default=1024)
    parser.add_argument('--kv-compress-topk', type=int, default=20)
    parser.add_argument('--kv-compress-window-blocks', type=int, default=4)
    parser.add_argument('--kv-compress-keep-ratio', type=float, default=0.5)
    parser.add_argument('--kv-compress-smoothing-window', type=int, default=5)
    parser.add_argument('--kv-compress-sink-tokens', type=int, default=1)
    parser.add_argument('--kv-compress-min-tokens', type=int, default=0)
    parser.add_argument('--json-output', default=None)
    return parser


def engine_kwargs(args):
    return {
        'tensor_parallel_size': args.tp,
        'enforce_eager': args.eager,
        'enable_vision': not args.disable_vision,
        'max_model_len': args.max_model_len,
        'max_num_batched_tokens': args.max_batched_tokens,
        'max_num_seqs': 1,
        'gpu_memory_utilization': args.gpu_memory_utilization,
        'kv_compress_enabled': args.kv_compress,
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


def request_input(args):
    if args.image is None:
        return args.prompt
    return [
        {
            'role': 'user',
            'content': [
                {'type': 'image', 'image': args.image},
                {'type': 'text', 'text': args.prompt},
            ],
        }
    ]


def validate_request_geometry(args, seq):
    if (
        args.image is not None
        and len(seq) > args.max_batched_tokens
    ):
        raise ValueError(
            'multimodal smoke requires the processed prompt to fit one '
            'prefill batch; increase --max-batched-tokens to at least '
            f'{len(seq)} because split vision-token prefill is unsupported'
        )


def run_smoke(args):
    if args.devices is not None:
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', args.devices)

    import torch

    from nanovllm import LLM, SamplingParams

    model_path = os.path.expanduser(args.model)
    llm = LLM(model_path, **engine_kwargs(args))
    try:
        llm.add_request(
            request_input(args),
            SamplingParams(
                temperature=0.0,
                max_tokens=args.max_tokens,
                ignore_eos=False,
            ),
        )
        seq = llm.scheduler.waiting[-1]
        validate_request_geometry(args, seq)
        started = perf_counter()
        first_token_seconds = None
        prefill_seconds = 0.0
        decode_seconds = 0.0
        prefill_tokens = 0
        decode_tokens = 0
        block_size = llm.scheduler.block_manager.block_size
        compression_discard_tokens = (
            llm.model_runner.config.kv_compress_window_tokens
            - llm.model_runner.config.kv_compress_keep_tokens
        )
        peak_used_blocks = len(llm.scheduler.block_manager.used_block_ids)
        observed_kv_tokens = []
        observed_kv_blocks = []
        compression_steps = []
        final_token_ids = None

        while not llm.is_finished():
            before_count = seq.compression_count
            before_kv_tokens = seq.kv_num_tokens
            torch.cuda.synchronize()
            step_started = perf_counter()
            outputs, num_tokens = llm.step()
            torch.cuda.synchronize()
            elapsed = perf_counter() - step_started

            if num_tokens > 0:
                prefill_seconds += elapsed
                prefill_tokens += num_tokens
            else:
                decode_seconds += elapsed
                decode_tokens += -num_tokens
            if first_token_seconds is None and seq.num_completion_tokens > 0:
                first_token_seconds = perf_counter() - started
            if seq.kv_num_tokens > 0:
                observed_kv_tokens.append(seq.kv_num_tokens)
                observed_kv_blocks.append(len(seq.block_table))
            peak_used_blocks = max(
                peak_used_blocks,
                len(llm.scheduler.block_manager.used_block_ids),
            )
            if seq.compression_count > before_count:
                source_kv_tokens = before_kv_tokens + 1
                target_kv_tokens = (
                    source_kv_tokens - compression_discard_tokens
                )
                source_kv_blocks = (
                    source_kv_tokens + block_size - 1
                ) // block_size
                target_kv_blocks = (
                    target_kv_tokens + block_size - 1
                ) // block_size
                compression_steps.append({
                    'compression_id': seq.last_applied_compression_id,
                    'step_seconds': elapsed,
                    'kv_tokens_before': source_kv_tokens,
                    'kv_tokens_after': target_kv_tokens,
                    'discarded_kv_tokens': (
                        source_kv_tokens - target_kv_tokens
                    ),
                    'kv_blocks_before': source_kv_blocks,
                    'kv_blocks_after': target_kv_blocks,
                    'released_kv_blocks': (
                        source_kv_blocks - target_kv_blocks
                    ),
                    'sequence_finished_after_step': seq.is_finished,
                })
            if outputs:
                final_token_ids = outputs[0][1]

        latency = perf_counter() - started
        final_token_ids = final_token_ids or seq.completion_token_ids
        result = {
            'model': model_path,
            'tensor_parallel_size': args.tp,
            'compression_enabled': args.kv_compress,
            'enforce_eager': args.eager,
            'multimodal': args.image is not None,
            'prompt_tokens': seq.num_prompt_tokens,
            'output_tokens': len(final_token_ids),
            'token_ids': list(final_token_ids),
            'text': llm.tokenizer.decode(final_token_ids),
            'latency_seconds': latency,
            'ttft_seconds': first_token_seconds,
            'prefill_seconds': prefill_seconds,
            'prefill_tokens': prefill_tokens,
            'decode_seconds': decode_seconds,
            'decode_tokens': decode_tokens,
            'compression_events': seq.compression_count,
            'compression_steps': compression_steps,
            'min_observed_kv_tokens': (
                min(observed_kv_tokens) if observed_kv_tokens else 0
            ),
            'max_observed_kv_tokens': (
                max(observed_kv_tokens) if observed_kv_tokens else 0
            ),
            'min_observed_kv_blocks': (
                min(observed_kv_blocks) if observed_kv_blocks else 0
            ),
            'max_observed_kv_blocks': (
                max(observed_kv_blocks) if observed_kv_blocks else 0
            ),
            'peak_used_kv_blocks': peak_used_blocks,
        }
        if args.expect_compression and result['compression_events'] == 0:
            raise RuntimeError(
                'no compression event occurred; increase context/output '
                'length or lower the period/window threshold'
            )
        if not args.kv_compress and result['compression_events'] != 0:
            raise RuntimeError(
                'compression-disabled smoke test emitted compression events'
            )
        return result
    finally:
        llm.exit()


def main(argv=None):
    args = build_parser().parse_args(argv)
    result = run_smoke(args)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.json_output is not None:
        output_path = Path(args.json_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
