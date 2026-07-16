import pickle
import unittest
from types import SimpleNamespace

import torch

from nanovllm.engine.model_runner import (
    ModelRunner,
    completed_compression_events,
    should_run_eager,
)
from nanovllm.kv_compression.events import (
    KVCompressionProgress,
    KVCompressionRequest,
    ModelRunnerOutput,
    mark_kv_layer_complete,
    take_completed_event,
)
from nanovllm.utils.context import get_context, reset_context, set_context


def make_completed_progress():
    request = KVCompressionRequest(
        request_id=4,
        seq_id=7,
        batch_index=0,
        source_kv_num_tokens=5,
        window_start=0,
        window_end=4,
        keep_tokens=1,
        required_window_indices=(),
        new_kv_num_tokens=2,
        new_kv_uncompressed_start=1,
    )
    progress = KVCompressionProgress(request, num_kv_layers=1)
    progress = mark_kv_layer_complete(progress, 0)
    progress, event = take_completed_event(progress)
    return progress, event


class FakeModel:

    def __init__(self):
        self.eager_calls = 0
        self.logit_calls = 0

    def __call__(self, input_ids, positions, **kwargs):
        self.eager_calls += 1
        return input_ids.float().unsqueeze(1)

    def compute_logits(self, hidden_states):
        self.logit_calls += 1
        return hidden_states


class FakeGraph:

    def __init__(self):
        self.replays = 0

    def replay(self):
        self.replays += 1


class KVCompressionModelRunnerTests(unittest.TestCase):

    def tearDown(self):
        reset_context()

    @staticmethod
    def make_graph_runner():
        runner = ModelRunner.__new__(ModelRunner)
        runner.enforce_eager = False
        runner.model = FakeModel()
        runner.config = SimpleNamespace(is_hybrid=False)
        runner.graph_bs = [1]
        graph = FakeGraph()
        runner.graphs = {1: graph}
        runner.graph_vars = {
            'input_ids': torch.zeros(1, dtype=torch.int64),
            'positions': torch.zeros(1, dtype=torch.int64),
            'slot_mapping': torch.zeros(1, dtype=torch.int32),
            'context_lens': torch.zeros(1, dtype=torch.int32),
            'block_tables': torch.full((1, 4), 99, dtype=torch.int32),
            'outputs': torch.ones(1, 1),
        }
        return runner, graph

    def test_compression_step_forces_eager_execution(self):
        progress, _ = make_completed_progress()
        # A real request is present; completion state is irrelevant to routing.
        progress = KVCompressionProgress(progress.request, num_kv_layers=1)
        context_lens = torch.tensor([5], dtype=torch.int32)
        set_context(
            False,
            slot_mapping=torch.tensor([4], dtype=torch.int32),
            context_lens=context_lens,
            block_tables=torch.tensor([[2, 3]], dtype=torch.int32),
            kv_compression_progress=(progress,),
            kv_compression_base_context_lens=context_lens.clone(),
        )
        runner, graph = self.make_graph_runner()

        runner.run_model(
            torch.tensor([8]),
            torch.tensor([11]),
            False,
        )

        self.assertEqual(runner.model.eager_calls, 1)
        self.assertEqual(graph.replays, 0)
        self.assertTrue(
            should_run_eager(
                is_prefill=False,
                enforce_eager=False,
                batch_size=1,
                has_kv_compression=True,
            )
        )

    def test_normal_decode_can_return_to_cuda_graph_path(self):
        set_context(
            False,
            slot_mapping=torch.tensor([3], dtype=torch.int32),
            context_lens=torch.tensor([4], dtype=torch.int32),
            block_tables=torch.tensor([[7]], dtype=torch.int32),
        )
        runner, graph = self.make_graph_runner()

        runner.run_model(
            torch.tensor([8]),
            torch.tensor([11]),
            False,
        )

        self.assertEqual(runner.model.eager_calls, 0)
        self.assertEqual(graph.replays, 1)
        self.assertEqual(
            runner.graph_vars['block_tables'].tolist(),
            [[7, -1, -1, -1]],
        )
        self.assertFalse(
            should_run_eager(
                is_prefill=False,
                enforce_eager=False,
                batch_size=1,
                has_kv_compression=False,
            )
        )

    def test_completed_events_are_validated_before_context_reset(self):
        progress, event = make_completed_progress()
        context_lens = torch.tensor([2], dtype=torch.int32)
        set_context(
            False,
            context_lens=context_lens,
            kv_compression_progress=(progress,),
            kv_compression_base_context_lens=torch.tensor(
                [5], dtype=torch.int32
            ),
        )
        get_context().kv_compression_events = (event,)

        events = completed_compression_events(get_context())

        self.assertEqual(events, (event,))
        output = ModelRunnerOutput((12,), events)
        self.assertEqual(pickle.loads(pickle.dumps(output)), output)

    def test_incomplete_progress_cannot_return_a_successful_result(self):
        completed, _ = make_completed_progress()
        incomplete = KVCompressionProgress(
            completed.request,
            num_kv_layers=1,
        )
        context_lens = torch.tensor([5], dtype=torch.int32)
        set_context(
            False,
            context_lens=context_lens,
            kv_compression_progress=(incomplete,),
            kv_compression_base_context_lens=context_lens.clone(),
        )
        with self.assertRaisesRegex(RuntimeError, 'before every KV layer'):
            completed_compression_events(get_context())

    def test_run_returns_structured_output_only_when_enabled(self):
        completed, event = make_completed_progress()

        def prepare_decode(_seqs):
            context_lens = torch.tensor([2], dtype=torch.int32)
            set_context(
                False,
                context_lens=context_lens,
                kv_compression_progress=(completed,),
                kv_compression_base_context_lens=torch.tensor(
                    [5], dtype=torch.int32
                ),
            )
            get_context().kv_compression_events = (event,)
            return torch.tensor([1]), torch.tensor([4])

        runner = ModelRunner.__new__(ModelRunner)
        runner.config = SimpleNamespace(kv_compress_enabled=True)
        runner.rank = 0
        runner.world_size = 1
        runner.prepare_decode = prepare_decode
        runner.run_model = lambda *args, **kwargs: torch.ones(1, 1)
        runner.sample = lambda *args, **kwargs: [13]
        seq = SimpleNamespace(temperature=0.0)

        result = runner.run([seq], False)

        self.assertEqual(result, ModelRunnerOutput((13,), (event,)))
        self.assertFalse(get_context().has_kv_compression)

        def prepare_disabled_decode(_seqs):
            set_context(False)
            return torch.tensor([1]), torch.tensor([4])

        runner.config = SimpleNamespace(kv_compress_enabled=False)
        runner.prepare_decode = prepare_disabled_decode
        runner.sample = lambda *args, **kwargs: [14]

        legacy_result = runner.run([seq], False)

        self.assertEqual(legacy_result, [14])
        self.assertNotIsInstance(legacy_result, ModelRunnerOutput)
        self.assertFalse(get_context().has_kv_compression)

    def test_compression_enabled_tp_worker_returns_none_and_resets_context(self):
        completed, event = make_completed_progress()

        def prepare_decode(_seqs):
            context_lens = torch.tensor([2], dtype=torch.int32)
            set_context(
                False,
                context_lens=context_lens,
                kv_compression_progress=(completed,),
                kv_compression_base_context_lens=torch.tensor(
                    [5], dtype=torch.int32
                ),
            )
            get_context().kv_compression_events = (event,)
            return torch.tensor([1]), torch.tensor([4])

        runner = ModelRunner.__new__(ModelRunner)
        runner.config = SimpleNamespace(kv_compress_enabled=True)
        runner.rank = 1
        runner.world_size = 2
        runner.prepare_decode = prepare_decode
        runner.run_model = lambda *args, **kwargs: torch.ones(1, 1)
        runner.sample = lambda *args, **kwargs: None
        seq = SimpleNamespace(temperature=0.0)

        result = runner.run([seq], False)

        self.assertIsNone(result)
        self.assertFalse(get_context().has_kv_compression)


if __name__ == '__main__':
    unittest.main()
