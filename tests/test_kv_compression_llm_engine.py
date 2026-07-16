import unittest
from types import SimpleNamespace

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.kv_compression.events import (
    KVCompressionEvent,
    ModelRunnerOutput,
)


class FakeScheduler:

    def __init__(self, seqs, is_prefill, after_postprocess=None):
        self.seqs = seqs
        self.is_prefill = is_prefill
        self.after_postprocess = after_postprocess
        self.postprocess_call = None

    def schedule(self):
        return self.seqs, self.is_prefill

    def postprocess(
        self,
        seqs,
        token_ids,
        is_prefill,
        compression_events=(),
    ):
        self.postprocess_call = (
            seqs,
            token_ids,
            is_prefill,
            compression_events,
        )
        if self.after_postprocess is not None:
            self.after_postprocess(seqs, token_ids)


class FakeModelRunner:

    def __init__(self, output):
        self.output = output
        self.call_args = None

    def call(self, method, seqs, is_prefill):
        self.call_args = (method, seqs, is_prefill)
        return self.output


def make_seq(seq_id, num_scheduled_tokens):
    return SimpleNamespace(
        seq_id=seq_id,
        num_scheduled_tokens=num_scheduled_tokens,
        completion_token_ids=[],
        is_finished=False,
    )


class KVCompressionLLMEngineTests(unittest.TestCase):

    @staticmethod
    def make_engine(scheduler, model_runner):
        engine = LLMEngine.__new__(LLMEngine)
        engine.scheduler = scheduler
        engine.model_runner = model_runner
        return engine

    def test_structured_decode_output_forwards_events_and_counts_batch(self):
        seqs = [make_seq(10, 1), make_seq(11, 1)]
        event = KVCompressionEvent(
            request_id=4,
            seq_id=11,
            batch_index=1,
            source_kv_num_tokens=8,
            new_kv_num_tokens=5,
            kv_uncompressed_start=3,
        )
        runner_output = ModelRunnerOutput(
            token_ids=(101, 102),
            compression_events=(event,),
        )

        def finish_second_sequence(scheduled, token_ids):
            scheduled[1].completion_token_ids.append(token_ids[1])
            scheduled[1].is_finished = True

        scheduler = FakeScheduler(
            seqs,
            is_prefill=False,
            after_postprocess=finish_second_sequence,
        )
        model_runner = FakeModelRunner(runner_output)
        engine = self.make_engine(scheduler, model_runner)

        outputs, num_tokens = engine.step()

        self.assertEqual(model_runner.call_args, ('run', seqs, False))
        forwarded_seqs, token_ids, is_prefill, events = (
            scheduler.postprocess_call
        )
        self.assertIs(forwarded_seqs, seqs)
        self.assertIsInstance(token_ids, list)
        self.assertEqual(token_ids, [101, 102])
        self.assertFalse(is_prefill)
        self.assertEqual(events, (event,))
        self.assertEqual(num_tokens, -2)
        self.assertEqual(outputs, [(11, [102])])

    def test_legacy_prefill_output_forwards_no_events_and_counts_tokens(self):
        seqs = [make_seq(20, 3), make_seq(21, 2)]
        legacy_token_ids = [201, 202]

        def finish_first_sequence(scheduled, token_ids):
            scheduled[0].completion_token_ids.append(token_ids[0])
            scheduled[0].is_finished = True

        scheduler = FakeScheduler(
            seqs,
            is_prefill=True,
            after_postprocess=finish_first_sequence,
        )
        model_runner = FakeModelRunner(legacy_token_ids)
        engine = self.make_engine(scheduler, model_runner)

        outputs, num_tokens = engine.step()

        self.assertEqual(model_runner.call_args, ('run', seqs, True))
        forwarded_seqs, token_ids, is_prefill, events = (
            scheduler.postprocess_call
        )
        self.assertIs(forwarded_seqs, seqs)
        self.assertIs(token_ids, legacy_token_ids)
        self.assertTrue(is_prefill)
        self.assertEqual(events, ())
        self.assertEqual(num_tokens, 5)
        self.assertEqual(outputs, [(20, [201])])

    def test_structured_prefill_output_forwards_empty_events(self):
        seqs = [make_seq(30, 4)]
        runner_output = ModelRunnerOutput(
            token_ids=(301,),
            compression_events=(),
        )
        scheduler = FakeScheduler(seqs, is_prefill=True)
        model_runner = FakeModelRunner(runner_output)
        engine = self.make_engine(scheduler, model_runner)

        outputs, num_tokens = engine.step()

        forwarded_seqs, token_ids, is_prefill, events = (
            scheduler.postprocess_call
        )
        self.assertIs(forwarded_seqs, seqs)
        self.assertEqual(token_ids, [301])
        self.assertTrue(is_prefill)
        self.assertEqual(events, ())
        self.assertEqual(num_tokens, 4)
        self.assertEqual(outputs, [])


if __name__ == '__main__':
    unittest.main()
