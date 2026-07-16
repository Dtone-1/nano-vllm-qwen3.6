import pickle
import unittest
from dataclasses import FrozenInstanceError

from nanovllm.kv_compression.events import (
    KVCompressionEvent,
    KVCompressionProgress,
    KVCompressionRequest,
    mark_kv_layer_complete,
    take_completed_event,
)


def make_request(**overrides):
    values = {
        'request_id': 17,
        'seq_id': 23,
        'batch_index': 2,
        'source_kv_num_tokens': 16,
        'window_start': 4,
        'window_end': 12,
        'keep_tokens': 4,
        'required_window_indices': (),
        'new_kv_num_tokens': 12,
        'new_kv_uncompressed_start': 8,
    }
    values.update(overrides)
    return KVCompressionRequest(**values)


class KVCompressionEventTests(unittest.TestCase):

    def test_event_records_are_frozen_slotted_and_pickleable(self):
        request = make_request()
        progress = KVCompressionProgress(request, num_kv_layers=3)
        event = KVCompressionEvent(17, 23, 2, 16, 12, 8)

        for value in (request, progress, event):
            restored = pickle.loads(pickle.dumps(value))
            self.assertEqual(restored, value)
            self.assertFalse(hasattr(value, '__dict__'))
        with self.assertRaises(FrozenInstanceError):
            request.keep_tokens = 3

    def test_last_kv_layer_not_last_model_layer_emits_event(self):
        progress = KVCompressionProgress(make_request(), num_kv_layers=2)

        progress = mark_kv_layer_complete(progress, 0)
        progress, event = take_completed_event(progress)
        self.assertIsNone(event)

        progress = mark_kv_layer_complete(progress, 1)
        progress, event = take_completed_event(progress)

        self.assertEqual(
            event,
            KVCompressionEvent(17, 23, 2, 16, 12, 8),
        )
        self.assertTrue(progress.event_emitted)

    def test_compression_event_applied_exactly_once(self):
        progress = KVCompressionProgress(make_request(), num_kv_layers=1)
        progress = mark_kv_layer_complete(progress, 0)

        progress, first = take_completed_event(progress)
        same_progress, duplicate = take_completed_event(progress)

        self.assertIsNotNone(first)
        self.assertIsNone(duplicate)
        self.assertIs(same_progress, progress)

    def test_layers_may_complete_out_of_order_and_repeats_are_idempotent(self):
        progress = KVCompressionProgress(make_request(), num_kv_layers=4)

        progress = mark_kv_layer_complete(progress, 3)
        repeated = mark_kv_layer_complete(progress, 3)
        self.assertIs(repeated, progress)
        for layer_index in (1, 0):
            progress = mark_kv_layer_complete(progress, layer_index)
        progress, event = take_completed_event(progress)
        self.assertIsNone(event)

        progress = mark_kv_layer_complete(progress, 2)
        self.assertEqual(progress.completed_layer_mask, 0b1111)
        progress, event = take_completed_event(progress)
        self.assertIsNotNone(event)

    def test_invalid_kv_layer_indices_are_rejected(self):
        progress = KVCompressionProgress(make_request(), num_kv_layers=2)

        for index in (-1, 2, True):
            with self.subTest(index=index):
                with self.assertRaises((TypeError, ValueError)):
                    mark_kv_layer_complete(progress, index)

    def test_request_validation_covers_window_budget_and_current_token(self):
        invalid = (
            (
                {'window_end': 4},
                'window',
            ),
            (
                {'keep_tokens': 8, 'new_kv_num_tokens': 16,
                 'new_kv_uncompressed_start': 12},
                'keep_tokens',
            ),
            (
                {'required_window_indices': [1]},
                'tuple',
            ),
            (
                {'required_window_indices': (2, 1)},
                'strictly increasing',
            ),
            (
                {'new_kv_num_tokens': 11},
                'new_kv_num_tokens',
            ),
            (
                {'new_kv_uncompressed_start': 7},
                'new_kv_uncompressed_start',
            ),
        )
        for overrides, message in invalid:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex((TypeError, ValueError), message):
                    make_request(**overrides)

        with self.assertRaisesRegex(ValueError, 'current decode token'):
            make_request(
                source_kv_num_tokens=12,
                required_window_indices=(),
                new_kv_num_tokens=8,
            )
        request = make_request(
            source_kv_num_tokens=12,
            required_window_indices=(7,),
            new_kv_num_tokens=8,
        )
        self.assertEqual(request.required_window_indices, (7,))

    def test_event_and_progress_reject_inconsistent_state(self):
        with self.assertRaisesRegex(ValueError, 'strictly shorten'):
            KVCompressionEvent(1, 2, 0, 8, 8, 4)
        with self.assertRaisesRegex(ValueError, 'within the new KV'):
            KVCompressionEvent(1, 2, 0, 8, 4, 5)
        with self.assertRaisesRegex(ValueError, 'invalid KV layer'):
            KVCompressionProgress(
                make_request(),
                num_kv_layers=2,
                completed_layer_mask=0b100,
            )
        with self.assertRaisesRegex(ValueError, 'before every KV layer'):
            KVCompressionProgress(
                make_request(),
                num_kv_layers=2,
                completed_layer_mask=0b01,
                event_emitted=True,
            )


if __name__ == '__main__':
    unittest.main()
