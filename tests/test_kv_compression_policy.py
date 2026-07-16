import pickle
import unittest

from nanovllm.kv_compression.policy import (
    KVCompressionCandidate,
    is_periodic_compression_step,
    plan_frontier_request,
    select_compression_requests,
)


class KVCompressionPolicyTests(unittest.TestCase):

    def test_policy_selects_only_eligible_topk_sequences(self):
        candidates = (
            KVCompressionCandidate(10, 5, 40, 8, True),
            KVCompressionCandidate(11, 4, 35, 8, True),
            KVCompressionCandidate(12, 3, 60, 8, False),
            KVCompressionCandidate(13, 2, 60, 8, True, 77),
            KVCompressionCandidate(14, 1, 11, 0, True),
            KVCompressionCandidate(15, 0, 20, 13, True),
        )

        requests, next_request_id = select_compression_requests(
            reversed(candidates),
            decode_step=8,
            period=4,
            topk=2,
            first_request_id=100,
            window_tokens=8,
            keep_tokens=4,
            sink_tokens=1,
            min_tokens=12,
        )

        self.assertEqual([request.seq_id for request in requests], [10, 11])
        self.assertEqual(
            [request.request_id for request in requests],
            [100, 101],
        )
        self.assertEqual(next_request_id, 102)
        self.assertTrue(all(request.source_kv_num_tokens in (40, 35)
                            for request in requests))

    def test_period_filter_does_not_consume_request_ids(self):
        candidate = KVCompressionCandidate(1, 0, 16, 0, True)

        requests, next_request_id = select_compression_requests(
            (candidate,),
            decode_step=3,
            period=4,
            topk=1,
            first_request_id=50,
            window_tokens=8,
            keep_tokens=4,
            sink_tokens=1,
            min_tokens=9,
        )

        self.assertEqual(requests, ())
        self.assertEqual(next_request_id, 50)
        self.assertFalse(is_periodic_compression_step(0, 4))
        self.assertTrue(is_periodic_compression_step(4, 4))

    def test_frontier_and_sink_choose_oldest_uncompressed_window(self):
        sink_limited = KVCompressionCandidate(1, 0, 20, 0, True)
        frontier_limited = KVCompressionCandidate(2, 1, 20, 6, True)

        sink_request = plan_frontier_request(
            sink_limited,
            request_id=1,
            window_tokens=8,
            keep_tokens=4,
            sink_tokens=3,
            min_tokens=0,
        )
        frontier_request = plan_frontier_request(
            frontier_limited,
            request_id=2,
            window_tokens=8,
            keep_tokens=4,
            sink_tokens=3,
            min_tokens=0,
        )

        self.assertEqual(
            (sink_request.window_start, sink_request.window_end),
            (3, 11),
        )
        self.assertEqual(
            (frontier_request.window_start, frontier_request.window_end),
            (6, 14),
        )
        self.assertEqual(sink_request.new_kv_uncompressed_start, 7)
        self.assertEqual(frontier_request.new_kv_uncompressed_start, 10)

    def test_tail_is_preserved_and_source_already_includes_decode_token(self):
        candidate = KVCompressionCandidate(7, 3, 16, 5, True)

        request = plan_frontier_request(
            candidate,
            request_id=9,
            window_tokens=8,
            keep_tokens=4,
            sink_tokens=1,
            min_tokens=0,
        )

        self.assertEqual(request.source_kv_num_tokens, 16)
        self.assertEqual((request.window_start, request.window_end), (5, 13))
        self.assertEqual(request.new_kv_num_tokens, 12)
        self.assertEqual(request.new_kv_uncompressed_start, 9)
        self.assertEqual(request.required_window_indices, ())
        self.assertEqual(
            request.new_kv_num_tokens - request.new_kv_uncompressed_start,
            3,
        )

    def test_current_decode_token_is_required_only_when_inside_window(self):
        current_in_window = KVCompressionCandidate(1, 0, 13, 5, True)
        current_in_tail = KVCompressionCandidate(2, 1, 14, 5, True)

        in_window = plan_frontier_request(
            current_in_window,
            request_id=3,
            window_tokens=8,
            keep_tokens=4,
            sink_tokens=1,
            min_tokens=0,
        )
        in_tail = plan_frontier_request(
            current_in_tail,
            request_id=4,
            window_tokens=8,
            keep_tokens=4,
            sink_tokens=1,
            min_tokens=0,
        )

        self.assertEqual(in_window.required_window_indices, (7,))
        self.assertEqual(in_tail.required_window_indices, ())

    def test_shared_pending_minimum_and_frontier_filters(self):
        cases = (
            KVCompressionCandidate(1, 0, 20, 0, False),
            KVCompressionCandidate(2, 1, 20, 0, True, 8),
            KVCompressionCandidate(3, 2, 8, 0, True),
            KVCompressionCandidate(4, 3, 20, 13, True),
        )

        for candidate in cases:
            with self.subTest(seq_id=candidate.seq_id):
                request = plan_frontier_request(
                    candidate,
                    request_id=10,
                    window_tokens=8,
                    keep_tokens=4,
                    sink_tokens=1,
                    min_tokens=9,
                )
                self.assertIsNone(request)

    def test_deterministic_sort_uses_span_source_seq_then_batch(self):
        candidates = (
            KVCompressionCandidate(9, 1, 30, 10, True),
            KVCompressionCandidate(4, 5, 30, 10, True),
            KVCompressionCandidate(8, 2, 32, 12, True),
            KVCompressionCandidate(7, 3, 35, 10, True),
        )

        requests, _ = select_compression_requests(
            candidates,
            decode_step=2,
            period=2,
            topk=4,
            first_request_id=0,
            window_tokens=8,
            keep_tokens=4,
            sink_tokens=1,
            min_tokens=0,
        )

        self.assertEqual(
            [request.seq_id for request in requests],
            [7, 8, 4, 9],
        )

    def test_candidate_is_frozen_slotted_and_pickleable(self):
        candidate = KVCompressionCandidate(3, 1, 20, 4, True, None)

        self.assertEqual(pickle.loads(pickle.dumps(candidate)), candidate)
        self.assertFalse(hasattr(candidate, '__dict__'))

    def test_policy_option_and_candidate_validation(self):
        with self.assertRaisesRegex(ValueError, 'within the source KV'):
            KVCompressionCandidate(1, 0, 4, 5, True)
        with self.assertRaisesRegex(TypeError, 'blocks_exclusive'):
            KVCompressionCandidate(1, 0, 4, 0, 1)
        with self.assertRaisesRegex(ValueError, 'strictly shorten'):
            plan_frontier_request(
                KVCompressionCandidate(1, 0, 8, 0, True),
                request_id=1,
                window_tokens=4,
                keep_tokens=4,
                sink_tokens=0,
                min_tokens=0,
            )


if __name__ == '__main__':
    unittest.main()
