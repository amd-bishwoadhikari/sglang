"""MiniMax Gluon sparse prefill: the per-forward metadata cache keeps two entries.

A prefill batch split into two micro-batches (two-batch overlap) runs the
layers alternately for the two; with one entry each layer would rebuild the
other micro-batch's metadata. CPU-only: the builder is plain torch.
"""

import unittest

import torch

from sglang.kernels.ops.attention.minimax_sparse.prefill import gluon_prefill
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _batch(second_prefix):
    cu = torch.tensor([0, 3, 8], dtype=torch.int32)
    prefix = torch.tensor([5, second_prefix], dtype=torch.int32)
    seq_lens = prefix + torch.tensor([3, 5], dtype=torch.int32)
    return cu, prefix, seq_lens, seq_lens.clone(), 8


class TestGluonPrefillMetaCache(CustomTestCase):
    def setUp(self):
        gluon_prefill._META_CACHE.clear()
        self.addCleanup(gluon_prefill._META_CACHE.clear)

    def test_two_alternating_batches_hit(self):
        a, b = _batch(300), _batch(400)
        meta_a = gluon_prefill._build_gluon_prefill_meta(*a)
        meta_b = gluon_prefill._build_gluon_prefill_meta(*b)
        for _ in range(3):
            self.assertIs(gluon_prefill._build_gluon_prefill_meta(*a), meta_a)
            self.assertIs(gluon_prefill._build_gluon_prefill_meta(*b), meta_b)
        self.assertEqual(meta_b[1].tolist(), [5, 6, 7] + list(range(400, 405)))

    def test_a_third_batch_evicts_the_oldest(self):
        a, b, c = _batch(300), _batch(400), _batch(500)
        meta_a = gluon_prefill._build_gluon_prefill_meta(*a)
        meta_b = gluon_prefill._build_gluon_prefill_meta(*b)
        gluon_prefill._build_gluon_prefill_meta(*c)
        self.assertEqual(len(gluon_prefill._META_CACHE), 2)
        self.assertIs(gluon_prefill._build_gluon_prefill_meta(*b), meta_b)
        self.assertIsNot(gluon_prefill._build_gluon_prefill_meta(*a), meta_a)

    def test_equal_values_in_new_tensors_miss(self):
        # The key is tensor identity: a new forward builds new tensors.
        meta = gluon_prefill._build_gluon_prefill_meta(*_batch(300))
        self.assertIsNot(gluon_prefill._build_gluon_prefill_meta(*_batch(300)), meta)


if __name__ == "__main__":
    unittest.main()
