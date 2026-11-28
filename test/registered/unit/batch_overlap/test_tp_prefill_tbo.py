"""TP-only prefill two-batch overlap (two_batch_overlap.py, SGLANG_ENABLE_TP_PREFILL_TBO).

Which batches are split and at what ratio, and how the two micro-batches
interleave at the TP all-reduces. CPU-only: the copy-engine communicator, the
TP group, the streams and the events are stand-ins.
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.batch_overlap import two_batch_overlap as tbo
from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    get_forward_context,
    set_forward_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIN_TOKENS = 6144
BIG_TOKENS = 16384
MAX_TOKENS = 24576


def _batch(
    num_tokens,
    *,
    mode=ForwardMode.EXTEND,
    spec=SpeculativeAlgorithm.NONE,
    seqs=None,
    split=None,
):
    # Only the fields the eligibility check reads.
    return SimpleNamespace(
        forward_mode=mode,
        spec_algorithm=spec,
        input_ids=torch.zeros(num_tokens, dtype=torch.long),
        extend_seq_lens_cpu=[num_tokens] if seqs is None else seqs,
        tbo_split_seq_index=split,
    )


class _TpTboCase(CustomTestCase):
    """SGLANG_ENABLE_TP_PREFILL_TBO on a TP-only topology whose TP group holds
    a healthy stand-in communicator."""

    def setUp(self):
        self.comm = SimpleNamespace(
            disabled=False, max_tokens=MAX_TOKENS, comm_stream=None
        )
        self.tp_group = SimpleNamespace(sdma_comm=self.comm, overlap_all_reduce=None)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(get_context().override_server_args())
        stack.enter_context(
            get_parallel().override(
                attn_dp_size=1, attn_cp_size=1, pp_size=1, tp_group=self.tp_group
            )
        )
        stack.enter_context(envs.SGLANG_ENABLE_TP_PREFILL_TBO.override(True))
        stack.enter_context(envs.SGLANG_TP_PREFILL_TBO_MIN_TOKENS.override(MIN_TOKENS))
        stack.enter_context(envs.SGLANG_TP_PREFILL_TBO_BIG_TOKENS.override(BIG_TOKENS))
        stack.enter_context(envs.SGLANG_TP_PREFILL_TBO_BIG_RATIO.override("7/10"))
        if tbo.greenlet is None:  # the eligibility checks only ask for it
            stack.enter_context(patch.object(tbo, "greenlet", object()))


class TestTpTboEligibility(_TpTboCase):
    def test_below_min_tokens_is_not_split(self):
        self.assertFalse(tbo.tp_tbo_batch_eligible(_batch(MIN_TOKENS - 1)))
        self.assertFalse(tbo.tp_tbo_batch_eligible(_batch(1)))

    def test_at_and_above_min_tokens_is_split(self):
        for n in (MIN_TOKENS, 12000, BIG_TOKENS, 17496):
            with self.subTest(num_tokens=n):
                self.assertTrue(tbo.tp_tbo_batch_eligible(_batch(n)))

    def test_min_tokens_follows_the_env(self):
        with envs.SGLANG_TP_PREFILL_TBO_MIN_TOKENS.override(12000):
            self.assertFalse(tbo.tp_tbo_batch_eligible(_batch(11999)))
            self.assertTrue(tbo.tp_tbo_batch_eligible(_batch(12000)))

    def test_speculative_algorithms(self):
        # NONE and DSPARK extend batches are plain prefill; others are not split.
        for spec, expected in (
            (SpeculativeAlgorithm.NONE, True),
            (SpeculativeAlgorithm.DSPARK, True),
            (SpeculativeAlgorithm.EAGLE, False),
            (SpeculativeAlgorithm.EAGLE3, False),
        ):
            with self.subTest(spec=spec):
                self.assertEqual(
                    tbo.tp_tbo_batch_eligible(_batch(12000, spec=spec)), expected
                )

    def test_forward_modes(self):
        for mode, expected in (
            (ForwardMode.EXTEND, True),
            (ForwardMode.MIXED, True),
            (ForwardMode.DECODE, False),
            (ForwardMode.TARGET_VERIFY, False),
        ):
            with self.subTest(mode=mode):
                self.assertEqual(
                    tbo.tp_tbo_batch_eligible(_batch(12000, mode=mode)), expected
                )

    def test_missing_extend_lens_is_not_split(self):
        batch = _batch(12000)
        batch.extend_seq_lens_cpu = None
        self.assertFalse(tbo.tp_tbo_batch_eligible(batch))

    def test_env_off_is_not_split(self):
        with envs.SGLANG_ENABLE_TP_PREFILL_TBO.override(False):
            self.assertFalse(tbo.tp_prefill_tbo_enabled())
            self.assertFalse(tbo.tp_tbo_batch_eligible(_batch(12000)))

    def test_no_or_disabled_communicator_is_not_split(self):
        self.comm.disabled = True
        self.assertFalse(tbo.tp_tbo_batch_eligible(_batch(12000)))
        self.tp_group.sdma_comm = None
        self.assertFalse(tbo.tp_tbo_batch_eligible(_batch(12000)))

    def test_bigger_child_must_fit_the_receive_slots(self):
        self.comm.max_tokens = 10000
        # 16000 < BIG_TOKENS: halves of 8000 fit.
        self.assertTrue(tbo.tp_tbo_batch_eligible(_batch(16000)))
        # 20000 >= BIG_TOKENS: the first child takes 14000, which does not.
        self.assertFalse(tbo.tp_tbo_batch_eligible(_batch(20000)))
        # 14286 * 7 / 10 rounds up to 10001 rows.
        with envs.SGLANG_TP_PREFILL_TBO_BIG_TOKENS.override(0):
            self.assertTrue(tbo.tp_tbo_batch_eligible(_batch(14285)))
            self.assertFalse(tbo.tp_tbo_batch_eligible(_batch(14286)))

    def test_unsupported_topology_is_not_split(self):
        tp2 = dict(tp_size=2, moe_tp_size=2)
        for topology in (
            dict(tp2, attn_tp_size=1, attn_dp_size=2),
            dict(tp2, attn_tp_size=1, attn_cp_size=2),
            dict(pp_size=2),
        ):
            with self.subTest(**topology):
                with get_parallel().override(**topology):
                    self.assertFalse(tbo.tp_prefill_tbo_enabled())
                    self.assertFalse(tbo.tp_tbo_batch_eligible(_batch(12000)))

    def test_missing_greenlet_raises(self):
        with patch.object(tbo, "greenlet", None):
            with self.assertRaisesRegex(ImportError, "greenlet"):
                tbo.tp_prefill_tbo_enabled()

    def test_would_split_skips_an_already_split_batch(self):
        self.assertTrue(tbo.tp_tbo_would_split(_batch(12000)))
        self.assertFalse(tbo.tp_tbo_would_split(_batch(12000, split=0)))
        self.assertFalse(tbo.tp_tbo_would_split(_batch(100)))


class TestTpTboSplitRatio(_TpTboCase):
    def test_ratio(self):
        self.assertEqual(tbo._split_ratio(BIG_TOKENS - 1), (1, 2))
        self.assertEqual(tbo._split_ratio(BIG_TOKENS), (7, 10))
        with envs.SGLANG_ENABLE_TP_PREFILL_TBO.override(False):
            self.assertEqual(tbo._split_ratio(BIG_TOKENS), (1, 2))

    def test_invalid_ratio_raises(self):
        for ratio in ("1", "0", "3/2"):
            with self.subTest(ratio=ratio):
                with envs.SGLANG_TP_PREFILL_TBO_BIG_RATIO.override(ratio):
                    with self.assertRaises(ValueError):
                        tbo._split_ratio(BIG_TOKENS)

    def test_one_sequence_is_cut_inside_at_the_ratio(self):
        mode = ForwardMode.EXTEND
        for n, first in ((12000, 6000), (17496, 12247)):
            with self.subTest(num_tokens=n):
                index = tbo.compute_split_seq_index(mode, n, [n], None)
                self.assertEqual(index, 0)
                self.assertEqual(
                    tbo.compute_split_token_index(index, mode, [n], None), first
                )

    def test_boundary_close_to_the_target_cut_is_kept(self):
        mode = ForwardMode.EXTEND
        seqs = [7000, 7000, 6000]  # 20000 tokens
        # 7/10: the boundary after seq 1 is the target cut.
        index = tbo.compute_split_seq_index(mode, sum(seqs), seqs, None)
        self.assertEqual(index, 2)
        self.assertEqual(tbo.compute_split_token_index(index, mode, seqs, None), 14000)
        # 1/2: no boundary is within the tolerance; seq 1 is cut at 10000.
        with envs.SGLANG_TP_PREFILL_TBO_BIG_TOKENS.override(10**9):
            index = tbo.compute_split_seq_index(mode, sum(seqs), seqs, None)
            self.assertEqual(index, 1)
            self.assertEqual(
                tbo.compute_split_token_index(index, mode, seqs, None), 10000
            )

    def test_split_without_the_env_is_unchanged(self):
        mode = ForwardMode.EXTEND
        with envs.SGLANG_ENABLE_TP_PREFILL_TBO.override(False):
            index = tbo.compute_split_seq_index(mode, 17496, [17496], None)
            self.assertEqual(
                tbo.compute_split_token_index(index, mode, [17496], None), 8748
            )


class TestTpTboHealthCheck(_TpTboCase):
    """_sdma_health_check: the all-gather of the per-rank verdicts disables
    the communicator on every rank when either rank reports a fault."""

    def setUp(self):
        super().setUp()
        self.tp_group.cpu_group = object()
        self.comm.check = False
        self.comm.health = None
        self.comm.poll_health = lambda: self.comm.health
        self.peer = None
        patcher = patch.object(tbo.dist, "all_gather_object", self._gather)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _gather(self, out, obj, group):
        self.assertIs(group, self.tp_group.cpu_group)
        out[0], out[1] = obj, self.peer

    def _pick(self, found):
        def pick(compute):
            if found:
                self.comm.comm_stream = "picked"
            return found

        self.comm.pick_comm_stream = pick

    def test_first_split_batch_picks_the_comm_stream(self):
        self._pick(True)
        self.peer = True
        with patch("torch.cuda.current_stream"):
            tbo._sdma_health_check()
        self.assertEqual(self.comm.comm_stream, "picked")
        self.assertFalse(self.comm.disabled)

    def test_a_rank_without_a_concurrent_stream_disables_both(self):
        for found, peer in ((True, False), (False, True)):
            with self.subTest(found=found, peer=peer):
                self.comm.disabled, self.comm.comm_stream = False, None
                self._pick(found)
                self.peer = peer
                with patch("torch.cuda.current_stream"):
                    tbo._sdma_health_check()
                self.assertTrue(self.comm.disabled)

    def test_a_failed_probe_still_takes_part_in_the_gather(self):
        def pick(compute):
            raise RuntimeError("probe failed")

        self.comm.pick_comm_stream = pick
        self.peer = True
        with patch("torch.cuda.current_stream"):
            tbo._sdma_health_check()
        self.assertTrue(self.comm.disabled)

    def test_later_split_batches_read_the_health_record(self):
        self.comm.comm_stream = "picked"
        for health, peer, check, disabled in (
            (None, None, False, False),  # nothing recorded yet: no gather
            ((0, 7, 48), (0, 9, 48), False, False),
            ((0, 7, 48), (0, 7, 48), True, False),
            ((0, 7, 48), (1, 7, 48), False, True),  # a wait timeout on the peer
            ((0, 7, 48), (0, 9, 48), True, True),  # outputs differ
        ):
            with self.subTest(health=health, peer=peer, check=check):
                self.comm.disabled, self.comm.check = False, check
                self.comm.health, self.peer = health, peer
                tbo._sdma_health_check()
                self.assertEqual(self.comm.disabled, disabled)


class TestPrepareTpTboBatch(_TpTboCase):
    def setUp(self):
        super().setUp()
        self.prepare = self._patch(tbo.TboForwardBatchPreparer, "prepare")
        self.health_check = self._patch(tbo, "_sdma_health_check")

    def _patch(self, target, name):
        patcher = patch.object(target, name)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_an_eligible_extend_batch_is_split(self):
        batch = _batch(12000, seqs=[2000, 10000])
        tbo.prepare_tp_tbo_batch(batch)
        self.health_check.assert_called_once_with()
        self.assertEqual(batch.tbo_split_seq_index, 1)
        self.prepare.assert_called_once_with(batch=batch)

    def test_other_batches_are_left_alone(self):
        for batch in (
            _batch(100),
            _batch(12000, mode=ForwardMode.MIXED),
            _batch(12000, split=0),
        ):
            with self.subTest(batch=batch):
                split = batch.tbo_split_seq_index
                tbo.prepare_tp_tbo_batch(batch)
                self.assertEqual(batch.tbo_split_seq_index, split)
        self.health_check.assert_not_called()
        self.prepare.assert_not_called()

    def test_a_communicator_disabled_by_the_check_does_not_split(self):
        self.health_check.side_effect = lambda: setattr(self.comm, "disabled", True)
        batch = _batch(12000)
        tbo.prepare_tp_tbo_batch(batch)
        self.assertIsNone(batch.tbo_split_seq_index)
        self.prepare.assert_not_called()


class TestGroupCoordinatorHook(CustomTestCase):
    def test_hook_takes_the_device_all_reduces(self):
        calls = []
        group = SimpleNamespace(
            world_size=2,
            overlap_all_reduce=lambda x, impl: calls.append(("hook", impl)) or x,
            _all_reduce_impl=lambda x: calls.append(("stock",)) or x,
        )
        GroupCoordinator.all_reduce(group, torch.empty(2, 4, device="meta"))
        self.assertEqual(calls, [("hook", group._all_reduce_impl)])
        calls.clear()
        GroupCoordinator.all_reduce(group, torch.empty(2, 4))  # CPU tensor
        self.assertEqual(calls, [("stock",)])
        calls.clear()
        group.overlap_all_reduce = None
        GroupCoordinator.all_reduce(group, torch.empty(2, 4, device="meta"))
        self.assertEqual(calls, [("stock",)])

    def test_fused_all_reduce_paths_step_aside(self):
        ca_comm = SimpleNamespace(
            disabled=False,
            fused_allreduce_rmsnorm=MagicMock(),
            custom_fused_ar_rms=MagicMock(),
            custom_fused_ar_rms_per_group_quant=MagicMock(),
        )
        group = SimpleNamespace(
            world_size=2, ca_comm=ca_comm, overlap_all_reduce=lambda x, impl: x
        )
        x = torch.empty(2, 128, dtype=torch.bfloat16)
        self.assertIsNone(
            GroupCoordinator.fused_allreduce_rmsnorm(group, x, x, x[0], 1e-6)
        )
        with (
            patch.object(parallel_state, "is_hip", return_value=True),
            patch.object(parallel_state, "is_gfx95_supported", return_value=True),
        ):
            self.assertIsNone(
                GroupCoordinator.fused_allreduce_rmsnorm_quant_per_group(
                    group, x, x, x[0], 1e-6
                )
            )
        for fn in vars(ca_comm).values():
            if isinstance(fn, MagicMock):
                fn.assert_not_called()


class _TpGroup:
    """The TP group of the runner tests: GroupCoordinator.all_reduce's routing
    (TestGroupCoordinatorHook) for the CPU tensors that stand in for device
    ones; the stock all-reduce doubles its input, as two equal ranks would."""

    world_size = 2
    overlap_all_reduce = None

    def __init__(self, log):
        self.log = log

    def _all_reduce_impl(self, x):
        self.log.append(("stock",))
        return x * 2

    def all_reduce(self, x):
        if self.overlap_all_reduce is not None:
            return self.overlap_all_reduce(x, self._all_reduce_impl)
        return self._all_reduce_impl(x)


class _Layer:
    """Adds one, then all-reduces through the TP group; logs the issue order
    and checks the forward context each call sees."""

    def __init__(self, layer_id, tp_group, log, capture=False):
        self.layer_id = layer_id
        self.tp_group = tp_group
        self.log = log
        self._is_layer_to_capture = capture

    def __call__(
        self, positions, hidden_states, forward_batch, captured_last_layer_outputs
    ):
        assert get_forward_context().tbo_parent_token_range == (
            forward_batch.tbo_parent_token_range
        )
        self.log.append(("compute", forward_batch.child, self.layer_id))
        if forward_batch.fail_at == self.layer_id:
            raise RuntimeError("layer failed")
        hidden_states = self.tp_group.all_reduce(self.reshape(hidden_states + 1))
        if captured_last_layer_outputs is not None:
            captured_last_layer_outputs.append(hidden_states)
        return hidden_states

    def reshape(self, x):
        return x


class _Sdma:
    """Stand-in copy-engine transport for 2-D inputs; doubles them."""

    def __init__(self, log):
        self.log = log
        self.comm_stream = MagicMock()

    def supports(self, x):
        return x.dim() == 2

    def all_reduce(self, x):
        self.log.append(("all_reduce", x.shape[0]))
        return x * 2


@unittest.skipIf(tbo.greenlet is None, "greenlet is not installed")
class TestTpTboRunner(CustomTestCase):
    def setUp(self):
        self.log = []
        self.tp_group = _TpGroup(self.log)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(get_context().override_server_args())
        stack.enter_context(
            get_parallel().override(
                tp_size=2, attn_tp_size=2, moe_tp_size=2, tp_group=self.tp_group
            )
        )
        stack.enter_context(patch("torch.cuda.Event", MagicMock))
        stack.enter_context(patch("torch.cuda.current_stream", MagicMock))
        stack.enter_context(
            patch("torch.cuda.stream", lambda s: contextlib.nullcontext())
        )
        self.ctx0 = ForwardContext(attn_backend=object())
        prev = set_forward_context(self.ctx0)
        self.addCleanup(set_forward_context, prev)

    def _parts(self, rows=(3, 2), fail_at=None):
        parts, start = [], 0
        for child, n in enumerate(rows):
            fb = SimpleNamespace(
                child=child,
                fail_at=fail_at if child == 1 else None,
                moe_num_token_non_padded=None,
                tbo_parent_token_range=(start, start + n),
                tbo_parent_dp_offset=None,
            )
            parts.append(
                dict(
                    positions=None,
                    hidden_states=torch.full((n, 4), float(child)),
                    forward_batch=fb,
                    tbo_subbatch_index=child,
                )
            )
            start += n
        return parts

    def _run(self, layers, aux=None, **kwargs):
        aux = [] if aux is None else aux
        return tbo._run_tp_tbo_layers(
            layers, self._parts(**kwargs), aux, _Sdma(self.log)
        )

    def _assert_restored(self):
        self.assertIsNone(self.tp_group.overlap_all_reduce)
        self.assertIs(get_forward_context(), self.ctx0)

    def test_children_alternate_at_every_all_reduce(self):
        outputs = self._run([_Layer(i, self.tp_group, self.log) for i in range(3)])
        expected = []
        for layer_id in range(3):
            for child, rows in ((0, 3), (1, 2)):
                expected += [("compute", child, layer_id), ("all_reduce", rows)]
        self.assertEqual(self.log, expected)
        # h -> 2 * (h + 1), three times: 8 h + 14.
        for child, out in enumerate(outputs):
            self.assertEqual(out["tbo_subbatch_index"], child)
            self.assertTrue(
                torch.equal(
                    out["hidden_states"],
                    torch.full_like(out["hidden_states"], 8.0 * child + 14),
                )
            )
        self._assert_restored()

    def test_unsupported_input_takes_the_stock_all_reduce(self):
        layer = _Layer(0, self.tp_group, self.log)
        layer.reshape = torch.flatten
        self._run([layer])
        self.assertEqual(
            self.log,
            [("compute", 0, 0), ("stock",), ("compute", 1, 0), ("stock",)],
        )
        self._assert_restored()

    def test_aux_captures_are_concatenated_per_layer(self):
        layers = [
            _Layer(i, self.tp_group, self.log, capture=i in (0, 2)) for i in range(3)
        ]
        aux = []
        self._run(layers, aux)
        self.assertEqual([a.shape for a in aux], [torch.Size([5, 4])] * 2)
        # Child 0 rows first: 2 (h + 1) after layer 0, 8 h + 14 after layer 2.
        self.assertEqual(aux[0][:, 0].tolist(), [2.0, 2.0, 2.0, 4.0, 4.0])
        self.assertEqual(aux[1][:, 0].tolist(), [14.0, 14.0, 14.0, 22.0, 22.0])

    def test_failure_clears_the_hook_and_the_context(self):
        layers = [_Layer(i, self.tp_group, self.log) for i in range(3)]
        with self.assertRaisesRegex(RuntimeError, "layer failed"):
            self._run(layers, fail_at=1)
        self._assert_restored()


if __name__ == "__main__":
    unittest.main()
