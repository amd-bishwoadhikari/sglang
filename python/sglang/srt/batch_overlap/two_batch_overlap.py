from __future__ import annotations

import copy
import dataclasses
import functools
import logging
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from sglang.srt.batch_overlap.operations import (
    _resolve_tbo_child_contexts,
    execute_operations,
    execute_overlapped_operations,
)
from sglang.srt.batch_overlap.operations_strategy import OperationsStrategy
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.layer_boundary import (
    Layout,
    tbo_split_moves,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.layers.layernorm_sp import layernorm_sp_enabled
from sglang.srt.layers.moe import (
    get_deepep_mode,
    get_moe_a2a_backend,
    get_tbo_token_distribution_threshold,
    is_tbo_enabled,
)
from sglang.srt.layers.moe.token_dispatcher import (
    DeepEPDispatcher,
    MooncakeEPDispatcher,
    MoriEPDispatcher,
    NixlEPDispatcher,
    PplxDispatcher,
)
from sglang.srt.layers.moe.token_dispatcher.base import BaseDispatcher
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, compute_position
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_forward_context,
    set_forward_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    attention_backends,
    get_device,
    get_parallel,
)
from sglang.srt.speculative.spec_info import SpecInput
from sglang.srt.utils import BumpAllocator, empty_context, is_hip

try:
    from greenlet import greenlet
except ImportError:  # optional: only the TP-only prefill overlap below uses it
    greenlet = None

if TYPE_CHECKING:
    from sglang.srt.batch_overlap.single_batch_overlap import CombineOverlapArgs
    from sglang.srt.layers.moe.token_dispatcher import DispatchOutput
    from sglang.srt.speculative.eagle_info import EagleVerifyInput

_is_hip = is_hip()

_tbo_debug = envs.SGLANG_TBO_DEBUG.get()

logger = logging.getLogger(__name__)


# -------------------------------- Compute Basic Info ---------------------------------------


def get_token_num_per_seq(
    forward_mode: ForwardMode,
    spec_info: Optional[SpecInput] = None,
):
    if forward_mode.is_target_verify():
        return spec_info.draft_token_num
    elif forward_mode.is_decode():
        return 1
    elif forward_mode.is_idle():
        return 0
    else:
        # For extend, we should not use `token_num_per_seq`.
        return None


# TODO: may smartly disable TBO when batch size is too small b/c it will slow down
def compute_split_seq_index(
    forward_mode: ForwardMode,
    num_tokens: int,
    extend_lens: Optional[Sequence[int]],
    token_num_per_seq: Optional[int],
) -> Optional[int]:
    if forward_mode == ForwardMode.EXTEND or forward_mode == ForwardMode.MIXED:
        assert extend_lens is not None
        return _split_extend_seqs(extend_lens)
    elif forward_mode.is_target_verify() or forward_mode.is_decode():
        assert token_num_per_seq is not None
        return (num_tokens // token_num_per_seq) // 2
    elif forward_mode.is_idle() or forward_mode.is_prebuilt():
        assert num_tokens == 0
        return 0
    else:
        raise NotImplementedError()


def _split_ratio(total_tokens: int) -> Tuple[int, int]:
    """(num, den): the first child takes num/den of the tokens. 1/2, except
    for a big batch of the TP-only prefill overlap (SGLANG_TP_PREFILL_TBO_BIG_*)."""
    if (
        tp_prefill_tbo_enabled()
        and total_tokens >= envs.SGLANG_TP_PREFILL_TBO_BIG_TOKENS.get()
    ):
        ratio = Fraction(envs.SGLANG_TP_PREFILL_TBO_BIG_RATIO.get())
        if not 0 < ratio < 1:
            raise ValueError(
                f"SGLANG_TP_PREFILL_TBO_BIG_RATIO {ratio} is not in (0, 1)"
            )
        return ratio.numerator, ratio.denominator
    return 1, 2


def _split_tokens(total_tokens: int) -> int:
    num, den = _split_ratio(total_tokens)
    return total_tokens * num // den


def _is_two_chunk_split_enabled(extend_lens: Sequence[int]) -> bool:
    if extend_lens is None:
        return False

    vanilla_split_seq_index = _split_array_by_balanced_sum(extend_lens)
    left_sum = sum(extend_lens[:vanilla_split_seq_index])
    overall_sum = sum(extend_lens)
    threshold = get_tbo_token_distribution_threshold()
    assert threshold <= 0.5, f"{threshold=}"
    num, den = _split_ratio(overall_sum)
    if den == 2:
        want_two_chunk = left_sum < overall_sum * threshold or left_sum > (
            overall_sum * (1 - threshold)
        )
    else:
        # The same tolerance around the target cut instead of the half.
        target = overall_sum * num / den
        want_two_chunk = abs(left_sum - target) > (0.5 - threshold) * overall_sum
    if not want_two_chunk:
        return False

    # Two-chunk splits a single seq across both micro-batches by cutting at
    # overall_sum // 2. child_a then spans seqs [0 : split_seq_index + 1]
    # (batch_size = split_seq_index + 1) but only receives overall_sum // 2
    # query tokens. For a degenerate batch (a single seq, or a near-empty
    # DP-sync batch) this cut is 0 or tiny, leaving child_a with more seqs
    # than query tokens (e.g. (bs=1, tok=0)). That violates the DSV4 compress
    # planner invariant `batch_size <= num_q_tokens` and crashes the kernel.
    # Fall back to a seq-boundary split, whose child_a is seq-aligned (each
    # seq contributes >= 1 token) and cannot become empty-with-count.
    split_seq_index = _split_array_by_cum_less_than_half(extend_lens)
    child_a_batch_size = split_seq_index + 1
    child_a_num_q_tokens = _split_tokens(overall_sum)
    if child_a_batch_size > child_a_num_q_tokens:
        return False

    return True


def _split_extend_seqs(arr: Sequence[int]) -> int:
    if _is_two_chunk_split_enabled(arr):
        return _split_array_by_cum_less_than_half(arr)

    return _split_array_by_balanced_sum(arr)


def _split_array_by_cum_less_than_half(arr: Sequence[int]) -> int:
    left_sum = 0
    overall_sum = sum(arr)
    half_sum = _split_tokens(overall_sum)
    chosen_index = 0

    for i in range(len(arr)):
        left_sum += arr[i]
        if left_sum > half_sum:
            chosen_index = i
            break

    return chosen_index


def _split_array_by_balanced_sum(arr: Sequence[int]) -> int:
    overall_sum = sum(arr)
    left_sum = 0
    min_diff = float("inf")
    best_index = 0
    num, den = _split_ratio(overall_sum)

    for i in range(1, len(arr)):
        left_sum += arr[i - 1]
        # den * |left - target cut|; |left - right| at 1/2
        diff = abs(left_sum * den - overall_sum * num)
        if diff <= min_diff:
            min_diff = diff
            best_index = i
        else:
            break

    return best_index


def _update_device_and_sum_field_from_cpu_field(
    batch: ForwardBatch, cpu_field: str, device_field: str, sum_field: str = None
):
    cpu_value = getattr(batch, cpu_field, None)
    old_device_value = getattr(batch, device_field, None)
    if (
        cpu_value is None
        or old_device_value is None
        or not (isinstance(cpu_value, torch.Tensor) or isinstance(cpu_value, list))
    ):
        return

    new_device_value = (
        cpu_value
        if isinstance(cpu_value, torch.Tensor)
        else torch.tensor(cpu_value, dtype=old_device_value.dtype)
    ).to(device=get_device().device, non_blocking=True)
    setattr(batch, device_field, new_device_value)

    if sum_field is not None:
        sum_value = (
            cpu_value.sum().item()
            if isinstance(cpu_value, torch.Tensor)
            else sum(cpu_value)
        )
        setattr(batch, sum_field, sum_value)


def _compute_mask_offset(seq_index: int, spec_info: Optional[EagleVerifyInput]) -> int:
    if seq_index == 0:
        return 0

    offset = 0
    max_seq_len = min(seq_index, spec_info.seq_lens_cpu.shape[0])
    for i in range(max_seq_len):
        offset += (
            spec_info.seq_lens_cpu[i] + spec_info.draft_token_num
        ) * spec_info.draft_token_num
    return offset


def split_spec_info(
    spec_info: Optional[EagleVerifyInput],
    start_seq_index: int,
    end_seq_index: int,
    start_token_index: int,
    end_token_index: int,
):
    if spec_info is None:
        return None
    if spec_info.draft_token is not None:
        draft_token = spec_info.draft_token[start_token_index:end_token_index]
    else:
        draft_token = None
    if spec_info.custom_mask is not None and spec_info.draft_token is not None:
        custom_mask_start = _compute_mask_offset(start_seq_index, spec_info)
        if end_seq_index == spec_info.seq_lens_cpu.shape[0]:
            custom_mask_end = spec_info.custom_mask.shape[0]
        else:
            custom_mask_end = _compute_mask_offset(end_seq_index, spec_info)

        if custom_mask_end > custom_mask_start:
            custom_mask = spec_info.custom_mask[custom_mask_start:custom_mask_end]
        else:
            custom_mask = spec_info.custom_mask
    else:
        custom_mask = spec_info.custom_mask
    if spec_info.positions is not None:
        positions = spec_info.positions[start_token_index:end_token_index]
    else:
        positions = None
    if spec_info.retrieve_index is not None:
        retrieve_index = spec_info.retrieve_index[start_seq_index:end_seq_index]
    else:
        retrieve_index = None
    if spec_info.retrieve_next_token is not None:
        retrieve_next_token = spec_info.retrieve_next_token[
            start_seq_index:end_seq_index
        ]
    else:
        retrieve_next_token = None
    if spec_info.retrieve_next_sibling is not None:
        retrieve_next_sibling = spec_info.retrieve_next_sibling[
            start_seq_index:end_seq_index
        ]
    else:
        retrieve_next_sibling = None
    if spec_info.retrieve_cum_len is not None:
        retrieve_cum_len = spec_info.retrieve_cum_len[start_seq_index:end_seq_index]
    else:
        retrieve_cum_len = None

    if spec_info.seq_lens_cpu is not None:
        seq_lens_cpu = spec_info.seq_lens_cpu[start_seq_index:end_seq_index]
    else:
        seq_lens_cpu = None
    if seq_lens_cpu is not None:
        seq_lens_sum = seq_lens_cpu.sum()
    else:
        seq_lens_sum = None
    output_spec_info = replace(
        spec_info,
        custom_mask=custom_mask,
        draft_token=draft_token,
        positions=positions,
        retrieve_index=retrieve_index,
        retrieve_next_token=retrieve_next_token,
        retrieve_next_sibling=retrieve_next_sibling,
        retrieve_cum_len=retrieve_cum_len,
        seq_lens_cpu=seq_lens_cpu,
        seq_lens_sum=seq_lens_sum,
    )
    return output_spec_info


def compute_split_token_index(
    split_seq_index: int,
    forward_mode: ForwardMode,
    extend_seq_lens: Optional[Sequence[int]],
    token_num_per_seq: Optional[int],
) -> int:
    if forward_mode == ForwardMode.EXTEND or forward_mode == ForwardMode.MIXED:
        assert extend_seq_lens is not None
        if _is_two_chunk_split_enabled(extend_seq_lens):
            return _split_tokens(sum(extend_seq_lens))
        return sum(extend_seq_lens[:split_seq_index])
    elif forward_mode.is_target_verify() or forward_mode.is_decode():
        assert token_num_per_seq is not None
        return split_seq_index * token_num_per_seq
    elif forward_mode.is_idle():
        assert split_seq_index == 0
        return 0
    else:
        raise NotImplementedError


def compute_split_indices_for_cuda_graph_replay(
    forward_mode: ForwardMode,
    cuda_graph_num_tokens: int,
    spec_info: Optional[SpecInput],
):
    forward_mode_for_tbo_split = (
        forward_mode if forward_mode != ForwardMode.IDLE else ForwardMode.DECODE
    )
    token_num_per_seq = get_token_num_per_seq(
        forward_mode=forward_mode, spec_info=spec_info
    )
    tbo_split_seq_index = compute_split_seq_index(
        forward_mode=forward_mode_for_tbo_split,
        num_tokens=cuda_graph_num_tokens,
        extend_lens=None,
        token_num_per_seq=token_num_per_seq,
    )
    tbo_split_token_index = compute_split_token_index(
        split_seq_index=tbo_split_seq_index,
        forward_mode=forward_mode_for_tbo_split,
        extend_seq_lens=None,
        token_num_per_seq=token_num_per_seq,
    )
    return tbo_split_seq_index, tbo_split_token_index


# -------------------------------- Preparation ---------------------------------------


class TboCudaGraphRunnerPlugin:
    def __init__(self):
        self._tbo_children_num_token_non_padded = torch.zeros(
            (2,), dtype=torch.int32, device=get_device().device
        )

    def capture_one_batch_size(self, batch: ForwardBatch, num_tokens: int):
        if not is_tbo_enabled():
            return
        token_num_per_seq = get_token_num_per_seq(
            forward_mode=batch.forward_mode, spec_info=batch.spec_info
        )

        batch.tbo_split_seq_index = compute_split_seq_index(
            forward_mode=batch.forward_mode,
            num_tokens=num_tokens,
            extend_lens=None,
            token_num_per_seq=token_num_per_seq,
        )
        # For simplicity, when two_batch_overlap is enabled, we only capture CUDA Graph for tbo=true
        assert batch.tbo_split_seq_index is not None, f"{num_tokens=}"

        self._tbo_children_num_token_non_padded[...] = (
            TboForwardBatchPreparer.compute_tbo_children_num_token_non_padded(batch)
        )

        TboForwardBatchPreparer.prepare_raw(
            batch,
            tbo_children_num_token_non_padded=self._tbo_children_num_token_non_padded,
        )

    def replay_prepare(
        self,
        forward_mode: ForwardMode,
        bs: int,
        num_token_non_padded: int,
        spec_info: Optional[SpecInput],
    ):
        token_num_per_seq = get_token_num_per_seq(
            forward_mode=forward_mode, spec_info=spec_info
        )
        tbo_split_seq_index, tbo_split_token_index = (
            compute_split_indices_for_cuda_graph_replay(
                forward_mode=forward_mode,
                cuda_graph_num_tokens=bs * token_num_per_seq,
                spec_info=spec_info,
            )
        )

        self._tbo_children_num_token_non_padded[...] = (
            TboForwardBatchPreparer.compute_tbo_children_num_token_non_padded_raw(
                tbo_split_token_index=tbo_split_token_index,
                num_token_non_padded=num_token_non_padded,
            )
        )


class TboDPAttentionPreparer:
    def prepare_all_gather(
        self,
        local_batch: ScheduleBatch,
    ):

        deepep_mode = get_deepep_mode()
        enable_a2a_moe = not get_moe_a2a_backend().is_none()
        enable_two_batch_overlap = is_tbo_enabled()

        self.enable_two_batch_overlap = enable_two_batch_overlap

        # Short-circuit when TBO is off: prepare_mlp_sync_batch_raw invokes
        # this preparer unconditionally for the forward_mode all-gather, but
        # compute_split_seq_index is TBO-only and undefined for some modes
        # (e.g. MIXED from enable_mixed_chunk).
        if not enable_two_batch_overlap:
            self.local_tbo_split_seq_index = None
            return False, self._compute_local_forward_mode(local_batch)

        if local_batch is not None:
            token_num_per_seq = get_token_num_per_seq(
                forward_mode=local_batch.forward_mode, spec_info=local_batch.spec_info
            )

            if (
                local_batch.forward_mode.is_target_verify()
                or local_batch.forward_mode.is_decode()
            ):
                num_tokens = local_batch.batch_size() * token_num_per_seq
            elif local_batch.forward_mode.is_prebuilt():
                num_tokens = 0
            else:
                num_tokens = local_batch.extend_num_tokens
            self.local_tbo_split_seq_index = compute_split_seq_index(
                forward_mode=local_batch.forward_mode,
                num_tokens=num_tokens,
                extend_lens=local_batch.extend_lens,
                token_num_per_seq=token_num_per_seq,
            )
            resolved_deepep_mode = deepep_mode.resolve(local_batch.is_extend_in_batch)
            local_can_run_tbo = (self.local_tbo_split_seq_index is not None) and not (
                (
                    local_batch.forward_mode.is_extend()
                    and not local_batch.forward_mode.is_target_verify()
                )
                and enable_a2a_moe
                and (resolved_deepep_mode.is_low_latency())
            )
        else:
            self.local_tbo_split_seq_index = 0
            local_can_run_tbo = True

        local_forward_mode = self._compute_local_forward_mode(local_batch)

        return local_can_run_tbo, local_forward_mode

    def compute_output(self, partial_global_info_cpu):
        local_can_run_tbo_aggregated = min(partial_global_info_cpu[:, 0].tolist())
        forward_modes = partial_global_info_cpu[:, 1].tolist()

        global_forward_mode, forward_mode_agree = self._compute_global_forward_mode(
            forward_modes
        )

        can_run_tbo = (
            self.enable_two_batch_overlap
            and local_can_run_tbo_aggregated
            and forward_mode_agree
        )

        tbo_split_seq_index = self.local_tbo_split_seq_index if can_run_tbo else None
        global_forward_mode = global_forward_mode if can_run_tbo else None
        return tbo_split_seq_index, global_forward_mode

    @staticmethod
    def _compute_local_forward_mode(local_batch):
        return (
            local_batch.forward_mode if local_batch is not None else ForwardMode.IDLE
        ).value

    @staticmethod
    def _compute_global_forward_mode(forward_modes):
        forward_modes_excluding_idle_and_prebuilt = [
            x
            for x in forward_modes
            if x != ForwardMode.IDLE.value and x != ForwardMode.PREBUILT.value
        ]

        if not forward_modes_excluding_idle_and_prebuilt:
            return ForwardMode.IDLE, False

        forward_mode_agree = TboDPAttentionPreparer._is_all_same(
            forward_modes_excluding_idle_and_prebuilt
        )

        global_forward_mode = (
            ForwardMode(forward_modes_excluding_idle_and_prebuilt[0])
            if forward_mode_agree
            else None
        )
        return global_forward_mode, forward_mode_agree

    @staticmethod
    def _is_all_same(x):
        return all(value == x[0] for value in x)


class TboForwardBatchPreparer:
    @classmethod
    def prepare(cls, batch: ForwardBatch, is_draft_worker: bool = False):
        if batch.tbo_split_seq_index is None or is_draft_worker:
            return

        tbo_children_num_token_non_padded = (
            cls.compute_tbo_children_num_token_non_padded(batch)
        )
        cls.prepare_raw(
            batch,
            tbo_children_num_token_non_padded=tbo_children_num_token_non_padded,
            # Eager split: the children can carry a CPU count too, so the
            # attention 0-token skip (which reads global_num_token_non_padded_cpu)
            # survives the split. The cuda-graph plugin path below leaves this
            # None because its device buffer is refreshed per replay.
            tbo_children_num_token_non_padded_cpu=cls._split_num_token_non_padded(
                tbo_split_token_index=cls._compute_split_token_index(batch),
                num_token_non_padded=cls._get_num_token_non_padded_cpu(batch),
            ),
        )

    @classmethod
    def prepare_raw(
        cls,
        batch: ForwardBatch,
        tbo_children_num_token_non_padded: torch.Tensor,
        tbo_children_num_token_non_padded_cpu: Optional[tuple[int, int]] = None,
    ):
        from sglang.srt.layers.attention.tbo_backend import TboAttnBackend

        tbo_split_token_index = cls._compute_split_token_index(batch)

        is_enable_two_chunk = (
            batch.forward_mode == ForwardMode.EXTEND
            and _is_two_chunk_split_enabled(batch.extend_seq_lens_cpu)
        )

        if _tbo_debug:
            logger.info(
                f"TboForwardBatchPreparer.prepare "
                f"is_enable_two_chunk={is_enable_two_chunk} "
                f"tbo_split_seq_index={batch.tbo_split_seq_index} "
                f"tbo_split_token_index={tbo_split_token_index} "
                f"extend_seq_lens={batch.extend_seq_lens_cpu} "
                f"bs={batch.batch_size} "
                f"forward_mode={batch.forward_mode}"
            )

        # Sanity check: the global attn_backend should be a TboAttnBackend
        # whose children handle the two halves.
        attn_backend = get_attn_backend()
        assert isinstance(attn_backend, TboAttnBackend)

        [out_num_token_non_padded_a, out_num_token_non_padded_b] = (
            tbo_children_num_token_non_padded
        )
        out_num_token_non_padded_cpu_a, out_num_token_non_padded_cpu_b = (
            tbo_children_num_token_non_padded_cpu or (None, None)
        )

        child_a = cls.filter_batch(
            batch,
            start_token_index=0,
            end_token_index=tbo_split_token_index,
            start_seq_index=0,
            end_seq_index=(
                batch.tbo_split_seq_index + 1
                if is_enable_two_chunk
                else batch.tbo_split_seq_index
            ),
            out_num_token_non_padded=out_num_token_non_padded_a,
            out_num_token_non_padded_cpu=out_num_token_non_padded_cpu_a,
        )
        child_b = cls.filter_batch(
            batch,
            start_token_index=tbo_split_token_index,
            end_token_index=batch.input_ids.shape[0],
            start_seq_index=batch.tbo_split_seq_index,
            end_seq_index=batch.batch_size,
            out_num_token_non_padded=out_num_token_non_padded_b,
            out_num_token_non_padded_cpu=out_num_token_non_padded_cpu_b,
        )

        if is_enable_two_chunk:
            cls.derive_fields_related_to_seq_len_for_two_chunk(
                batch,
                child_a=child_a,
                child_b=child_b,
                tbo_split_seq_index=batch.tbo_split_seq_index,
            )

        assert batch.tbo_children is None
        batch.tbo_children = [child_a, child_b]

    @classmethod
    def derive_fields_related_to_seq_len_for_two_chunk(
        cls,
        batch: ForwardBatch,
        *,
        child_a: ForwardBatch,
        child_b: ForwardBatch,
        tbo_split_seq_index: int,
    ):
        extend_seq_lens_cpu = batch.extend_seq_lens_cpu
        overall_seq_lens_sum = sum(extend_seq_lens_cpu)
        half_seq_lens_sum = _split_tokens(overall_seq_lens_sum)
        left_last_seq_token_num = half_seq_lens_sum - sum(
            extend_seq_lens_cpu[:tbo_split_seq_index]
        )
        right_first_seq_token_num = (
            extend_seq_lens_cpu[tbo_split_seq_index] - left_last_seq_token_num
        )

        # making deepcopy to be extra safe
        child_a.extend_seq_lens_cpu = copy.deepcopy(child_a.extend_seq_lens_cpu)
        child_a.extend_seq_lens_cpu[-1] = left_last_seq_token_num
        child_b.extend_seq_lens_cpu = copy.deepcopy(child_b.extend_seq_lens_cpu)
        child_b.extend_seq_lens_cpu[0] = right_first_seq_token_num
        for child in [child_a, child_b]:
            _update_device_and_sum_field_from_cpu_field(
                batch=child,
                cpu_field="extend_seq_lens_cpu",
                device_field="extend_seq_lens",
                sum_field="extend_num_tokens",
            )

        assert child_a.extend_num_tokens == half_seq_lens_sum, (
            f"{child_a.extend_num_tokens=}, {half_seq_lens_sum=}"
        )

        child_a.seq_lens_cpu = copy.deepcopy(child_a.seq_lens_cpu)
        child_a.seq_lens_cpu[-1] = (
            child_a.extend_seq_lens_cpu[-1] + child_a.extend_prefix_lens_cpu[-1]
        )
        _update_device_and_sum_field_from_cpu_field(
            batch=child_a,
            cpu_field="seq_lens_cpu",
            device_field="seq_lens",
            sum_field="seq_lens_sum",
        )

        child_b.extend_prefix_lens_cpu = copy.deepcopy(child_b.extend_prefix_lens_cpu)
        child_b.extend_prefix_lens_cpu[0] += left_last_seq_token_num
        _update_device_and_sum_field_from_cpu_field(
            batch=child_b,
            cpu_field="extend_prefix_lens_cpu",
            device_field="extend_prefix_lens",
            sum_field=None,
        )
        # The prefill half: this computes extend positions.
        prefill_backend, _ = attention_backends()
        _, child_b.extend_start_loc = compute_position(
            prefill_backend,
            child_b.extend_prefix_lens,
            child_b.extend_seq_lens,
            child_b.extend_num_tokens,
        )

    @classmethod
    def filter_batch(
        cls,
        batch: ForwardBatch,
        *,
        start_token_index: int,
        end_token_index: int,
        start_seq_index: int,
        end_seq_index: int,
        out_num_token_non_padded: torch.Tensor,
        out_num_token_non_padded_cpu: Optional[int] = None,
    ):
        assert end_token_index >= start_token_index, (
            f"{end_token_index=}, {start_token_index=}, batch={batch}"
        )
        assert batch.logical_forward_mode == batch.forward_mode, (
            "Two-batch overlap does not support hybrid-SSM decode batches "
            "relabeled as extend for DP padding."
        )
        num_tokens = batch.input_ids.shape[0]
        num_seqs = batch.batch_size

        output_dict = dict()

        for key in [
            "input_ids",
            "positions",
            "out_cache_loc",
        ]:
            old_value = getattr(batch, key)
            assert old_value.shape[0] == num_tokens, (
                f"{key=} {old_value=} {num_tokens=} {batch=}"
            )
            output_dict[key] = old_value[start_token_index:end_token_index]

        if batch.out_cache_loc_virtual is not None:
            output_dict["out_cache_loc_virtual"] = batch.out_cache_loc_virtual[
                start_token_index:end_token_index
            ]
        output_dict["out_cache_loc_is_physical"] = batch.out_cache_loc_is_physical
        # Unified memory refuses two-batch overlap, so the plan's reads stay in
        # `req_to_token`, which each child indexes at its own rows; each child
        # writes its own tokens of the plan's window.
        output_dict["iteration_ids"] = batch.iteration_ids
        if batch.iteration_ids is not None:
            output_dict["iteration_cols"] = batch.iteration_ids.cols_slice(
                batch.iteration_cols, slice(start_token_index, end_token_index)
            )

        # A TP-only prefill child is not sequence-sharded: no attention-TP padding.
        attention_tp_size = (
            1 if tp_prefill_tbo_enabled() else get_parallel().attn_tp_size
        )
        _tbo_padded_len = (
            (end_token_index - start_token_index - 1) // attention_tp_size + 1
        ) * attention_tp_size
        output_dict["tbo_padded_len"] = _tbo_padded_len

        for key in [
            "req_pool_indices",
            "req_pool_indices_cpu",
            "seq_lens",
            "seq_lens_cpu",
            "extend_seq_lens",
            "extend_prefix_lens",
            "extend_start_loc",
            "extend_prefix_lens_cpu",
            "extend_seq_lens_cpu",
            "extend_logprob_start_lens_cpu",
            "extend_is_final_cpu",
            "lora_ids",
            "rids",
        ]:
            old_value = getattr(batch, key)
            if old_value is None:
                continue
            elif batch.forward_mode.is_target_verify() and (
                key == "extend_seq_lens"
                or key == "extend_prefix_lens"
                or key == "extend_start_loc"
                or key == "extend_prefix_lens_cpu"
                or key == "extend_seq_lens_cpu"
                or key == "extend_logprob_start_lens_cpu"
            ):
                output_dict[key] = None
                continue
            elif key == "rids" and len(old_value) != num_seqs:
                output_dict[key] = old_value[
                    start_seq_index : min(end_seq_index, len(old_value))
                ]
                continue
            assert len(old_value) == num_seqs, (
                f"{key=} {old_value=} {num_seqs=} {batch=}"
            )
            output_dict[key] = old_value[start_seq_index:end_seq_index]

        spec_info = getattr(batch, "spec_info")
        output_spec_info = split_spec_info(
            spec_info=spec_info,
            start_token_index=start_token_index,
            end_token_index=end_token_index,
            start_seq_index=start_seq_index,
            end_seq_index=end_seq_index,
        )
        output_dict["spec_info"] = output_spec_info
        for key in [
            "forward_mode",
            "is_extend_in_batch",
            "dp_spec_prefill_coordination_applied",
            "return_logprob",
            "can_run_decode_cuda_graph",
            "can_run_dp_draft_cuda_graph",
            "can_run_dp_prefill_cuda_graph",
            "dp_prefill_cuda_graph_max_prefix_len",
            "dp_padding_mode",
            "global_forward_mode",
            "is_prefill_only",
            "contains_last_prefill_chunk",
            "spec_algorithm",
            "capture_hidden_mode",
            "defer_logits_to_eager",  # forward-level flag, inherited by both child batches
            "full_prefill_cuda_graph_capture",  # forward-level flag, inherited by both child batches
            "input_ids_from_graph",
            "orig_seq_lens",  # only used by qwen-1m, thus not care
            "return_pooled_hidden_states",
            "reuse_dsa_topk_indices",  # forward-level flag, inherited by both child batches
            "verify_route",  # forward-level, inherited by both child batches
        ]:
            output_dict[key] = getattr(batch, key)

        mrope_positions = getattr(batch, "mrope_positions")
        if mrope_positions is not None:
            output_dict["mrope_positions"] = mrope_positions[
                :, start_token_index:end_token_index
            ]
        else:
            output_dict["mrope_positions"] = None

        if not batch.forward_mode.is_target_verify():
            assert (
                _compute_extend_num_tokens(batch.input_ids, batch.forward_mode)
                == batch.extend_num_tokens
            ), f"{batch=}"
        extend_num_tokens = _compute_extend_num_tokens(
            output_dict["input_ids"], output_dict["forward_mode"]
        )

        # TODO improve, e.g. unify w/ `init_raw`
        if (
            get_parallel().moe_dense_tp_size == 1
            and batch.global_dp_buffer_len is not None
        ):
            sum_len = end_token_index - start_token_index
            global_dp_buffer_len = sum_len
        else:
            global_dp_buffer_len = None

        output_dict.update(
            dict(
                batch_size=end_seq_index - start_seq_index,
                seq_lens_sum=(
                    output_dict["seq_lens_cpu"].sum()
                    if "seq_lens_cpu" in output_dict
                    else None
                ),
                extend_num_tokens=extend_num_tokens,
                num_token_non_padded=out_num_token_non_padded,
                # TODO: handle it when we need TBO + DeepSeek V3.2
                global_num_token_non_padded=None,
                global_num_token_non_padded_cpu=out_num_token_non_padded_cpu,
                # The child runs the same forward, so it keeps the parent's
                # sharding verdict; its counts above are already per-child.
                attn_tp_sequence_sharded=batch.attn_tp_sequence_sharded,
                encoder_swa_replay=batch.encoder_swa_replay,
                tbo_split_seq_index=None,
                tbo_parent_token_range=(start_token_index, end_token_index),
                tbo_children=None,
                original_global_num_tokens_cpu=None,
                _original_batch_size=None,
                _original_forward_mode=None,
                _original_num_tokens=None,
                global_num_tokens_gpu=None,
                global_num_tokens_cpu=None,
                # Children publish no per-rank list of their own; the parent
                # published the gather sizes before it was split.
                global_num_tokens_padded_cpu=None,
                global_late_layer_num_tokens_cpu=None,
                global_late_layer_tail_graph_compatible=False,
                global_dp_buffer_len=global_dp_buffer_len,
                global_num_tokens_for_logprob_gpu=None,
                global_num_tokens_for_logprob_cpu=None,
                sampling_info=None,
                # For logits and logprobs post processing, thus we do not care
                temperature=None,
                top_p=None,
                mm_inputs=None,
                top_logprobs_nums=None,
                input_candidate_selectors=None,
                token_ids_logprobs=None,
                extend_input_logprob_token_ids_gpu=None,
                next_token_logits_buffer=None,
                # The aux packer runs in the parent model forward, not per child.
                aux_hidden_states_buffer=None,
                # A one-request batch's bound; a split batch has none to give.
                attention_kv_len_lower_bound=None,
                return_hidden_states_before_norm=False,
                # TBO children start unplanned — planned by the TBO-aware init
                # flow; a stale parent "ready" would wrongly skip that.
                forward_metadata_ready=False,
                forward_metadata_planned_bs=None,
                forward_metadata_planned_num_tokens=None,
                forward_metadata_replan_equivalent=False,
            )
        )

        errors = []
        for field in dataclasses.fields(ForwardBatch):
            if getattr(batch, field.name) is not None and field.name not in output_dict:
                errors.append(
                    f"Field {field.name} has value, but is not yet supported (value={getattr(batch, field.name)} batch={batch})"
                )
        if len(errors) > 0:
            raise Exception(f"{len(errors)} errors happen:\n" + "\n\n".join(errors))

        return ForwardBatch(**output_dict)

    @classmethod
    def compute_tbo_children_num_token_non_padded(cls, batch: ForwardBatch):
        return cls.compute_tbo_children_num_token_non_padded_raw(
            tbo_split_token_index=cls._compute_split_token_index(batch),
            # Prefer the parent CPU count: len(input_ids) is the padded
            # (MAX_LEN) count and would undo the idle-rank dummy-token mask.
            # The resolver falls back to physical rows only for capture
            # batches that intentionally leave the CPU mirror unset.
            num_token_non_padded=cls._get_num_token_non_padded_cpu(batch),
        )

    @staticmethod
    def _get_num_token_non_padded_cpu(batch: ForwardBatch) -> int:
        num_token_non_padded = (
            batch.global_num_token_non_padded_cpu
            if batch.global_num_token_non_padded_cpu is not None
            else len(batch.input_ids)
        )
        return num_token_non_padded

    @classmethod
    def compute_tbo_children_num_token_non_padded_raw(
        cls, tbo_split_token_index: int, num_token_non_padded: int
    ):
        value_a, value_b = cls._split_num_token_non_padded(
            tbo_split_token_index=tbo_split_token_index,
            num_token_non_padded=num_token_non_padded,
        )
        return torch.tensor([value_a, value_b], dtype=torch.int32).to(
            device=get_device().device, non_blocking=True
        )

    @staticmethod
    def _split_num_token_non_padded(
        *, tbo_split_token_index: int, num_token_non_padded: int
    ) -> tuple[int, int]:
        # TODO we may make padding on both sub-batches to make it slightly more balanced
        value_a = min(tbo_split_token_index, num_token_non_padded)
        value_b = max(0, num_token_non_padded - tbo_split_token_index)
        return value_a, value_b

    @classmethod
    def _compute_split_token_index(cls, batch: ForwardBatch):
        token_num_per_seq = get_token_num_per_seq(
            forward_mode=batch.forward_mode, spec_info=batch.spec_info
        )
        return compute_split_token_index(
            split_seq_index=batch.tbo_split_seq_index,
            forward_mode=batch.forward_mode,
            extend_seq_lens=batch.extend_seq_lens_cpu,
            token_num_per_seq=token_num_per_seq,
        )


def _compute_extend_num_tokens(input_ids, forward_mode: ForwardMode):
    if (
        forward_mode.is_decode()
        or forward_mode.is_idle()
        or forward_mode.is_target_verify()
    ):
        return None
    elif forward_mode.is_extend():
        return input_ids.shape[0]
    raise NotImplementedError


# -------------------------------- Execution ---------------------------------------


def model_forward_stages(
    layers,
    enable_tbo: bool,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    hidden_states: torch.Tensor,
    zero_allocator: Optional[BumpAllocator] = None,
):
    """Run stage operations with an independent residual stream per microbatch."""
    strategy = OperationsStrategy.init_new_tbo(
        layers, forward_batch.global_forward_mode
    )
    inputs = dict(
        positions=positions,
        hidden_states=hidden_states,
        forward_batch=forward_batch,
        zero_allocator=zero_allocator,
    )
    if not enable_tbo:
        return execute_operations(inputs, strategy.operations)["hidden_states"]

    stream = residual_batch.stream_of(forward_batch)
    pending = stream.pending
    hidden_states, residual = stream.export(hidden_states)
    inputs["hidden_states"] = hidden_states
    parts = _model_forward_tbo_split_inputs(
        **inputs,
        residual=residual,
        layer_input_rows=layers[0].attn_boundary.incoming_residual_rows,
    )
    for part in parts:
        part["hidden_states"], child_stream = ResidualStream.from_handoff(
            part["hidden_states"],
            part.pop("residual"),
            pending.update if pending is not None else None,
        )
        part["forward_batch"].residual_stream = child_stream

    original_len = hidden_states.shape[0]
    forward_batch.residual_stream = None
    del inputs, pending, stream, hidden_states, residual

    context = (
        empty_context()
        if _is_hip
        else deep_gemm_wrapper.configure_deep_gemm_num_sms(strategy.deep_gemm_num_sms)
    )
    with context:
        outputs = execute_overlapped_operations(
            inputs_arr=parts,
            operations_arr=[strategy.operations] * 2,
            delta_stages=[0, strategy.tbo_delta_stages],
        )
    for output in outputs:
        output["residual"] = residual_batch.stream_of(output["forward_batch"])
    hidden_states, forward_batch.residual_stream = _model_forward_tbo_merge_outputs(
        *outputs, original_len
    )
    for output in outputs:
        output["forward_batch"].residual_stream = None
    return hidden_states


def _model_forward_tbo_split_inputs(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    zero_allocator: Optional[BumpAllocator],
    layer_input_rows: Layout,
) -> List[Dict]:
    to_splitter, to_layer_input = tbo_split_moves(layer_input_rows)

    hidden_states, residual = to_splitter(
        hidden_states=hidden_states,
        residual=residual,
        forward_batch=forward_batch,
    )

    inputs_arr = _model_forward_tbo_split_inputs_raw(
        hidden_states=hidden_states,
        residual=residual,
        positions=positions,
        forward_batch=forward_batch,
        zero_allocator=zero_allocator,
    )

    def _post_transform(hidden_states, residual, forward_batch, **kwargs):
        hidden_states, residual = to_layer_input(
            hidden_states=hidden_states,
            residual=residual,
            forward_batch=forward_batch,
        )
        return dict(
            hidden_states=hidden_states,
            residual=residual,
            forward_batch=forward_batch,
            **kwargs,
        )

    return [_post_transform(**inputs) for inputs in inputs_arr]


def _model_forward_tbo_split_inputs_raw(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    zero_allocator: Optional[BumpAllocator],
) -> List[Dict]:
    return [
        dict(
            **_model_forward_filter_inputs(
                hidden_states=hidden_states,
                residual=residual,
                positions=positions,
                output_forward_batch=output_forward_batch,
                tbo_subbatch_index=tbo_subbatch_index,
            ),
            **(
                dict(zero_allocator=zero_allocator)
                if zero_allocator is not None
                else {}
            ),
        )
        for tbo_subbatch_index, output_forward_batch in enumerate(
            forward_batch.tbo_children
        )
    ]


def _model_forward_filter_inputs(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    positions: torch.Tensor,
    output_forward_batch: ForwardBatch,
    tbo_subbatch_index: int,
) -> Dict:
    token_slice = slice(*output_forward_batch.tbo_parent_token_range)
    hidden_states = hidden_states[token_slice]
    residual = None if residual is None else residual[token_slice]
    positions = positions[token_slice]

    assert output_forward_batch.tbo_padded_len is not None
    padded_len = output_forward_batch.tbo_padded_len

    def _pad(x):
        nonlocal padded_len
        if x is None:
            return None
        if x.shape[0] == padded_len:
            return x
        res = torch.zeros((padded_len, *x.shape[1:]), dtype=x.dtype, device=x.device)
        res[: x.shape[0]] = x
        return res

    return dict(
        hidden_states=_pad(hidden_states),
        residual=_pad(residual),
        positions=_pad(positions),
        forward_batch=output_forward_batch,
        tbo_subbatch_index=tbo_subbatch_index,
    )


def _model_forward_tbo_merge_outputs(output_a, output_b, original_len):
    stream_a, stream_b = output_a["residual"], output_b["residual"]
    pending_a, pending_b = stream_a.pending, stream_b.pending
    assert (pending_a is None) == (pending_b is None)
    update = None
    if pending_a is not None:
        assert pending_a.update is pending_b.update
        update = pending_a.update
    for output in (output_a, output_b):
        output["hidden_states"], output["residual"] = output["residual"].export(
            output["hidden_states"]
        )

    hidden = _model_forward_tbo_merge_key(
        output_a, output_b, "hidden_states", original_len
    )
    residual = _model_forward_tbo_merge_key(
        output_a, output_b, "residual", original_len
    )
    return ResidualStream.from_handoff(hidden, residual, update)


def _model_forward_tbo_merge_key(output_a, output_b, name, original_len):
    value_a = output_a[name]
    value_b = output_b[name]
    assert (value_a is None) == (value_b is None)
    if value_a is None:
        return None
    s0, t0 = output_a["forward_batch"].tbo_parent_token_range
    s1, t1 = output_b["forward_batch"].tbo_parent_token_range
    res = torch.zeros(
        (original_len, *value_a.shape[1:]),
        dtype=value_a.dtype,
        device=value_a.device,
    )
    res[slice(s0, t0)] = value_a[: t0 - s0]
    res[slice(s1, t1)] = value_b[: t1 - s1]
    return res


# -------------------------------- Utilities and wrappers ---------------------------------------


class MaybeTboDeepEPDispatcher(BaseDispatcher):
    def __init__(self, runner_backend=None, **kwargs):
        super().__init__()
        num_inner_dispatchers = 2 if is_tbo_enabled() else 1
        if get_moe_a2a_backend().is_deepep():
            self._inners = [
                DeepEPDispatcher(runner_backend=runner_backend, **kwargs)
                for _ in range(num_inner_dispatchers)
            ]
        elif get_moe_a2a_backend().is_mooncake():
            self._inners = [
                MooncakeEPDispatcher(**kwargs) for _ in range(num_inner_dispatchers)
            ]
        elif get_moe_a2a_backend().is_mori():
            self._inners = [
                MoriEPDispatcher(instance_id=i, **kwargs)
                for i in range(num_inner_dispatchers)
            ]
        elif get_moe_a2a_backend().is_nixl():
            self._inners = [
                NixlEPDispatcher(**kwargs) for _ in range(num_inner_dispatchers)
            ]
        elif get_moe_a2a_backend().is_pplx():
            self._inners = [
                PplxDispatcher(runner_backend=runner_backend, **kwargs)
                for _ in range(num_inner_dispatchers)
            ]

    @property
    def expert_mask_gpu(self):
        return self._inners[0].expert_mask_gpu

    @property
    def prebuild_pending(self) -> bool:
        return any(inner.prebuild_pending for inner in self._inners)

    def prebuild(self) -> None:
        for inner in self._inners:
            inner.prebuild()

    def _execute(self, name, tbo_subbatch_index: Optional[int] = None, **kwargs):
        return getattr(self._inners[tbo_subbatch_index or 0], name)(**kwargs)

    def dispatch(self, **kwargs) -> DispatchOutput:
        return self._execute("dispatch", **kwargs)

    def dispatch_a(self, **kwargs):
        return self._execute("dispatch_a", **kwargs)

    def dispatch_b(self, **kwargs):
        return self._execute("dispatch_b", **kwargs)

    def combine(self, **kwargs) -> torch.Tensor:
        return self._execute("combine", **kwargs)

    def combine_a(self, **kwargs):
        return self._execute("combine_a", **kwargs)

    def combine_b(self, **kwargs):
        return self._execute("combine_b", **kwargs)

    def register_deepep_dispatch_hook(self, hook):
        handle_list = []
        for inner in self._inners:
            handle_list.append(inner.register_deepep_dispatch_hook(hook))
        return handle_list

    def set_quant_config(self, quant_config: dict):
        super().set_quant_config(quant_config)
        for inner in self._inners:
            inner.set_quant_config(quant_config)

    def set_overlap_args(
        self, combine_overlap_args: CombineOverlapArgs, meta_overlap_args: dict
    ):
        super().set_overlap_args(combine_overlap_args, meta_overlap_args)
        for inner in self._inners:
            inner.set_overlap_args(combine_overlap_args, meta_overlap_args)

    def clear_overlap_args(self):
        super().clear_overlap_args()
        for inner in self._inners:
            inner.clear_overlap_args()


# -------------------------------- TP-only prefill two-batch overlap ---------------------------------------
#
# With a TP-only group the all-reduces after the attention and the MoE of every
# layer sit on the critical path of a prefill step. Two-batch overlap can hide
# one micro-batch's all-reduce behind the other's compute, but the operations /
# strategy machinery above is written for expert all-to-all communication that
# the operation itself issues asynchronously. Here the layers keep their own
# forward; what changes is who runs them:
#   * the batch is split into two children (TboForwardBatchPreparer; their
#     attention metadata comes from TboAttnBackend),
#   * each child runs all layers in its own greenlet on the one compute stream,
#   * the TP group's all-reduce is routed to TpTboRunner
#     (GroupCoordinator.overlap_all_reduce): the reduction is enqueued on the
#     comm stream, control switches to the other child, which issues its
#     compute while the reduction runs; when the first child resumes, its
#     compute stream waits for the reduction before the consumer kernels.
# Compute of both children stays on one stream (no new races on shared
# workspaces; child A's KV writes precede child B's attention), and the
# all-reduces run on the comm stream in the same order on every rank. The
# transport is the copy-engine all-reduce (sdma_all_reduce.py,
# SGLANG_ROCM_SDMA_ALL_REDUCE), which leaves the CUs to the compute. Without a
# healthy one no batch is split, and every batch that is not split runs the
# stock path unchanged.

_tp_tbo_stats = {"batches": 0}
_tp_tbo_unsupported_logged = False


def tp_prefill_tbo_enabled() -> bool:
    """SGLANG_ENABLE_TP_PREFILL_TBO on a topology it supports: TP only (no
    attention DP or CP, PP, expert all-to-all or layernorm SP) and without
    --enable-two-batch-overlap, which owns the TBO machinery there."""
    if not envs.SGLANG_ENABLE_TP_PREFILL_TBO.get():
        return False
    if greenlet is None:
        raise ImportError(
            "SGLANG_ENABLE_TP_PREFILL_TBO=1 needs the greenlet package "
            "(pip install greenlet)"
        )
    parallel = get_parallel()
    supported = (
        not is_tbo_enabled()
        and parallel.attn_dp_size == 1
        and parallel.attn_cp_size == 1
        and parallel.pp_size == 1
        and get_moe_a2a_backend().is_none()
        and not layernorm_sp_enabled()
    )
    global _tp_tbo_unsupported_logged
    if not supported and not _tp_tbo_unsupported_logged:
        _tp_tbo_unsupported_logged = True
        logger.warning(
            "SGLANG_ENABLE_TP_PREFILL_TBO is ignored: it needs a TP-only group "
            "without --enable-two-batch-overlap, PP, attention DP / CP, expert "
            "all-to-all or layernorm SP"
        )
    return supported


def _sdma_comm():
    """The TP group's copy-engine all-reduce, or None: not requested, failed
    to initialize on some rank, or disabled by the health check."""
    comm = get_parallel().tp_group.sdma_comm
    return comm if comm is not None and not comm.disabled else None


def tp_tbo_batch_eligible(forward_batch: ForwardBatch) -> bool:
    """Whether a prefill batch is split into two micro-batches. Side-effect
    free and the same on every TP rank: it reads only the batch and the
    communicator state, which all ranks change together."""
    if not tp_prefill_tbo_enabled():
        return False
    spec = forward_batch.spec_algorithm
    # MIXED: the eager runner turns it into EXTEND before the model's
    # prepare_forward_batch; the prefill graph runner's can_run_graph sees MIXED.
    if forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
        return False
    if not (spec.is_none() or spec.is_dspark()):
        return False
    num_tokens = forward_batch.input_ids.shape[0]
    if (
        num_tokens < envs.SGLANG_TP_PREFILL_TBO_MIN_TOKENS.get()
        or forward_batch.extend_seq_lens_cpu is None
    ):
        return False
    comm = _sdma_comm()
    num, den = _split_ratio(num_tokens)
    # The bigger child must fit the communicator's receive slots.
    bigger_child = -(-num_tokens * max(num, den - num) // den)
    return comm is not None and bigger_child <= comm.max_tokens


def tp_tbo_would_split(forward_batch: ForwardBatch) -> bool:
    """For the prefill graph runner: a batch that will be split runs eager,
    since a captured graph holds the unsplit layer stack."""
    return forward_batch.tbo_split_seq_index is None and tp_tbo_batch_eligible(
        forward_batch
    )


def _sdma_health_check() -> None:
    """At the start of a split batch, on every TP rank. The first one picks the
    comm stream; later ones read the previous split batch's wait timeouts (an
    all-reduce whose peer was late consumed a stale slot) and, in check mode,
    compare the ranks' output checksums. A fault disables the copy-engine
    all-reduce on every rank (the all-gather is the agreement); no batch is
    split afterwards."""
    comm = _sdma_comm()
    if comm is None:
        return
    group = get_parallel().tp_group.cpu_group
    if comm.comm_stream is None:
        try:
            found = comm.pick_comm_stream(torch.cuda.current_stream())
        except Exception as e:  # this rank must still reach the gather below
            logger.warning("TP TBO: comm stream probe failed: %r", e)
            found = False
        verdicts = [None, None]  # two ranks (sdma_all_reduce.WORLD_SIZE)
        dist.all_gather_object(verdicts, found, group=group)
        if not all(verdicts):
            comm.disabled = True
            logger.error(
                "TP TBO: no stream runs concurrently with the compute stream on "
                "rank(s) %s: copy-engine all-reduce disabled, using the stock "
                "all-reduce",
                [i for i, v in enumerate(verdicts) if not v],
            )
        return
    health = comm.poll_health()
    if health is None:
        return
    gathered = [None, None]
    dist.all_gather_object(gathered, health, group=group)
    if any(g[0] for g in gathered):
        comm.disabled = True
        logger.error(
            "TP TBO: copy-engine all-reduce wait timeouts %s since the last split "
            "batch: disabled, using the stock all-reduce from now on",
            [g[0] for g in gathered],
        )
    elif comm.check:
        if gathered[0][1] != gathered[1][1]:
            comm.disabled = True
            logger.error(
                "TP TBO: copy-engine all-reduce outputs differ between the TP "
                "ranks after %d all-reduces: disabled",
                gathered[0][2],
            )
        elif _tp_tbo_stats["batches"] % 50 == 0:
            logger.info(
                "TP TBO: copy-engine all-reduce check: %d all-reduces, outputs "
                "bit-identical on both ranks",
                gathered[0][2],
            )


def prepare_tp_tbo_batch(forward_batch: ForwardBatch) -> None:
    """Split an eager prefill batch into two children when it is eligible.
    Call from the model's prepare_forward_batch, before the attention metadata
    is planned."""
    if (
        forward_batch.tbo_split_seq_index is not None
        or forward_batch.forward_mode != ForwardMode.EXTEND
        or not tp_tbo_batch_eligible(forward_batch)
    ):
        return
    _sdma_health_check()
    if not tp_tbo_batch_eligible(forward_batch):  # the check may have disabled it
        return
    num_tokens = forward_batch.input_ids.shape[0]
    extend_lens = forward_batch.extend_seq_lens_cpu
    forward_batch.tbo_split_seq_index = compute_split_seq_index(
        forward_batch.forward_mode, num_tokens, extend_lens, None
    )
    TboForwardBatchPreparer.prepare(batch=forward_batch)
    _tp_tbo_stats["batches"] += 1
    batches = _tp_tbo_stats["batches"]
    if _tbo_debug or batches <= 3 or batches % 200 == 0:
        logger.info(
            "TP TBO: split %d tokens (seqs %s) at seq %d; batches so far %d",
            num_tokens,
            list(extend_lens),
            forward_batch.tbo_split_seq_index,
            batches,
        )


class TpTboRunner:
    """Two greenlets, one per micro-batch, switching at every TP all-reduce."""

    def __init__(self, sdma, ctxs):
        self.sdma = sdma
        self.comm = sdma.comm_stream
        self.ctxs = ctxs
        self.greenlets = [None, None]
        self.current = 0
        # Three events for the whole step instead of two per all-reduce: every
        # live hipEvent holds an HSA signal, and thousands in flight ran the
        # process out of them. A wait captures the record that precedes it in
        # issue order, so re-recording later does not move an earlier wait.
        # `done` is per child: the other child records its own all-reduce's
        # completion before this one resumes.
        self.ready = torch.cuda.Event()
        self.done = [torch.cuda.Event(), torch.cuda.Event()]

    def _yield_to_other(self) -> None:
        me = self.current
        other = self.greenlets[1 - me]
        if other is None or other.dead:
            return
        self.current = 1 - me
        other.switch()
        self.current = me
        set_forward_context(self.ctxs[me])

    def all_reduce(self, input_: torch.Tensor, impl) -> torch.Tensor:
        # No record_stream: input_ stays referenced by the suspended caller
        # until compute has waited for `done`, and `out` (allocated on the comm
        # stream) can only be handed out again to a later all-reduce, which
        # starts after all compute issued before it (the ready event), this
        # out's consumers included.
        me = self.current
        compute = torch.cuda.current_stream()
        self.ready.record(compute)
        self.comm.wait_event(self.ready)
        with torch.cuda.stream(self.comm):
            if self.sdma.supports(input_):
                out = self.sdma.all_reduce(input_)
            else:
                out = impl(input_)
        self.done[me].record(self.comm)
        self._yield_to_other()
        compute.wait_event(self.done[me])
        return out


def _run_tp_tbo_layers(layers, parts, aux_hidden_states, sdma):
    """Run both children through all layers. A child captures the aux hidden
    states of the layers flagged ``_is_layer_to_capture`` (speculative draft
    input) into its own list; the two lists, whose rows are the two contiguous
    token ranges, are concatenated into ``aux_hidden_states`` in capture order."""
    from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList

    ctx0 = get_forward_context()
    ctxs = [
        replace(
            ctx_i if ctx_i is not None else ctx0,
            moe_num_token_non_padded=part["forward_batch"].moe_num_token_non_padded,
            tbo_parent_token_range=part["forward_batch"].tbo_parent_token_range,
            tbo_parent_dp_offset=part["forward_batch"].tbo_parent_dp_offset,
        )
        for ctx_i, part in zip(_resolve_tbo_child_contexts(), parts)
    ]
    runner = TpTboRunner(sdma, ctxs)
    outputs = [None, None]
    captured = [AuxHiddenStateList(), AuxHiddenStateList()]

    def body(i):
        set_forward_context(ctxs[i])
        part = parts[i]
        hidden_states = part["hidden_states"]
        for layer in layers:
            capture = getattr(layer, "_is_layer_to_capture", False)
            hidden_states = layer(
                positions=part["positions"],
                hidden_states=hidden_states,
                forward_batch=part["forward_batch"],
                captured_last_layer_outputs=captured[i] if capture else None,
            )
        outputs[i] = dict(
            positions=part["positions"],
            hidden_states=hidden_states,
            forward_batch=part["forward_batch"],
            tbo_subbatch_index=part["tbo_subbatch_index"],
        )

    runner.greenlets = [greenlet(functools.partial(body, i)) for i in (0, 1)]
    tp_group = get_parallel().tp_group
    tp_group.overlap_all_reduce = runner.all_reduce
    try:
        runner.greenlets[0].switch()
        # A finished greenlet returns to this one; resume whoever is suspended.
        for g in runner.greenlets:
            while not g.dead:
                g.switch()
    finally:
        tp_group.overlap_all_reduce = None
        set_forward_context(ctx0)
    assert len(captured[0]) == len(captured[1]), (len(captured[0]), len(captured[1]))
    for first, second in zip(*captured):
        aux_hidden_states.append(torch.cat([first, second], dim=0))
    return outputs


def model_forward_tp_tbo(
    layers,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    hidden_states: torch.Tensor,
    aux_hidden_states,
) -> torch.Tensor:
    """model_forward_stages for a TP-only group: split, run the two children
    through all layers with overlapped all-reduces, merge."""
    sdma = _sdma_comm()
    # prepare_tp_tbo_batch split the batch only with a healthy communicator
    # whose comm stream was picked.
    assert sdma is not None and sdma.comm_stream is not None
    stream = residual_batch.stream_of(forward_batch)
    pending = stream.pending
    hidden_states, residual = stream.export(hidden_states)
    parts = _model_forward_tbo_split_inputs(
        hidden_states=hidden_states,
        residual=residual,
        positions=positions,
        forward_batch=forward_batch,
        zero_allocator=None,
        layer_input_rows=layers[0].attn_boundary.incoming_residual_rows,
    )
    for part in parts:
        part["hidden_states"], child_stream = ResidualStream.from_handoff(
            part["hidden_states"],
            part.pop("residual"),
            pending.update if pending is not None else None,
        )
        part["forward_batch"].residual_stream = child_stream
    original_len = hidden_states.shape[0]
    forward_batch.residual_stream = None
    del pending, stream, hidden_states, residual

    outputs = _run_tp_tbo_layers(layers, parts, aux_hidden_states, sdma)
    # Read back lazily, at the start of the next split batch.
    sdma.record_health()
    for output in outputs:
        output["residual"] = residual_batch.stream_of(output["forward_batch"])
    hidden_states, forward_batch.residual_stream = _model_forward_tbo_merge_outputs(
        *outputs, original_len
    )
    for output in outputs:
        output["forward_batch"].residual_stream = None
    return hidden_states
