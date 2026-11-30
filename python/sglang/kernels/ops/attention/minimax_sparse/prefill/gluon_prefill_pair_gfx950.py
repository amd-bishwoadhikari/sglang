"""MiniMax-M3 sparse prefill attention on gfx950, two queries per program.

Consecutive queries share most of their top-k blocks, so one single-warp program walks the
union of both queries' blocks and loads each K/V tile once for both; each query's 16 heads
are their own 16-row MFMA tile, which skips the blocks that query did not select. K/V come
from the bf16 SHUFFLE scratch that ``gluon_prefill`` gathers (64-token pages, x = 8; an fp8
pool is widened and an NVFP4 pool dequantized there, both exactly):

- K page [D // 8, 64, 8]: elem(d, t) at (d // 8) * 512 + t * 8 + d % 8
- V page [64 // 8, D, 8]: elem(t, d) at (t // 8) * 8 * D + d * 8 + t % 8

and load straight into the MFMA operand layouts: 8 contiguous dims per token for K and 8
contiguous tokens per dim for V, so no LDS transpose is needed.
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna4 import buffer_load, buffer_store, mfma

from ..common.out_quant_gfx950 import store_fp8_out

_LOG2E = 1.4426950408889634
# Measured on MI350X: below these the single-warp programs underfill the GPU; the per-query
# kernel reads an fp8 scratch at half the bytes, so pairs win later there.
PAIR_MIN_TOKENS_FP8 = 4096
PAIR_MIN_TOKENS_BF16 = 2048
# Programs are dispatched round-robin over MI350X's 8 XCDs.
_XCDS = 8
# Consecutive pairs one XCD runs together when the pairs are dealt round-robin.
_CHUNK = 16
# _pair_union holds both queries' padded candidate lists, 2 * max(16, next_pow2(topk))
# entries, one per lane of the program's single 64-lane wave.
_MAX_TOPK = 32


@gluon.jit
def _pair_keys(
    topk_ptr, req_id_ptr, page_start_ptr, q0, c, total_q, topk, stride_t_n, TOPK_P
):
    # Scratch page of each candidate block of the pair; int32 max marks an empty entry.
    cq = q0 + c // TOPK_P
    q_ok = cq < total_q
    ok = q_ok & (c % TOPK_P < topk)
    blk = gl.load(
        topk_ptr + cq.to(gl.int64) * stride_t_n + c % TOPK_P, mask=ok, other=-1
    )
    req = gl.load(req_id_ptr + cq, mask=q_ok, other=0)
    return gl.where(blk >= 0, gl.load(page_start_ptr + req) + 2 * blk, 0x7FFFFFFF)


@gluon.jit
def _pair_union(
    topk_ptr,
    req_id_ptr,
    page_start_ptr,
    q0,
    total_q,
    topk,
    stride_t_n,
    self0,
    self1,
    q1_ok,
    TOPK_P: gl.constexpr,
    pair_layout: gl.constexpr,
    lane_layout: gl.constexpr,
    NL: gl.constexpr,
):
    """Per candidate entry of the pair, in a one-lane-per-entry layout:
    key * 32 | 16 | active0 | active1 << 1 | own0 << 2 | own1 << 3, or int32 max.

    Only the first entry of a key is live; repeats and entries neither query attends hold
    int32 max. The live values are distinct and ordered by key, so walking them in
    ascending order visits each block of the union once, in key order.
    """
    NC: gl.constexpr = 2 * TOPK_P
    gl.static_assert(NC <= NL, "both queries' candidates must fit one entry per lane")
    cj = gl.arange(0, NC, layout=gl.SliceLayout(0, pair_layout))
    key_j = _pair_keys(
        topk_ptr, req_id_ptr, page_start_ptr, q0, cj, total_q, topk, stride_t_n, TOPK_P
    )
    ci = gl.arange(0, NC, layout=gl.SliceLayout(1, pair_layout))
    key_i = gl.convert_layout(key_j, gl.SliceLayout(1, pair_layout))
    # Whether each entry's key is among query 0's / query 1's candidates (one NC x NC pass).
    same = (key_i[:, None] == key_j[None, :]).to(gl.int32)
    in0 = gl.max(gl.where((ci < TOPK_P)[:, None], same, 0), axis=0) != 0
    in1 = gl.max(gl.where((ci >= TOPK_P)[:, None], same, 0), axis=0) != 0
    # Only the first copy of a key stays, so the live entries are distinct.
    first = gl.max(gl.where(ci[:, None] < cj[None, :], same, 0), axis=0) == 0
    act0 = in0 & (key_j <= self0)
    act1 = in1 & (key_j <= self1) & q1_ok
    info_j = gl.where(
        (key_j != 0x7FFFFFFF) & (act0 | act1) & first,
        key_j * 32
        + 16
        + act0.to(gl.int32)
        + act1.to(gl.int32) * 2
        + (key_j == self0).to(gl.int32) * 4
        + (key_j == self1).to(gl.int32) * 8,
        0x7FFFFFFF,
    )
    # Pad to one entry per lane: a full-wave reduction ends in a readlane, so the keys and
    # flags read back from it are scalars and every branch is uniform.
    pad_rows: gl.constexpr = NL // NC
    rr = gl.arange(0, pad_rows, layout=gl.SliceLayout(1, pair_layout))
    info2 = gl.where(rr[:, None] == 0, info_j[None, :], 0x7FFFFFFF)
    return gl.convert_layout(gl.reshape(info2, [NL]), lane_layout)


@gluon.jit
def _qk(q, k, mfma_layout: gl.constexpr, H: gl.constexpr, SUB: gl.constexpr):
    return mfma(q, k, gl.zeros([H, SUB], gl.float32, mfma_layout))


@gluon.jit
def _fmax(a, b):
    # llvm.maximum: no NaN-quieting canonicalise of each operand (inputs are never NaN).
    return gl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@gluon.jit
def _tok(c):
    # Score column c = tile * 16 + group * 4 + i holds token group * 8 + tile * 4 + i.
    return ((c % 16) // 4) * 8 + (c // 16) * 4 + c % 4


@gluon.jit
def _p_to_dot_a(p, dot_a: gl.constexpr):
    # Reindex the columns by token (see _tok): a pure relabelling of the same registers.
    H: gl.constexpr = p.shape[0]
    p4 = gl.reshape(p, [H, 2, 4, 4])
    p4 = gl.permute(p4, [0, 2, 1, 3])
    return gl.convert_layout(gl.reshape(p4, [H, 32]), dot_a)


@gluon.jit
def _lane_sum(p):
    # Per lane group partial row sums [H, 4] (in-thread adds only); the cross-lane sum is
    # taken once, after the loop.
    H: gl.constexpr = p.shape[0]
    return gl.sum(gl.sum(gl.reshape(p, [H, 2, 4, 4]), axis=3), axis=1)


@gluon.jit
def _lane_max(s):
    # Per lane group partial row maxima [H, 4] (in-thread only), in _lane_sum's layout.
    H: gl.constexpr = s.shape[0]
    return gl.reduce(gl.reduce(gl.reshape(s, [H, 2, 4, 4]), 3, _fmax), 1, _fmax)


@gluon.jit
def _joint_row_max(s_a, s_b):
    """Both queries' row maxima, in _lane_sum's [H, 4] layout (each lane group holds the
    full row max). One cross-lane chain serves both: a permlane32 swap puts a's and b's
    halves side by side, so the permlane16 step reduces both at once (7 VALU vs 12)."""
    return gl.inline_asm_elementwise(
        "s_nop 1\n"
        "v_permlane32_swap_b32 $0, $1\n"
        "v_max_f32 $0, $0, $1\n"
        "v_mov_b32 $1, $0\n"
        "s_nop 1\n"
        "v_permlane16_swap_b32 $0, $1\n"
        "v_max_f32 $0, $0, $1\n"
        "v_mov_b32 $1, $0\n"
        "s_nop 1\n"
        "v_permlane32_swap_b32 $0, $1",
        "=v,=v,0,1",
        [_lane_max(s_a), _lane_max(s_b)],
        dtype=(gl.float32, gl.float32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _softmax_m4(s, mx, m_i, l_i, acc, c2, dot_a: gl.constexpr):
    """One query's online-softmax update over the raw scores ``s`` of a SUB-token tile,
    scaled by ``c2``, given their row max ``mx``; returns P in the dot_a layout. m is
    kept per lane group in _lane_sum's [H, 4] layout (no cross-lane work). Masked
    scores are -inf: the running max starts finite, so a fully masked row keeps p = 0
    and alpha = 1."""
    H: gl.constexpr = s.shape[0]
    D: gl.constexpr = acc.shape[1]
    m_new = _fmax(m_i, mx * c2)
    s4 = gl.reshape(s, [H, 2, 4, 4])
    m_s = gl.convert_layout(m_new, gl.SliceLayout(1, gl.SliceLayout(3, s4.type.layout)))
    p4 = gl.exp2(gl.fma(s4, c2, -m_s[:, None, :, None]))
    alpha = gl.exp2(m_i - m_new)
    l_i = l_i * alpha + gl.sum(gl.sum(p4, axis=3), axis=1)
    acc4 = gl.reshape(acc, [H, D // 16, 4, 4])
    alpha4 = gl.convert_layout(
        alpha, gl.SliceLayout(1, gl.SliceLayout(3, acc4.type.layout))
    )
    acc = gl.convert_layout(
        gl.reshape(acc4 * alpha4[:, None, :, None], [H, D]), acc.type.layout
    )
    p4 = gl.permute(p4.to(gl.bfloat16), [0, 2, 1, 3])
    return m_new, l_i, acc, gl.convert_layout(gl.reshape(p4, [H, 32]), dot_a)


@gluon.jit
def _softmax2_c2(s0, s1, m_i, l_i, acc, c2, dot_a: gl.constexpr):
    """One query's online-softmax update over the 64 tokens of two SUB-token tiles of raw
    scores, scaled by ``c2``: one max, one alpha and one rescale of acc for both; returns
    both P tiles in the dot_a layout. Masked scores are -inf: the running max starts
    finite, so a fully masked row keeps p = 0 and alpha = 1."""
    m_new = _fmax(m_i, gl.reduce(_fmax(s0, s1), 1, _fmax) * c2)
    p0 = gl.exp2(gl.fma(s0, c2, -m_new[:, None]))
    p1 = gl.exp2(gl.fma(s1, c2, -m_new[:, None]))
    alpha = gl.exp2(m_i - m_new)
    l_i = l_i * gl.convert_layout(alpha, gl.SliceLayout(1, l_i.type.layout))[
        :, None
    ] + (_lane_sum(p0) + _lane_sum(p1))
    acc = acc * alpha[:, None]
    return (
        m_new,
        l_i,
        acc,
        _p_to_dot_a(p0.to(gl.bfloat16), dot_a),
        _p_to_dot_a(p1.to(gl.bfloat16), dot_a),
    )


@gluon.jit
def _store_query_out(
    acc,
    l_i,
    v_scale,
    row,
    o_ptr,
    o_off,
    stride_o_n,
    q8_ptr,
    q8_off,
    stride_q8_n,
    scale_ptr,
    scale_off,
    OUT_QUANT: gl.constexpr,
):
    """Store one query's O as bf16 [H, D], or with OUT_QUANT as per 1 x 128 FP8.

    The FP8 bytes and scales are those the o_proj's separate quant of that bf16 O writes
    (see ``store_fp8_out``).
    """
    l_i = gl.convert_layout(gl.sum(l_i, axis=1), gl.SliceLayout(1, acc.type.layout))
    out = (acc * (v_scale / gl.where(l_i > 0, l_i, 1.0))[:, None]).to(
        o_ptr.dtype.element_ty
    )
    if OUT_QUANT:
        store_fp8_out(
            out.to(gl.float32),
            q8_ptr + q8_off + row * stride_q8_n,
            scale_ptr,
            scale_off + row,
            2,
        )
    else:
        buffer_store(out, ptr=o_ptr, offsets=o_off + row * stride_o_n)


# xcd_ranges stays a runtime flag; STEP64, which the launch sets with it, selects the
# compiled variant.
@gluon.jit(do_not_specialize=["xcd_ranges"])
def _sparse_prefill_pair_kernel(
    q_ptr,  # [total_q, H, D] bf16
    k_scr_ptr,  # bf16 SHUFFLE K pages
    v_scr_ptr,  # bf16 SHUFFLE V pages
    topk_ptr,  # [total_q, topk] int32 block ids, -1 = empty
    o_ptr,  # [total_q, H, D] bf16; only its dtype is read with OUT_QUANT
    q8_ptr,  # [total_q, H * D] fp8, with OUT_QUANT
    scale_ptr,  # [H, total_q] fp32 (column-major per 1 x 128 scales), with OUT_QUANT
    req_id_ptr,  # [total_q] int32
    abs_pos_ptr,  # [total_q] int32
    page_start_ptr,  # [batch] int32 first scratch page of each request
    total_q,
    topk,
    qk_scale,  # sm_scale * k_scale * log2(e)
    v_scale,
    stride_q_n,
    stride_q_h,
    stride_t_n,
    stride_o_n,
    stride_o_h,
    stride_q8_n,
    stride_s_h,
    xcd_ranges,  # 1: a contiguous range of pairs per XCD, 0: CHUNK-pair runs round-robin
    H: gl.constexpr,
    D: gl.constexpr,
    TOPK_P: gl.constexpr,
    X: gl.constexpr,  # scratch elements per 16 bytes
    XCDS: gl.constexpr,
    CHUNK: gl.constexpr,
    OUT_QUANT: gl.constexpr,
    STEP64: gl.constexpr,  # 64-token softmax step (the one-wave round-robin launch)
    num_warps: gl.constexpr,
):
    SUB: gl.constexpr = 32
    PAGE: gl.constexpr = 64
    PAGE_ELEMS: gl.constexpr = PAGE * D
    BLOCK_TOKENS: gl.constexpr = 128
    # Pairs run last-first: a request's later queries see more blocks, so the longest pairs
    # start first and the short ones fill the tail.
    pid = gl.program_id(0)
    if xcd_ranges != 0:
        # Each XCD runs a contiguous range of pairs, so the blocks neighbouring queries
        # share stay in its L2 (balanced when every XCD holds about a whole request).
        per_xcd = gl.cdiv(gl.num_programs(0), XCDS)
        q0 = ((pid % XCDS) * per_xcd + (per_xcd - 1 - pid // XCDS)) * 2
    else:
        # Fewer requests than XCDs: ranges would cut the requests' ramps into pieces of
        # unequal work, so deal CHUNK-pair runs round-robin over the XCDs instead.
        j = pid // XCDS
        idx = ((j // CHUNK) * XCDS + pid % XCDS) * CHUNK + j % CHUNK
        q0 = (gl.cdiv(total_q, 2) - 1 - idx) * 2
        if q0 < 0:
            return
    if q0 >= total_q:
        return

    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[num_warps, 1],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8
    )
    dot_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, mfma_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, mfma_layout)
    pair_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [2, 32], [num_warps, 1], [1, 0]
    )
    # The scalar loads and Q go out first, so their latency overlaps the union math.
    q1 = gl.minimum(q0 + 1, total_q - 1)
    q1_ok = q0 + 1 < total_q
    pos0 = gl.load(abs_pos_ptr + q0)
    pos1 = gl.load(abs_pos_ptr + q1)
    req0 = gl.load(req_id_ptr + q0)
    req1 = gl.load(req_id_ptr + q1)
    self0 = gl.load(page_start_ptr + req0) + 2 * (pos0 // BLOCK_TOKENS)
    self1 = gl.load(page_start_ptr + req1) + 2 * (pos1 // BLOCK_TOKENS)

    qh = gl.arange(0, H, layout=gl.SliceLayout(1, dot_a))
    qd = gl.arange(0, D, layout=gl.SliceLayout(0, dot_a))
    q_off = (qh * stride_q_h)[:, None] + qd[None, :]
    q_a = buffer_load(ptr=q_ptr, offsets=q_off + q0 * stride_q_n)
    q_b = buffer_load(ptr=q_ptr, offsets=q_off + q1 * stride_q_n)

    NL: gl.constexpr = 64 * num_warps
    lane_layout: gl.constexpr = gl.BlockedLayout([1], [64], [num_warps], [0])
    info_l = _pair_union(
        topk_ptr,
        req_id_ptr,
        page_start_ptr,
        q0,
        total_q,
        topk,
        stride_t_n,
        self0,
        self1,
        q1_ok,
        TOPK_P,
        pair_layout,
        lane_layout,
        NL,
    )
    # Score column c holds token _tok(c) (K is loaded in that order), so that the
    # 16x16 MFMA result registers of P are already the PV dot_a operand registers.
    t_cols = _tok(gl.arange(0, SUB, layout=col_layout))
    kd = gl.arange(0, D, layout=gl.SliceLayout(1, dot_b))
    kt = _tok(gl.arange(0, SUB, layout=gl.SliceLayout(0, dot_b)))
    k_off = (kd // X)[:, None] * (PAGE * X) + kt[None, :] * X + (kd % X)[:, None]
    vt = gl.arange(0, SUB, layout=gl.SliceLayout(1, dot_b))
    vd = gl.arange(0, D, layout=gl.SliceLayout(0, dot_b))
    v_off = (vt // X)[:, None] * (X * D) + vd[None, :] * X + (vt % X)[:, None]

    m_a = gl.full([H], -1e30, gl.float32, row_layout)
    l_a = _lane_sum(gl.zeros([H, SUB], gl.float32, mfma_layout))
    acc_a = gl.zeros([H, D], gl.float32, mfma_layout)
    m_b = gl.full([H], -1e30, gl.float32, row_layout)
    l_b = _lane_sum(gl.zeros([H, SUB], gl.float32, mfma_layout))
    acc_b = gl.zeros([H, D], gl.float32, mfma_layout)
    m4_a = _lane_max(gl.full([H, SUB], -1e30, gl.float32, mfma_layout))
    m4_b = m4_a
    n_iter = gl.sum((info_l != 0x7FFFFFFF).to(gl.int32), axis=0)
    tail0 = pos0 % BLOCK_TOKENS + 1
    tail1 = pos1 % BLOCK_TOKENS + 1
    # Each step takes the next larger entry (a full-wave min, so a wave-uniform scalar).
    # K is prefetched one sub-tile ahead (V of the current sub-tile is issued first, so the
    # PV wait does not cover the prefetch). Past the last block the key reads as 0: page 0.
    info = gl.min(info_l, axis=0)
    if STEP64:
        k_page = gl.where(info != 0x7FFFFFFF, info >> 5, 0) * PAGE_ELEMS
        k = buffer_load(ptr=k_scr_ptr + k_page, offsets=k_off)
        k1 = buffer_load(ptr=k_scr_ptr + (k_page + SUB * X), offsets=k_off)
        for it in range(n_iter):
            key = info >> 5
            active0 = (info & 1) != 0
            active1 = (info & 2) != 0
            own0 = (info & 4) != 0
            own1 = (info & 8) != 0
            info = gl.min(gl.where(info_l > info, info_l, 0x7FFFFFFF), axis=0)
            for half in gl.static_range(BLOCK_TOKENS // PAGE):
                # One 64-token page per step: two SUB-token tiles (K in k, k1) share one
                # online-softmax update (one max, alpha and acc rescale per query). Both V tiles
                # and both K tiles of the next page are issued at the step start: one wave per
                # SIMD has the registers (VGPRs + AGPRs) to hold them all.
                base = (key + half) * PAGE_ELEMS
                if half + 1 < BLOCK_TOKENS // PAGE:
                    k_next_base = (key + half + 1) * PAGE_ELEMS
                else:
                    k_next_base = (
                        gl.where(info != 0x7FFFFFFF, info >> 5, 0) * PAGE_ELEMS
                    )
                # A page of the own block wholly past the query is fully masked: skip it.
                run0 = active0 & ((not own0) | (half * PAGE < tail0))
                run1 = active1 & ((not own1) | (half * PAGE < tail1))
                if run0 | run1:
                    v0 = buffer_load(ptr=v_scr_ptr + base, offsets=v_off)
                    v1 = buffer_load(ptr=v_scr_ptr + (base + SUB * D), offsets=v_off)
                    k_next = buffer_load(ptr=k_scr_ptr + k_next_base, offsets=k_off)
                    k1_next = buffer_load(
                        ptr=k_scr_ptr + (k_next_base + SUB * X), offsets=k_off
                    )
                    msk0 = own0 & (half * PAGE + PAGE > tail0)
                    msk1 = own1 & (half * PAGE + PAGE > tail1)
                    s0_a = _qk(q_a, k, mfma_layout, H, SUB)
                    s1_a = _qk(q_a, k1, mfma_layout, H, SUB)
                    if not (run0 & (not msk0)):
                        lim0 = gl.where(
                            run0, gl.where(key == self0, tail0 - half * PAGE, PAGE), 0
                        )
                        s0_a = gl.where((t_cols < lim0)[None, :], s0_a, float("-inf"))
                        s1_a = gl.where(
                            (t_cols < lim0 - SUB)[None, :], s1_a, float("-inf")
                        )
                    s0_b = _qk(q_b, k, mfma_layout, H, SUB)
                    s1_b = _qk(q_b, k1, mfma_layout, H, SUB)
                    m_a, l_a, acc_a, p0_a, p1_a = _softmax2_c2(
                        s0_a, s1_a, m_a, l_a, acc_a, qk_scale, dot_a
                    )
                    acc_a = mfma(p0_a, v0, acc_a)
                    if not (run1 & (not msk1)):
                        lim1 = gl.where(
                            run1, gl.where(key == self1, tail1 - half * PAGE, PAGE), 0
                        )
                        s0_b = gl.where((t_cols < lim1)[None, :], s0_b, float("-inf"))
                        s1_b = gl.where(
                            (t_cols < lim1 - SUB)[None, :], s1_b, float("-inf")
                        )
                    m_b, l_b, acc_b, p0_b, p1_b = _softmax2_c2(
                        s0_b, s1_b, m_b, l_b, acc_b, qk_scale, dot_a
                    )
                    acc_b = mfma(p0_b, v0, acc_b)
                    acc_a = mfma(p1_a, v1, acc_a)
                    acc_b = mfma(p1_b, v1, acc_b)
                else:
                    k_next = buffer_load(ptr=k_scr_ptr + k_next_base, offsets=k_off)
                    k1_next = buffer_load(
                        ptr=k_scr_ptr + (k_next_base + SUB * X), offsets=k_off
                    )
                k = k_next
                k1 = k1_next
    else:
        k = buffer_load(
            ptr=k_scr_ptr + gl.where(info != 0x7FFFFFFF, info >> 5, 0) * PAGE_ELEMS,
            offsets=k_off,
        )
        for it in range(n_iter):
            key = info >> 5
            active0 = (info & 1) != 0
            active1 = (info & 2) != 0
            own0 = (info & 4) != 0
            own1 = (info & 8) != 0
            info = gl.min(gl.where(info_l > info, info_l, 0x7FFFFFFF), axis=0)
            for sub in gl.static_range(BLOCK_TOKENS // SUB):
                base = (key + sub // 2) * PAGE_ELEMS
                # The page base is wave-uniform: it goes into the buffer address, not the offsets.
                v = buffer_load(
                    ptr=v_scr_ptr + (base + (sub % 2) * SUB * D), offsets=v_off
                )
                if sub + 1 < BLOCK_TOKENS // SUB:
                    k_next = buffer_load(
                        ptr=k_scr_ptr
                        + (
                            (key + (sub + 1) // 2) * PAGE_ELEMS
                            + ((sub + 1) % 2) * SUB * X
                        ),
                        offsets=k_off,
                    )
                else:
                    k_next = buffer_load(
                        ptr=k_scr_ptr
                        + gl.where(info != 0x7FFFFFFF, info >> 5, 0) * PAGE_ELEMS,
                        offsets=k_off,
                    )
                # A sub-tile of the own block wholly past the query is fully masked: skip it; only
                # the one holding the query masks. Its limit reads key == self (the same as own)
                # so it stays in the loop and its compare masks are not hoisted into spilled SGPRs.
                run0 = active0 & ((not own0) | (sub * SUB < tail0))
                run1 = active1 & ((not own1) | (sub * SUB < tail1))
                if run0 | run1:
                    # Both queries in one body; the rare masking branches (a query idle here,
                    # or the own-block sub-tile holding the query) set masked columns to -inf.
                    # One cross-lane chain reduces both queries' row maxima.
                    msk0 = own0 & (sub * SUB + SUB > tail0)
                    msk1 = own1 & (sub * SUB + SUB > tail1)
                    s_a = _qk(q_a, k, mfma_layout, H, SUB)
                    if not (run0 & (not msk0)):
                        lim0 = gl.where(
                            run0, gl.where(key == self0, tail0 - sub * SUB, SUB), 0
                        )
                        s_a = gl.where((t_cols < lim0)[None, :], s_a, float("-inf"))
                    s_b = _qk(q_b, k, mfma_layout, H, SUB)
                    if not (run1 & (not msk1)):
                        lim1 = gl.where(
                            run1, gl.where(key == self1, tail1 - sub * SUB, SUB), 0
                        )
                        s_b = gl.where((t_cols < lim1)[None, :], s_b, float("-inf"))
                    mx_a, mx_b = _joint_row_max(s_a, s_b)
                    m4_a, l_a, acc_a, p_a = _softmax_m4(
                        s_a, mx_a, m4_a, l_a, acc_a, qk_scale, dot_a
                    )
                    acc_a = mfma(p_a, v, acc_a)
                    m4_b, l_b, acc_b, p_b = _softmax_m4(
                        s_b, mx_b, m4_b, l_b, acc_b, qk_scale, dot_a
                    )
                    acc_b = mfma(p_b, v, acc_b)
                k = k_next

    oh = gl.arange(0, H, layout=row_layout)
    od = gl.arange(0, D, layout=col_layout)
    o_off = (oh * stride_o_h)[:, None] + od[None, :]
    q8_off = (oh * D)[:, None] + od[None, :]
    scale_off = oh * stride_s_h
    _store_query_out(
        acc_a,
        l_a,
        v_scale,
        q0,
        o_ptr,
        o_off,
        stride_o_n,
        q8_ptr,
        q8_off,
        stride_q8_n,
        scale_ptr,
        scale_off,
        OUT_QUANT,
    )
    if q1_ok:
        _store_query_out(
            acc_b,
            l_b,
            v_scale,
            q1,
            o_ptr,
            o_off,
            stride_o_n,
            q8_ptr,
            q8_off,
            stride_q8_n,
            scale_ptr,
            scale_off,
            OUT_QUANT,
        )


def can_use_pair_prefill(q: torch.Tensor, fp8_pool: bool, topk: int) -> bool:
    min_tokens = PAIR_MIN_TOKENS_FP8 if fp8_pool else PAIR_MIN_TOKENS_BF16
    return (
        q.shape[0] >= min_tokens
        and q.shape[1] == 16
        and q.shape[2] == 128
        and q.dtype == torch.bfloat16
        and topk <= _MAX_TOPK
    )


def view_fits_buffer_offsets(view: torch.Tensor) -> bool:
    """Whether 32-bit byte offsets from ``view``'s base reach its last element.

    ``buffer_load`` and ``buffer_store`` take a 32-bit offset from the base pointer and
    the buffer's default bound is 2^31 - 2 bytes; an access past it does nothing, so the
    view fits when its span is at most that. The span is that of
    ``nvfp4_gfx950.fits_buffer_offsets``, for one tensor.
    """
    span = 1 + sum((n - 1) * s for n, s in zip(view.shape, view.stride()))
    return view.element_size() * span <= 2**31 - 2


def pair_sparse_prefill(
    q: torch.Tensor,  # [total_q, 16, 128] bf16
    k_scratch: torch.Tensor,  # bf16 SHUFFLE K pages from gluon_prefill
    v_scratch: torch.Tensor,  # bf16 SHUFFLE V pages
    topk_idx: torch.Tensor,  # [1, total_q, topk] int32
    req_id: torch.Tensor,  # [total_q] int32
    abs_pos: torch.Tensor,  # [total_q] int32
    page_start: torch.Tensor,  # [batch] int32
    sm_scale: float,
    k_scale: float,
    v_scale: float,
    out_quant: str = "",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Sparse prefill attention, two queries per program, over gluon_prefill's scratch.

    ``out_quant`` is the o_proj's ``fp8_input_quant_format``: for "fp8" O comes back
    as the (fp8 [total_q, H * D], scale [total_q, H] column-major) pair the o_proj's
    separate per 1 x 128 quant would write, else as bf16."""
    total_q, num_heads, head_dim = q.shape
    out_fp8 = out_quant == "fp8"
    if out_fp8:
        q8 = torch.empty(
            total_q, num_heads * head_dim, dtype=torch.float8_e4m3fn, device=q.device
        )
        # The block GEMM reads per 1 x 128 scales column-major: [heads, rows] bytes.
        scale = torch.empty(num_heads, total_q, dtype=torch.float32, device=q.device)
        out = q
    else:
        out = torch.empty_like(q)
        q8, scale = out, out
    pair_sparse_prefill_into(
        q,
        k_scratch,
        v_scratch,
        topk_idx[0],
        req_id,
        abs_pos,
        page_start,
        sm_scale,
        k_scale,
        v_scale,
        out,
        q8,
        scale,
        out_fp8,
    )
    if out_fp8:
        return q8, scale.t()
    return out


def pair_sparse_prefill_into(
    q: torch.Tensor,  # [total_q, 16, 128] bf16, may be a head slice of a wider q
    k_scratch: torch.Tensor,  # bf16 SHUFFLE K pages
    v_scratch: torch.Tensor,  # bf16 SHUFFLE V pages
    topk_rows: torch.Tensor,  # [total_q, topk] int32, unit stride on dim 1
    req_id: torch.Tensor,  # [total_q] int32
    abs_pos: torch.Tensor,  # [total_q] int32
    page_start: torch.Tensor,  # [batch] int32
    sm_scale: float,
    k_scale: float,
    v_scale: float,
    out: torch.Tensor,  # [total_q, 16, 128] bf16 view; with out_fp8 only its dtype
    q8: torch.Tensor,  # [total_q, 16 * 128] fp8 view, with out_fp8
    scale: torch.Tensor,  # [16, total_q] fp32 view, with out_fp8
    out_fp8: bool,
) -> None:
    """The pair kernel over caller-owned views.

    q, O, the fp8 O and its scales may be head slices of full-width tensors (the kernel
    takes their strides), so several KV heads can fill one output without copies. The
    last dimensions must have unit stride (asserted). q, and a bf16 O, go through 32-bit
    buffer offsets that must reach their views (``view_fits_buffer_offsets``). Only the
    several-KV-head caller checks that; ``pair_sparse_prefill``, for one KV head, does
    not and keeps the limit it had.
    """
    assert q.stride(-1) == out.stride(-1) == topk_rows.stride(-1) == 1, (
        "pair prefill needs unit last-dim strides on q, out and topk_rows, got "
        f"{q.stride(-1)}, {out.stride(-1)}, {topk_rows.stride(-1)}"
    )
    assert not out_fp8 or q8.stride(-1) == scale.stride(-1) == 1, (
        "pair prefill needs unit last-dim strides on q8 and scale, got "
        f"{q8.stride(-1)}, {scale.stride(-1)}"
    )
    total_q, num_heads, head_dim = q.shape
    topk = topk_rows.shape[1]
    num_pairs = triton.cdiv(total_q, 2)
    # Measured on MI350X: XCD ranges are faster with at least one request per XCD, the
    # round-robin chunks with fewer.
    xcd_ranges = page_start.shape[0] >= _XCDS
    grid_unit = _XCDS if xcd_ranges else _CHUNK * _XCDS
    grid = (triton.cdiv(num_pairs, grid_unit) * grid_unit,)
    args = (
        q,
        k_scratch,
        v_scratch,
        topk_rows,
        out,
        q8,
        scale,
        req_id,
        abs_pos,
        page_start,
        total_q,
        topk,
        sm_scale * k_scale * _LOG2E,
        v_scale,
        q.stride(0),
        q.stride(1),
        topk_rows.stride(0),
        out.stride(0),
        out.stride(1),
        q8.stride(0),
        scale.stride(0),
        int(xcd_ranges),
    )
    meta = dict(
        H=num_heads,
        D=head_dim,
        TOPK_P=max(16, triton.next_power_of_2(topk)),
        X=16 // k_scratch.element_size(),
        XCDS=_XCDS,
        CHUNK=_CHUNK,
        OUT_QUANT=out_fp8,
        num_warps=1,
    )
    if xcd_ranges:
        # Two waves per SIMD fit in 256 registers here; the default allocation runs one.
        _sparse_prefill_pair_kernel[grid](*args, STEP64=False, waves_per_eu=2, **meta)
        return
    # Measured on MI350X: the round-robin chunks run best at one wave per SIMD, whose
    # registers (VGPRs + AGPRs) hold Q for the 64-token step.
    _sparse_prefill_pair_kernel[grid](*args, STEP64=True, waves_per_eu=1, **meta)
