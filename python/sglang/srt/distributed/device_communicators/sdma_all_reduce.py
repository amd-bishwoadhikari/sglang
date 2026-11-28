# SPDX-License-Identifier: Apache-2.0
"""Copy-engine (SDMA) all-reduce for a two-rank tensor-parallel group on ROCm.

Why
---
A CU all-reduce kernel (custom or quick all-reduce) cannot hide behind another
micro-batch's compute: it competes for the CUs and dilates the concurrent
kernels (+37% compute kernel time beside QuickReduce INT4 in a two-rank MI350X
harness of a MoE decoder layer). This all-reduce moves the bytes with the
copy engines and uses the CUs only for two small memory-bound codec kernels, so
a two-micro-batch prefill can run one micro-batch's all-reduce while the other
computes (``batch_overlap/two_batch_overlap.py``).

Protocol
--------
One all-reduce of an ``[n, hidden]`` bf16 partial sum, enqueued on the current
stream. All all-reduces of a rank run on one stream, in the same order on both
ranks; that order is what makes the receive ring safe.

1. quantize into the send buffer: groups of 32, fp16 scale, 4.5 bits per element
   (the bit budget of QuickReduce INT4, with its own Triton codec),
2. copy the payload into the peer's receive slot (copy engine, IPC memory),
3. write this all-reduce's sequence number into a local cell and copy it into
   the peer's flag of that slot; it follows the data copy on the same stream,
4. poll the local flag with ``.cv`` loads (past the caches) until it holds the
   expected sequence number; the wait is bounded by ``spins`` polls and a wait
   that runs out is counted,
5. dequantize both payloads, add in fp32, store bf16. The sum is commutative,
   so both ranks produce the same bits.

The receive slots form a ring of ``RING``. A rank waits for the peer's flag
before its next send, so a slot is never overwritten before the peer read it.
``exact`` mode carries the bf16 partial sums instead of the INT4 payload.

Concurrency with compute
------------------------
HIP maps streams onto a few hardware queues, and two streams on one queue run
in issue order. In a serving process a fresh stream can share the compute
stream's queue, which removes the overlap. :meth:`SdmaAllReduce.pick_comm_stream`
tries candidate streams against the actual compute stream and keeps the first
one on which a tiny kernel completes while a long compute kernel still runs.

Failure handling
----------------
:func:`create_sdma_all_reduce` returns None on every rank unless every rank
initialized, opened the peer's buffers and passed the self-test. A rank that
fails locally still takes part in the same collectives, so a failure means "use
the stock all-reduce" on all ranks, never a hang. :meth:`SdmaAllReduce.poll_health`
reports wait timeouts so that the caller can stop using the transport.
"""

import logging
import time
from typing import Optional

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# The protocol exchanges one payload with one peer.
WORLD_SIZE = 2
# Elements per quantize / dequantize program (64 groups of 32); hidden is a multiple.
TILE = 2048
RING = 4  # receive slots
SEQ_MOD = 1 << 30  # sequence numbers 1..SEQ_MOD, compared for equality
OVERLAP_CANDIDATES = 12  # comm streams tried by pick_comm_stream
OVERLAP_PROBE_CYCLES = 40_000_000  # compute-stream spin of the probe (~20 ms)
SELFTEST_SPINS = 4_000_000  # a failing self-test exchange costs ~0.5 s, not the cap


@triton.jit
def _q4(x_ptr, q_ptr, s_ptr, n_cols: tl.constexpr):
    row = tl.program_id(0)
    t = tl.program_id(1)
    g = tl.arange(0, 64)
    e = tl.arange(0, 32)
    j = tl.arange(0, 16)
    x = tl.load(x_ptr + row * n_cols + t * 2048 + g[:, None] * 32 + e[None, :]).to(
        tl.float32
    )
    amax = tl.max(tl.abs(x), axis=1)
    s16 = (amax / 7.0).to(tl.float16)
    s = s16.to(tl.float32)
    safe = tl.where(s > 0, s, 1.0)
    q = tl.floor(x / safe[:, None] + 0.5)
    q = tl.minimum(tl.maximum(q, -8.0), 7.0) + 8.0
    qr = tl.reshape(q.to(tl.uint8), (64, 16, 2))
    lo, hi = tl.split(qr)
    tl.store(
        q_ptr + row * (n_cols // 2) + t * 1024 + g[:, None] * 16 + j[None, :],
        lo | (hi << 4),
    )
    tl.store(s_ptr + row * (n_cols // 32) + t * 64 + g, s16)


@triton.jit
def _dq4_add(qa_ptr, sa_ptr, qb_ptr, sb_ptr, out_ptr, n_cols: tl.constexpr):
    row = tl.program_id(0)
    t = tl.program_id(1)
    g = tl.arange(0, 64)
    e = tl.arange(0, 32)
    j = tl.arange(0, 16)
    qoff = row * (n_cols // 2) + t * 1024 + g[:, None] * 16 + j[None, :]
    soff = row * (n_cols // 32) + t * 64 + g
    a = tl.load(qa_ptr + qoff)
    sa = tl.load(sa_ptr + soff).to(tl.float32)
    # The peer's payload was written by a copy engine: read it past the caches.
    b = tl.load(qb_ptr + qoff, cache_modifier=".cv")
    sb = tl.load(sb_ptr + soff, cache_modifier=".cv").to(tl.float32)
    va = (
        tl.reshape(
            tl.join((a & 0xF).to(tl.float32) - 8.0, (a >> 4).to(tl.float32) - 8.0),
            (64, 32),
        )
        * sa[:, None]
    )
    vb = (
        tl.reshape(
            tl.join((b & 0xF).to(tl.float32) - 8.0, (b >> 4).to(tl.float32) - 8.0),
            (64, 32),
        )
        * sb[:, None]
    )
    tl.store(
        out_ptr + row * n_cols + t * 2048 + g[:, None] * 32 + e[None, :],
        (va + vb).to(tl.bfloat16),
    )


@triton.jit(do_not_specialize=["seq"])
def _put_seq(cell_ptr, seq):
    tl.store(cell_ptr, seq)


@triton.jit(do_not_specialize=["expect", "spins"])
def _wait(flag_ptr, expect, dbg_ptr, spins):
    """Poll the local flag until it equals ``expect`` or ``spins`` polls passed
    (about 120 ns each); dbg[0] counts timeouts (cumulative), dbg[1] holds the
    polls of the last wait.

    The poll is a vector load with the .cv modifier. ``tl.load(volatile=True)``
    of this uniform address compiles to a scalar load hoisted out of the loop
    (``s_load_dword``, never re-read), which ends only when the cap runs out.
    """
    v = tl.load(flag_ptr, cache_modifier=".cv")
    i = 0
    while (v != expect) & (i < spins):
        v = tl.load(flag_ptr, cache_modifier=".cv")
        i += 1
    if v != expect:
        tl.atomic_add(dbg_ptr, 1)
    tl.store(dbg_ptr + 1, i)


@triton.jit
def _checksum(x_ptr, n_elem, acc_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offs, mask=offs < n_elem, other=0).to(tl.int64)
    tl.atomic_add(acc_ptr, tl.sum(v * ((offs % 65521) + 1), axis=0))


def payload_bytes(n: int, hidden: int) -> int:
    """n rows of nibbles (hidden / 2 bytes) and fp16 group scales (hidden / 16)."""
    return n * (hidden // 2 + hidden // 16)


def _share(t: torch.Tensor):
    return t.untyped_storage()._share_cuda_()


def _open_peer(handle, nbytes: int) -> torch.Tensor:
    storage = torch.UntypedStorage._new_shared_cuda(*handle)
    return torch.empty(0, dtype=torch.uint8, device=f"cuda:{handle[0]}").set_(
        storage, 0, (nbytes,)
    )


class SdmaAllReduce:
    """One rank's side of the transport. Build it with
    :func:`create_sdma_all_reduce`, which also exchanges the buffers and runs
    the self-test."""

    def __init__(
        self,
        hidden: int,
        max_tokens: int,
        device: torch.device,
        spins: int,
        check: bool = False,
        exact: bool = False,
    ):
        if hidden % TILE:
            raise ValueError(f"hidden {hidden} is not a multiple of {TILE}")
        self.hidden = hidden
        self.max_tokens = max_tokens
        self.spins = spins
        self.check = check
        self.exact = exact
        self.device = device
        self.me = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self.disabled = False
        self._count = 0
        nbytes = max_tokens * hidden * 2 if exact else payload_bytes(max_tokens, hidden)
        with torch.cuda.device(self.me):
            self.recv = torch.zeros(RING, nbytes, dtype=torch.uint8, device=device)
            self.flags = torch.zeros(RING, dtype=torch.int32, device=device)
            self.send = torch.empty(nbytes, dtype=torch.uint8, device=device)
            self.seq_cell = torch.zeros(1, dtype=torch.int32, device=device)
            self.dbg = torch.zeros(2, dtype=torch.int32, device=device)
            self.acc = torch.zeros(1, dtype=torch.int64, device=device)
            self._dbg_host = torch.zeros(2, dtype=torch.int32).pin_memory()
            self._acc_host = torch.zeros(1, dtype=torch.int64).pin_memory()
        self._health_event: Optional[torch.cuda.Event] = None
        self._timeouts_seen = 0
        self.peer_recv = self.peer_flags = self.peer = self.dst_stream = None
        # Set by pick_comm_stream.
        self.comm_stream: Optional[torch.cuda.Stream] = None

    # ---- buffer exchange
    def handles(self) -> tuple:
        return (_share(self.recv), _share(self.flags))

    def open_peer(self, handles: tuple) -> None:
        h_recv, h_flags = handles
        self.peer = h_recv[0]
        self.peer_recv = _open_peer(h_recv, self.recv.numel()).view(RING, -1)
        self.peer_flags = _open_peer(h_flags, self.flags.numel() * 4).view(torch.int32)
        self.dst_stream = torch.cuda.Stream(device=self.peer)

    def warmup(self) -> None:
        """Compile every kernel on local buffers, so that the first exchange
        does not wait for a rank that is still compiling."""
        h = self.hidden
        x = torch.zeros(1, h, dtype=torch.bfloat16, device=self.device)
        out = torch.empty_like(x)
        q, s = self._payload_views(self.send, 1)
        _q4[(1, h // TILE)](x, q, s, n_cols=h)
        _put_seq[(1,)](self.seq_cell, 1)
        self.flags[:1].fill_(1)
        _wait[(1,)](self.flags, 1, self.dbg, self.spins)
        _dq4_add[(1, h // TILE)](
            q, s, *self._payload_views(self.recv[0], 1), out, n_cols=h
        )
        if self.check:
            _checksum[(1,)](out.view(torch.int16).view(-1), h, self.acc, BLOCK=4096)
        torch.cuda.synchronize(self.device)
        self.flags.zero_()
        self.dbg.zero_()
        self.acc.zero_()

    def _payload_views(self, buf: torch.Tensor, n: int):
        """(nibbles, fp16 scales) of an n-row payload at the start of ``buf``."""
        nib = n * (self.hidden // 2)
        return buf[:nib], buf[nib : payload_bytes(n, self.hidden)].view(torch.float16)

    # ---- the stream the all-reduces run on
    def _runs_concurrently(
        self, compute: torch.cuda.Stream, comm: torch.cuda.Stream
    ) -> bool:
        """True if a tiny kernel on ``comm`` completes while a ~20 ms spin on
        ``compute`` is still running (on one hardware queue it runs after it)."""
        with torch.cuda.stream(compute):
            torch.cuda._sleep(OVERLAP_PROBE_CYCLES)
        with torch.cuda.stream(comm):
            _put_seq[(1,)](self.seq_cell, 1)
            done = torch.cuda.Event()
            done.record(comm)
        time.sleep(0.004)
        ok = done.query()
        compute.synchronize()
        comm.synchronize()
        return ok

    def pick_comm_stream(self, compute: torch.cuda.Stream) -> bool:
        """Set ``self.comm_stream`` to the first of OVERLAP_CANDIDATES fresh
        streams that runs concurrently with ``compute``; False if none does."""
        for i in range(OVERLAP_CANDIDATES):
            candidate = torch.cuda.Stream(device=self.device)
            if self._runs_concurrently(compute, candidate):
                self.comm_stream = candidate
                logger.info(
                    "copy-engine all-reduce: comm stream candidate %d of %d runs "
                    "concurrently with the compute stream",
                    i + 1,
                    OVERLAP_CANDIDATES,
                )
                return True
        return False

    # ---- the all-reduce
    def supports(self, x: torch.Tensor) -> bool:
        return (
            not self.disabled
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and x.shape[1] == self.hidden
            and 0 < x.shape[0] <= self.max_tokens
            and x.is_contiguous()
            and x.device.index == self.me
        )

    def _peer_copy(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        with (
            torch.cuda.device(self.peer),
            torch.cuda.stream(self.dst_stream),
            torch.cuda.device(self.me),
        ):
            dst.copy_(src, non_blocking=True)

    def _exchange(self, nbytes: int, src: torch.Tensor) -> tuple[int, int]:
        """Steps 2-4 of the protocol for one all-reduce: send ``src[:nbytes]``,
        then wait for the peer's payload. Returns (slot, sequence number)."""
        self._count += 1
        slot = self._count % RING
        expect = self._count % SEQ_MOD + 1
        self._peer_copy(self.peer_recv[slot, :nbytes], src[:nbytes])
        _put_seq[(1,)](self.seq_cell, expect)
        self._peer_copy(self.peer_flags[slot : slot + 1], self.seq_cell)
        _wait[(1,)](self.flags[slot:], expect, self.dbg, self.spins)
        return slot, expect

    def all_reduce(
        self, x: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """out = deq(q(x of this rank)) + deq(q(x of the peer)), enqueued on the
        current stream. The caller checks :meth:`supports` first."""
        n, h = x.shape
        if out is None:
            out = torch.empty_like(x)
        if self.exact:
            slot, _ = self._exchange(n * h * 2, x.view(torch.uint8).view(-1))
            peer = self.recv[slot, : n * h * 2].view(torch.bfloat16).view(n, h)
            out.copy_(x.float() + peer.float())
        else:
            q, s = self._payload_views(self.send, n)
            _q4[(n, h // TILE)](x, q, s, n_cols=h)
            slot, _ = self._exchange(payload_bytes(n, h), self.send)
            _dq4_add[(n, h // TILE)](
                q, s, *self._payload_views(self.recv[slot], n), out, n_cols=h
            )
        if self.check:
            flat = out.view(torch.int16).view(-1)
            _checksum[(triton.cdiv(flat.numel(), 4096),)](
                flat, flat.numel(), self.acc, BLOCK=4096
            )
        return out

    # ---- health: cumulative wait timeouts and the check-mode output checksum
    def record_health(self) -> None:
        """Enqueue a copy of the counters to pinned host memory on the current
        stream (no sync); :meth:`poll_health` reads it."""
        self._dbg_host.copy_(self.dbg, non_blocking=True)
        self._acc_host.copy_(self.acc, non_blocking=True)
        self._health_event = torch.cuda.Event()
        self._health_event.record()

    def poll_health(self) -> Optional[tuple[int, int, int]]:
        """(new wait timeouts since the last poll and the checksum of all
        outputs, both as of the last :meth:`record_health`; all-reduces issued
        so far), or None if nothing was recorded. Blocks until that copy is
        done."""
        if self._health_event is None:
            return None
        self._health_event.synchronize()
        self._health_event = None
        timeouts = int(self._dbg_host[0])
        new, self._timeouts_seen = timeouts - self._timeouts_seen, timeouts
        return new, int(self._acc_host[0]), self._count


def _gather(obj, group) -> list:
    gathered = [None] * WORLD_SIZE
    dist.all_gather_object(gathered, obj, group=group)
    return gathered


def _selftest(sdma: SdmaAllReduce, group) -> Optional[str]:
    """None if this rank saw a correct exchange, else a description. The data
    is regenerated from seeds so each rank can form the exact sum; the ranks'
    outputs are compared by checksum. 16 all-reduces back to back reuse the
    ring four times."""
    rank = dist.get_rank(group)
    dev = sdma.device
    sizes = [1, 7, 777, 4096, min(sdma.max_tokens, 8748), 5]
    sizes += [min(sdma.max_tokens, 17496), 2048]
    sizes += sizes[::-1]

    def data(k: int, r: int) -> torch.Tensor:
        g = torch.Generator(device=dev).manual_seed(7919 * k + 31 * r + 5)
        x = torch.randn(sizes[k], sdma.hidden, device=dev, generator=g)
        col = torch.exp(torch.randn(sdma.hidden, device=dev, generator=g) * 0.8)
        return (x * col).to(torch.bfloat16)

    problems, sums, outs = [], None, []
    spins, sdma.spins = sdma.spins, min(sdma.spins, SELFTEST_SPINS)
    try:
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            outs = [sdma.all_reduce(data(k, rank)) for k in range(len(sizes))]
        stream.synchronize()
        sums = []
        for o in outs:
            v = o.view(torch.int16).to(torch.int64)
            idx = torch.arange(v.numel(), device=dev, dtype=torch.int64).view_as(v)
            sums.append((int(v.sum()), int((v * (idx % 65521 + 1)).sum())))
    except Exception as e:  # the peer waits in the gather below
        problems.append(f"exchange: {e!r}")
    sdma.spins = spins
    gathered = _gather(sums, group)
    if problems:
        return "; ".join(problems)
    if any(g is None for g in gathered):
        return "the peer rank's exchange failed"
    if int(sdma.dbg[0]) != 0:
        problems.append(f"{int(sdma.dbg[0])} wait timeouts")
    if any(g != sums for g in gathered):
        problems.append("outputs differ between ranks")
    # INT4 measures 0.12-0.16 relative L2 on this data, bf16 transport < 0.01.
    max_rel = 0.02 if sdma.exact else 0.35
    for k, o in enumerate(outs):
        if not bool(torch.isfinite(o).all()):
            problems.append(f"non-finite output at all-reduce {k}")
            break
        exact = data(k, 0).float() + data(k, 1).float()
        rel = float((o.float() - exact).norm() / exact.norm())
        if rel > max_rel:
            problems.append(
                f"all-reduce {k} ({sizes[k]} rows): relative L2 error {rel:.3f}"
            )
            break
    sdma.dbg.zero_()
    sdma.acc.zero_()
    sdma._timeouts_seen = 0
    return "; ".join(problems) or None


def create_sdma_all_reduce(
    group,
    device: torch.device,
    hidden: int,
    max_tokens: Optional[int] = None,
    spins: Optional[int] = None,
    check: Optional[bool] = None,
    exact: Optional[bool] = None,
) -> Optional[SdmaAllReduce]:
    """Collective over ``group`` (a two-rank CPU group): this rank's transport
    once every rank has it initialized, connected and self-tested, else None on
    every rank. Unset arguments come from the SGLANG_ROCM_SDMA_ALL_REDUCE_*
    environment variables. Never raises."""
    if dist.get_world_size(group) != WORLD_SIZE:
        # The same answer on every rank, so returning before any collective is safe.
        logger.warning(
            "copy-engine all-reduce is for a %d-rank group, not %d: not created",
            WORLD_SIZE,
            dist.get_world_size(group),
        )
        return None
    max_tokens = max_tokens or envs.SGLANG_ROCM_SDMA_ALL_REDUCE_MAX_TOKENS.get()
    spins = spins or envs.SGLANG_ROCM_SDMA_ALL_REDUCE_SPINS.get()
    check = envs.SGLANG_ROCM_SDMA_ALL_REDUCE_CHECK.get() if check is None else check
    exact = envs.SGLANG_ROCM_SDMA_ALL_REDUCE_EXACT.get() if exact is None else exact
    rank = dist.get_rank(group)
    sdma, err, handles = None, None, None
    try:
        sdma = SdmaAllReduce(hidden, max_tokens, device, spins, check, exact)
        sdma.warmup()
        handles = sdma.handles()
    except Exception as e:  # reported to every rank below
        err = f"init: {e!r}"
    # Phase 1: every rank reports its buffers or its error.
    reports = _gather((err, handles), group)
    if any(r[0] for r in reports):
        logger.warning(
            "copy-engine all-reduce unavailable, using the stock all-reduce: %s",
            [r[0] for r in reports],
        )
        return None
    # Phase 2: every rank opens the peer's buffers.
    verdict = None
    try:
        sdma.open_peer(reports[1 - rank][1])
    except Exception as e:  # reported to every rank below
        verdict = f"connect: {e!r}"
    verdicts = _gather(verdict, group)
    if any(verdicts):
        logger.warning(
            "copy-engine all-reduce could not connect to the peer, using the "
            "stock all-reduce: %s",
            verdicts,
        )
        return None
    # Phase 3: the self-test (every rank reaches its gather), then the verdicts.
    try:
        verdict = _selftest(sdma, group)
    except Exception as e:  # only reachable after the inner gather
        verdict = f"self-test: {e!r}"
    verdicts = _gather(verdict, group)
    if any(verdicts):
        logger.warning(
            "copy-engine all-reduce failed its self-test, using the stock "
            "all-reduce: %s",
            verdicts,
        )
        return None
    logger.info(
        "copy-engine all-reduce ready: hidden %d, up to %d rows per all-reduce, "
        "ring %d, %d spins%s%s",
        hidden,
        max_tokens,
        RING,
        spins,
        ", check mode" if check else "",
        ", exact bf16 transport" if exact else "",
    )
    return sdma
