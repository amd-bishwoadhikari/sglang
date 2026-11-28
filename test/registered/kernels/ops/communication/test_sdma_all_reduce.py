"""Copy-engine (SDMA) all-reduce of a two-rank group (sdma_all_reduce.py).

Two processes, one GPU each, a gloo group, no server. Every two-rank case runs
under a hard timeout: a hang is a failure.

  normal        create (self-test included), then rounds of 16 all-reduces of
                different sizes back to back on one side stream (the ring is
                reused four times) plus four one at a time: outputs bit-identical
                on both ranks, finite, close to the exact sum, no wait timeouts,
                equal non-zero check-mode checksums
  exact         the bf16 transport: error is the bf16 rounding of the sum only
  bad-hidden    an unsupported hidden size on both ranks: None on both ranks
  bad-hidden-1  the same on rank 1 only: None on BOTH ranks (the failing rank
                still takes part in the collectives)
  corrupt-1     rank 1 returns garbage during the self-test: None on both ranks
  timeout       rank 1 stalls ~1.5 s before one all-reduce with a tiny wait cap:
                exactly one timeout is reported on rank 0 and none on rank 1
  pick          pick_comm_stream accepts a fresh stream, rejects the compute
                stream itself, and the chosen stream carries a correct
                all-reduce while the compute stream spins
"""

import multiprocessing as mp
import queue
import socket
import sys
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators import sdma_all_reduce
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=120, stage="base-a-sgl-kernel-unit", runner_config="2-gpu-amd")

HIDDEN = 6144
MAX_TOKENS = 24576
SIZES = [17496, 8748, 4000, 123, 12247, 5249, 2048, 17496, 1, 16, 8748, 9000]
SIZES += [4096, 777, 17496, 6144]
ROUNDS = 3
TIMEOUT_S = 300
# INT4 measures 0.12-0.16 relative L2 on heavy-tailed partial sums; a transport
# that dropped the peer's payload would be near 0.7.
INT4_MAX_REL_L2 = 0.2
EXACT_MAX_REL_L2 = 0.01

# Validated on gfx950 only; the scheduled AMD CI runs this stage on gfx942.
requires_two_gfx95_gpus = pytest.mark.skipif(
    not (
        is_hip()
        and torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
        and is_gfx95_supported()
    ),
    reason="needs two gfx95 GPUs",
)


def _open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _data(n: int, rank: int, it: int, k: int, dev) -> torch.Tensor:
    """Per-rank heavy-tailed partial sums: column and row scales, spikes."""
    g = torch.Generator(device=dev).manual_seed(1000 * it + 17 * k + rank)
    x = torch.randn(n, HIDDEN, device=dev, generator=g)
    col_gen = torch.Generator(device=dev).manual_seed(5)
    col = torch.exp(torch.randn(HIDDEN, device=dev, generator=col_gen) * 0.8)
    x = x * col[None, :] * torch.exp(torch.randn(n, 1, device=dev, generator=g) * 0.5)
    x[:, ::701] *= 12.0
    return x.to(torch.bfloat16)


def _rel_l2(out: torch.Tensor, n: int, it: int, k: int, dev) -> float:
    exact = _data(n, 0, it, k, dev).float() + _data(n, 1, it, k, dev).float()
    return float((out.float() - exact).norm() / exact.norm())


def _checksum(t: torch.Tensor) -> int:
    v = t.view(torch.int16).to(torch.int64)
    idx = torch.arange(v.numel(), device=v.device, dtype=torch.int64).view_as(v)
    return int((v * (idx % 65521 + 1)).sum())


def _gather(obj) -> list:
    out = [None, None]
    dist.all_gather_object(out, obj)
    return out


def _create(rank: int, dev, mode: str):
    hidden = (
        100
        if mode == "bad-hidden" or (mode == "bad-hidden-1" and rank == 1)
        else HIDDEN
    )
    if mode == "corrupt-1" and rank == 1:
        # A garbage exchange during the self-test only.
        with patch.object(
            sdma_all_reduce.SdmaAllReduce,
            "all_reduce",
            lambda self, x, out=None: torch.zeros_like(x),
        ):
            return sdma_all_reduce.create_sdma_all_reduce(
                dist.group.WORLD, dev, hidden, MAX_TOKENS, check=True
            )
    return sdma_all_reduce.create_sdma_all_reduce(
        dist.group.WORLD, dev, hidden, MAX_TOKENS, check=True, exact=mode == "exact"
    )


def _run_rounds(sd, rank: int, dev) -> dict:
    res = dict(mismatch=0, nan=0, ars=0, max_rel_l2=0.0)
    side = torch.cuda.Stream(device=dev)  # stands for the TBO comm stream
    for it in range(ROUNDS):
        xs = [_data(n, rank, it, k, dev) for k, n in enumerate(SIZES)]
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda._sleep(int(0.5e6 * (1 + (it * 7 + rank * 3) % 5)))  # rank skew
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            outs = [sd.all_reduce(x) for x in xs]
        side.synchronize()
        gathered = _gather([_checksum(o) for o in outs])
        for k, o in enumerate(outs):
            res["ars"] += 1
            res["mismatch"] += int(gathered[0][k] != gathered[1][k])
            res["nan"] += int(not bool(torch.isfinite(o).all()))
            rel = _rel_l2(o, SIZES[k], it, k, dev)
            res["max_rel_l2"] = max(res["max_rel_l2"], rel)
        for k in (0, 3, 8, 12):  # one at a time
            torch.cuda.synchronize()
            dist.barrier()
            with torch.cuda.stream(side):
                o = sd.all_reduce(xs[k])
            side.synchronize()
            gathered = _gather(_checksum(o))
            res["ars"] += 1
            res["mismatch"] += int(gathered[0] != gathered[1])
    with torch.cuda.stream(side):
        sd.record_health()
    side.synchronize()
    health = sd.poll_health()
    res["new_timeouts"] = health[0]
    res["checksum"] = health[1]
    res["checksums_equal"] = len(set(g[1] for g in _gather(health))) == 1
    return res


def _run_timeout(sd, rank: int, dev) -> dict:
    sd.spins = 2000
    x = _data(8748, rank, 0, 0, dev)
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 1:
        torch.cuda._sleep(int(3e9))  # ~1.5 s of GPU time before this rank sends
    sd.all_reduce(x)
    sd.record_health()
    torch.cuda.synchronize()
    return {"new_timeouts": sd.poll_health()[0]}


def _run_pick(sd, rank: int, dev) -> dict:
    compute = torch.cuda.current_stream()
    res = {
        "picked": sd.pick_comm_stream(compute),
        # Negative control: a kernel queued behind the spin on the same stream.
        "same_stream_concurrent": sd._runs_concurrently(compute, compute),
    }
    dist.barrier()
    x = _data(8748, rank, 0, 0, dev)
    torch.cuda.synchronize()
    torch.cuda._sleep(int(2e7))  # the compute stream is busy meanwhile
    with torch.cuda.stream(sd.comm_stream):
        out = sd.all_reduce(x)
    sd.comm_stream.synchronize()
    res["finite"] = bool(torch.isfinite(out).all())
    res["rel_l2"] = _rel_l2(out, 8748, 0, 0, dev)
    return res


def _worker(rank: int, mode: str, port: int, results) -> None:
    try:
        dev = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(dev)
        dist.init_process_group(
            "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
        )
        sd = _create(rank, dev, mode)
        res = {"created": sd is not None}
        if sd is not None:
            if mode in ("normal", "exact"):
                res.update(_run_rounds(sd, rank, dev))
            elif mode == "timeout":
                res.update(_run_timeout(sd, rank, dev))
            elif mode == "pick":
                res.update(_run_pick(sd, rank, dev))
        dist.barrier()
        dist.destroy_process_group()
        results.put((rank, res))
    except BaseException as e:  # reported to the launcher
        results.put((rank, {"error": repr(e)}))
        raise


def _run_two_ranks(mode: str) -> dict:
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    port = _open_port()
    procs = [ctx.Process(target=_worker, args=(r, mode, port, results)) for r in (0, 1)]
    for p in procs:
        p.start()
    out = {}
    try:
        while len(out) < 2:
            rank, res = results.get(timeout=TIMEOUT_S)
            out[rank] = res
    except queue.Empty:
        pytest.fail(f"mode {mode}: hang or crash, got {out}")
    finally:
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.kill()
    for rank, res in out.items():
        assert "error" not in res, f"rank {rank}: {res['error']}"
    return out


@requires_two_gfx95_gpus
@pytest.mark.parametrize("mode", ["normal", "exact"])
def test_rounds_are_exact_across_ranks(mode):
    out = _run_two_ranks(mode)
    max_rel = EXACT_MAX_REL_L2 if mode == "exact" else INT4_MAX_REL_L2
    for rank, res in out.items():
        assert res["created"], rank
        assert res["ars"] == ROUNDS * (len(SIZES) + 4), res
        assert res["mismatch"] == 0, res
        assert res["nan"] == 0, res
        assert res["new_timeouts"] == 0, res
        assert res["checksum"] != 0, res  # check mode summed every output
        assert res["checksums_equal"], res
        assert res["max_rel_l2"] < max_rel, res


@requires_two_gfx95_gpus
@pytest.mark.parametrize("mode", ["bad-hidden", "bad-hidden-1", "corrupt-1"])
def test_failure_on_any_rank_disables_on_every_rank(mode):
    out = _run_two_ranks(mode)
    assert [out[r]["created"] for r in (0, 1)] == [False, False], out


@requires_two_gfx95_gpus
def test_wait_timeout_is_counted_on_the_waiting_rank():
    out = _run_two_ranks("timeout")
    assert [out[r]["created"] for r in (0, 1)] == [True, True], out
    assert [out[r]["new_timeouts"] for r in (0, 1)] == [1, 0], out


@requires_two_gfx95_gpus
def test_pick_comm_stream():
    out = _run_two_ranks("pick")
    for rank, res in out.items():
        assert res["created"] and res["picked"], (rank, res)
        assert not res["same_stream_concurrent"], (rank, res)
        assert res["finite"], (rank, res)
        assert res["rel_l2"] < INT4_MAX_REL_L2, (rank, res)


def test_unsupported_hidden_raises_before_allocating():
    with pytest.raises(ValueError, match="multiple of 2048"):
        sdma_all_reduce.SdmaAllReduce(100, MAX_TOKENS, torch.device("cpu"), 1)


def test_non_two_rank_group_returns_none_without_collectives():
    """Every rank sees the same world size, so all return before any gather."""
    for world_size in (1, 4, 8):
        with (
            patch.object(
                sdma_all_reduce.dist, "get_world_size", return_value=world_size
            ),
            patch.object(
                sdma_all_reduce.dist,
                "all_gather_object",
                side_effect=AssertionError("collective reached"),
            ),
            patch.object(
                sdma_all_reduce,
                "SdmaAllReduce",
                side_effect=AssertionError("transport built"),
            ),
        ):
            assert (
                sdma_all_reduce.create_sdma_all_reduce(
                    object(), torch.device("cpu"), HIDDEN
                )
                is None
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
