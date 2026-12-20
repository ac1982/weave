"""Real two-process Gloo vote on training-step health, including a failing peer."""
from datetime import timedelta
import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import train_weave_ddp as train


def run_rank(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        for failure in ("none", "grad", "ce", "ticks", "none"):
            # A real autograd/clip path with NaN on rank one only. An infinite CE is independent.
            p = torch.nn.Parameter(torch.tensor([1.0]))
            loss = (p * (float("nan") if failure == "grad" and rank == 1 else 1.0)).sum()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([p], 1.)
            ce = torch.tensor(float("inf") if failure == "ce" and rank == 0 else 1.)
            ticks = torch.tensor(float("nan") if failure == "ticks" else 2.)
            reads = []

            def observe(frame, event, fn):
                if event == "c_call" and frame.f_code is train._read_step_stats.__code__:
                    if fn.__name__ in ("item", "tolist"):
                        reads.append(fn.__name__)

            prev = sys.getprofile()
            try:
                sys.setprofile(observe)
                n, c, t, local, skip = train._read_step_stats(norm, ce, ticks, is_ddp=True)
            finally:
                sys.setprofile(prev)
            assert reads == ["tolist"], reads
            assert skip == (failure in {"grad", "ce"}), (failure, skip)
            assert local == ((failure == "grad" and rank == 1) or (failure == "ce" and rank == 0))
            assert (math.isnan(n) if math.isnan(norm) else n == float(norm))
            assert c == float(ce)
            assert (math.isnan(t) if failure == "ticks" else t == 2.)
            print(rank, failure, "local", local, "skip", skip, flush=True)
    finally:
        dist.destroy_process_group()


class StepGuard(unittest.TestCase):
    def test_local(self):
        args = torch.tensor(1.25), torch.tensor(4.5), torch.tensor(3.)
        self.assertEqual(train._read_step_stats(*args, is_ddp=False), (1.25, 4.5, 3., False, False))
        self.assertEqual(train._read_step_stats(args[0], -args[1] / 0., args[2], is_ddp=False)[3:],
                         (True, True))

    def test_two_rank_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(run_rank, args=((Path(tmp) / "rendezvous").as_uri(),), nprocs=2)


if __name__ == "__main__":
    unittest.main()
