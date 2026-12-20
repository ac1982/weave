"""R185.02–04. One CUDA worker per cell. Restart with the same command and output root."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from experiments.agi_relation_scaling import run
from weave.optim.muon_hybrid import export_hybrid_optimizer_state, load_hybrid_optimizer_state

ARMS = ("cortex_v33_T4", "moderngpt", "north_dp")


class RestartTest(Exception):
    """Only used by QA to force a fresh model, optimizer and deserialization."""


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return {"bytes": path.stat().st_size, "sha256": h.hexdigest()}


def load_checked(path, expected):
    if fingerprint(path) != expected:
        raise ValueError(f"checkpoint checksum mismatch {path}")
    return torch.load(path, weights_only=True, map_location="cpu")


def publish(path, payload):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    info = fingerprint(tmp)
    # Check both archives before publishing the commit record for this step.
    reloaded = torch.load(tmp, weights_only=True, map_location="cpu")
    if reloaded["step"] != payload["step"] or reloaded["spec"] != payload["spec"]:
        raise ValueError(f"failed to reload {path}")
    tmp.replace(path)
    return info


class Journal:
    def __init__(self, spec, smoke=False):
        self.spec = spec
        self.smoke = smoke

    def record(self, step):
        rec = json.loads((self.root / f"nodes/step_{step:04d}.json").read_text())
        if rec["spec"] != self.spec or rec["step"] != step:
            raise ValueError("mismatched experiment or training data")
        return rec

    def weights(self, step):
        path = f"weights/step_{step:04d}.pt"
        return load_checked(self.root / path, self.record(step)["files"][path])

    def open(self, root, model, opt, meta, device):
        self.root, self.meta = root, meta
        for name in ("weights", "resume", "nodes"):
            (root / name).mkdir(exist_ok=True)
        records = sorted((root / "nodes").glob("step_*.json"))
        if not records:
            return None
        step = int(records[-1].stem.split("_")[-1])
        rec = self.record(step)
        path = f"resume/step_{step:04d}.pt"
        state = load_checked(root / path, rec["files"][path])
        ckpt = self.weights(step)
        for obj in (state, ckpt):
            if obj["step"] != step or obj["spec"] != self.spec:
                raise ValueError("inconsistent checkpoint pair")
        if ckpt["meta"] != meta:
            raise ValueError("architecture mismatch")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        with torch.no_grad():
            for name, buf in state["transient"].items():
                model.get_buffer(name).copy_(buf)
        load_hybrid_optimizer_state(model, opt, state["optimizer"], device)
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        progress = state["progress"]
        if (progress["curve"][-1]["step"] if progress["curve"] else 0) != step:
            raise ValueError("curve does not match checkpoint")
        print(f"[R185] resumed {root.name} at {step}", flush=True)
        return progress

    def save(self, step, model, opt, progress):
        start = time.perf_counter()
        sd = model.state_dict()
        base = {"step": step, "spec": self.spec}
        wp, rp = (f"{folder}/step_{step:04d}.pt" for folder in ("weights", "resume"))
        files = {}
        files[wp] = publish(self.root / wp, dict(
            **base, arm=self.spec["arm"], seed=self.spec["seed"], scale=self.spec["scale"],
            meta=self.meta, model_state_dict=sd))
        files[rp] = publish(self.root / rp, dict(
            **base, optimizer=export_hybrid_optimizer_state(model, opt), progress=progress,
            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
            transient={k: v for k, v in model.named_buffers() if k not in sd}))
        elapsed = round(time.perf_counter() - start, 3)
        run._atomic_write_json(self.root / f"nodes/step_{step:04d}.json",
                               dict(**base, files=files, save_and_readback_s=elapsed))
        print(f"[R185] {self.root.name} published {step} in {elapsed}s", flush=True)
        if self.smoke and step == 4:
            raise RestartTest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(2026, 2027, 2028), required=True)
    parser.add_argument("--scale", default="30M", choices=("30M", "80M"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--usd-per-hour", type=float, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not 0 < args.usd_per_hour < float("inf"):
        parser.error("CUDA and a positive hourly rate are required")
    os.umask(0o077)
    steps, every, n = (8, 4, 8) if args.smoke else (4000, 200, 256)
    out = (args.out / "qa" if args.smoke else args.out) / args.scale / f"seed{args.seed}"
    cell = out / f"{args.arm}_{args.scale}_seed{args.seed}"
    train = run._build_shared_train_stream(args.seed, steps, 64)
    dev = run._build_eval_bundle(args.seed + 333000, n)
    test = run._build_eval_bundle(args.seed + 444000, n)
    spec = dict(protocol="R185-v1", arm=args.arm, scale=args.scale, seed=args.seed,
                steps=steps, every=every, bsz=64, n_eval=n,
                train={k: v for k, v in train[-1].items() if k.endswith("_sha256")},
                dev=dev["base_sha256"], test=test["base_sha256"])
    print(json.dumps(spec), flush=True)
    journal = Journal(spec, args.smoke)
    while True:
        try:
            result = run.run_one_cell(
                args.arm, run.BUILTIN_FACTORIES[args.arm], args.scale, train, dev, test, out,
                torch.device("cuda"), seed=args.seed, steps=steps, eval_every=every,
                usd_per_hour=args.usd_per_hour, journal=journal)
            break
        except RestartTest:
            journal.smoke = False
        gc.collect()
        torch.cuda.empty_cache()
    records = [journal.record(s) for s in range(0, steps + 1, every)]
    if len(result["dev_curve"]) != len(records) - 1:
        raise ValueError("missing evaluation")
    run._atomic_write_json(cell / "manifest.json", dict(
        spec=spec, nodes=records, first_hit=result["first_hit_step"],
        confirmed=result["confirm3_step"], final=steps, torch=str(torch.__version__)))
    print(f"[R185] COMPLETE {cell} {len(records)} nodes", result["full_budget_cost"], flush=True)


if __name__ == "__main__":
    main()
