"""Read-only native-tick capture and paired behavioral tests of fourth-position errors."""
import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .fourth_hop import follow
from weave.cortex import WeaveCortex, WeaveCortexConfig

PAD, POS, LENGTH, VOCAB = 1, 85, 128, 288
ARMS = ("cortex_v33_T4", "pure_v2_orig_T3")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def source(root, c):
    arm, seed, scale = c["arm"], c["seed"], c["scale"]
    if seed != 2026:
        folder = f"replica_{seed}"
    else:
        folder = ("shard_pure" if arm == ARMS[1] else
                  "shard_other" if scale == "1M" else "shard_v33_ndp")
    return root / folder / f"{arm}_{scale}_seed{seed}" / "ckpt_final.pt"


def prepare(raw, c):
    """Three graph versions x two original starts. Add other two starts for controls."""
    seed = c["seed"]
    key = f'{c["arm"]}_{c["scale"]}_{seed}_final'
    def combine(name, which):
        a, b = [raw[f"{name}_j{j}{which}"].reshape(256, 4, 4, -1)[:, :, 3] for j in (2, 3)]
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        return np.concatenate([a, b[:, 2:]], 1).reshape(768, 2, -1).astype(np.int64)
    orig = combine(seed, "_x")
    y = combine(seed, "_answer").squeeze(2)
    old = combine(key, "").squeeze(2)
    require((orig[:, :, 83] == 204).all(), "expected k=4")
    np.testing.assert_array_equal(orig[:, 0, :84], orig[:, 1, :84])
    np.testing.assert_array_equal(orig[:, 0, 85], orig[:, 1, 85])
    src, dst = orig[:, 0, 1:81:4], orig[:, 0, 3:81:4]
    starts = src[(src[:, :, None] != dst[:, None]).all(2)].reshape(768, 4)
    extra = starts[(starts[:, :, None] != orig[:, None, :, 84]).all(2)].reshape(768, 2)
    x = np.repeat(orig[:, :1], 4, axis=1)
    x[:, 1] = orig[:, 1]
    x[:, 2:, 84] = extra
    paths = follow(x)
    require((np.diff(np.sort(paths.reshape(768, 24), axis=1), axis=1) > 0).all(), "shared node")
    np.testing.assert_array_equal(paths[:, :2, 4], y)
    return x, paths, old


@contextmanager
def tap(ticks):
    """Observe the actual Python reference frame, without changing any model tensors."""
    code = WeaveCortex._forward_reference_impl.__code__
    lines, offset = inspect.getsourcelines(code)
    hit, = [offset+i for i, line in enumerate(lines)
            if line.strip() == "volt_s = volt_s + v_tick * ph.unsqueeze(1)"]
    def local(frame, event, arg):
        if event == "line" and frame.f_lineno == hit:
            f = frame.f_locals
            ticks.append((f["tick"], *(f[k][POS::LENGTH].detach().clone()
                                       for k in ("v_grown", "v_tick", "ph"))))
        return local
    def call(frame, event, arg):
        return local if frame.f_code is code else None
    current = sys.gettrace()
    require(current is None, "cannot share tracing with debugger")
    try:
        sys.settrace(call)
        yield
    finally:
        sys.settrace(current)


@torch.no_grad()
def forward(model, x, batch, traced=False):
    require(x.ndim == 2 and x.shape[1] == POS+1, "only prefixes allowed")
    # Pad every row after the prediction position. No gold answers enter this function.
    xb = torch.full((len(x), LENGTH), PAD, dtype=torch.long, device="cuda")
    xb[:, :POS+1] = torch.as_tensor(x, device="cuda")
    zs, vs, ps, gs = [], [], [], []
    for chunk in xb.split(batch):
        calls = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if traced:
                with tap(calls):
                    out = model(chunk)
            else:
                out = model(chunk)
        z = out[0][:, POS].float().clone()
        if traced:
            require([a[0] for a in calls] == list(range(model.cfg.max_ticks)), "bad tick order")
            g, v, p = [torch.stack([a[i] for a in calls], 1) for i in range(1, 4)]
            agg = torch.zeros_like(z)
            for i in range(v.shape[1]):
                agg = agg + v[:, i] * p[:, i, None]
            cap = model.cfg.logit_reversal_softcap
            calc = cap * torch.tanh(agg / cap) if cap > 0 else agg
            torch.testing.assert_close(calc, z, atol=1.e-5, rtol=1.e-6)
            torch.testing.assert_close(p.sum(1), torch.ones_like(p[:, 0]))
            vs.append(v)
            gs.append(g)
            ps.append(p)
        zs.append(z)
    result = {}
    for name, seq in zip(("z", "v", "ph", "g"), (zs, vs, ps, gs)):
        if seq:
            value = torch.cat(seq).cpu().numpy()
            require(np.isfinite(value).all(), "nonfinite "+name)
            result[name] = value
    return result


def relabel(x, paths, shift):
    """Permute only the four depth-four labels in the entire serialized graph."""
    labels = paths[:, :, 4]
    repl = np.roll(labels, -shift, axis=1)
    lut = np.broadcast_to(np.arange(VOCAB), (len(x), VOCAB)).copy()
    rows = np.arange(len(x))
    lut[rows[:, None], labels] = repl
    q = lut[rows[:, None, None], x[:, :2]]
    np.testing.assert_array_equal(follow(q)[:, :, 4], repl[:, :2])
    require(((q != x[:, :2]).sum(-1) == 8).all(), "rename altered other nodes")
    return q


def snapshot(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_one(args, raw, c):
    t = time.perf_counter()
    path = source(args.root, c)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    require(ck["step"] == 4000 and ck["seed"] == c["seed"] and ck["scale"] == c["scale"]
            and ck["arm"] == c["arm"], "wrong checkpoint")
    model = WeaveCortex(WeaveCortexConfig(**ck["meta"]["config"]))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    before = snapshot(model)
    model.cuda()
    x, paths, pred = prepare(raw, c)
    # In each world query all four source nodes, without identifying any candidate answers.
    result = forward(model, x.reshape(-1, 86), args.batch, traced=True)
    data = {k: v.reshape(768, 4, *v.shape[1:]) for k, v in result.items()}
    archive_match = data["z"][:, :2].argmax(-1) == pred
    require(archive_match.all(), f"archived top-1 mismatch on {(~archive_match).sum()} rows: {path}")
    # Confirm that instrumentation leaves the first batch bitwise unchanged.
    plain = forward(model, x.reshape(-1, 86)[:args.batch], args.batch)
    np.testing.assert_array_equal(result["z"][:args.batch], plain["z"])
    data.update(x=x, paths=paths, archived=pred)
    sub = x[:, :2].copy()
    sub[:, :, 84] = paths[:, :2, 1]
    sub[:, :, 83] = 203
    np.testing.assert_array_equal(follow_three(sub), paths[:, :2, 4])
    data["restart"] = forward(model, sub.reshape(-1, 86), args.batch)["z"].reshape(768, 2, -1)
    variants = [forward(model, relabel(x, paths, s).reshape(-1, 86), args.batch)["z"]
                for s in (1, 2, 3)]
    data["renamed"] = np.stack(variants, axis=1).reshape(768, 2, 3, VOCAB)
    require(before == snapshot(model.cpu()), "checkpoint changed")
    name = path.parent.name
    with (args.out/(name+".tmp")).open("wb") as f:
        np.savez_compressed(f, **data)
    (args.out/(name+".tmp")).replace(args.out/(name+".npz"))
    meta = dict(arm=c["arm"], scale=c["scale"], seed=c["seed"], n_ticks=model.cfg.max_ticks,
                cap=model.cfg.logit_reversal_softcap, checkpoint=hashlib.sha256(path.read_bytes()).hexdigest(),
                state=before, seconds=time.perf_counter()-t, matched=int(archive_match.sum()))
    (args.out/(name+".json")).write_text(json.dumps(meta, indent=2)+"\n")
    print(name, meta["matched"], "seconds", round(meta["seconds"], 2), flush=True)


def follow_three(q):
    node = q[..., 84]
    for _ in range(3):
        matched = q[..., 1:81:4] == node[..., None]
        require((matched.sum(-1) == 1).all(), "not a path")
        node = (q[..., 3:81:4] * matched).sum(-1)
    return node


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(.16)
    a.out.mkdir(exist_ok=a.resume, parents=True)
    with np.load(a.audit/"decisions.npz", allow_pickle=False) as f:
        inputs = {k: f[k] for k in f.files}
    cells = json.loads((a.audit/"audit.json").read_text())["cells"]
    for cell in sorted((c for c in cells if c["arm"] in ARMS),
                       key=lambda c: -c["final"]["other_chain_same_depth_k4"])[:a.limit]:
        stem = f'{cell["arm"]}_{cell["scale"]}_seed{cell["seed"]}'
        if a.resume and (a.out/(stem+".json")).exists() and (a.out/(stem+".npz")).exists():
            continue
        run_one(a, inputs, cell)
