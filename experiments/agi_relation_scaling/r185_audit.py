"""Frozen R185 exam. Run on a worker with --cell path/to/a/completed/cell."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.agi_relation_scaling import run
from experiments.agi_relation_scaling.r185 import load_checked
from experiments.r191.mixed import mixed_questions, metrics

CHAIN_SEED, RING_SEED = 185191, 185192
MODES = ("random", "forward", "reverse", "inside")


def exam(n):
    rng = np.random.default_rng(CHAIN_SEED)
    blocks, targets = [], []
    for _ in range(n):
        chains, edges = run.gen_fixed_len5_var_k_graph(rng, n_syms=run.N_SYMS)
        rand = rng.permutation(20)
        # Order the chains independently of which chain is queried.
        order = np.arange(20).reshape(4, 5)[rng.permutation(4)]
        formats = (rand, order.ravel(), order[:, ::-1].ravel(), rand)
        for i, perm in enumerate(formats):
            prefix = [run.TAG_PTR]
            for j in perm:
                a, b = edges[j]
                prefix.extend([a, run.TOK_ARROW, b, run.TOK_SEMI])
            s = int(MODES[i] == "inside")
            for k in range(1, 5):
                blocks.append(prefix + [run.TOK_Q, run.TAG_PTR, run.HOP_BASE + k,
                                        chains[0][s], run.TOK_EQ])
                targets.append(chains[0][s + k])
    x = np.asarray(blocks, dtype=np.int64).reshape(n, 4, 4, 86)
    y = np.asarray(targets, dtype=np.int64).reshape(n, 4, 4)
    np.testing.assert_array_equal(x[:, 0, :, :84], x[:, 3, :, :84])
    np.testing.assert_array_equal(y[:, 0, 1:], y[:, 3, :-1])
    point = x[..., 84].copy()
    for k in range(4):
        match = x[..., 1:81:4] == point[..., None]
        assert (match.sum(-1) == 1).all()
        point = (match * x[..., 3:81:4]).sum(-1)
        np.testing.assert_array_equal(point[:, :, k], y[:, :, k])
    u, v = mixed_questions(seed=RING_SEED, n=n)
    return x, y, u, v


@torch.no_grad()
def predict(model, x):
    # Preserve the original sequence shape and replace every suffix with padding.
    z = x.reshape(-1, 86)
    prompts = np.full((len(z), run.SEQ_LEN), run.TOK_PAD, dtype=np.int64)
    prompts[:, :86] = z
    answers = []
    for batch in torch.from_numpy(prompts).split(128):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(batch.cuda())
            logits = (out[0] if isinstance(out, tuple) else out)[:, 85]
        if logits.shape != (len(batch), run.VOCAB_SIZE) or not torch.isfinite(logits).all():
            raise ValueError("invalid exam logits")
        answers.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(answers).reshape(x.shape[:-1])


def audit(cell):
    manifest = json.loads((cell / "manifest.json").read_text())
    spec = manifest["spec"]
    arm, seed, scale = spec["arm"], spec["seed"], spec["scale"]
    x, y, u, v = exam(spec["n_eval"])
    qhash = hashlib.sha256(b"".join(a.tobytes() for a in (x, y, u, v))).hexdigest()
    nodes = {r["step"]: r for r in manifest["nodes"]}
    result = dict(spec=spec, exam_sha256=qhash, chain_seed=CHAIN_SEED,
                  ring_seed=RING_SEED, scores={})
    for stage in ("final", "first_hit"):
        step = manifest[stage]
        if step is None:
            continue
        name = f"weights/step_{step:04d}.pt"
        info = nodes[step]["files"][name]
        state = load_checked(cell / name, info)
        if state["spec"] != spec or state["step"] != step:
            raise ValueError("incorrect state")
        model, meta = run.BUILTIN_FACTORIES[arm](
            scale_tag=scale, target_params=run.SCALE_TARGETS[scale], seed=seed)
        assert meta == state["meta"]
        model.load_state_dict(state["model_state_dict"], strict=True)
        model.cuda().eval().requires_grad_(False)
        # Replay the original masked test on the restored checkpoint.
        with np.load(cell / f"preds_{stage}.npz") as raw:
            np.testing.assert_array_equal(predict(model, raw["base_x"]), raw["base_pred"])
        p, q = predict(model, x), predict(model, u)
        ok = p == y
        np.savez_compressed(cell / f"transfer_{stage}.npz", chains=x, targets=y, pred=p,
                            rings=u, ring_targets=v, ring_pred=q)
        scores = dict(step=step, weights_sha256=info["sha256"], n=len(x),
                      all_orders_12of12=int(ok[:, :3].all((1, 2)).sum()),
                      modes={key: dict(all4=int(ok[:, i].all(-1).sum()),
                                      per_hop=ok[:, i].sum(0).tolist())
                             for i, key in enumerate(MODES)},
                      mixed=metrics(q, u, v))
        result["scores"][stage] = scores
        print(cell.name, stage, scores, flush=True)
        del model, state
    run._atomic_write_json(cell / "transfer.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", type=Path, required=True)
    audit(parser.parse_args().cell)
