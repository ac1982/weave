"""R191.08. Swap which start returns in four steps, keeping one 4-cycle and one 16-cycle."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.north_south_30m.cortex_tick_hop_matrix import (
    SYM_BASE, TAG_PTR, TOK_ARROW, TOK_SEMI, TOK_Q, HOP_BASE, TOK_EQ)


def mixed_questions(seed=19108, n=64):
    rng = np.random.default_rng(seed)
    prompts, labels = [], []
    for _ in range(n):
        nodes = rng.choice(48, 20, replace=False) + SYM_BASE
        order = rng.permutation(20)
        a, b, c = nodes[0], nodes[4], nodes[8]
        for small, large in [(a, b), (b, a)]:
            dst = np.roll(nodes, -1)
            dst[3], dst[7], dst[19] = (a, c, b) if small == a else (c, b, a)
            np.testing.assert_array_equal(np.sort(nodes), np.sort(dst))
            edges = np.column_stack((nodes, np.full(20, TOK_ARROW), dst, np.full(20, TOK_SEMI)))
            prefix = [TAG_PTR, *edges[order].flatten()]
            for start in (a, b):
                prompts.append(prefix + [TOK_Q, TAG_PTR, HOP_BASE + 4, start, TOK_EQ])
                labels.append(start if start == small else c)
            assert dst[-1] == large
    x = np.asarray(prompts).reshape(n, 2, 2, 86)
    y = np.asarray(labels).reshape(n, 2, 2)
    assert ((x[:, 0] != x[:, 1]).sum(-1) == 3).all()
    assert ((x[:, :, 0] != x[:, :, 1]).sum(-1) == 1).all()
    start = x[..., 84]
    point = start.copy()
    period = np.zeros_like(start)
    for step in range(1, 17):
        match = x[..., 1:81:4] == point[..., None]
        assert (match.sum(-1) == 1).all()
        point = (x[..., 3:81:4] * match).sum(-1)
        if step == 4:
            np.testing.assert_array_equal(y, point)
        period[(period == 0) & (point == start)] = step
    assert (period == [[4, 16], [16, 4]]).all()
    return x, y


def metrics(pred, x, y):
    ok = pred == y
    small = x[..., 84] == y
    return dict(n=len(y), small=int(ok[small].sum()), large=int(ok[~small].sum()),
                large_copied_start=int((pred == x[..., 84])[~small].sum()),
                both_starts=int(ok.all(2).sum()), both_maps=int(ok.all(1).sum()),
                all_four=int(ok.all((1, 2)).sum()))


@torch.inference_mode()
def main(args):
    from experiments.r191.transfer import ARMS, check, forward_logits
    x, y = mixed_questions()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.seed is None:
        np.savez_compressed(args.out / "questions.npz", x=x, y=y)
        return
    for arm in ARMS:
        model, info = check(args.root, arm, args.seed, args.scale)
        batches = torch.from_numpy(x.reshape(-1, 86)).split(16)
        z = torch.cat([forward_logits(model, batch)[:, -1].float() for batch in batches])
        assert z.shape == (256, 288) and torch.isfinite(z).all()
        single = forward_logits(model, batches[0][:1])[:, -1].float()
        torch.testing.assert_close(z[:1], single, rtol=.001, atol=.001)
        pred = z.argmax(-1).numpy().reshape(y.shape)
        info.update(scores=metrics(pred, x, y), raw_token_ids=pred.tolist())
        name = f"{args.scale}_{args.seed}_{arm}"
        (args.out / (name + ".json")).write_text(json.dumps(info, allow_nan=False) + "\n")
        print(name, info["scores"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=(2026, 2027, 2028))
    parser.add_argument("--scale", default="1M")
    main(parser.parse_args())
