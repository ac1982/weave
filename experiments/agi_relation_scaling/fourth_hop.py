"""Decompose the fixed-depth errors. Inputs are archived predictions, no weights."""
import argparse
import json
from pathlib import Path

import numpy as np


def follow(board):
    src, dst = board[..., 1:81:4], board[..., 3:81:4]
    here = board[..., 84]
    path = [here]
    for _ in range(5):
        mask = src == here[..., None]
        if not (mask.sum(-1) == 1).all():
            raise ValueError("nonunique next node")
        here = (mask * dst).sum(-1)
        path.append(here)
    return np.stack(path, -1)


def analyze(folder):
    cells = json.loads((folder/"audit.json").read_text())["cells"]
    with np.load(folder/"decisions.npz", allow_pickle=False) as f:
        raw = {k: f[k] for k in f.files}
    runs = {}
    example = None
    for c in cells:
        if c["arm"] not in ("cortex_v33_T4", "pure_v2_orig_T3"):
            continue
        seed = c["seed"]
        k = f'{c["arm"]}_{c["scale"]}_{seed}_final'
        stats = {}
        for j in (2, 3):
            name = f"{seed}_j{j}_"
            prompts = raw[name+"x"].reshape(256, 4, 4, 86)
            truth = raw[name+"answer"].reshape(256, 4, 4)
            answers = raw[k+f"_j{j}"].reshape(256, 4, 4)
            chains = follow(prompts[:, :, 0])
            np.testing.assert_array_equal(chains[:, :, 1:5], truth)
            np.testing.assert_array_equal(answers[:, :, :3], truth[:, :, :3])
            old, new = truth[:, :2, 3], truth[:, 2:, 3]
            np.testing.assert_array_equal(old[:, ::-1], new)
            err_orig = answers[:, :2, 3] != old
            if j == 2:
                stats["orig_errors"] = int(err_orig.sum())
                if k == "cortex_v33_T4_3M_2028_final":
                    example = dict(model=k, graph_index=53, swapped_edge=j,
                                   paths=chains[53].tolist(), answers=answers[53].tolist())
            else:
                if stats["orig_errors"] != int(err_orig.sum()):
                    raise ValueError("original runs disagree")
            err = answers[:, 2:, 3] != new
            matches_old = err & (answers[:, 2:, 3] == old)
            stats[f"swap{j}_errors"] = int(err.sum())
            stats[f"swap{j}_pre_swap_target"] = int(matches_old.sum())
            stats[f"swap{j}_correct_before_and_pre_swap_target"] = int((~err_orig & matches_old).sum())
        total = stats["orig_errors"] + stats["swap2_errors"] + stats["swap3_errors"]
        if [0, 0, 0, total] != c["final"]["dedup_errors_per_k"]:
            raise ValueError("inconsistent error counts")
        stats["another_depth_four_node"] = c["final"]["other_chain_same_depth_k4"]
        runs[k] = stats
    if len(runs) != 18 or example is None:
        raise ValueError("expected all three seeds")
    totals = {key: sum(r[key] for r in runs.values()) for key in stats}
    return dict(example=example, totals=totals, per_cell=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    print(json.dumps(analyze(args.folder), indent=2))
