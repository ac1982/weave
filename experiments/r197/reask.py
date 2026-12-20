"""Frozen cross-check. Hold each image fixed and change only the question."""
from pathlib import Path
from dataclasses import replace
import argparse
import time

import numpy as np

from . import common as c


def questions(i, x, y, latent):
    query = x.copy()
    end = int(np.flatnonzero(x[0] == c.ASK)[0])
    u = query[:, 8:end]
    if i in (3, 11, 12):
        u[:, -1] ^= 1
    elif i in (5, 6):
        # Opposite cell, same training/transfer angle stratum.
        u[:, -1] = 16 + (8 - (u[:, -1]-16))
    elif i == 9:
        # Ask the switch exchanged with the target between the two videos.
        events = latent.reshape(-1, 4, 8)
        response = events[:, :, 4:]
        associations = np.einsum('ntk,ntl->nkl', events[:, :, :4], response).argmax(2)
        u[:, -1] = 12 + (associations == (y[np.arange(len(y)) ^ 1] - 20)[:, None]).argmax(1)
    elif i == 13:
        u[:, 5] = 24 + latent[:, 2] + latent[:, 3] - u[:, 5]
    elif i == 14:
        u[:, 1] ^= 1
    else:
        raise ValueError(i)
    assert (np.count_nonzero(x != query, axis=1) == 1).all()
    assert np.array_equal(query[::2], query[1::2])
    answer = c.module(i, True).solve(i, u.reshape(-1, 2, u.shape[1]),
                                     latent.reshape(-1, 2, latent.shape[1])).reshape(-1)
    assert (answer != y).all()
    return query, answer


def metrics(y, p, y2, p2):
    good = (y == p) & (y2 == p2)
    return dict(query_both=float(good.mean()), four=float(good.reshape(-1, 2).all(1).mean()),
                changed=float((p != p2).mean()), alt_acc=float((y2 == p2).mean()))


def cell(path):
    import torch
    from .visual import media
    from experiments.r196.train import build_cortex_v33_T4, SCALE_TARGETS, save
    from weave.cortex import WeaveSensoryStem
    ck = torch.load(path / 'step1152.pt', map_location='cpu', weights_only=True)
    spec = ck['spec']
    m, _ = build_cortex_v33_T4(scale_tag='1M', target_params=SCALE_TARGETS['1M'],
                               vocab_size=c.VOCAB, seed=spec['seed'])
    m.cfg = replace(m.cfg, use_sensory_stem=True)
    m.sensory_stem = WeaveSensoryStem(m.cfg.d_embed, width_mult=m.cfg.sensory_width_mult)
    m.load_state_dict(ck['model_state_dict'], strict=True)
    m = m.cuda().eval()

    @torch.no_grad()
    def run(x, frames):
        out = []
        for j in range(0, len(x), c.BATCH):
            a = torch.as_tensor(x[j:j+c.BATCH], device='cuda', dtype=torch.long)
            image = torch.as_tensor(frames[j:j+c.BATCH], device='cuda')
            with torch.autocast('cuda', torch.bfloat16):
                z = m(a, media_pack=media(image), forced_max_ticks=4)
            z = z[0] if isinstance(z, tuple) else z
            v = z[torch.arange(len(a), device='cuda'), a.eq(c.ASK).long().argmax(1)].float()
            assert torch.isfinite(v).all()
            out.append(v.argmax(1).cpu().numpy())
        return np.concatenate(out).astype(np.int16)

    data, result = {}, {}
    with np.load(path / 'exam.npz') as f:
        for split in ('test', 'transfer'):
            x, y, p, frames, latent = (f[split+'_'+k] for k in ['x','y','p','frames','latent'])
            replay = run(x, frames)
            mismatch = int((replay != p).sum())
            print('REPLAY', spec['job'], spec['seed'], split, mismatch, 'of', len(p), flush=True)
            if mismatch:
                repeated = run(x, frames)
                assert np.array_equal(repeated, replay), 'non-repeatable frozen inference'
            qx, qy = questions(spec['task'], x, y, latent)
            qp = run(qx, frames)
            result[split] = dict(**metrics(y, replay, qy, qp), replay_mismatch=mismatch)
            data.update({split+'_x':qx, split+'_y':qy, split+'_p':qp, split+'_replay':replay})
    np.savez_compressed(path/'question.npz', **data)
    save(path/'question.json', result)
    print('QUESTION', spec['job'], spec['seed'], result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('jobs', nargs='+')
    a = p.parse_args()
    deadline = time.monotonic() + 2400
    while True:
        pending = 0
        for job in a.jobs:
            for seed in c.SEEDS:
                path = a.root / job / f'seed{seed}'
                if (path / 'question.json').exists():
                    continue
                if (path / 'result.json').exists():
                    cell(path)
                else:
                    pending += 1
        if pending == 0:
            break
        if time.monotonic() > deadline:
            raise TimeoutError(a.jobs)
        time.sleep(4)
    print('FINISHED', a.jobs)
