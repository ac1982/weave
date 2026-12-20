"""Each job initializes a fresh 1M-class Cortex v3.3. No cross-task training."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

from . import common as c


def launch(args):
    args.root.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        log = Path.home() / f'r197_{seed}.log'
        cmd = [sys.executable, '-um', 'experiments.r197.train', '--root', str(args.root),
               '--revision', args.revision, '--seeds', str(seed), '--jobs', *args.jobs]
        with log.open('a') as f:
            print(subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                   start_new_session=True, close_fds=True).pid)


def work(args):
    import numpy as np
    import torch
    from experiments.r196.train import (build_cortex_v33_T4, SCALE_TARGETS, save,
                                         WeaveMuonHybridOptimizer, wsd_lr)
    from .visual import add_eyes, media
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    def device(x):
        return torch.as_tensor(x, dtype=torch.long, device='cuda')

    @torch.no_grad()
    def predict(model, x, images=None):
        model.eval()
        output = []
        for i in range(0, len(x), c.BATCH):
            a = device(x[i:i+c.BATCH])
            batch = None if images is None else torch.as_tensor(images[i:i+c.BATCH], device='cuda')
            with torch.autocast('cuda', torch.bfloat16):
                z = model(a, forced_max_ticks=4, media_pack=media(batch))
            z = z[0] if isinstance(z, tuple) else z
            selected = z[torch.arange(len(a),device='cuda'), a.eq(c.ASK).long().argmax(1)].float()
            assert torch.isfinite(selected).all()
            output.append(selected.argmax(1).cpu().numpy())
        model.train()
        return np.concatenate(output).astype(np.int16)

    def train(job, seed):
        task = int(job[1:])
        visual = job[0] == 'v'
        dest = args.root / job / f'seed{seed}'
        dest.mkdir(parents=True, exist_ok=True)
        if (dest/'result.json').exists():
            return
        print('START', job, seed, time.asctime(), flush=True)
        records, checks = c.make(task, visual, seed)
        x, y, frames, _ = records.pop('train')
        torch.manual_seed(seed)
        np.random.seed(seed)
        model, meta = build_cortex_v33_T4(scale_tag='1M', target_params=SCALE_TARGETS['1M'],
                                          vocab_size=c.VOCAB, seed=seed)
        assert model.cfg.bt_memory_mode == 'deltaproduct_nh2' and model.cfg.max_ticks == 4
        assert model.cfg.d_pure_field == 0 and meta['non_l0_neurons'] >= c.VOCAB
        model = model.cuda().train()
        images = None if frames is None else torch.as_tensor(frames, device='cuda')
        del frames
        warm = add_eyes(model, images, seed) if visual else None
        params = sum(p.numel() for p in model.parameters())
        print('READY', job, seed, params, '0F', warm, flush=True)
        opt = WeaveMuonHybridOptimizer(model, muon_lr=.008, adamw_lr=.0008,
                                      weight_decay=.01, edge_router_wd=.1)
        # Each twin goes into a different half of the shuffled data stream.
        rng = np.random.default_rng([1971, seed])
        first = 2*np.arange(len(x)//2) + rng.integers(2, size=len(x)//2)
        order = np.concatenate([rng.permutation(first), rng.permutation(first ^ 1)])
        xx, yy = device(x[order]).view(c.STEPS, c.BATCH, -1), device(y[order]).view(c.STEPS, c.BATCH)
        indices = device(order).view(c.STEPS, c.BATCH)
        info = dict(seed=seed, job=job, task=task, revision=args.revision, params=params,
                    core_params=meta['n_params'], device=torch.cuda.get_device_name(),
                    stage0=warm, steps=c.STEPS, batch=c.BATCH, samples=len(x),
                    split_checks=checks, order_sha256=c.digest(order), scale='1M', ticks=4)
        save(dest/'plan.json', info)
        history, devpred = [], {}
        dx, dy, df, _ = records['dev']
        start = time.monotonic()
        ema = None
        elapsed = 0.
        for i in range(c.STEPS):
            inp = xx[i]
            mask = inp.eq(c.ASK)
            lab = torch.where(mask, yy[i, :, None], c.PAD)
            pack = media(images[indices[i]]) if visual else None
            opt.zero_grad(set_to_none=True)
            grow = i < .3*c.STEPS and i%4 == 0
            with torch.autocast('cuda', torch.bfloat16):
                loss = model(inp, targets=lab, loss_mask=mask.float(), media_pack=pack,
                             forced_max_ticks=4, include_topdown_aux=False,
                             accumulate_hebbian_growth=grow, accumulate_wm_plasticity=grow)[0]
            loss.backward()
            if visual and i == 0:
                g = model.sensory_stem.retina.periph_net[0].weight.grad
                assert g is not None and g.norm().item() > 0
                info['retina_grad'] = g.norm().item()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            ce = loss.item()
            assert np.isfinite(ce)
            opt.step(lr_scale=wsd_lr(i, c.STEPS))
            model.step_homeostatic_districts_(sync_ddp=False)
            if i < .3*c.STEPS and (i+1) % (c.STEPS//16) == 0:
                model.grow_territories_hebbian_(adamw_opt=opt.adamw)
                model.step_white_matter_plasticity_(adamw_opt=opt.adamw)
            if i == int(np.ceil(.3*c.STEPS)):
                model.lock_white_matter_myelination_()
            ema = ce if ema is None else .95*ema + .05*ce
            step = i+1
            if step not in (1, 24, 48) and step % 96:
                continue
            torch.cuda.synchronize()
            elapsed += time.monotonic() - start
            pred = predict(model, dx, df)
            devpred[str(step)] = pred
            row = dict(step=step, ce=ce, ema=ema, norm=float(norm), sec=elapsed,
                       examples_s=step*c.BATCH/elapsed, **c.scores(dy, pred))
            history.append(row)
            save(dest/'curve.json', history)
            print(job, seed, step, 'ema %.3f ex/s %.0f acc %.4f both %.4f' %
                  (ema, row['examples_s'], row['accuracy'], row['both']), flush=True)
            if step in (c.STEPS//2, c.STEPS):
                save(dest/f'step{step}.pt', dict(spec=info, model_state_dict=model.state_dict()))
            start = time.monotonic()
        data, scores = {}, {}
        np.savez_compressed(dest/'development.npz', **devpred)
        for split in ['test', 'transfer']:
            x, y, frames, latent = records[split]
            p = predict(model, x, frames)
            scores[split] = c.scores(y, p)
            data.update({split+'_x': x, split+'_y': y, split+'_p': p})
            if visual:
                blank = predict(model, x, np.zeros_like(frames))
                erased = x.copy()
                erased[:, 8:] = np.where(erased[:, 8:] >= 8, 5, erased[:, 8:])
                no_query = predict(model, erased, frames)
                scores[split+'_blank'] = c.scores(y, blank)
                scores[split+'_noquery'] = c.scores(y, no_query)
                assert scores[split+'_blank']['both'] == 0
                data.update({split+'_blank':blank, split+'_noquery':no_query,
                             split+'_latent':latent, split+'_frames':frames})
        np.savez_compressed(dest/'exam.npz', **data)
        info.update(scores=scores, training_seconds=elapsed, eval_seconds=time.monotonic()-start)
        save(dest/'result.json', info)
        print('DONE', job, seed, {k: v['both'] for k,v in scores.items()}, flush=True)

    for job in args.jobs:
        for seed in args.seeds:
            train(job, seed)
            gc.collect()
            torch.cuda.empty_cache()
    print('FINISHED', args.jobs, args.seeds, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--jobs', nargs='+', required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=c.SEEDS)
    p.add_argument('--revision', required=True)
    p.add_argument('--launch', action='store_true')
    a = p.parse_args()
    (launch if a.launch else work)(a)
