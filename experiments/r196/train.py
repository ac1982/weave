"""R196. Train each scale on independent single-step reference questions."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.agi_relation_scaling.models import build_cortex_v33_T4, SCALE_TARGETS
from experiments.agi_relation_scaling.r184_data import digest
from experiments.north_south_30m.cortex_diagnostics_round2 import wsd_lr
from weave.optim.muon_hybrid import (WeaveMuonHybridOptimizer, export_hybrid_optimizer_state,
                                      load_hybrid_optimizer_state)
from . import task


def save(path,obj):
    tmp=path.with_suffix('.tmp')
    if path.suffix=='.json':
        tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    else:
        torch.save(obj,tmp)
    tmp.replace(path)


@torch.no_grad()
def predict(m,x,ask):
    m.eval()
    pieces=[]
    for j in range(0,len(x),64):
        a=torch.as_tensor(x[j:j+64],device='cuda',dtype=torch.long)
        pos=a.eq(ask).long().argmax(1)
        with torch.autocast('cuda',torch.bfloat16):
            z=m(a,forced_max_ticks=4)
        if isinstance(z,tuple):
            z=z[0]
        val=z[torch.arange(len(a),device='cuda'),pos].float()
        assert bool(torch.isfinite(val).all())
        out=val.argmax(1).unsqueeze(1)
        pieces.append(out.cpu().numpy())
        del val,z
    return np.concatenate(pieces)




def train(args, seed):
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert os.environ['WEAVE_R148_MODE'] == '0' and os.environ['WEAVE_MUON_GRAPH'] == '1'
    scale = args.scale
    vocab, ask = task.VOCAB, task.ASK
    x, y = task.training(seed)
    batch = task.BATCH
    assert len(x) % batch == 0 and (np.sum(x == ask, axis=1) == 1).all()
    steps = len(x) // batch
    spec = dict(seed=seed, scale=scale, train_digest=digest(x, y), width=x.shape[1],
                vocab=vocab, steps=steps, batch=batch)
    out = args.root / scale / f'seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'result.json').exists():
        assert json.loads((out / 'result.json').read_text())['spec'] == spec
        return
    print('start', spec, flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    np.random.seed(seed)
    m,meta=build_cortex_v33_T4(scale_tag=scale,target_params=SCALE_TARGETS[scale],vocab_size=vocab,seed=seed)
    assert m.cfg.bt_memory_mode=='deltaproduct_nh2' and m.cfg.max_ticks==4
    assert meta['non_l0_neurons']>=vocab and m.cfg.d_pure_field==0
    m=m.cuda().train()
    opt=WeaveMuonHybridOptimizer(m,muon_lr=.008,adamw_lr=.0008,weight_decay=.01,edge_router_wd=.1)
    trace=[]
    ck=out/'resume.pt'
    elapsed=0.
    ema=None
    start=0
    if ck.exists():
        obj=torch.load(ck,map_location='cpu',weights_only=True)
        assert obj['spec']==spec
        m.load_state_dict(obj['model'],strict=True)
        load_hybrid_optimizer_state(m,opt,obj['opt'],torch.device('cuda'))
        trace=obj['trace']
        start,elapsed,ema=trace[-1]['step'],trace[-1]['seconds'],trace[-1]['ema']
        torch.set_rng_state(obj['rng'])
        torch.cuda.set_rng_state(obj['cuda_rng'])
        del obj
    grow_every=max(1,steps//16)
    dev = task.devset()
    xx = torch.as_tensor(x, device='cuda', dtype=torch.long).view(steps, batch, -1)
    yy = torch.as_tensor(y, device='cuda', dtype=torch.long).view(steps, batch)
    print('ready', seed, scale, meta['n_params'], steps, flush=True)
    last=time.perf_counter()
    for i in range(start,steps):
        inp=xx[i]
        mask=inp.eq(ask)
        lab=torch.where(mask,yy[i,:,None],1)
        opt.zero_grad(set_to_none=True)
        grow=i<.3*steps and i%4==0
        with torch.autocast('cuda',torch.bfloat16):
            loss=m(inp,targets=lab,loss_mask=mask.float(),forced_max_ticks=4,
                   include_topdown_aux=False,accumulate_hebbian_growth=grow,
                   accumulate_wm_plasticity=grow)[0]
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        ce=loss.item()
        assert math.isfinite(ce)
        opt.step(lr_scale=wsd_lr(i,steps))
        m.step_homeostatic_districts_(sync_ddp=False)
        if i<.3*steps and (i+1)%grow_every==0:
            m.grow_territories_hebbian_(adamw_opt=opt.adamw)
            m.step_white_matter_plasticity_(adamw_opt=opt.adamw)
        if i==math.ceil(.3*steps):
            m.lock_white_matter_myelination_()
        ema=ce if ema is None else .95*ema+.05*ce
        step=i+1
        if step not in [1, 20] and step % 48:
            continue
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - last
        dev_preds = [predict(m, dx, ask)[:, 0].astype(np.int16) for dx, dy in dev]
        m.train()
        acc = [float((p == dy).mean()) for p, (dx, dy) in zip(dev_preds, dev)]
        row = dict(step=step, ce=ce, ema=ema, norm=float(norm), seconds=elapsed,
                   single=acc[0], dual=acc[1], examples_s=round(step * batch / elapsed, 1),
                   graph_replays=opt.graph_replays, graph_checks=opt.graph_checks)
        trace.append(row)
        print(scale, seed, step, round(ema, 4), row['examples_s'], *np.round(acc, 4), flush=True)
        save(out / 'curve.json', trace)
        np.savez_compressed(out / f'dev{step}.npz', single=dev_preds[0], dual=dev_preds[1])
        if step % 288 == 0:
            save(ck, dict(spec=spec, model=m.state_dict(), opt=export_hybrid_optimizer_state(m, opt),
                          trace=trace, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
        if step in (steps, steps // 2):
            save(out / f'step{step}.pt', dict(spec=spec, model_state_dict=m.state_dict(), meta=meta))
        last = time.perf_counter()
    t = time.perf_counter()
    data, scores = {}, {}
    for name, (qx, qy) in task.exams():
        p = predict(m, qx, ask)[:, 0].astype(np.int16)
        data.update({name + '_x': qx, name + '_y': qy, name + '_p': p})
        scores[name] = task.metrics(qx, qy, p)
    np.savez_compressed(out / 'exam.npz', **data)
    result = dict(spec=spec, meta=meta, device=torch.cuda.get_device_name(), code=args.revision,
                  wall_eval_seconds=time.perf_counter()-t, train_seconds=elapsed,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20, final=trace[-1], scores=scores)
    save(out / 'result.json', result)
    print('DONE', scale, seed, {k: round(v['accuracy'], 4) for k, v in scores.items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--scale', choices=task.SCALES, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=task.SEEDS)
    p.add_argument('--revision', required=True)
    args = p.parse_args()
    for seed in args.seeds:
        train(args, seed)
        gc.collect()
        torch.cuda.empty_cache()
