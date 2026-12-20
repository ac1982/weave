"""R191.06. Can a frozen four-chain tracker start inside a chain or use a cyclic graph?"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from experiments.agi_relation_scaling.models import BUILTIN_FACTORIES, SCALE_TARGETS
from experiments.north_south_30m.cortex_tick_hop_matrix import (
    TAG_PTR, SYM_BASE, TOK_ARROW, TOK_SEMI, TOK_Q, HOP_BASE, TOK_EQ)
from experiments.monitor.probes.common import forward_logits

MODES = ("ordinary","inside","ring20","ring4")
ARMS = ("cortex_v33_T4","north_dp","moderngpt")


def questions(n):
    rng = np.random.default_rng(19106)
    blocks, labels = [], []
    for _ in range(n):
        paths = rng.choice(48,24,replace=False).reshape(4,6)+SYM_BASE
        perm = rng.permutation(20)
        src, dst = paths[:,:-1].flatten(),paths[:,1:].flatten()
        assert len(set(src))==20
        for mode in MODES:
            end = dst.copy()
            if mode == "ring20":
                end = np.roll(src,-1)
            elif mode == "ring4":
                end = np.roll(src.reshape(5,4),-1,axis=1).flatten()
            start = src[int(mode=="inside")]
            table = dict(zip(src,end))
            prefix=[TAG_PTR]
            for j in perm:
                prefix += [src[j],TOK_ARROW,end[j],TOK_SEMI]
            point = start
            for k in (1,2,3,4):
                point = table[point]
                blocks.append(prefix+[TOK_Q,TAG_PTR,HOP_BASE+k,start,TOK_EQ])
                labels.append(point)
    x = np.array(blocks, dtype=np.int64).reshape(n,4,4,86)
    y = np.array(labels, dtype=np.int64).reshape(n,4,4)
    np.testing.assert_array_equal(x[:,0,:,:84],x[:,1,:,:84])
    np.testing.assert_array_equal(y[:,0],y[:,2])
    np.testing.assert_array_equal(y[:,0,:3],y[:,3,:3])
    np.testing.assert_array_equal(y[:,3,3],x[:,3,3,84])
    np.testing.assert_array_equal(y[:,0,1:],y[:,1,:3])
    # Independently solve the serialized prompts. No future token is passed.
    point = x[:,:,:,84].copy()
    for k in range(4):
        matches = x[:,:,:,1:81:4] == point[...,None]
        assert (matches.sum(-1)==1).all()
        point = (x[:,:,:,3:81:4]*matches).sum(-1)
        np.testing.assert_array_equal(point[:,:,k],y[:,:,k])
    return x,y


def check(root,arm,seed,scale):
    shard = f"replica_{seed}"
    if seed == 2026:
        shard = ("shard_other" if scale=="1M" and arm!="north_dp" else
                 "shard_modern_maskfix" if arm=="moderngpt" else "shard_v33_ndp")
    f = root/shard/f"{arm}_{scale}_seed{seed}"/"ckpt_final.pt"
    ck = torch.load(f,map_location="cpu",weights_only=True)
    assert (ck["arm"],ck["seed"],ck["step"],ck["scale"]) == (arm,seed,4000,scale)
    model,meta = BUILTIN_FACTORIES[arm](scale_tag=scale,target_params=SCALE_TARGETS[scale],seed=seed)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    assert meta["n_params"] == ck["meta"]["n_params"]
    return model.eval().requires_grad_(False), dict(arm=arm,seed=seed,n_params=meta["n_params"],
            steps=ck["step"],scale=scale,sha256=hashlib.sha256(f.read_bytes()).hexdigest())


def stats(p,y):
    ok = p == y
    summary = {}
    for i,mode in enumerate(MODES):
        summary[mode]=dict(n=len(y),per_hop=ok[:,i].sum(0).tolist(),
                           all4=int(ok[:,i].all(-1).sum()),total=int(ok[:,i].sum()))
    summary["ring4_and_ring20"]=int((ok[:,2].all(-1)&ok[:,3].all(-1)).sum())
    summary["inside_old_distance_errors"] = int((p[:,1]==y[:,0]).sum())
    return summary


@torch.no_grad()
def run(args):
    x,y = questions(args.n)
    args.out.mkdir(exist_ok=True,parents=True)
    if args.seed is None:
        np.savez_compressed(args.out/"questions.npz",x=x,y=y)
        return
    saved = np.load(args.out/"questions.npz")
    np.testing.assert_array_equal(x,saved["x"])
    np.testing.assert_array_equal(y,saved["y"])
    for arm in ARMS:
        name = f"{args.scale}_{args.seed}_{arm}"
        model,info = check(args.root,arm,args.seed,args.scale)
        print("loaded",name,flush=True)
        rows = torch.from_numpy(x.reshape(-1,86))
        pred = []
        for i, batch in enumerate(rows.split(16)):
            z = forward_logits(model,batch)[:,-1].float()
            assert z.shape==(len(batch),288) and torch.isfinite(z).all()
            if i==0:
                single = forward_logits(model,batch[:1])[:,-1].float()
                torch.testing.assert_close(z[:1],single,rtol=.001,atol=.001)
            pred.append(z.argmax(-1).numpy())
        p = np.concatenate(pred).reshape(y.shape)
        info["scores"] = stats(p,y)
        info["raw_token_ids"] = p.tolist()
        (args.out/(name+".json")).write_text(json.dumps(info,allow_nan=False)+"\n")
        print(name,info["scores"],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int,choices=(2026,2027,2028))
    p.add_argument("--scale",default="1M")
    p.add_argument("--n",type=int,default=64)
    run(p.parse_args())
