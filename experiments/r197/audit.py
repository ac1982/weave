"""Verify every saved prediction and generate the R197 tables without a GPU."""
import argparse
import csv
from pathlib import Path
import json
import numpy as np

from . import common as c, reask

JOBS = [f's{i:02}' for i in range(1,19)] + [f'v{i:02}' for i in c.VISUAL]
SEEDS = c.SEEDS


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n')


def read(path):
    return json.loads(path.read_text())


def check(y,p):
    assert p.shape == y.shape and p.min() >= 0 and p.max() < c.VOCAB
    good = p == y
    pairs = good[::2] & good[1::2]
    repeat = p[::2] == p[1::2]
    return dict(n=len(p), correct=int(good.sum()), accuracy=float(good.mean()), pairs=int(pairs.sum()),
                both=float(pairs.mean()), unchanged=float(repeat.mean()))


def verify(root, job):
    idx = int(job[1:])
    visual = job.startswith('v')
    engine = c.module(idx,visual)
    title, purpose, change, outside = engine.INFO[idx]
    symbols = engine.LABELS[idx]
    stats, records = [], {}
    # Re-generate the shared exam, compare exact RGB, then recompute scores.
    for split in c.SPLITS[1:]:
        records[split] = c.generate(idx,visual,split)
    for seed in SEEDS:
        path = root / job / f'seed{seed}'
        result = read(path/'result.json')
        assert result['seed']==seed and result['job']==job and result['steps']==c.STEPS
        assert result['samples']==c.SIZES['train']*2
        if visual:
            assert result['retina_grad']>0 and result['stage0']['steps_completed']==192
            assert result['revision'] and result['stage0']['fresh_from_step0']
            alt = read(path/'question.json')
            with np.load(path/'question.npz') as r:
                second = {k: r[k] for k in r.files}
        for split,(x,y,frames,_) in records.items():
            assert c.digest(x,y,frames)==result['split_checks'][split]['digest']
        history = read(path/'curve.json')
        assert [r['step'] for r in history] == [1,24,48,*range(96,c.STEPS+1,96)]
        with np.load(path/'development.npz') as rec:
            for row in history:
                sc = check(records['dev'][1], rec[str(row['step'])])
                assert all(row[k]==v for k,v in sc.items())
        info = dict(seed=seed, params=result['params'], revision=result['revision'],
                    first95=next((r['step'] for r in history if r['both']>=.95), None),
                    train_distinct=result['split_checks']['train']['distinct'],
                    seconds=result['training_seconds'], development=[[r['step'],r['both']] for r in history])
        with np.load(path/'exam.npz') as a:
            for split in ('test','transfer'):
                x,y,frames,latent = records[split]
                for key, val in [('x',x),('y',y),('frames',frames),('latent',latent)]:
                    if val is not None:
                        assert np.array_equal(a[split+'_'+key],val)
                p = a[split+'_p']
                part = check(y,p)
                assert part == result['scores'][split]
                if visual:
                    for key in ['blank','noquery']:
                        pred = a[split+'_'+key]
                        assert check(y,pred)==result['scores'][split+'_'+key]
                        part[key+'_both'] = check(y,pred)['both']
                        part[key+'_accuracy'] = check(y,pred)['accuracy']
                    assert part['blank_both'] == 0
                    qx, qy = reask.questions(idx,x,y,latent)
                    assert np.array_equal(second[split+'_x'],qx) and np.array_equal(second[split+'_y'],qy)
                    qp = second[split+'_p']
                    replay = second.get(split+'_replay', p)
                    changed = int((replay != p).sum())
                    data = reask.metrics(y,replay,qy,qp)
                    assert all(v==alt[split][k] for k,v in data.items())
                    assert changed==alt[split].get('replay_mismatch',0)
                    data.update(replay_mismatch=changed, replay_both=check(y,replay)['both'],
                                four_live_base=reask.metrics(y,p,qy,qp)['four'])
                    assert int(data['four']*1024)==int(((replay[::2]==y[::2]) & (replay[1::2]==y[1::2]) &
                                                      (qp[::2]==qy[::2]) & (qp[1::2]==qy[1::2])).sum())
                    part.update(data)
                info[split] = part
        stats.append(info)
    out = dict(task=idx, title=title, purpose=purpose, intervention=change, transfer_change=outside,
               labels={int(k):str(v) for k,v in symbols.items()}, runs=stats)
    for split in ('test','transfer'):
        out[split] = {k:float(np.mean([v[split][k] for v in stats])) for k in stats[0][split]}
        out[split]['passes'] = sum(v[split]['both']>=.95 for v in stats)
        out[split]['min_both'] = min(v[split]['both'] for v in stats)
    return out


def pct(x, places=2):
    return f'{100*x:.{places}f}%'


def export(root, data):
    write_json(root/'summary.json',data)
    paths = sorted(data, key=lambda j:(int(j[1:]),j[0]))
    with (root/'scores.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['编号','题型','能力','实参','种子','训练题数','训练去重','首次验证双问95%步数',
                         '常规单题','常规双问','迁移单题','迁移双问','常规换问','迁移换问','常规四问','迁移四问',
                         '常规遮图双问','常规遮题双问','常规改动','迁移改动'])
        for job in paths:
            v=data[job]
            for r in v['runs']:
                a,b=r['test'],r['transfer']
                writer.writerow([f"R197.{job[1:]}",'符号' if job[0]=='s' else '视觉＋符号',v['title'],
                                 r['params'],r['seed'],c.STEPS*c.BATCH,r['train_distinct'],r['first95'] or '未达',
                                 a['accuracy'],a['both'],b['accuracy'],b['both'],
                                 a.get('query_both'),b.get('query_both'),a.get('four'),b.get('four'),
                                 a.get('blank_both'),a.get('noquery_both'),v['intervention'],v['transfer_change']])
    header = ['# R197　Cortex v3.3 小尺度认知表','',
              '[逐题回放](index.html) · [分种子 CSV](scores.csv) · [原始统计](summary.json) · [设计与复核](PROTOCOL.md)','',
              '每项独立从零训练，三次各 73,728 题。每套试卷 1,024 对。表中均为同一对题两问全对的比例，取三个种子的均值。换题内容因任务而异，各项难度和猜测基线不同，不能直接平均为一个智能分数。','',
              '| 编号 | 最小操作 | 符号常规 | 符号迁移 | 视觉常规 | 视觉迁移 |',
              '|---|---|---:|---:|---:|---:|']
    for i in range(1,19):
        a,b=data.get(f's{i:02}'),data.get(f'v{i:02}')
        if not a:
            continue
        values = [pct(z[t]['both']) if z else '—' for z in (a,b) for t in ('test','transfer')]
        header.append(' | '.join([f'| R197.{i:02}',a['title'],*values])+' |')
    header += ['', '## 四问交叉验证','',
               '同一组的两幅画面分别搭配两个有效的提问。固定问题换图，固定图换问题，各自都要改答。四次独立作答均正确才计分。两图原有答案不同，新问题的答案也都必须与同一图的原答案不同。','',
               '| 视觉任务 | 换图双问 | 换问题双问 | 四问全对 | 迁移四问全对 | 遮图双问 |',
               '|---|---:|---:|---:|---:|---:|']
    for job in paths:
        if job[0]!='v':
            continue
        v=data[job]
        a=v['test']
        header.append(' | '.join(['| '+job[1:]+' '+v['title'],pct(a['both']),pct(a['query_both']),
                                  pct(a['four']),pct(v['transfer']['four']),pct(a['blank_both'])])+' |')
    header += ['','## 分种子复核','',
               '顺序均为 2026、2027、2028。过线指验证集两问全对率首次达到 95% 的观察步。未达用横线表示。S 表示符号，V 表示视觉加符号。','',
               '| 题型 | 常规双问 | 迁移双问 | 首次过线 | 迁移变化 |',
               '|---|---|---|---|---|']
    for job in paths:
        v=data[job]
        cells=[' / '.join(pct(r[t]['both']) for r in v['runs']) for t in ('test','transfer')]
        steps=' / '.join(str(r['first95'] or '—') for r in v['runs'])
        header.append(' | '.join([f"| [{job.upper()}]({job}/) "+v['title'],*cells,steps,v['transfer_change']])+' |')
    (root/'TABLE.md').write_text('\n'.join(header)+'\n')


def main(root, partial):
    data={}
    for job in JOBS:
        key = 'question.json' if job.startswith('v') else 'result.json'
        if partial and not all((root/job/f'seed{s}'/key).exists() for s in SEEDS):
            continue
        v=data[job]=verify(root,job)
        print(job, *[pct(v[t]['both']) for t in ('test','transfer')],
              *[pct(r['test']['both']) for r in v['runs']],
              *[pct(v[t]['four']) for t in ('test','transfer') if 'four' in v[t]],flush=True)
    export(root,data)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    main(args.root,args.partial)
