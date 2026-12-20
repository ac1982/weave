"""Recreate the training pair and read the original V12 exam. No model calls.

Run from repo root with python -m experiments.r197.observer_examples
"""
import base64
from collections import Counter
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import common as c

ROOT = Path('results/R197/v12')
OUT = ROOT / 'examples'
SIDE = ['左边的人', '右边的人']
EYES = ['左边睁眼', '右边睁眼', '两人睁眼']


def inspect_scene(frames, prompt, answer, prediction=None):
    # Read the same pixels as the observer generator, independent of latent labels.
    seen = frames[:, 0, 5, 8::16] == 244
    balls = frames[:, 0, 24, 4::8] == 252
    assert seen[0].all() and (seen[1:].sum(1) == 1).all() and (balls.sum(1) == 1).all()
    path = balls.argmax(1)
    who = int(prompt[9]) - 12
    assert who in (0, 1) and prompt[8] == 8 and prompt[10] == c.ASK
    assert answer == path[seen[:, who]][-1] + 20
    watch = np.where(seen.all(1), 2, seen.argmax(1))
    return dict(path=(path+1).tolist(), watch=watch.tolist(), prompt=prompt[8:11].tolist(),
                target=int(answer), prediction=None if prediction is None else int(prediction))


def key(row):
    return tuple(row['path'] + row['watch'] + [row['prompt'][1]])


def training(folder):
    plan = json.loads((folder/'result.json').read_text())
    x, y, frames, latent = c.generate(12, True, 'train', plan['seed'])
    assert c.digest(x, y, frames) == plan['split_checks']['train']['digest']
    rng = np.random.default_rng([1971, plan['seed']])
    first = 2*np.arange(len(x)//2) + rng.integers(2, size=len(x)//2)
    order = np.concatenate([rng.permutation(first), rng.permutation(first ^ 1)])
    assert c.digest(order) == plan['order_sha256']
    counts = Counter(map(tuple, np.c_[latent[:, ::2]+1, latent[:, 1::2], x[:, 9]].tolist()))
    examples = []
    images = []
    for i in (order[4], order[4] ^ 1):
        step, offset = divmod(int(np.flatnonzero(order == i)[0]), plan['batch'])
        row = inspect_scene(frames[i], x[i], y[i])
        row.update(step=step+1, batch_position=offset+1, index=int(i))
        examples.append(row)
        images.append(frames[i].copy())
    return examples, images, counts, plan


def exam(folder, split, counts):
    with np.load(folder/'exam.npz') as f, np.load(folder/'question.npz') as a:
        x, y, p, frames = (f[split+'_'+k] for k in ('x', 'y', 'p', 'frames'))
        xx, yy, pp = (a[split+'_'+k] for k in ('x', 'y', 'p'))
        if split+'_replay' in a:
            assert np.array_equal(a[split+'_replay'], p)
        assert np.array_equal(xx[:, 9], x[:, 9] ^ 1)
        assert (np.count_nonzero(x != xx, axis=1) == 1).all()
        good = ((p == y) & (pp == yy)).reshape(-1, 2).all(1)
        assert good.mean() == json.loads((folder/'question.json').read_text())[split]['four']
        ids = [0, 1] if split == 'test' else [int(np.flatnonzero(p != y)[0])]
        rows = []
        for i in ids:
            for source, inp, label, pred in [('exam', x, y, p), ('question', xx, yy, pp)]:
                row = inspect_scene(frames[i], inp[i], label[i], pred[i])
                row.update(index=i, source=source, train_count=counts[key(row)])
                rows.append(row)
        return rows, frames[ids], [int(good.sum()), len(good)]


def png(rgb):
    out = BytesIO()
    Image.fromarray(rgb).save(out, format='PNG')
    return out.getvalue()


def sheet(name, videos):
    # Contact sheet for chat, each block is the original RGB matrix at 6x.
    n, t, _, h, w = np.shape(videos)
    grid = np.full((n*(h+1)-1, t*(w+1)-1, 3), 245, dtype=np.uint8)
    for i, video in enumerate(videos):
        for j, frame in enumerate(video):
            u, v = i*(h+1), j*(w+1)
            grid[u:u+h, v:v+w] = frame.transpose(1, 2, 0)
    (OUT/f'{name}.png').write_bytes(png(grid.repeat(6, 0).repeat(6, 1)))


def card(title, video, rows):
    frames, answers = '', ''
    for frame, ball, eye in zip(video, rows[0]['path'], rows[0]['watch']):
        src = base64.b64encode(png(frame.transpose(1, 2, 0))).decode()
        frames += f'<div><img src="data:image/png;base64,{src}" alt="{EYES[eye]}，球在{ball}号"><br>{EYES[eye]}<br>球在 {ball} 号</div>'
    for row in rows:
        side = SIDE[row['prompt'][1]-12]
        gold, pred = row['target'], row['prediction']
        query = ' '.join(map(str, row['prompt']))
        msg = f'训练目标 {gold-19} 号'
        if pred is not None:
            symbol = '✓' if pred == gold else '✗'
            msg = f'织答 {pred-19} 号 {symbol}　正确 {gold-19} 号'
            if row['train_count']:
                msg += f'　<small>同一剧情与提问在训练中出现 {row["train_count"]} 次</small>'
        answers += f'<p><code>{query}</code>　{side}会去哪找球？<br><b>{msg}</b></p>'
    return f'<section><h2>{title}</h2><div class="strip">{frames}</div>{answers}</section>'


def main():
    OUT.mkdir(exist_ok=True)
    train, tr, counts, plan = training(ROOT/'seed2026')
    report = dict(train=train, patterns=len(counts), min_count=min(counts.values()),
                  max_count=max(counts.values()), train_digest=plan['split_checks']['train']['digest'],
                  order_digest=plan['order_sha256'])
    sheet('train', tr)
    cards = ''.join(card(f'训练 · 第 {r["step"]} 步，批内第 {r["batch_position"]} 题', v, [r])
                    for r, v in zip(train, tr))
    for split in ('test', 'transfer'):
        totals = []
        for seed in c.SEEDS:
            rows, images, scores = exam(ROOT/f'seed{seed}', split, counts)
            totals.append(scores)
            if seed == 2026:
                report[split] = rows
                sheet(split, images)
                for j, v in enumerate(images):
                    label = f'测试 · 第一组，视频{"甲乙"[j]}' if split == 'test' else '多移动一次 · 第一份答错的原题'
                    cards += card(label, v, rows[2*j:2*j+2])
        report[split+'_scores'] = totals
    text = json.dumps(report, indent=2)
    (OUT/'examples.json').write_text(text+'\n')
    print(json.dumps(report))
    page = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>织 · 两个人看到同一颗球了吗？</title>
<style>
body{font:16px/1.65 system-ui,sans-serif;color:#172e38;background:#eef3f6;max-width:730px;margin:36px auto;padding:0 14px}
section{background:white;border-radius:14px;padding:14px 4%;margin:20px 0}h1{font-size:1.6em}h2{font-size:1.15em;margin-top:4px}
.strip{display:flex;gap:1.5%;text-align:center;font-size:clamp(11px,3vw,15px)}.strip div{flex:1;min-width:0}
img{width:100%;image-rendering:pixelated}small,code{color:#446372}b{color:#126554}p{margin:12px 0 4px}
</style><main><small>WEAVE　/　R197.12　/　SEED 2026</small>
<h1>两个人看到同一颗球了吗？</h1>
<p>按时间从左往右读。每幅图的四个格子从左到右编号 1 至 4。眼白表示看见，黑线表示闭眼。正确答案取被问者最后看见球的位置。</p>
<p>图下的中文仅供读者参考。织收到原始画面和问题编号。8 代表找球，12 或 13 指定左边或右边的人，7 表示作答。答案编号 20 至 23 对应格子 1 至 4。</p>
<p>两道训练题在不同批次出现，单题预测未留存。两段考试视频各问两人，四问独立作答。每张图展示一个原始画面，省略输入时的重复帧。</p>"""
    (OUT/'index.html').write_text(page+cards+'<p>剧情按球的路线、每次睁眼者和提问对象统计，忽略配色。专项训练的画面与测试画面分开。</p></main></html>')


if __name__ == '__main__':
    main()
