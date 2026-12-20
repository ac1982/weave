"""Build a self-contained offline viewer. All shown frames are raw pre-resize inputs."""
import base64
import json
from pathlib import Path
import sys

import numpy as np

from .audit import SEEDS, read
from .visual_a import RGB


def pack(frames):
    # Encode the exact sequence as a color palette and runs, without interpolation.
    pixels = frames.transpose(0, 2, 3, 1).reshape(-1, 3)
    palette, ix = np.unique(pixels, axis=0, return_inverse=True)
    ix = ix.ravel()
    starts = np.flatnonzero(np.r_[True, ix[1:] != ix[:-1]])
    data = np.column_stack([ix[starts], np.diff(np.r_[starts, len(ix)])]).astype('<u2')
    assert np.array_equal(pixels, palette[np.repeat(data[:, 0], data[:, 1])])
    return [len(frames), palette.tolist(), base64.b64encode(data.tobytes()).decode()]


def previews(root, job, split):
    visual = job[0]=='v'
    p, alt, live = [], [], []
    for j, seed in enumerate(SEEDS):
        path = root / job / f'seed{seed}'
        with np.load(path / 'exam.npz') as d:
            if not j:
                x = d[split+'_x']
                y = d[split+'_y']
                frames = d[split+'_frames'] if visual else None
            p.append(d[split+'_p'])
        if visual:
            with np.load(path / 'question.npz') as d:
                if not j:
                    x2, y2 = d[split+'_x'], d[split+'_y']
                live.append(p[-1])
                if split+'_replay' in d:
                    p[-1]=d[split+'_replay']
                alt.append(d[split+'_p'])
    p = np.stack(p)
    ok = (p == y)
    if visual:
        alt = np.stack(alt)
        live = np.stack(live)
        ok &= alt == y2
    ok = ok.reshape(3,-1,2).all(2)
    pick = list(range(32))
    for row in ok:
        for mask in [row,~row]:
            loc = np.flatnonzero(mask)
            if len(loc) and int(loc[0]) not in pick:
                pick.append(int(loc[0]))
    if visual:
        for different in (live!=p).reshape(3,-1,2).any(2):
            loc = np.flatnonzero(different)
            if len(loc) and int(loc[0]) not in pick:
                pick.append(int(loc[0]))
    examples = []
    lo = 8 if visual else 0
    hi = np.flatnonzero(x[0] == 7)[0]
    for pair in pick:
        s = slice(2*pair,2*pair+2)
        record = dict(n=pair+1, x=x[s,lo:hi].tolist(), y=y[s].tolist(), p=p[:,s].tolist())
        if visual:
            record.update(q=x2[s,lo:hi].tolist(), a=y2[s].tolist(), b=alt[:,s].tolist(),
                          live=live[:,s].tolist(), frames=[pack(f) for f in frames[s]])
        examples.append(record)
    return examples


def export(root):
    d=read(root/'summary.json')
    for job, cell in d.items():
        cell['examples']={t:previews(root, job, t) for t in ['test','transfer']}
    source=Path(__file__).with_name('replay.html').read_text()
    out=source.replace('/*R197_DATA*/',json.dumps(d,ensure_ascii=False,separators=(',',':')))
    (root/'index.html').write_text(out.replace('/*RGB*/',json.dumps(RGB[:16].tolist())))


if __name__=='__main__':
    export(Path(sys.argv[1]))
