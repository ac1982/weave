"""Post-hoc diagnostic. Locate predicted answers on the input boards and check source-cell reuse."""
from pathlib import Path
import json
import sys
import numpy as np
from .common import SEEDS
from .visual_a import RGB

RIM = np.array([0, 1, 2, 5, 8, 7, 6, 3])
POSITIONS = np.stack([np.rot90(np.arange(9).reshape(3, 3), -k).ravel() for k in range(4)])


def counts(path, split, visual):
    with np.load(path / 'exam.npz') as d:
        x,y,p=(d[split+'_'+k] for k in ('x','y','p'))
        if visual:
            # Decode color at each cell center from the actual pixels.
            pixels=d[split+'_frames'][:, -1, :, 5::10, 5::10].transpose(0,2,3,1).reshape(-1,9,3)
            mask=(pixels[:,:,None,:]==RGB[None,None,:16,:]).all(axis=3)
            assert (mask.sum(2)==1).all()
            board=mask.argmax(axis=2)+192
            rotation=x[:,8]-10
            q=x[:,9]-16
        else:
            rotation=x[:,29]-10
            q=x[:,30]-16
            board=x[:,20:29]
    rows = np.arange(len(x))
    true_source = POSITIONS[rotation, q]
    assert np.array_equal(board[rows,true_source],y)
    # Learn the two source cells associated with each question position from
    # the explicit training support. The remaining two are held out in transfer.
    qi = (q[:,None]==RIM[None]).argmax(1)
    learned_rotations = (np.arange(2)[None]-qi[:,None])%4
    eligible = POSITIONS[learned_rotations, q[:,None]]
    assert ((true_source[:,None] == eligible).any(1) == (split=='test')).all()
    source = np.where((board==p[:,None]).any(1), (board==p[:,None]).argmax(1), 9)
    familiar = (source[:,None]==eligible).any(1)
    grid=np.zeros((9,10),int)
    np.add.at(grid,(q,source),1)
    return dict(n=len(x), exact=int((y==p).sum()), familiar_source=int(familiar.sum()),
                other_source=int(((source<9)&~familiar).sum()), off_board=int((source==9).sum()),
                corner_edge_swaps=int(((source<9)&(source!=4)&(source%2!=q%2)).sum()),
                center=int((source==4).sum()),
                query_by_predicted_source=grid.tolist())


def export(root):
    out = {}
    for job in ('s05','v05'):
        out[job]={}
        for split in ('test','transfer'):
            rows = [counts(root/job/f'seed{seed}',split,job=='v05') for seed in SEEDS]
            data={k:sum(r[k] for r in rows) for k in ('n','exact','familiar_source','other_source','off_board',
                                                      'corner_edge_swaps','center')}
            print(job,split,data)
            out[job][split]=dict(**data, per_seed=rows)
    (root/'spatial.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    export(Path(sys.argv[1]))
