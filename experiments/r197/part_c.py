"""R197.13–18. Synthetic paired single-output tasks. No hidden solver state in inputs."""

import numpy as np

from .common import names


INFO = {
    13: ('目标规划', '从两条路线中选到达目标的首动作', '改变目标', '目标从第二段移至第三段'),
    14: ('工具使用', '用两项规格选唯一适配的工具', '只改一项规格', '反转要求的列举顺序'),
    15: ('不确定性判断', '判断偏序能否确定两者先后', '反转一项比较', '相关路径由两边变成三边'),
    16: ('主动探索', '选使八种可能分得更均匀的探测器', '各改一个探测结果', '两种探测的少数侧人数相差二'),
    17: ('错误反思', '定位模八运算中唯一错误的步骤', '更换出错步骤', '四步记录加长为六步'),
    18: ('元学习', '从四个示例确定临时布尔规则', '改问另一个未示范输入', '留出两种变量组合'),
}
LABELS = {
    13: {8: 'START', 9: 'GOAL', 10: 'FIRST'},
    14: {8: 'NEED', 9: 'TOOL', 10: 'ROUND', 11: 'SQUARE', 12: 'STRAIGHT',
         13: 'BENT', 14: 'HOOK', 15: 'MAGNET'},
    15: {8: 'ORDER?', 9: 'BEFORE', 10: 'FIXED', 11: 'UNKNOWN'},
    16: {8: 'PROBES', 9: 'PICK', 10: 'NO', 11: 'YES'},
    17: {8: 'INIT', 9: 'ERROR?', 10: '+1', 11: '-1', 12: '+2', 13: '-2',
         **{20 + i: str(i) for i in range(8)}},
    18: {8: 'OUTPUTS', 9: 'QUERY', 10: '0', 11: '1', 12: '->'},
}
_DELTA = np.array([1, -1, 2, -2])
# Lookup table for the 16 affine functions of three bits, including constants.
_BITS = (np.arange(8)[:, None] >> np.arange(3)) & 1
_LINEAR = (_BITS @ _BITS.T) % 2
_AFFINE = np.concatenate((_LINEAR, 1 - _LINEAR))


def _shuffle(a, rng):
    order = rng.random(a.shape[:2]).argsort(1)
    return a[np.arange(len(a))[:, None], order]


def _pair(a):
    return np.repeat(a[:, None, :], 2, axis=1)


def _plan(split, n, rng):
    e = names(rng, split, n, 13)
    # Six edge triples (from, action, to). The two root choices are listed first.
    src = e[:, [2, 2, 3, 4, 5, 6]]
    act = e[:, [0, 1, 9, 10, 11, 12]]
    edges = np.stack([src, act, e[:, 3:9]], axis=-1)
    edges[:, 2:] = _shuffle(edges[:, 2:], rng)
    x = np.empty((n, 2, 23), dtype=np.int16)
    x[:, :, :18] = edges.reshape(n, 1, 18)
    x[:, :, 18:] = [8, 0, 9, 0, 10]
    x[:, :, 19] = e[:, 2, None]
    x[:, :, 21] = e[:, 7:9] if split == 'transfer' else e[:, 5:7]
    return x, e[:, :2]


def _tools(split, n, rng):
    e = names(rng, split, n, 4)
    # Choose either parity class, shuffled. Every pair of distinct features
    # takes all four binary values exactly once.
    base = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
    bits = _shuffle(base[None] ^ rng.integers(2, size=(n, 1, 3)), rng)
    feat = bits + np.array([10, 12, 14])
    cols = rng.random((n, 3)).argsort(1)[:, :2]
    cols.sort(axis=1)
    if split == 'transfer':
        cols = cols[:, ::-1]
    a = np.arange(n)
    i = rng.integers(4, size=n)
    clues = _pair(feat[a[:, None], i[:, None], cols])
    changed = rng.integers(2, size=n)
    clues[a, 1, changed] ^= 1
    # Within one parity class changing one given bit toggles the omitted bit too.
    other = 3 - cols.sum(1)
    target = bits[a, i].copy()
    target[a, cols[a, changed]] ^= 1
    target[a, other] ^= 1
    j = (bits == target[:, None, :]).all(2).argmax(1)
    x = np.empty((n, 2, 20), dtype=np.int16)
    x[:, :, :16] = np.concatenate([e[:, :, None], feat], axis=2).reshape(n, 1, 16)
    x[:, :, 16:] = [8, 0, 0, 9]
    x[:, :, 17:19] = clues
    return x, np.stack([e[a, i], e[a, j]], axis=1)


def _uncertain(split, n, rng):
    e = names(rng, split, n, 6)
    distance = 3 if split == 'transfer' else 2
    start = rng.integers(6 - distance, size=n)
    pos = np.arange(6)[None, :]
    # Place queried nodes at the selected positions along an undirected path.
    idx = 2 + pos - (pos > start[:, None]) - (pos > start[:, None] + distance)
    idx = np.where(pos == start[:, None], 0,
                   np.where(pos == start[:, None] + distance, 1, idx))
    path = np.take_along_axis(e, idx, axis=1)
    sign = rng.integers(2, size=(n, 5))
    a = np.arange(n)
    sign[a[:, None], start[:, None] + np.arange(distance)] = rng.integers(2, size=(n, 1))
    sign = _pair(sign)
    sign[a, 1, start + rng.integers(distance, size=n)] ^= 1
    chosen = rng.random((n, 5)).argsort(1)
    lower = np.where(sign, path[:, None, :-1], path[:, None, 1:])
    upper = np.where(sign, path[:, None, 1:], path[:, None, :-1])
    x = np.empty((n, 2, 18), dtype=np.int16)
    x[:, :, 0] = 8
    x[:, :, 1:3] = e[:, None, :2]
    x[:, :, 3::3] = np.take_along_axis(lower, chosen[:, None, :], axis=2)
    x[:, :, 4::3] = 9
    x[:, :, 5::3] = np.take_along_axis(upper, chosen[:, None, :], axis=2)
    return x, np.broadcast_to([10, 11], (n, 2))


def _explore(split, n, rng):
    e = names(rng, split, n, 10)
    margin = 2 if split == 'transfer' else 1
    lo = rng.integers(1, 5 - margin, size=n)
    count = lo[:, None, None, None] + np.eye(2, dtype=int)[None, :, None, :] * margin
    rank = rng.random((n, 8, 2)).argsort(1)[:, None]
    bits = (rank < count) ^ rng.integers(2, size=(n, 1, 1, 2))
    x = np.empty((n, 2, 28), dtype=np.int16)
    x[:, :, 0] = 8
    x[:, :, 1:3] = e[:, None, :2]
    x[:, :, 3:27:3] = e[:, None, 2:]
    x[:, :, 4:27:3], x[:, :, 5:27:3] = 10 + bits[..., 0], 10 + bits[..., 1]
    x[:, :, -1] = 9
    return x, e[:, :2]


def _error(split, n, rng):
    length = 6 if split == 'transfer' else 4
    e = names(rng, split, n, length)
    initial = rng.integers(8, size=(n, 1))
    ops = rng.integers(4, size=(n, length))
    values = (initial + np.cumsum(_DELTA[ops], axis=1)) % 8
    idx = rng.random((n, length)).argsort(1)[:, :2]
    altered = _pair(ops)
    altered[np.arange(n)[:, None], np.arange(2), idx] = (
        np.take_along_axis(ops, idx, axis=1) + rng.integers(1, 4, size=(n, 2))) % 4
    x = np.empty((n, 2, 3 + 3 * length), dtype=np.int16)
    x[:, :, 0] = 8
    x[:, :, 1] = 20 + initial
    x[:, :, 2:-1:3] = e[:, None]
    x[:, :, 3:-1:3] = 10 + altered
    x[:, :, 4:-1:3] = 20 + values[:, None]
    x[:, :, -1] = 9
    return x, np.take_along_axis(e, idx, axis=1)


def _meta(split, n, rng):
    e = names(rng, split, n, 2)
    # A random centre and its three neighbours determine a unique affine rule.
    mask = rng.choice([3, 4] if split == 'transfer' else [1, 2, 5, 6, 7], size=n)
    rule = mask + 8 * rng.integers(2, size=n)
    centre = rng.integers(8, size=(n, 1))
    demo = _shuffle(centre ^ [0, 1, 2, 4], rng)
    rest = centre ^ [3, 5, 6, 7]
    truth = _AFFINE[rule[:, None], rest]
    key = rng.random((n, 4))
    order = np.stack([(key + (truth != i)).argmin(axis=1) for i in range(2)], axis=1)
    q = np.take_along_axis(rest, order, axis=1)
    x = np.empty((n, 2, 27), dtype=np.int16)
    x[:, :, 0] = 8
    x[:, :, 1:3] = e[:, None]
    ex = np.empty((n, 4, 5), dtype=np.int16)
    ex[:, :, :3] = 10 + _BITS[demo]
    ex[:, :, 3] = 12
    ex[:, :, 4] = np.take_along_axis(e, _AFFINE[rule[:, None], demo], axis=1)
    x[:, :, 3:23] = ex.reshape(n, 1, 20)
    x[:, :, 23] = 9
    x[:, :, 24:] = 10 + _BITS[q]
    return x, e


def generate(task, split, n, rng):
    fn = {13: _plan, 14: _tools, 15: _uncertain, 16: _explore, 17: _error, 18: _meta}[task]
    x, y = fn(split, n, rng)
    order = rng.integers(2, size=(n, 1)) ^ np.arange(2)
    rows = np.arange(n)[:, None]
    return x[rows, order].astype(np.int16), y[rows, order].astype(np.int16)


def solve(task, x):
    """Reconstruct answers using only the serialized input, with no random state."""
    z = x.reshape(-1, x.shape[-1])
    row = np.arange(len(z))
    if task == 13:
        edge = z[:, :18].reshape(-1, 6, 3)
        src, action, dst = edge.transpose(2, 0, 1)
        reach = dst == z[:, 21, None]
        for _ in range(2):
            reach |= ((dst[:, :, None] == src[:, None, :]) & reach[:, None, :]).any(2)
        win = reach & (src == z[:, 19, None])
        assert (win.sum(1) == 1).all()
        y = action[row, win.argmax(1)]
    elif task == 14:
        tools = z[:, :16].reshape(-1, 4, 4)
        match = (tools[:, :, 1:, None] == z[:, None, None, 17:19]).any(2)
        win = match.all(2)
        assert (win.sum(1) == 1).all() and (match.sum(1) == 2).all()
        y = tools[row, win.argmax(1), 0]
    elif task == 15:
        src, dst = z[:, 3:18:3], z[:, 5:18:3]
        # Transitive closure on visible edges.
        link = dst[:, :, None] == src[:, None, :]
        reach = src[:, None, :] == z[:, 1:3, None]
        for _ in range(4):
            reach |= (reach[:, :, :, None] & link[:, None]).any(2)
        certain = (reach & (dst[:, None, :] == z[:, 2:0:-1, None])).any((1, 2))
        y = np.where(certain, 10, 11)
    elif task == 16:
        cnt = (z[:, 3:27].reshape(-1, 8, 3)[:, :, 1:] == 11).sum(1)
        # Minimise expected remaining hypotheses with a uniform prior.
        score = cnt**2 + (8 - cnt)**2
        assert (score[:, 0] != score[:, 1]).all()
        y = z[row, 1 + score.argmin(1)]
    elif task == 17:
        seq = z[:, 2:-1].reshape(len(z), -1, 3)
        prev = np.column_stack([z[:, 1], seq[:, :-1, 2]])
        err = (prev + _DELTA[seq[:, :, 1] - 10] - seq[:, :, 2]) % 8 != 0
        assert (err.sum(1) == 1).all()
        y = seq[row, err.argmax(1), 0]
    elif task == 18:
        demo = z[:, 3:23].reshape(-1, 4, 5)
        d = (demo[:, :, :3] - 10) @ np.array([1, 2, 4])
        q = (z[:, 24:27] - 10) @ np.array([1, 2, 4])
        assert not (d == q[:, None]).any()
        values = demo[:, :, 4] == z[:, 2, None]
        consistent = (_AFFINE[:, d] == values[None]).all(2)
        assert (consistent.sum(0) == 1).all()
        y = z[row, 1 + _AFFINE[consistent.argmax(0), q]]
    else:
        raise ValueError(task)
    return y.reshape(x.shape[:2]).astype(np.int16)
