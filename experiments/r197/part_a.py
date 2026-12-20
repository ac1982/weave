"""Single-output symbolic pairs, R197.01 through R197.06."""
import numpy as np

from .common import names


INFO = {
    1: ('关系追踪', '三条乱序五边链，从指定起点走四步', '交换两链同一步的终点', '沿每条链逆序呈现边'),
    2: ('指代消解', '从两个相反线索中找指定代词所指实体', '只换问题中的代词', '熟悉代词首次配对'),
    3: ('属性绑定', '按人和属性查询四人八条事实', '换人或换属性', '同一个人的两条记录分开给出'),
    4: ('状态更新', '读四个初值和四次覆盖，取指定对象的最新值', '只改一次写入的对象', '同一对象写入三次或两对象各写两次'),
    5: ('空间旋转', '给示范和角度，找旋转后指定格的物体', '改变示范中的旋转及角度指令', '留出角度与查询位置的搭配'),
    6: ('示例类比', '从示范推断旋转，再用于另一张方格图', '只改变示范的旋转结果', '留出角度与查询位置的搭配'),
}

_GRID = {8: 'TO', 9: 'NEW', **{16+i: f'P{i//3+1}{i%3+1}' for i in range(9)}}
LABELS = {
    1: {},
    2: {8: 'FIT_FAIL', 9: 'HOLD_FAIL', 10: 'TOO_BIG', 11: 'TOO_SMALL',
        12: 'CAUSE', 13: 'REF', **{16+i: f'v{i}' for i in range(8)}},
    3: {8: 'COLOR', 9: 'SHAPE', 10: 'GET'},
    4: {8: 'INIT', 9: 'SET', 10: 'GET'},
    5: {**_GRID, **{10+i: f'CW{i*90}' for i in range(4)}},
    6: {**_GRID, 14: 'APPLY'},
}


def _twice(a):
    return np.repeat(a[:, None, :], 2, axis=1)


def _chains(rng, split, n):
    # Number edges by depth * 3 + chain. The first two visible sources
    # always form the split key, regardless of the presentation order.
    ids = names(rng, split, n, 18)
    order = rng.random((n, 15))
    if split == 'transfer':
        # Independently order the five slots on each chain, tail to head.
        order = np.sort(order.reshape(n, 5, 3), axis=1)[:, ::-1].reshape(n, 15)
    order = order.argsort(axis=1)
    canonical = np.take_along_axis(ids[:, :15], order.argsort(axis=1), axis=1)
    node = np.concatenate([canonical, ids[:, 15:]], axis=1)
    j = np.arange(n)
    start = rng.integers(3, size=n)
    alt = (start + rng.integers(1, 3, size=n)) % 3
    depth = rng.integers(4, size=n) * 3
    end = _twice(node[:, 3:])
    end[j, 1, depth + start] = node[j, depth + 3 + alt]
    end[j, 1, depth + alt] = node[j, depth + 3 + start]
    x = np.empty((n, 2, 31), dtype=np.int16)
    x[:, :, :30:2] = ids[:, None, :15]
    x[:, :, 1:30:2] = np.take_along_axis(end, order[:, None, :], axis=2)
    x[:, :, 30] = node[j, start][:, None]
    y = np.stack([node[j, 12 + start], node[j, 12 + alt]], axis=1)
    return x, y


def _refer(rng, split, n):
    entity = names(rng, split, n, 2)
    orientation, first_big = rng.integers(2, size=(2, n))
    i = rng.integers(8, size=n)
    offset = rng.choice([1, 7] if split == 'transfer' else [2, 3, 4, 5, 6], size=n)
    u, v = i + 16, (i + offset) % 8 + 16
    a = np.empty((n, 11), dtype=np.int16)
    a[:, 0], a[:, 1], a[:, 2] = entity[:, 0], 8 + orientation, entity[:, 1]
    a[:, 3], a[:, 4], a[:, 5] = 12, u, 11 - first_big
    a[:, 6], a[:, 7], a[:, 8] = 12, v, 10 + first_big
    a[:, 9], a[:, 10] = 13, u
    x = _twice(a)
    x[:, 1, 10] = v
    # FIT_FAIL means the object on the left is too big for the one on the right.
    left = (orientation == 0) == first_big.astype(bool)
    y = np.where(left[:, None], entity, entity[:, ::-1])
    return x, y


def _lookup(rng, split, n):
    ids = names(rng, split, n, 12)
    people = np.broadcast_to(np.arange(4), (n, 4))
    key = rng.integers(2, size=(n, 4))
    if split == 'transfer':
        # Separate the two attributes by a complete round over all four people.
        person = np.concatenate([people, people], axis=1)
        attr = np.concatenate([key, 1-key], axis=1)
    else:
        person = np.repeat(people, 2, axis=1)
        attr = np.stack([key, 1-key], axis=-1).reshape(n, 8)
    a = np.empty((n, 27), dtype=np.int16)
    a[:, 0:24:3] = np.take_along_axis(ids, person, axis=1)
    a[:, 1:24:3] = 8 + attr
    a[:, 2:24:3] = np.take_along_axis(ids, 4 + person*2 + attr, axis=1)
    a[:, 24:] = 10
    x = _twice(a)
    p = rng.integers(4, size=n)
    k = rng.integers(2, size=n)
    change_key = rng.integers(2, size=n)
    alt = (p + rng.integers(1, 4, size=n)) % 4
    qp = np.stack([p, np.where(change_key, p, alt)], axis=1)
    qk = np.stack([k, k ^ change_key], axis=1)
    x[:, :, 25] = np.take_along_axis(ids, qp, axis=1)
    x[:, :, 26] = 8 + qk
    return x, np.take_along_axis(ids, 4 + 2*qp + qk, axis=1)


def _state(rng, split, n):
    ids = names(rng, split, n, 12)
    # Columns of role assign entity indices to A,B,C,D. The question always
    # names A. Alter the recipient of its last write, keeping the value fixed.
    role = rng.random((n, 4)).argsort(axis=1)
    if split == 'transfer':
        targets = np.broadcast_to([0, 0, 0, 1], (n, 4))
        new_target = np.ones(n, dtype=int)
    else:
        repeat = rng.integers(2, size=(n, 1)).astype(bool)
        targets = np.where(repeat, [0, 0, 1, 2], [0, 1, 1, 2])
        new_target = np.where(repeat[:, 0], 1, 3)
    t = np.take_along_axis(targets, rng.random((n, 4)).argsort(axis=1), axis=1)
    last = np.where(t == 0, np.arange(4), -1).max(axis=1)
    j = np.arange(n)
    t = _twice(t)
    t[j, 1, last] = new_target
    x = np.empty((n, 2, 26), dtype=np.int16)
    x[:, :, 0:12:3], x[:, :, 12:24:3] = 8, 9
    x[:, :, 1:12:3] = ids[:, None, :4]
    x[:, :, 13:24:3] = ids[j[:, None, None], role[j[:, None, None], t]]
    x[:, :, 2:24:3] = ids[:, None, 4:]
    x[:, :, 24], x[:, :, 25] = 10, ids[j, role[:, 0]][:, None]
    # Forward execution with the initial value as the default.
    answer = np.broadcast_to(ids[j, 4 + role[:, 0]][:, None], (n, 2))
    for pos in range(4):
        answer = np.where(t[:, :, pos] == 0, ids[:, None, 8 + pos], answer)
    return x, answer


def _grid(task, rng, split, n):
    ids = names(rng, split, n, 18)
    demo, subject = ids[:, :9], ids[:, 9:]
    rim = np.array([0, 1, 2, 5, 8, 7, 6, 3])
    q = rng.permutation(n) % 8
    # For each queried cell, hold out two of the four rotations. Every
    # angle and every input and output cell is covered in both splits.
    turn = (np.arange(2)[None] - q[:, None] + (2 if split == 'transfer' else 0)) % 4
    x = np.empty((n, 2, 31), dtype=np.int16)
    x[:, :, :9] = demo[:, None, :]
    x[:, :, 9] = 8
    mapping = np.stack([np.rot90(np.arange(9).reshape(3, 3), -a).ravel() for a in range(4)])
    x[:, :, 10:19] = np.take_along_axis(demo[:, None, :], mapping[turn], axis=2)
    x[:, :, 19] = 9
    x[:, :, 20:29] = subject[:, None, :]
    x[:, :, 29] = 10 + turn if task == 5 else 14
    x[:, :, 30] = 16 + rim[q, None]
    source = rim[(q[:, None] - 2 * turn) % 8]
    return x, np.take_along_axis(subject, source, axis=1)


def generate(task, split, n, rng):
    if task in (5, 6):
        x, y = _grid(task, rng, split, n)
    else:
        x, y = {1: _chains, 2: _refer, 3: _lookup, 4: _state}[task](rng, split, n)
    order = (rng.integers(2, size=(n, 1)) ^ np.arange(2)[None, :])
    row = np.arange(n)[:, None]
    return x[row, order].astype(np.int16), y[row, order].astype(np.int16)


def solve(task, x):
    """Recover both answers from the unpadded prompts alone."""
    a = np.asarray(x).reshape(-1, x.shape[-1])
    j = np.arange(len(a))
    if task == 1:
        src, dst = a[:, :30:2], a[:, 1:30:2]
        ans = a[:, 30]
        for _ in range(4):
            match = src == ans[:, None]
            assert (match.sum(axis=1) == 1).all()
            ans = dst[j, match.argmax(axis=1)]
    elif task == 2:
        clue = np.where(a[:, 10] == a[:, 4], a[:, 5], a[:, 8])
        large = np.where(a[:, 1] == 8, a[:, 0], a[:, 2])
        small = np.where(a[:, 1] == 8, a[:, 2], a[:, 0])
        ans = np.where(clue == 10, large, small)
    elif task == 3:
        match = (a[:, :24:3] == a[:, 25:26]) & (a[:, 1:24:3] == a[:, 26:27])
        assert (match.sum(axis=1) == 1).all()
        ans = a[j, 3 * match.argmax(axis=1) + 2]
    elif task == 4:
        match = a[:, 1:24:3] == a[:, 25:26]
        assert match.any(axis=1).all()
        ans = a[j, 3 * (7 - match[:, ::-1].argmax(axis=1)) + 2]
    elif task in (5, 6):
        # Match the item at the queried demo output to its original location.
        # Its index identifies the corresponding item on the new board.
        q = a[:, 30] - 16
        match = a[:, :9] == a[j, 10 + q][:, None]
        assert (match.sum(axis=1) == 1).all()
        source = match.argmax(axis=1)
        if task == 5:
            r, c = divmod(q, 3)
            for i in range(3):
                rotate = a[:, 29] > 10 + i
                r, c = np.where(rotate, 2 - c, r), np.where(rotate, r, c)
            assert np.array_equal(3*r + c, source)
        ans = a[j, 20 + source]
    else:
        raise ValueError(task)
    return ans.astype(np.int16).reshape(-1, 2)
