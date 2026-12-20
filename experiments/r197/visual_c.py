"""R197.13v / 14v. Paired visual worlds with a shared, task-relevant query."""
import numpy as np

from .common import names


INFO = {
    13: ('目标规划', '沿两段车道到指定颜色终点，选底部首个岔口', '切换一段的交叉桥', '未见过的终点颜色组合'),
    14: ('工具使用', '从四把工具中找符合两项规格的一把', '调换目标与干扰工具的位置', '重组端头、柄型、抓取器'),
}
LABELS = {
    13: {8: 'LEFT', 9: 'RIGHT', 10: 'GOAL', 11: 'FIRST', 12: 'RED', 13: 'GOLD',
         14: 'GREEN', 15: 'CYAN', 16: 'BLUE', 17: 'PINK'},
    14: {8: 'NEED', 10: 'ROUND', 11: 'SQUARE', 12: 'STRAIGHT',
         13: 'BENT', 14: 'HOOK', 15: 'MAGNET'},
}
_PALETTE = np.array([[254, 66, 48], [250, 207, 27], [43, 235, 97], [10, 214, 235],
                     [90, 99, 255], [247, 87, 225]], dtype=np.uint8)


def _map(shift, segment, colours):
    # Shape (batch,32,32,3). Both routes are continuous at an X bridge,
    # where no turn is legal. At the lower fork either entrance is legal.
    count = len(shift)
    y, x = np.indices((32, 32))
    canvas = np.full((count, 32, 32, 3), [10, 20, 35], dtype=np.uint8)
    a = 7 + shift[:, 0, None, None]
    b = 24 + shift[:, 1, None, None]
    mid = 14 + shift[:, 2, None, None]
    for j, (bottom, top) in enumerate([(24, mid), (mid, 4)]):
        active = (y <= bottom) & (y >= top)
        f = (bottom - y) / (bottom - top) * segment[:, j, None, None]
        one = a + f * (b - a)
        two = b - f * (b - a)
        canvas[active & ((abs(x - one) <= 1.5) | (abs(x - two) <= 1.5))] = [192, 205, 219]
    for side in (a, b):
        line = side + (16 - side) * (y - 24) / 5.
        canvas[(y >= 24) & (y <= 29) & (abs(x - line) <= 1.5)] = [192, 205, 219]
    canvas[:, 27:31, 14:18] = [255, 255, 255]
    for j, centre in enumerate((a, b)):
        mask = (abs(x - centre) <= 3) & (abs(y - 4) <= 3)
        canvas[mask] = np.repeat(_PALETTE[colours[:, j]], 49, axis=0)
    return canvas


def _plan(split, n, rng):
    labels = names(rng, split, n, 2)
    first = rng.integers(6, size=n)
    gap = 3 if split == 'transfer' else rng.choice([1, 2, 4, 5], size=n)
    colours = np.column_stack([first, (first + gap) % 6])
    goal = rng.integers(2, size=n)
    a = np.arange(n)
    x = np.empty((n, 2, 7), dtype=np.int16)
    x[:] = [8, 0, 9, 0, 10, 0, 11]
    x[:, :, 1], x[:, :, 3] = labels[:, 0, None], labels[:, 1, None]
    x[:, :, 5] = 12 + colours[a, goal, None]
    shift = rng.integers(-2, 3, size=(n, 3))
    seg = np.repeat(rng.integers(2, size=(n, 1, 2)), 2, axis=1)
    seg[a, 1, rng.integers(2, size=n)] ^= 1
    l = np.concatenate((seg, np.repeat(colours[:, None], 2, axis=1),
                        np.repeat(shift[:, None], 2, axis=1)), axis=-1)
    answer = np.take_along_axis(labels, goal[:, None] ^ seg[:, :, 0] ^ seg[:, :, 1], axis=1)
    flat = l.reshape(-1, 7)
    frames = _map(flat[:, 4:], flat[:, :2], flat[:, 2:4])
    return x, answer, frames, l


def _icons():
    # Bit 0 head geometry, bit 1 handle geometry, bit 2 grip geometry.
    idx, y, x = np.indices((8, 16, 16))
    canvas = np.full((8, 16, 16, 3), [13, 25, 38], dtype=np.uint8)
    canvas[:, [0, 15], :] = [36, 53, 71]
    canvas[:, :, [0, 15]] = [36, 53, 71]
    bent = (idx & 2) > 0
    shaft = ((~bent & (abs(x - 7) <= 1)) |
             (bent & (((y == 7) | (y == 10)) & (x >= 6) & (x <= 12))) |
             (bent & (y >= 7) & (y <= 10) & (x >= 10) & (x <= 12)))
    canvas[(y >= 6) & (y <= 10) & shaft] = [68, 195, 240]
    round_head = (y - 4)**2 + (x - 7)**2 <= 9
    square_head = (abs(y - 4) <= 3) & (abs(x - 7) <= 3)
    canvas[np.where(idx % 2 == 0, round_head, square_head)] = [248, 177, 45]
    hook = (((x == 7) | (x == 8)) & (y >= 10) & (y <= 13)) | (
        (y >= 13) & (y <= 14) & (x >= 4) & (x <= 8)) | ((y == 12) & (x == 4))
    magnet = ((y == 11) & (abs(x - 7) <= 4)) | (
        (y >= 11) & (y <= 14) & (abs(x - 7) >= 3) & (abs(x - 7) <= 4))
    canvas[np.where(idx < 4, hook, magnet)] = [235, 105, 154]
    return canvas


def _tools(split, n, rng):
    labels = names(rng, split, n, 4)
    ids = np.array([1, 2, 4, 7] if split == 'transfer' else [0, 3, 5, 6])
    order = rng.random((n, 4)).argsort(1)
    initial = ids[order]
    a = np.arange(n)
    winners = rng.random((n, 4)).argsort(1)[:, :2]
    clue_cols = rng.random((n, 3)).argsort(1)[:, :2]
    clue = (initial[a, winners[:, 0], None] >> clue_cols) & 1
    x = np.empty((n, 2, 7), dtype=np.int16)
    x[:, :, 0] = 8
    x[:, :, 1:3] = (10 + 2 * clue_cols + clue)[:, None]
    x[:, :, 3:] = labels[:, None]
    l = np.repeat(initial[:, None], 2, axis=1)
    l[a[:, None], 1, winners] = initial[a[:, None], winners[:, ::-1]]
    icons = _icons()[l.reshape(-1, 2, 2)]
    frames = icons.transpose(0, 1, 3, 2, 4, 5).reshape(2*n, 32, 32, 3)
    return x, np.take_along_axis(labels, winners, axis=1), frames, l


def generate(task, split, n, rng):
    x, y, frames, l = {13: _plan, 14: _tools}[task](split, n, rng)
    frames = frames.transpose(0, 3, 1, 2).reshape(n, 2, 1, 3, 32, 32)
    a = np.arange(n)[:, None]
    order = rng.integers(2, size=(n, 1)) ^ np.arange(2)
    return (x[a, order], y[a, order].astype(np.int16), frames[a, order],
            l[a, order].astype(np.int16))


def solve(task, x, latent):
    if task == 13:
        # Simulate each legal action forward to its endpoint.
        columns = np.broadcast_to(np.arange(2), x.shape[:2] + (2,))
        for j in (0, 1):
            columns = np.where(latent[:, :, j, None], 1 - columns, columns)
        ends = np.take_along_axis(latent[:, :, 2:4], columns, axis=2) + 12
        win = (ends == x[:, :, 5, None])
        labels = x[:, :, [1, 3]]
    elif task == 14:
        parts = ((latent[..., None] >> np.arange(3)) & 1) + [10, 12, 14]
        matches = (parts[..., None] == x[:, :, None, None, 1:3]).any(3)
        assert (matches.sum(2) == 2).all()
        win = matches.all(3)
        labels = x[:, :, 3:7]
    else:
        raise ValueError(task)
    assert (win.sum(2) == 1).all()
    return np.sum(labels * win, axis=2).astype(np.int16)
