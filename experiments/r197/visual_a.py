"""Image-conditioned object attributes, rotation and example transfer for R197."""
from functools import lru_cache
from itertools import combinations

import numpy as np


INFO = {
    3: ('视觉属性绑定', '四个双色图形，问指定图形左半或右半的颜色', '只交换目标图形左右颜色', '方形和菱形从相邻改为对角'),
    5: ('视觉空间旋转', '看一张彩色方格图，按角度求旋转后指定格的颜色', '对调原图中两格颜色', '留出角度与查询格搭配'),
    6: ('视觉示例类比', '前三帧依次给示范前后和新图，问同变换后指定格的颜色', '只改变示范结果帧', '留出角度与查询格搭配'),
}

# The last row is background only. Outputs have one fixed token per foreground color.
RGB = np.array([
    (235, 40, 50), (18, 190, 68), (35, 91, 242), (255, 230, 39),
    (8, 220, 228), (243, 45, 198), (255, 136, 30), (130, 49, 207),
    (154, 240, 41), (255, 255, 255), (137, 137, 137), (142, 76, 35),
    (36, 39, 106), (255, 160, 190), (128, 186, 253), (123, 250, 181),
    (0, 0, 0),
], dtype=np.uint8)
COLORS = {192+i: name for i, name in enumerate((
    'RED', 'GREEN', 'BLUE', 'YELLOW', 'CYAN', 'MAGENTA', 'ORANGE', 'PURPLE',
    'LIME', 'WHITE', 'GRAY', 'BROWN', 'NAVY', 'PINK', 'SKY', 'MINT'))}
_POS = {16+i: f'P{i//3+1}{i%3+1}' for i in range(9)}
LABELS = {
    3: {8: 'SQUARE', 9: 'DIAMOND', 10: 'CROSS', 11: 'TRIANGLE',
        12: 'LEFT', 13: 'RIGHT', 14: 'COLOR', **COLORS},
    5: {**_POS, **{10+i: f'CW{i*90}' for i in range(4)}, **COLORS},
    6: {**_POS, 14: 'APPLY', **COLORS},
}


@lru_cache(maxsize=2)
def _pools(k):
    # Split whole sets (before layout). Keep cyclic relabelings together so
    # that each color appears in exactly the same number of sets per split.
    pool = np.array(list(combinations(range(16), k)), dtype=np.int16)
    bits = np.sum(1 << pool.astype(np.int32), axis=1, dtype=np.int64)
    orbit = np.minimum.reduce([((bits >> j) | (bits << (16-j))) & 65535 for j in range(16)])
    groups, which = np.unique(orbit, return_inverse=True)
    bucket = np.random.default_rng(1970300+k).permutation(len(groups))[which] % 10
    return {'train': pool[bucket < 7], 'dev': pool[bucket == 7],
            'test': pool[bucket == 8], 'transfer': pool[bucket == 9]}


def _colors(rng, split, n, k):
    pool = _pools(k)[split]
    sets = pool[rng.integers(len(pool), size=n)]
    return np.take_along_axis(sets, rng.random((n, k)).argsort(axis=1), axis=1)


def _shape_frames(latent):
    """Rasterize both scenes in parallel. Each shape occupies a 16 by 16 tile."""
    y, x = np.indices((32, 32))
    slot = 2*(y//16) + x//16
    row, col = y % 16, x % 16
    dy, dx = np.abs(row-7.5), np.abs(col-7.5)
    square = np.maximum(dx, dy) < 7
    masks = np.stack([square, dy + dx <= 7, square & (np.minimum(dx, dy) < 3),
                      square & (dx <= row/2)])
    filled = masks[latent[..., slot], y, x]
    colors = latent[..., 4 + 2*slot + (col >= 8)]
    rgb = RGB[np.where(filled, colors, 16)]
    return np.ascontiguousarray(np.moveaxis(rgb, -1, -3)[:, :, None])


def _objects(rng, split, n):
    # 0=square, 1=diamond, 2=cross, 3=triangle. XOR 1/2 moves sideways
    # or vertically, XOR 3 moves to the diagonally opposite tile.
    j = np.arange(n)
    pos = rng.integers(4, size=n)
    diff = np.full(n, 3) if split == 'transfer' else rng.integers(1, 3, size=n)
    rest = np.where(diff == 1, 2, 1)
    other = np.where(rng.integers(2, size=n), rest, rest ^ diff)
    loc = pos[:, None] ^ np.stack([np.zeros(n, dtype=int), diff, other, other ^ diff], axis=1)
    shape, side = rng.integers(4, size=n), rng.integers(2, size=n)
    x = np.empty((n, 2, 3), dtype=np.int16)
    x[:, :, 0], x[:, :, 1], x[:, :, 2] = 14, 8+shape[:, None], 12+side[:, None]
    color = _colors(rng, split, n, 8)
    slot = 2*loc[j, shape]
    latent = np.empty((n, 2, 12), dtype=np.int16)
    latent[:, :, :4] = loc.argsort(axis=1)[:, None, :]
    latent[:, :, 4:] = color[:, None, :]
    latent[j, 1, 4+slot] = color[j, slot+1]
    latent[j, 1, 5+slot] = color[j, slot]
    y = 192 + np.stack([color[j, slot+side], color[j, slot+1-side]], axis=1)
    return x, y, latent


def _board_frames(boards):
    """boards is (pairs, 2, time, 9) in row-major order."""
    coord = ((np.arange(32) - 1) // 10).clip(0, 2)
    index = coord[:, None] * 3 + coord[None, :]
    rgb = RGB[boards[..., index]]
    # Three 10 by 10 tiles along each axis and one black pixel of outer margin.
    rgb[..., [0, 31], :, :] = 0
    rgb[..., :, [0, 31], :] = 0
    return np.ascontiguousarray(np.moveaxis(rgb, -1, -3))


def _boards(task, rng, split, n):
    j = np.arange(n)
    rim = np.array([0, 1, 2, 5, 8, 7, 6, 3])
    q = rng.permutation(n) % 8
    x = np.empty((n, 2, 2), dtype=np.int16)
    x[:, :, 1] = 16 + rim[q, None]
    base = _colors(rng, split, n, 9)
    offset = 2 if split == 'transfer' else 0
    if task == 5:
        turn = (rng.integers(2, size=n) - q + offset) % 4
        x[:, :, 0] = 10 + turn[:, None]
        source = rim[(q - 2*turn) % 8]
        distractor = (source + rng.integers(1, 9, size=n)) % 9
        latent = np.repeat(base[:, None, :], 2, axis=1)
        latent[j, 1, source] = base[j, distractor]
        latent[j, 1, distractor] = base[j, source]
        y = 192 + np.stack([base[j, source], base[j, distractor]], axis=1)
    else:
        turn = (np.arange(2)[None] - q[:, None] + offset) % 4
        x[:, :, 0] = 14
        demo = _colors(rng, split, n, 9)
        latent = np.empty((n, 2, 27), dtype=np.int16)
        latent[:, :, :9] = demo[:, None, :]
        mappings = np.stack([np.rot90(np.arange(9).reshape(3, 3), -i).ravel() for i in range(4)])
        latent[:, :, 9:18] = np.take_along_axis(demo[:, None, :], mappings[turn], axis=2)
        latent[:, :, 18:] = base[:, None, :]
        source = rim[(q[:, None] - 2*turn) % 8]
        y = 192 + np.take_along_axis(base, source, axis=1)
    return x, y, latent


def generate(task, split, n, rng):
    if task == 3:
        x, y, latent = _objects(rng, split, n)
    elif task in (5, 6):
        x, y, latent = _boards(task, rng, split, n)
    else:
        raise ValueError(task)
    order = rng.integers(2, size=(n, 1)) ^ np.arange(2)[None, :]
    j = np.arange(n)[:, None]
    y = y[j, order].astype(np.int16)
    latent = latent[j, order].astype(np.int16)
    frames = (_shape_frames(latent) if task == 3
              else _board_frames(latent.reshape(n, 2, -1, 9)))
    return x, y, frames, latent


def solve(task, x, latent):
    """Read the symbolic query and the scene. No orientation or answer in latent."""
    a = x.reshape(-1, x.shape[-1])
    scene = latent.reshape(-1, latent.shape[-1])
    j = np.arange(len(scene))
    if task == 3:
        matches = scene[:, :4] == a[:, 1:2] - 8
        assert np.all(matches.sum(axis=1) == 1)
        answer = scene[j, 4 + matches.argmax(axis=1)*2 + (a[:, 2]-12)]
    elif task == 5:
        r, c = divmod(a[:, 1]-16, 3)
        for i in range(3):
            rot = a[:, 0] > 10+i
            r, c = np.where(rot, 2-c, r), np.where(rot, r, c)
        answer = scene[j, 3*r+c]
    elif task == 6:
        post = scene[j, 9 + a[:, 1]-16]
        same = scene[:, :9] == post[:, None]
        assert np.all(same.sum(axis=1) == 1)
        answer = scene[j, 18 + same.argmax(axis=1)]
    else:
        raise ValueError(task)
    return (192 + answer).reshape(-1, 2).astype(np.int16)
