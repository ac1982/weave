"""Small videos for R197.09, .11 and .12. All task state labels are hidden from Cortex."""
import numpy as np

from .common import names

INFO = {
    9: ('因果发现', '看四次双开关干预，找指定开关控制的灯', '交换两根接线', '交换上下两排器件'),
    11: ('对象恒存', '圆和方放入箱子，封箱后问指定物品在哪侧', '交换装箱前的两件物品', '插入遮挡两箱的一帧'),
    12: ('心智理论', '看两位观察者的眼睛，预测指定观察者找球的位置', '只换末次睁眼者', '增加一次移动'),
}
LABELS = {
    9: {8: 'LAMP_OF', **{12+i: f'SW{i+1}' for i in range(4)},
        **{20+i: f'LAMP{i+1}' for i in range(4)}},
    11: {8: 'LOCATE', 12: 'CIRCLE', 13: 'SQUARE', 20: 'LEFT', 21: 'RIGHT'},
    12: {8: 'SEARCH_BY', 12: 'LEFT_AGENT', 13: 'RIGHT_AGENT',
         **{20+i: f'SLOT{i+1}' for i in range(4)}},
}


def _rect(canvas, x, y, w, h, color):
    canvas[:, y:y+h, x:x+w] = np.asarray(color)[..., None, None, :]


def _disc(canvas, x, y, r, color):
    dy, dx = np.ogrid[-r:r+1, -r:r+1]
    inside = (dx * dx + dy * dy) <= r * r
    cut = canvas[:, y-r:y+r+1, x-r:x+r+1]
    cut[:, inside] = np.asarray(color)[..., None, :]


def _rgb(r, g, b):
    return np.stack(np.broadcast_arrays(r, g, b), axis=-1).astype(np.uint8)


def _scene(rng, split, n, ticks, choices):
    # Split the green-channel levels of two foreground kinds as an unordered
    # pair. Individual levels remain familiar; both always appear in the video.
    a, b = np.repeat(names(rng, split, n, 2) - 64, 2, axis=0).T
    q = rng.integers(choices, size=n).repeat(2)
    frame = np.empty((2*n, ticks, 32, 32, 3), dtype=np.uint8)
    bg = rng.integers(10, 44, size=(n, 3)).repeat(2, axis=0)
    frame[:] = bg[:, None, None, None, :]
    return frame, q, a, b


def _switches(rng, split, n):
    # For each trial, illuminate precisely the lamps whose switches were flipped.
    frame, q, a, b = _scene(rng, split, n, 4, 4)
    m = len(q)
    order = rng.random((n, 4)).argsort(axis=1)
    flags = np.eye(4, dtype=bool)[order]
    flags |= np.roll(flags, -1, axis=1)
    flags = flags[np.arange(n)[:, None], rng.random((n, 4)).argsort(axis=1)].repeat(2, axis=0)
    links = rng.random((n, 4)).argsort(axis=1).repeat(2, axis=0)
    j = np.arange(1, m, 2)
    u = q[j]
    v = (u + rng.integers(1, 4, size=n)) % 4
    links[j, u], links[j, v] = links[j, v], links[j, u]
    bulbs = np.take_along_axis(flags, links.argsort(axis=1)[:, None, :], axis=2)
    sy, ly = (8, 23) if split == 'transfer' else (23, 8)
    panel = frame.reshape(-1, 32, 32, 3)
    switch_color = _rgb(25, 110 + a, 245).repeat(4, axis=0)
    lamp_color = _rgb(255, 108 + b, 27).repeat(4, axis=0)
    for col, xc in enumerate((4, 12, 20, 28)):
        on = flags[:, :, col].reshape(-1, 1)
        lit = bulbs[:, :, col].reshape(-1, 1)
        _rect(panel, xc-3, sy-4, 7, 10, (92, 106, 128))
        _rect(panel, xc-2, sy-3, 5, 8, (30, 44, 58))
        _rect(panel, xc-2, sy-3, 5, 4, np.where(on, switch_color, (30, 44, 58)))
        _rect(panel, xc-2, sy+1, 5, 4, np.where(on, (30, 44, 58), (135, 151, 159)))
        _rect(panel, xc-1, ly+3, 3, 2, (124, 133, 151))
        _disc(panel, xc, ly, 3, np.where(lit, lamp_color, (65, 73, 86)))
    # Check the rendered evidence, independently of the hidden wiring.
    shown = frame[:, :, sy-2, 4::8, 2] == 245
    light = frame[:, :, ly, 4::8, 0] == 255
    assert np.array_equal(shown, flags) and np.array_equal(light, bulbs)
    latent = np.concatenate([shown, light], axis=-1).reshape(m, -1)
    return frame, q, links[np.arange(m), q], latent


def _boxes(rng, split, n):
    ticks = 4 if split == 'transfer' else 3
    frame, q, a, b = _scene(rng, split, n, ticks, 2)
    m = len(q)
    # Side of the circle, red bin at entry, red bin at exit. Square and blue
    # bin are on the respective opposite sides. Initial and final are independent.
    circle = (rng.integers(2, size=(n, 1)) ^ np.arange(2)).ravel()
    entry, exit_ = rng.integers(2, size=(2, n)).repeat(2, axis=1)
    red, blue = _rgb(232, a+34, 41), _rgb(31, b+35, 235)
    item = (249, 225, 78)
    for side, xc in enumerate((8, 24)):
        for t in (0, 1, ticks-1):
            panel = frame[:, t]
            pos = entry if t < 2 else exit_
            color = np.where(pos[:, None] == side, red, blue)
            _rect(panel, xc-6, 15, 12, 12, color)
            _rect(panel, xc-6, 14, 12, 2, (11, 17, 32))
            if t:
                _rect(panel, xc-7, 12, 14, 3, color)
                _rect(panel, xc-1, 14, 2, 4, (229, 225, 199))
        panel = frame[:, 0]
        # One bright square or circle per bin. The corner pixel distinguishes them.
        dy, dx = np.ogrid[-4:5, -4:5]
        mask = ((dy*dy + dx*dx <= 16)[None] | (circle != side)[:, None, None])
        panel[:, 3:12, xc-4:xc+5][mask] = item
    if ticks == 4:
        _rect(frame[:, 2], 0, 9, 32, 22, (82, 95, 119))
        _rect(frame[:, 2], 0, 10, 32, 2, (151, 168, 187))
    # Check that the screen and lids never leak the shape.
    assert np.array_equal(frame[::2, 1:], frame[1::2, 1:])
    shown = np.column_stack([frame[:, 0, 3, 4, 0] == 249,
                             frame[:, 0, 21, 8, 0] != 232,
                             frame[:, -1, 21, 8, 0] != 232])
    assert np.array_equal(shown, np.column_stack([circle, entry, exit_]))
    final_side = (circle ^ q) ^ entry ^ exit_
    return frame, q, final_side, shown


def _observers(rng, split, n):
    ticks = 4 if split == 'transfer' else 3
    frame, q, a, b = _scene(rng, split, n, ticks, 2)
    m = len(q)
    path = rng.random((n, 4)).argsort(axis=1)[:, :ticks].repeat(2, axis=0)
    watch = rng.integers(2, size=(n, ticks)).repeat(2, axis=0)
    watch[:, 0] = 2
    watch[1::2, -1] ^= 1
    colors = [_rgb(222, a+66, 65), _rgb(52, b+72, 233)]
    opinion = np.repeat(path[:, :1], 2, axis=1)
    for t in range(ticks):
        panel = frame[:, t]
        for side, xc in enumerate((8, 24)):
            _disc(panel, xc, 7, 6, colors[side])
            eyes_open = ((watch[:, t] == side) | (t == 0))[:, None]
            _rect(panel, xc-4, 5, 9, 5, np.where(eyes_open, (244, 246, 255), colors[side]))
            _rect(panel, xc-4, 7, 9, 1, np.where(eyes_open, (244, 246, 255), (9, 12, 15)))
            _rect(panel, xc-1, 6, 3, 3, np.where(eyes_open, (9, 12, 15), colors[side]))
        for slot, xc in enumerate((4, 12, 20, 28)):
            _rect(panel, xc-3, 20, 7, 9, (63, 73, 89))
            _disc(panel, xc, 24, 3, np.where((path[:, t] == slot)[:, None],
                                             (252, 216, 82), (63, 73, 89)))
        if t:
            opinion[np.arange(m), watch[:, t]] = path[:, t]
    seen = frame[:, :, 5, 8::16, 0] == 244
    ball = frame[:, :, 24, 4::8, 0] == 252
    assert np.all(seen[:, 0]) and np.all(seen[:, 1:].sum(2) == 1)
    assert np.all(ball.sum(2) == 1) and np.array_equal(ball.argmax(2), path)
    assert np.array_equal(seen[:, 1:].argmax(2), watch[:, 1:])
    latent = np.stack([path, watch], axis=2).reshape(m, -1)
    return frame, q, opinion[np.arange(m), q], latent


def generate(task, split, n, rng):
    frames, q, ans, latent = {9: _switches, 11: _boxes, 12: _observers}[task](rng, split, n)
    x = np.stack([np.full_like(q, 8), q+12], axis=1)
    return (x.reshape(n, 2, -1).astype(np.int16), ans.reshape(n, 2).astype(np.int16)+20,
            frames.reshape(n, 2, -1, 32, 32, 3).transpose(0, 1, 2, 5, 3, 4).copy(),
            latent.reshape(n, 2, -1).astype(np.int16))


def solve(task, x, latent):
    q = x[..., -1].ravel() - 12
    n = len(q)
    a = latent.reshape(n, -1)
    if task == 9:
        records = a.reshape(n, 4, 8)
        used = records[np.arange(n), :, q].astype(bool)
        candidates = records[:, :, 4:][used].reshape(n, 2, 4).all(axis=1)
        assert np.all(candidates.sum(1) == 1)
        ans = candidates.argmax(axis=1)
    elif task == 11:
        circle, left_red, final_red = a.T
        original = np.where(q == 0, circle, 1-circle)
        ans = np.where(original == left_red, final_red, 1-final_red)
    elif task == 12:
        events = a.reshape(n, -1, 2)[:, ::-1]
        visible = (events[:, :, 1] == q[:, None]) | (events[:, :, 1] == 2)
        ans = events[np.arange(n), visible.argmax(axis=1), 0]
    else:
        raise ValueError(task)
    return (ans+20).astype(np.int16).reshape(x.shape[:-1])
