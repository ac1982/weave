"""Six paired symbolic operations. Each solver reads only a single prompt at a time."""
import numpy as np

from .common import names


INFO = {
    7: ('规律归纳', '从无重复元素的循环节推断下一项', '只改循环长度', '多展示一项'),
    8: ('演绎推理', '沿类别包含关系推断个体有无指定属性', '只换所问个体', '多一层类别包含'),
    9: ('因果发现', '根据成对拨动的结果识别独立开关对应的灯', '只换所问开关', '四组开关和灯扩为五组'),
    10: ('反事实推演', '依据实际观测推断改设一个开关后的灯态', '只改干预值', '双开关扩成三开关'),
    11: ('对象恒存', '物品封箱后根据箱子移动推断物品位置', '只换所问物品', '追加一次搬箱'),
    12: ('心智理论', '预测观察者根据所见会去哪里找物品', '只换最后一次移动的目击者', '多一次单人目击的移动'),
}
LABELS = {
    7: {8: 'SERIES', 9: 'NEXT'},
    8: {8: 'KIND', 9: 'SUBSET', 10: 'TRAIT', 11: 'HAS', 12: 'YES', 13: 'NO'},
    9: {8: 'FLIP2', 9: 'LAMP_OF'},
    10: {8: 'SET', 9: 'OBS_LAMP', 10: 'DO', 11: 'LAMP', 12: 'OFF', 13: 'ON'},
    11: {8: 'SEAL', 9: 'MOVE', 10: 'LOCATE'},
    12: {8: 'BOTH_SEE', 9: 'ONLY_SEES_MOVE', 10: 'SEARCH_BY'},
}


def _pick(a, idx):
    return a[np.arange(len(a)), idx]


def _matching(keys, values, q):
    match = keys == q[:, None]
    assert np.all(match.sum(axis=1) == 1)
    return _pick(values, match.argmax(axis=1))


def _pair(x, y, rng):
    n = len(x)
    assert np.all(y[:, 0] != y[:, 1])
    rows = np.arange(n)[:, None]
    order = rng.integers(2, size=(n, 1)) ^ np.arange(2)
    return x[rows, order].astype(np.int16), y[rows, order].astype(np.int16)


def _ask(prefix, op, query):
    x = np.empty((len(prefix), 2, prefix.shape[1] + 2), dtype=np.int16)
    x[:, :, :-2] = prefix[:, None, :]
    x[:, :, -2] = op
    x[:, :, -1] = query
    return x


def _facts(op, left, right):
    # One predicate, two fields per fact, in batch-major order.
    return np.stack((np.full_like(left, op), left, right), axis=-1)


def _induction(split, n, rng, transfer):
    symbols = names(rng, split, n, 5)
    length = 9 if transfer else 8
    # k in 3,4,5 yields three different next positions for both observation lengths.
    periods = rng.random((n, 3)).argsort(axis=1)[:, :2] + 3
    idx = np.arange(length + 1)[None, None, :] % periods[:, :, None]
    seq = symbols[np.arange(n)[:, None, None], idx]
    x = np.empty((n, 2, length + 2), dtype=np.int16)
    x[:, :, 0], x[:, :, -1] = 8, 9
    x[:, :, 1:-1] = seq[:, :, :-1]
    return x, seq[:, :, -1]


def _deduction(split, n, rng, transfer):
    e = names(rng, split, n, 8 if transfer else 6)
    people = e[:, :2]
    labels = rng.integers(2, size=(n, 1)) ^ np.arange(2)
    y = 12 + labels
    chunks = [_facts(8, people, e[:, 2:4]), _facts(9, e[:, 2:4], e[:, 4:6])]
    if transfer:
        chunks.append(_facts(9, e[:, 4:6], e[:, 6:8]))
    chunks.append(_facts(10, e[:, -2:], y))
    facts = np.concatenate(chunks, axis=1)
    facts = facts[np.arange(n)[:, None], rng.random(facts.shape[:2]).argsort(axis=1)]
    return _ask(facts.reshape(n, -1), 11, people), y


def _discover(split, n, rng, transfer):
    k = 5 if transfer else 4
    e = names(rng, split, n, 2 * k)
    switches, lights = e[:, :k], e[:, k:]
    # Each switch changes one and only one lamp. Every intervention flips two.
    # Cycle design: each switch is hit twice, each with a different co-intervention.
    pairs = np.stack([switches, np.roll(switches, -1, axis=1)], axis=-1)
    response = np.stack([lights, np.roll(lights, -1, axis=1)], axis=-1)
    for block in (pairs, response):
        flip = rng.integers(2, size=(n, k, 1))
        block[:] = np.take_along_axis(block, flip ^ np.arange(2), axis=-1)
    rows = np.concatenate([np.full((n, k, 1), 8, np.int16), pairs, response], axis=2)
    # Ask for a member of the first intervention. Independently shuffle the rest.
    idx = rng.random((n, k - 1)).argsort(axis=1) + 1
    rows[:, 1:] = rows[np.arange(n)[:, None], idx]
    return _ask(rows.reshape(n, -1), 9, switches[:, :2]), lights[:, :2]


def _counterfactual(split, n, rng, transfer):
    k = 3 if transfer else 2
    switches = names(rng, split, n, k)
    bits = rng.integers(2, size=(n, k))
    # Unobserved per-world wiring polarity, fixed across factual and intervened worlds.
    polarity = rng.integers(2, size=n)
    light = np.bitwise_xor.reduce(bits, axis=1) ^ polarity
    idx = rng.integers(k, size=n)
    x = np.empty((n, 2, 3 * k + 6), dtype=np.int16)
    x[:, :, :-6] = _facts(8, switches, bits + 12).reshape(n, 1, -1)
    x[:, :, -6], x[:, :, -5], x[:, :, -4] = 9, light[:, None] + 12, 10
    x[:, :, -3] = _pick(switches, idx)[:, None]
    x[:, :, -2], x[:, :, -1] = 12 + np.arange(2), 11
    changed = np.repeat(bits[:, None, :], 2, axis=1)
    changed[np.arange(n)[:, None], np.arange(2), idx[:, None]] = np.arange(2)
    return x, 12 + (np.bitwise_xor.reduce(changed, axis=2) ^ polarity[:, None])


def _permanence(split, n, rng, transfer):
    extra = 2 if transfer else 1
    e = names(rng, split, n, 9 + extra)
    items, boxes, places = e[:, :3], e[:, 3:6], e[:, 6:]
    idx = np.concatenate([rng.random((n, 3)).argsort(axis=1),
                          rng.random((n, 3)).argsort(axis=1)[:, :extra]], axis=1)
    move = boxes[np.arange(n)[:, None], idx]
    facts = np.concatenate([_facts(8, items, boxes), _facts(9, move, places)], axis=1)
    last = np.zeros_like(boxes)
    for t in range(3 + extra):
        last[np.arange(n), idx[:, t]] = places[:, t]
    return _ask(facts.reshape(n, -1), 10, items[:, :2]), last[:, :2]


def _belief(split, n, rng, transfer):
    count = 3 if transfer else 2
    e = names(rng, split, n, count + 3)
    agents, places = e[:, :2], e[:, 2:]
    recipient = rng.integers(2, size=n)
    watchers = rng.integers(2, size=(n, count - 1))
    prefix = np.column_stack([np.full(n, 8), agents, places[:, 0],
                              _facts(9, agents[np.arange(n)[:, None], watchers],
                                     places[:, 1:-1]).reshape(n, -1)])
    x = np.empty((n, 2, prefix.shape[1] + 5), np.int16)
    x[:, :, :-5] = prefix[:, None, :]
    x[:, :, -5], x[:, :, -4], x[:, :, -3] = 9, agents, places[:, -1, None]
    x[:, :, -2], x[:, :, -1] = 10, _pick(agents, recipient)[:, None]
    memories = np.repeat(places[:, :1], 2, axis=1)
    for t in range(count - 1):
        memories[np.arange(n), watchers[:, t]] = places[:, t + 1]
    y = np.where(np.arange(2) == recipient[:, None], places[:, -1, None],
                 _pick(memories, recipient)[:, None])
    return x, y


def generate(task, split, n, rng):
    methods = {7: _induction, 8: _deduction, 9: _discover, 10: _counterfactual,
               11: _permanence, 12: _belief}
    return _pair(*methods[task](split, n, rng, split == 'transfer'), rng)


def solve(task, x):
    """Reconstruct answers from visible tokens only, independently of the generator."""
    shape = x.shape[:-1]
    a = x.reshape(-1, x.shape[-1])
    if np.any(a == 7):
        end = (a == 7).argmax(axis=1)
        assert np.all(end == end[0])
        a = a[:, :end[0]]
    n = len(a)
    q = a[:, -1]
    if task == 7:
        s = a[:, 1:-1]
        period = (s[:, 1:] == s[:, :1]).argmax(axis=1) + 1
        assert np.all((period >= 3) & (period <= 5))
        rebuilt = s[np.arange(n)[:, None], np.arange(s.shape[1]) % period[:, None]]
        assert np.array_equal(rebuilt, s)
        y = _pick(s, s.shape[1] % period)
    elif task == 8:
        facts = a[:, :-2].reshape(n, -1, 3)
        k = facts.shape[1] // 2
        y = q
        for i in range(k):
            p = 8 if i == 0 else (10 if i == k - 1 else 9)
            y = _matching(np.where(facts[:, :, 0] == p, facts[:, :, 1], -1),
                          facts[:, :, 2], y)
    elif task == 9:
        rows = a[:, :-2].reshape(n, -1, 5)
        mask = (rows[:, :, 1:3] == q[:, None, None]).any(axis=2)
        assert np.all(mask.sum(axis=1) == 2)
        relevant = rows[:, :, 3:5][mask].reshape(n, 2, 2)
        common = (relevant[:, 0, :, None] == relevant[:, 1, None, :]).any(axis=2)
        assert np.all(common.sum(axis=1) == 1)
        y = _pick(relevant[:, 0], common.argmax(axis=1))
    elif task == 10:
        facts = a[:, :-6].reshape(n, -1, 3)
        was = _matching(facts[:, :, 1], facts[:, :, 2], a[:, -3])
        y = np.where(was == a[:, -2], a[:, -5], 25 - a[:, -5])
    elif task == 11:
        facts = a[:, :-2].reshape(n, -1, 3)
        box = _matching(facts[:, :3, 1], facts[:, :3, 2], q)
        newest = facts[:, :2:-1, :]
        mask = newest[:, :, 1] == box[:, None]
        assert mask.any(axis=1).all()
        y = _pick(newest[:, :, 2], mask.argmax(axis=1))
    elif task == 12:
        obs = a[:, 4:-2].reshape(n, -1, 3)[:, ::-1]
        seen = obs[:, :, 1] == q[:, None]
        y = np.where(seen.any(axis=1), _pick(obs[:, :, 2], seen.argmax(axis=1)), a[:, 3])
    else:
        raise ValueError(task)
    return y.astype(np.int16).reshape(shape)
