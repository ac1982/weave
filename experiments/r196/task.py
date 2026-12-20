"""Every row is a complete, independent question. The model only sees opaque token IDs."""
import numpy as np

VOCAB, WIDTH, ASK = 288, 32, 7
PAD, SEP, CAUSE, REF = 1, 2, 3, 4
N_TEST, BATCH, STEPS = 192, 64, 1152
SCALES = ('1M', '5M', '10M')
SEEDS = (2026, 2027, 2028)
WORDS = [
    [[['FIT_FAIL', 'HOLD_FAIL'], ['PASS_FAIL', 'ADMIT_FAIL'], ['INSERT_FAIL', 'ENCLOSE_FAIL']],
     [['TOO_BIG', 'TOO_SMALL'], ['TOO_WIDE', 'TOO_NARROW'], ['TOO_TALL', 'TOO_LOW']]],
    [[['GT', 'LT'], ['DIFF_POS', 'DIFF_NEG'], ['ABOVE', 'BELOW']],
     [['LARGER', 'SMALLER'], ['MAX', 'MIN'], ['UPPER', 'LOWER']]],
]
IDS = np.random.default_rng(196).permutation(np.arange(180, 204)).reshape(2, 2, 3, 2)
NAMES = {PAD: '_', SEP: ';', CAUSE: 'CAUSE', REF: 'REF', ASK: '=',
         **{i: f'v{i-10}' for i in range(10, 18)}, **{i: f'e{i}' for i in range(32, 160)},
         **dict(zip(IDS.ravel().tolist(), np.array(WORDS).ravel().tolist()))}


def pools():
    pairs = np.stack(np.triu_indices(128, 1), axis=1) + 32
    np.random.default_rng(196120).shuffle(pairs)
    test, dev, train = np.split(pairs, (N_TEST, N_TEST + 24))
    return dict(train=train, dev=dev, test=test)


def blocks(held):
    f, r, c = np.indices((2, 3, 3)).reshape(3, -1)
    return np.stack([f, r, c], axis=1)[((r + 1) % 3 == c) == held]


def tags(rng, n):
    first = rng.integers(8, size=n)
    return np.stack([first, (first + rng.integers(1, 8, size=n)) % 8], axis=1) + 10


def encode(pair, tag, block, swap, rel, c1, c2, dual, query):
    f, r, c = block.T
    a, b = pair.T
    u, v = tag.T
    left, right = np.where(swap, b, a), np.where(swap, a, b)
    x = np.full((len(pair), WIDTH), PAD, dtype=np.int16)
    x[:, :4] = np.stack([left, IDS[f, 0, r, rel], right, np.full_like(a, SEP)], 1)
    x[:, 4], x[:, 5], x[:, 6], x[:, 7] = CAUSE, u, IDS[f, 1, c, c1], SEP
    x[:, 8], x[:, 9], x[:, 10] = REF, u, ASK
    d = dual.astype(bool)
    x[d, 8], x[d, 9], x[d, 10], x[d, 11] = CAUSE, v[d], IDS[f[d], 1, c[d], c2[d]], SEP
    x[d, 12], x[d, 13], x[d, 14] = REF, np.where(query, v, u)[d], ASK
    clue = np.where(d & (query == 1), c2, c1)
    y = np.where(rel == clue, left, right).astype(np.int16)
    return x, y


def training(seed):
    rng = np.random.default_rng(seed + 196000)
    n = BATCH * STEPS
    b = blocks(False)
    base = np.indices((len(b), 2, 2, 2, 2, 2, 2)).reshape(7, -1).T
    assert n % len(base) == 0
    grid = np.tile(base, (n // len(base), 1))
    rng.shuffle(grid)
    train = pools()['train']
    pair = train[rng.integers(len(train), size=n)]
    return encode(pair, tags(rng, n), b[grid[:, 0]], *grid[:, 1:].T)


def panel(split, held, dual):
    pairs = pools()[split]
    n = len(pairs)
    b = blocks(held)
    rng = np.random.default_rng(196001 + int(split == 'test'))
    all_tags = tags(rng, n)
    j = rng.permutation(n) % len(b)
    size = 32 if dual else 8
    idx = np.repeat(np.arange(n), size)
    grid = np.tile(np.indices((2,) * (5 if dual else 3)).reshape(-1, size), n)
    swap, rel, c1 = grid[:3]
    nil = np.zeros_like(swap)
    c2, q = grid[3:] if dual else (nil, nil)
    return encode(pairs[idx], all_tags[idx], b[j[idx]], swap, rel, c1, c2, nil + int(dual), q)


def devset():
    # Complete groups on 24 held-back pairs, no use of the test set in training.
    return [panel('dev', False, d) for d in (False, True)]


def exams():
    for label, held in [('seen', False), ('held', True)]:
        for mode, dual in [('single', False), ('dual', True)]:
            yield label + '_' + mode, panel('test', held, dual)


def metrics(x, y, pred):
    hit = y == pred
    out = dict(n=len(y), correct=int(hit.sum()), accuracy=float(hit.mean()),
               outside=int(((pred != x[:, 0]) & (pred != x[:, 2])).sum()))
    if x[0, 8] == REF:
        group = hit.reshape(-1, 2, 2, 2)
        out.update(flip_cue=float(group.all(3).mean()), flip_relation=float(group.all(2).mean()),
                   swap_entities=float(group.all(1).mean()), all8=float(group.all((1, 2, 3)).mean()))
    else:
        group = hit.reshape(-1, 2, 2, 2, 2, 2)
        opp = np.stack([group[:, :, :, 0, 1, :], group[:, :, :, 1, 0, :]])
        ignore = np.stack([group[..., 0].all(-1), group[..., 1].all(-2)])
        out.update(query_both=float(opp.all(-1).mean()), query_n=int(opp.size // 2),
                   ignore_other=float(ignore.mean()), all32=float(hit.reshape(-1, 32).all(1).mean()))
    return out
