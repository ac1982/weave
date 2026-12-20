"""All evaluation inputs are generated independently of the training seed."""
import importlib
from hashlib import sha256
import numpy as np

ASK, PAD, WIDTH, VOCAB, BATCH, STEPS = 7, 1, 32, 288, 64, 1152
SEEDS = (2026, 2027, 2028)
VISUAL = (3, 5, 6, 9, 11, 12, 13, 14)
SPLITS = ('train', 'dev', 'test', 'transfer')
SIZES = dict(train=STEPS*BATCH//2, dev=128, test=1024, transfer=1024)


def names(rng, split, n, k):
    """Balanced split of unordered first-two entity pairs by circular distance."""
    assert 2 <= k <= 128
    lo, hi = {'train': (1, 40), 'dev': (40, 45), 'test': (45, 55), 'transfer': (55, 64)}[split]
    first = rng.integers(128, size=n)
    second = (first + rng.integers(lo, hi, size=n) * rng.choice([-1, 1], n)) % 128
    idx = np.column_stack([first, second])
    if k > 2:
        noise = rng.random((n, 128), dtype=np.float32)
        noise[np.arange(n)[:, None], idx] = 2
        idx = np.column_stack([idx, noise.argsort(1)[:, :k-2]])
    return np.random.default_rng(197120).permutation(np.arange(64, 192, dtype=np.int16))[idx]


def module(task, visual):
    return importlib.import_module('.' + ('visual_' if visual else 'part_') + 'abc'[(task-1)//6], __package__)


def digest(*arrays):
    h = sha256()
    for a in arrays:
        if a is not None:
            h.update(np.ascontiguousarray(a))
    return h.hexdigest()


def rows(x, frames):
    # Hash the actual delivered symbols and pixels, excluding latent information.
    return np.array([sha256(row).digest() for row in np.ascontiguousarray(x)], dtype='V32') if frames is None else np.array([
        sha256(row.tobytes() + im.tobytes()).digest() for row, im in zip(x, frames)], dtype='V32')


def generate(task, visual, split, seed=None, n=None):
    engine = module(task, visual)
    rng = np.random.default_rng([197, task, int(visual), SPLITS.index(split), seed if split == 'train' else 0])
    n = n or SIZES[split]
    # Limit the peak temporary working set for large visual sets.
    blocks = []
    for start in range(0, n, 1024):
        count = min(1024, n - start)
        tup = engine.generate(task, split, count, rng)
        x, y = tup[:2]
        assert x.shape[:2] == (count, 2) and y.shape == (count, 2)
        assert x.min() >= 8 and x.max() < VOCAB and y.min() >= 8 and y.max() < VOCAB
        assert np.all(y[:, 0] != y[:, 1]), (task, split, 'identical labels')
        if visual:
            frames, latent = tup[2:]
            assert frames.dtype == np.uint8 and frames.shape[:2] == (count, 2)
            assert frames.shape[3:] == (3, 32, 32) and 1 <= frames.shape[2] <= 8
            assert np.array_equal(x[:, 0], x[:, 1])
            assert np.all((frames[:, 0] != frames[:, 1]).reshape(count, -1).any(1))
            oracle = engine.solve(task, x.copy(), latent.copy())
        else:
            assert np.all((x[:, 0] != x[:, 1]).any(1))
            oracle = engine.solve(task, x.copy())
        assert np.array_equal(y, oracle), (task, split, 'oracle mismatch', y[:2], oracle[:2])
        blocks.append(tup)
    data = [np.concatenate(v) if len(v)>1 else v[0] for v in zip(*blocks)]
    x, y = data[:2]
    pos = 8 if visual else 0
    assert 0 < x.shape[-1] <= 31 - pos
    buf = np.full((n * 2, WIDTH), PAD, dtype=np.int16)
    buf[:, :pos] = 6  # slots for pulses from the native retina
    buf[:, pos:pos+x.shape[-1]] = x.reshape(2*n, -1)
    buf[:, pos+x.shape[-1]] = ASK
    frames = data[2].reshape(-1, *data[2].shape[2:]) if visual else None
    latent = data[3].reshape(n*2, -1) if visual else None
    return buf, y.astype(np.int16).reshape(-1), frames, latent


def make(task, visual, seed, tiny=False):
    records, signatures, counts = {}, {}, {}
    for split in SPLITS:
        x, y, images, latent = generate(task, visual, split, seed, 128 if tiny else None)
        key = rows(x, images)
        _, loc, freq = np.unique(key, return_index=True, return_counts=True)
        if len(loc) < len(x):
            order = np.argsort(key)
            assert not ((key[order][1:] == key[order][:-1]) & (np.diff(y[order]) != 0)).any(), (task, split, 'ambiguous')
        for other, keys in signatures.items():
            overlap = np.intersect1d(keys, key)
            assert not len(overlap), (task, visual, split, other, 'overlap', len(overlap))
        signatures[split] = key
        counts[split] = dict(rows=len(x), distinct=len(loc), digest=digest(x, y, images),
                             modal=float(np.bincount(y).max()/len(y)), length=int((x[0]!=PAD).sum()))
        records[split] = (x, y, images, latent)
    return records, counts


def scores(y, p):
    ok = (p == y).reshape(-1, 2)
    return dict(n=len(y), correct=int(ok.sum()), accuracy=float(ok.mean()), pairs=int(ok.all(1).sum()),
                both=float(ok.all(1).mean()), unchanged=float((p[::2] == p[1::2]).mean()))
