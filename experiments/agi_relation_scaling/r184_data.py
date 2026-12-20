"""R184 long-chain data. One world per training example, full counterfactual pairs on held-out worlds."""
import hashlib

import numpy as np

from experiments.north_south_30m.cortex_tick_hop_matrix import (
    HOP_BASE, SYM_BASE, TAG_PTR, TOK_ARROW, TOK_EQ, TOK_PAD, TOK_Q, TOK_SEMI,
)

WIDTH = 192  # padded after '=', even during training. 4 * 36 edges + 6 prompt tokens.
HOPS = np.arange(1, 8, dtype=np.int64)
BATCH = 64
VIEWS = ("random", "change", "after")
EXTRA = ("forward", "reverse", "middle")
# Last three have 32 edges and identical queried path length. Extra chains
# necessarily change distractor length and the number of distinct symbols.
STRESS = {"unequal": (9, 8, 7, 10), "chains3": (8, 12, 12),
          "chains4": (8, 8, 8, 8), "chains5": (8, 6, 6, 6, 6)}


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()


def layout(lengths):
    lengths = np.asarray(lengths)
    starts = np.r_[0, (lengths+1).cumsum()[:-1]]
    owner = np.repeat(np.arange(len(lengths)), lengths)
    step = np.arange(len(owner)) - np.repeat(np.r_[0, lengths.cumsum()[:-1]], lengths)
    return starts, owner, step


def worlds(rng, count, lengths, pool):
    n = sum(lengths) + len(lengths)
    if n > pool or pool + SYM_BASE > HOP_BASE or 4*sum(lengths)+6 > WIDTH:
        raise ValueError("invalid world size")
    ids = rng.permuted(np.broadcast_to(np.arange(pool, dtype=np.uint8), (count, pool)), axis=1)
    perm = rng.permuted(np.broadcast_to(np.arange(sum(lengths)), (count, sum(lengths))), axis=1)
    return (ids[:, :n] + SYM_BASE), perm


def keys(ids, lengths):
    """Canonical disjoint path set. Invariant to chain order, edge serialization and query."""
    starts, _, _ = layout(lengths)
    rows = np.zeros((len(ids), len(lengths), 13), dtype=np.uint8)
    for i, (start, length) in enumerate(zip(starts, lengths)):
        rows[:, i, :length+1] = ids[:, start:start+length+1]
    # Sort by start ID. Nodes are unique, including all starts.
    rows = rows[np.arange(len(ids))[:, None], rows[:, :, 0].argsort(axis=1)]
    return np.ascontiguousarray(rows).reshape(len(ids), -1).view(f"V{rows.shape[1]*13}").ravel()


def render(ids, perm, lengths, k, view):
    starts, owner, step = layout(lengths)
    n, m = perm.shape
    if view in ("forward", "reverse"):
        # Keep every chain's presentation slots, order only its own edges.
        slots = owner[perm]
        rank = np.argsort(np.argsort(slots, axis=1, kind="stable"), axis=1)
        if view == "reverse":
            rank = np.cumsum(lengths)[slots] - 1 - step[rank]
        perm = rank
    elif view not in VIEWS + ("middle",):
        raise ValueError(view)
    src = starts[owner] + step
    u = ids[:, src]
    v = ids[:, src+1].copy()
    y = ids[np.arange(n), k].copy()
    if view in ("change", "after", "middle"):
        # Swap two edge destinations at j, leaving all earlier facts and positions unchanged.
        j = {"change": k, "after": k+1, "middle": np.full(n, 3)}[view]
        r = np.arange(n)
        v[r, j-1], v[r, lengths[0]+j-1] = v[r, lengths[0]+j-1], v[r, j-1]
        y = np.where(k >= j, ids[r, starts[1]+k], y)
    x = np.full((n, WIDTH), TOK_PAD, dtype=np.uint8)
    x[:, 0] = TAG_PTR
    x[:, 1:4*m+1:4] = np.take_along_axis(u, perm, axis=1)
    x[:, 2:4*m+1:4] = TOK_ARROW
    x[:, 3:4*m+1:4] = np.take_along_axis(v, perm, axis=1)
    x[:, 4:4*m+1:4] = TOK_SEMI
    p = 4*m+5
    x[:, p-4:p+1] = [TOK_Q, TAG_PTR, 0, 0, TOK_EQ]
    x[:, p-2] = HOP_BASE + k
    x[:, p-1] = ids[:, 0]
    return x, y


def training(seed, steps, pool=48):
    """Small chunks keep peak RAM bounded. Within each 200-step block, k counts differ by at most one."""
    rng = np.random.default_rng([184, seed, 0, pool])
    n = steps * BATCH
    x = np.empty((n, WIDTH), np.uint8)
    y = np.empty(n, np.uint8)
    fingerprints = np.empty(n, "V52")
    for a in range(0, n, 200*BATCH):
        b = min(a + 200*BATCH, n)
        # Rotate the 1-6 leftover examples between blocks, then permute independently of length.
        k = rng.permutation(1 + np.arange(a, b) % len(HOPS))
        long = rng.permutation(np.arange(b-a)) % 2
        for flag in (0, 1):
            idx = np.flatnonzero(long == flag)
            lengths = (8+flag,) * 4
            ids, perm = worlds(rng, len(idx), lengths, pool)
            x[idx+a], y[idx+a] = render(ids, perm, lengths, k[idx], "random")
            fingerprints[idx+a] = keys(ids, lengths)
    if len(np.unique(fingerprints)) != n:
        raise ValueError("duplicate training world")
    return x, y, fingerprints


def held(seed, split, count, pool=48, *, extra=False):
    """Each row is an independent graph. Different views and k share it exactly."""
    rng = np.random.default_rng([184, seed, {"dev": 1, "test": 2}[split], pool])
    cases = {}
    canon = []
    for flag in (0, 1):
        lengths = (8+flag,) * 4
        ids, perm = worlds(rng, count//2, lengths, pool)
        # Every possible two-chain suffix exchange, even those unused by a particular metric.
        for j in range(0, 9):
            z = ids.reshape(len(ids), 4, -1).copy()
            if j:
                z[:, :2, j:] = z[:, 1::-1, j:].copy()
            canon.append(keys(z.reshape(len(ids), -1), lengths))
        for view in VIEWS + (EXTRA if extra else ()):
            xy = render(ids.repeat(7, 0), perm.repeat(7, 0), lengths, np.tile(HOPS, len(ids)), view)
            cases.setdefault(view, []).append(xy)
    if extra:
        for view, lengths in STRESS.items():
            ids, perm = worlds(rng, count, lengths, pool)
            if len(lengths) == 4:
                canon.append(keys(ids, lengths))
            cases[view] = [render(ids.repeat(7, 0), perm.repeat(7, 0), lengths, np.tile(HOPS, count), "random")]
    return {name: tuple(np.concatenate(v) for v in zip(*pairs)) for name, pairs in cases.items()}, np.concatenate(canon)


def make(seed, steps, n_dev, n_test, pool=48):
    x, y, train = training(seed, steps, pool)
    dev, d = held(seed, "dev", n_dev, pool)
    test, t = held(seed, "test", n_test, pool, extra=True)
    # Three- and five-chain stress worlds cannot be any four-chain training graph.
    h = np.concatenate((d, t))
    if len(np.unique(h)) != len(h) or np.isin(h, train).any():
        raise ValueError("held-out world collision")
    return x, y, dev, test


def solve(x):
    """Independent serialized-prompt checker. No access to the generator's chains."""
    if x.ndim != 2 or x.shape[1] != WIDTH or not (x[:, 0] == TAG_PTR).all():
        raise ValueError("invalid prefix")
    r = np.arange(len(x))
    p = (x == TOK_EQ).argmax(1)
    if not ((x[r, p] == TOK_EQ) & (x[r, p-4] == TOK_Q) & (x[r, p-3] == TAG_PTR)).all():
        raise ValueError("missing question")
    if ((np.arange(WIDTH)[None, :] > p[:, None]) & (x != TOK_PAD)).any():
        raise ValueError("answer suffix present")
    k = x[r, p-2].astype(int) - HOP_BASE
    if not np.isin(k, HOPS).all():
        raise ValueError("bad hop")
    a = x[r, p-1].copy()
    lut = np.zeros((len(x), 256), dtype=np.uint8)
    for end in np.unique(p):
        idx = np.flatnonzero(p == end)
        e = x[idx, 1:end-4].reshape(len(idx), -1, 4)
        if not (e[:, :, 1] == TOK_ARROW).all() or not (e[:, :, 3] == TOK_SEMI).all():
            raise ValueError("edge syntax")
        if (np.diff(np.sort(e[:, :, 0], axis=1), axis=1) == 0).any():
            raise ValueError("ambiguous successor")
        lut[idx[:, None], e[:, :, 0]] = e[:, :, 2]
    for i in HOPS:
        a = np.where(k >= i, lut[r, a], a)
    if (a < SYM_BASE).any():
        raise ValueError("broken chain")
    return a
