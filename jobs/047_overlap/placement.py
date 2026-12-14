"""Pilot-free Job 045 powers with matched class incidences and controllable placement overlap."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "jobs/044_polar_matched")]
from baselines.polar import PolarCode
from transfer import make_model

P, N, M, Q = 16384, 30000, 256, 127
GROUP = 3*np.arange(P)//P
SIZES = np.bincount(GROUP)
CLASSES = [slice(start, start+size) for start, size in zip(np.r_[0, SIZES.cumsum()[:-1]], SIZES)]
ENERGY = np.array([.64, .92, 1.44])[GROUP]
ENERGY /= ENERGY.mean()
WIDTH = np.array([117]*207 + [118]*48 + [117])
START = WIDTH.cumsum()-WIDTH


def _shuffle(rng, width):
    out = np.arange(P) % width
    for c in CLASSES:
        rng.shuffle(out[c])
    return out


def _affine(rng, pos):
    # Each class has a contiguous range of points on GF(127)^2 plus 85 extras.
    # A complete row of points contributes once to each bin in every direction.
    point = np.full(P, -1, dtype=int)
    base = 0
    for c, size in zip(CLASSES, SIZES):
        count = size-85
        point[c][:count] = np.arange(base, base+count)
        rng.shuffle(point[c])
        base += count
    assert base == Q*Q
    a, b = divmod(point, Q)
    targets = {width: [np.bincount(np.arange(P)[c] % width) for c in CLASSES] for width in np.unique(WIDTH)}
    for j, slope in enumerate(np.tile(np.arange(Q), 2), 1):
        width = WIDTH[j]
        col = rng.permutation(Q)[(a*slope+b) % Q]
        spill = (col >= width) | (point < 0)
        for c, goal in zip(CLASSES, targets[width]):
            used = np.bincount(col[c][~spill[c]], minlength=width)
            fill = np.repeat(np.arange(width), goal-used)
            col[c][spill[c]] = rng.permutation(fill)
        pos[:, j] = col


def strata(width):
    """Within four consecutive slots, pair bins having identical class sizes."""
    sizes = np.stack([np.bincount(np.arange(P)[c] % width) for c in CLASSES], axis=1)
    for degree in np.unique(sizes, axis=0):
        bins = np.flatnonzero(np.all(sizes == degree, axis=1))
        # Spread the users evenly over three complementary pairs of two-subsets.
        starts = np.r_[0, degree.cumsum()[:-1]]
        counts = np.array([np.bincount(np.arange(a, a+d) % 3) for a, d in zip(starts, degree)])
        for i in range(0, len(bins), 2):
            yield (width*np.arange(4)[:, None]+bins[i:i+2]).ravel(), counts


def _paired(rng, pos, complement):
    # The second half either repeats or complements the first. Both preserve all row intersections.
    edges = np.array([[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]])
    choices = np.c_[edges, 4+edges[np.arange(6) ^ int(complement)]]
    for j in (1, 2):
        pos[:, j] = _shuffle(rng, WIDTH[j]) + START[j]
    for width in np.unique(WIDTH):
        patterns = [[] for _ in CLASSES]
        for sites, counts in strata(width):
            for rows, count in zip(patterns, counts):
                if len(sites) == 8:
                    rows.append(np.repeat(sites[choices], count.repeat(2), axis=0))
                else:  # Every user assigned to an unpaired bin takes all four sites.
                    rows.append(np.tile(sites, (count.sum(), 1)))
        template = np.vstack([np.vstack(rows) for rows in patterns])
        columns = np.flatnonzero(WIDTH[3:-1] == width)+3
        for block in columns.reshape(-1, 4):
            assert np.all(np.diff(block) == 1)
            for c in CLASSES:
                pos[c, block] = START[block[0]] + rng.permutation(template[c])


def positions(seed, variant, bundle=8):
    """Hold both endpoint slots, per-class site degrees and chip interleavers fixed."""
    public, rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    pos = np.empty((P, M), dtype=np.int32)
    for j in (0, M-1):
        pos[:, j] = _shuffle(public, WIDTH[j])
    if variant in ("affine", "split"):
        _affine(rng, pos)
        if variant == "split":
            # Preserve the second sweep internally, but change its point assignment within each class.
            for c in CLASSES:
                rng.shuffle(pos[c, Q+1:-1])
    elif variant in ("independent", "bundled"):
        if not isinstance(bundle, int) or bundle < 1:
            raise ValueError("Expected a positive integer bundle size")
        for width in np.unique(WIDTH):
            columns = np.flatnonzero(WIDTH[1:-1] == width)+1
            step = bundle if variant == "bundled" else 1
            for i in range(0, len(columns), step):
                pos[:, columns[i:i+step]] = _shuffle(rng, width)[:, None]
    elif variant not in ("aligned", "complement"):
        raise ValueError(f"Unknown overlap design {variant}")
    # Disperse repeated collisions across both the 8 held-out folds and unrelated polar signs.
    if variant in ("aligned", "complement"):
        pos[:, [0, -1]] += START[[0, -1]]
        _paired(rng, pos, variant == "complement")
    else:
        pos += START
    pos = public.permutation(N).astype(np.int32)[pos]
    public.permuted(pos[:, 1:], axis=1, out=pos[:, 1:])
    return pos


def geometry(seed, variant, bundle=8):
    pos = positions(seed, variant, bundle)
    amp = np.broadcast_to(np.sqrt(ENERGY[:, None]/M), pos.shape)
    return make_model(PolarCode(86, M, 16, 128), pos, amp, N)
