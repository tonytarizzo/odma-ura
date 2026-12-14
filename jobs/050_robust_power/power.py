"""One fixed public B100 design per name. The bank never depends on the active count or observation."""
from pathlib import Path
import sys

import numpy as np

JOB = Path(__file__).resolve().parent
ROOT = JOB.parents[1]
OUT = ROOT/"results/dec50_robust_power"
sys.path.insert(0, str(JOB.parent/"049_joint_design"))
import trials
from trials import paired, radio, waveforms
from code_design import geometry as coded
from curve_stats import verify

PEAK = radio.LEVELS[-1]
SIZE = 1 << 15

# The penultimate class pays the mean constraint, unless explicitly specified.
PLANS = {
    "shoulder": ([10496, 12288, 9984], [.663, None, PEAK]),
    "priority": ([10924, 10922, 6922, 4000], [.675, None, 1.38, PEAK]),
    "margin": ([9843, 5736, 7106, 10083], [.6554494, .82208984, None, PEAK]),
    "split": ([10924, 10922, 5461, 5461], [.69, None, 2*1.38-PEAK, PEAK]),
    "mass2": ([13312, 9728, 9728], [.685, None, PEAK]),
    "minimax": ([11604, 10696, 10468], (np.array([4, 6, 9])*SIZE/204804).tolist()),
    "mass": ([13654, 8192, 10922], [.69, None, PEAK]),
    "push": ([12288, 9216, 11264], [.66, None, PEAK]),
    "ledge": ([4096, 8192, 9216, 11264], [.61, .69, None, PEAK]),
    "steady": ([12288, 9558, 10922], [.67, None, PEAK]),
    "rungs": ([10240, 4096, 7510, 10922], [.65, .81, None, PEAK]),
    "lattice": ([12288, 9556, 10924], (np.array([4, 6, 9])*SIZE/204804).tolist()),
}


def allocation(sizes, levels):
    if len(sizes) != len(levels) or sum(sizes) != SIZE or min(sizes) <= 0:
        raise ValueError("The bins must partition all 32768 placements")
    a = np.array(levels, dtype=float)
    if None in levels:
        j = levels.index(None)
        a[j] = 0.
        a[j] = (SIZE-a@sizes)/sizes[j]
    if not (0 < a[0] and a[-1] <= PEAK+1e-13 and np.all(np.diff(a) > 0) and abs(a@sizes/SIZE-1.) < 1e-13):
        raise ValueError(f"Invalid levels {a}")
    return np.repeat(a, sizes)


POOLS = {"equal": (4, 1200, True), "one": (1, 1200, False), "four": (4, 1200, False)}


def powers(profile):
    if profile in ("exact", "exact_random"):
        from integer_optimum import COUNTS, F, P, candidate_gram, complete, targets
        noise = F(150/(319*10**.35))
        x, f = complete([F(k, P) for k in COUNTS], candidate_gram(), targets(noise), noise)
        return allocation(COUNTS[::-1], [float(v/f) for v in x[::-1]])
    if profile in POOLS:
        profile = "new"
    if profile == "ramp":
        a, b = 21*512, 22*512
        t = np.exp(-np.log1p(-.75/SIZE)*np.arange(SIZE-a-b))
        # Seven equal-population middle levels avoid a separate occupancy lookup table for every prefix.
        t = np.repeat(t.reshape(7, -1).mean(1), len(t)//7)
        return np.r_[np.full(a, .64), t*((SIZE-.64*a-PEAK*b)/t.sum()), np.full(b, PEAK)]
    if profile == "common":
        from envelope import design, equal_stages
        p, _, noise = design()
        e = equal_stages(noise)[1]
        return allocation(np.rint(p[::-1]*SIZE).astype(int), (e[::-1]/(p@e)).tolist())
    if profile in ("unaware", "free") or profile.startswith("oracle_"):
        from envelope import adaptive, design, quantized, unaware
        p, ref, noise = design()
        counts = np.rint(p*SIZE).astype(int)
        if profile == "free":
            _, counts, e = quantized(p, ref, noise[0])
        elif profile == "unaware":
            e = unaware(p, ref, noise)[1]
        else:
            _, k, db = profile.split("_")
            e = adaptive(p, ref, 150/((int(k)-1)*10**(int(db)/1000)))[1]
        return allocation(counts[::-1], e[::-1].tolist())
    if profile == "regret":
        from envelope import design, energy_penalty
        p, ref, noise = design()
        return allocation(np.rint(p[::-1]*SIZE).astype(int), energy_penalty(p, ref, noise[0])[1][::-1].tolist())
    if profile == "shaped":
        profile = "robust"
    if profile in ("robust", "integer"):
        from envelope import balanced, design, gram, solve
        p, ref, noise = design()
        counts = np.rint(p*SIZE).astype(int)
        B = gram(balanced(counts)) if profile == "integer" else None
        return allocation(counts[::-1], solve(p, ref, noise, B)[1][::-1].tolist())
    if profile in ("original", "new", "balance"):
        key = {"original": "base", "new": "bridge", "balance": "balance"}[profile]
        return np.repeat(waveforms.powers(key), 2)
    return allocation(*PLANS[profile])


def exact_bank(seed):
    """Distribute each equal-degree site pool over the rows with the exact prescribed number of edges."""
    from contact import deal
    from integer_optimum import COUNTS, DEGREES, SITES
    rng = np.random.default_rng([50297, seed])
    degrees = rng.permutation(np.repeat(DEGREES, SITES, axis=0)).T
    at = np.empty((SIZE, radio.M), int)
    end = SIZE
    for degree, count in zip(degrees, COUNTS):
        rows = at[end-count:end]
        order = rng.permutation(count)
        total = 0
        i = np.arange(count)
        for d in np.unique(degree):
            pool = np.flatnonzero(degree == d)
            start = (total+i)//count
            total += d*len(pool)
            stop = (total+i)//count
            use = (np.arange(radio.M) >= start[:, None]) & (np.arange(radio.M) < stop[:, None])
            j, k = np.nonzero(use)
            rows[order[j], k] = deal(pool, stop-start, rng)
        np.testing.assert_array_equal(np.bincount(rows.ravel(), minlength=radio.N), degree)
        end -= count
    at.sort(axis=1)
    if np.any(np.diff(at, axis=1) == 0) or len(np.unique(at.view(np.dtype((np.void, at.strides[0]))))) != SIZE:
        raise ArithmeticError("Repeated site or repeated placement")
    return at


def geometry(seed, profile):
    if profile == "exact":
        return waveforms.make(radio.PolarCode(85, 256, 16, 128), exact_bank(seed), powers(profile))
    if profile == "shaped":
        from chip_bank import bank
        energy = powers(profile)
        at, amp = bank(seed, energy)
        model = radio.transfer.make_model(radio.PolarCode(85, 256, 16, 128), at, amp, radio.N)
        # Use the exact three analytical totals. Numerical summation otherwise splits identical classes.
        np.testing.assert_allclose(model.pattern_energy, energy, atol=1.e-13, rtol=0.)
        model.pattern_energy = energy
        return model
    if profile in ("integer", "free"):
        from envelope import realize
        e = powers(profile)
        at = realize(seed, np.unique(e, return_counts=True)[1][::-1])
        return waveforms.make(radio.PolarCode(85, 256, 16, 128), at, e)
    if profile in POOLS or profile == "priority":
        from contact import bank
        e = powers(profile)
        at = bank(seed, e, *POOLS["four" if profile == "priority" else profile])
        return waveforms.make(radio.PolarCode(85, 256, 16, 128), at, e)
    if profile == "base":
        return waveforms.geometry(seed, "base")
    return coded(seed, 15, 16, powers(profile))


def run(scenario, *, method="matched+cascade"):
    return waveforms.run(scenario, method=method)
