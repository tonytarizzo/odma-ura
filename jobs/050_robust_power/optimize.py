"""Offline power design for Job 050. All margins refer only to the fitted scalar progress law.

The residual z is packet energy per original user. At each load we require
    E[e F(z,e)] + t w(z) <= z     for z from start through 1.10,
    E[F(start,e)] <= .05,
and maximize t at mean packet energy 1. F is a blocked probability. The fixed reference standard
deviation w only weights the constraints. No target load, frame seed or label enters the receiver.
"""
from argparse import ArgumentParser
from functools import lru_cache
import json

import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtr

from power import PEAK, ROOT, SIZE, powers, radio, waveforms

TARGETS = ((250, 2.15), (275, 2.55), (300, 3.), (320, 3.5))
REFERENCE = np.array([.67, .93, PEAK]), np.array([.365, .316, .319])
MINIMUM, RHO, MAX_RESIDUAL = .55, 10922/SIZE, 1.10
PANELS = ("balance corners power-split stress stress-parts primary repeat lower upperDev combine lastPower "
          "dev range extended codes power small-bank start").split()


@lru_cache(None)
def old_bank(name):
    if name != "code15_16":
        return np.repeat(waveforms.powers(name), 2)
    group = 3*np.arange(SIZE)//SIZE
    levels = radio.LEVELS.copy()
    low, mid, high = np.bincount(group)
    levels[1] = (SIZE-low*levels[0]-high*levels[-1])/mid
    return levels[group]


def old_rounds(seed, k, db, name, rounds):
    """Invert cumulative accepted fractions at their empirical energy mixtures. False actions are included."""
    rng = np.random.default_rng([46101, seed])
    prefix = rng.integers(2, size=(k, 100), dtype=np.uint8)[:, :15] @ (1 << np.arange(14, -1, -1))
    e, count = np.unique(old_bank(name)[prefix], return_counts=True)
    p = count/k
    accepted = np.cumsum(rounds)
    fraction = np.clip(accepted, .5, k-.5)/k
    width = .08+.07*fraction
    lo, hi = np.zeros(len(rounds)), np.full(len(rounds), 3.)
    for _ in range(22):
        mid = (lo+hi)/2
        move = ndtr(np.log(e/mid[:, None])/width[:, None])@p >= fraction
        lo, hi = np.where(move, mid, lo), np.where(move, hi, mid)
    level = (lo+hi)/2
    unresolved = ndtr(np.log(level[:, None]/e)/width[:, None])@(p*e)
    energy = k*np.r_[p@e, unresolved[:-1]]
    # Descriptive weights prioritize early progress and downweight repeated, stalled or saturated rounds.
    j = np.arange(len(rounds))
    w = np.where(j == 0, 1., np.where(j >= 8, .15, .45))
    w *= np.where(accepted > .985*k, .1, 1.)*np.where(np.array(rounds) > 0, 1., .1)
    w *= (2. if k > 250 else 1.)*(.5 if db > 300 and k < 300 else 1.)
    if k == 250 and name == "bridge":
        w *= .4
    return np.column_stack([np.ones_like(j), np.full_like(level, 1.28*10**(-db/1000)-.77), energy/250, level, w])


def calibrate():
    paths = ROOT/"results/dec49_joint_design"
    bank = {}
    for panel in PANELS:
        with (paths/f"{panel}.jsonl").open() as stream:
            for r in map(json.loads, stream):
                name, _, method = r["arm"].partition(".")
                if r["k"] >= 190 and name.startswith("code15_16") and method == "matched":
                    bank[r["seed"], r["k"], r["db"], name.split("-")[-1]] = r["rounds"]
    a = np.vstack([old_rounds(*key, rounds) for key, rounds in bank.items()])
    x, y, w = a[:, :3], a[:, 3], np.sqrt(a[:, 4])
    coef = np.linalg.lstsq(w[:, None]*x, w*y, rcond=None)[0]
    error = np.sqrt(np.average((x@coef-y)**2, weights=w*w))
    np.testing.assert_allclose(coef.round(4), [.496, .5215, .9126])
    print(f"049 fit on {len(bank)} actions, {len(a)} rounds, {len({key[0] for key in bank})} seeds: {coef}, rms {error:.6f}")


def allowed(grid, gap):
    if not gap:
        return grid
    lo, hi = gap
    grid = np.unique(np.r_[grid, lo, hi])
    return grid[(grid >= MINIMUM) & (grid <= PEAK) & ((grid <= lo) | (grid >= hi))]


def blocked(z, k, db, e):
    """Lognormal threshold. z is unresolved energy per initial packet, including self."""
    level = .496+.5215*(1.28*10**(-db/10)-.77)+.9126*k*z/250
    width = .15-.07*np.minimum(1., z)
    return ndtr(np.log(level[:, None]/e)/width[:, None])


def moments(z, k, db):
    e, p = REFERENCE
    f = blocked(z, k, db, e)
    return f@(p*e), f@(p*e**2)


def constraints(e, z, panel):
    rows, rhs, points = [], [], []
    for k, db in panel:
        m, v = moments(z, k, db)
        w = np.sqrt((v-m*m)/k)
        f = blocked(z, k, db, e)
        rows.extend([np.r_[f[0], 0.], np.column_stack([e*f, w])])
        rhs.extend([.05, *z])
        points.extend([(k, db)]*(len(z)+1))
    return np.vstack(rows), np.array(rhs), np.array(points)


def refine(grid, active, delta):
    """Add neighbors of positive primal or dual masses."""
    new = np.r_[grid[active]-delta, grid[active]+delta]
    return np.unique(np.r_[grid, new[(new > grid[0]) & (new < grid[-1])].round(12)])


def solve(panel, start, rho=RHO, steps=9, gap=None):
    e = np.r_[np.arange(MINIMUM, 1.439, .005).round(6), PEAK]
    if rho and gap and gap[0] < PEAK < gap[1]:
        raise ValueError("Peak is required by the mass constraint")
    z = np.arange(start, MAX_RESIDUAL+.001, .01).round(6)
    for step in range(steps+1):
        e = allowed(e, gap)
        rows, rhs, points = constraints(e, z, panel)
        result = linprog(np.r_[np.zeros(len(e)), -1.], A_ub=rows, b_ub=rhs,
                         A_eq=[np.r_[e, 0.], np.r_[np.ones(len(e)), 0.]], b_eq=[1., 1.],
                         bounds=[(0., None)]*(len(e)-1)+[(rho, None), (None, None)], method="highs-ds",
                         options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
        if not result.success:
            raise ValueError(result.message)
        p, value = result.x[:-1], result.x[-1]
        costs = -result.ineqlin.marginals
        if step < steps:
            at = costs.reshape(len(panel), -1)[:, 1:].sum(0) > 1e-8
            z = refine(z, at, .01/2**(step+1))
            e = refine(e, p > 1e-9, .005/2**(step+1))
    positive = p > 1e-9
    at = costs > 1e-9
    scale = costs[at]@rows[at, -1]
    dual = costs[at]/scale, points[at], rhs[at], rows[at, -1] == 0., result.eqlin.marginals[0]/scale
    return value, e[positive], p[positive], dual


def dual_upper(start, rho, dual, gap=None):
    """Dual upper with an energy mesh and a global second derivative error, up to floating-point effects."""
    costs, points, rhs, counts, slope = dual

    def envelope(e):
        values = np.zeros_like(e)
        for c, (k, db), b, count in zip(costs, points, rhs, counts):
            f = blocked(np.array([start if count else b]), k, db, e)[0]
            values += c*(f if count else e*f)
        return values-slope*e

    grid = np.linspace(MINIMUM, PEAK, 65537)
    # sup phi < .399 and sup |x| phi(x) < .242. Width is at least .08.
    bound = (.399/.08+.242/.08**2)*sum(costs/np.where(counts, MINIMUM**2, MINIMUM))
    values = envelope(allowed(grid, gap))
    lower = values.min()-bound*(grid[1]-grid[0])**2/8
    return costs@rhs-slope-rho*envelope(np.array([PEAK]))[0]-(1-rho)*lower


def progress(panel, start, e, p, slack=1e-5):
    """Bracket min standardized progress on the entire residual interval by monotone subdivision."""
    if min(p) < 0 or abs(p.sum()-1) > 1e-10 or abs(e@p-1) > 1e-10 or min(e) < MINIMUM or max(e) > PEAK:
        raise ValueError("Invalid packet law")
    upper = np.inf
    terminal = 0.
    grid = np.linspace(start, MAX_RESIDUAL, 16385)
    for k, db in panel:
        # For z<1, sign of d(log(L/e)/s)/dz equals sign of L's/L + .07 log(L/e), decreasing to z=1.
        b = .9126*k/250
        level = .496+.5215*(1.28*10**(-db/10)-.77)+b
        if b*.08/level+.07*np.log(level/PEAK) < 0:
            raise ValueError("Not monotone on this panel")
        m, v = moments(grid, k, db)
        f = blocked(grid, k, db, e)
        terminal = max(terminal, f[0]@p)
        score = (grid-f@(p*e))/np.sqrt((v-m*m)/k)
        upper = min(upper, score.min())
    lower = upper-slack
    if lower < 0:
        raise ValueError("Subdivision requires nonnegative progress")
    for k, db in panel:
        a, b = grid[:-1], grid[1:]
        for _ in range(32):
            width = np.sqrt((moments(b, k, db)[1]-moments(a, k, db)[0]**2)/k)
            unresolved = blocked(b, k, db, e)@(p*e)
            bad = a-unresolved < lower*width
            if not bad.any():
                break
            left, right = a[bad], b[bad]
            mid = (left+right)/2
            a, b = np.r_[left, mid], np.r_[mid, right]
        else:
            raise ValueError("Could not verify the lower bound")
    return lower, upper, terminal


def quantize(e, p, chunk=1):
    """Merge adjacent sites, round free masses, pay the mean constraint at the penultimate level."""
    groups = np.split(np.arange(len(e)), np.where(np.diff(e) > .01)[0]+1)
    energy = np.array([np.average(e[g], weights=p[g]) for g in groups])
    mass = np.array([p[g].sum() for g in groups])
    n = np.rint(mass*SIZE)
    if chunk != 1:
        n[:-2] = chunk*np.rint(n[:-2]/chunk)
        energy[:-2] = np.round(energy[:-2], 2)
    n[-2] += SIZE-n.sum()
    energy[-1] = PEAK
    energy[-2] += (SIZE-energy@n)/n[-2]
    if np.any(n <= 0) or np.any(np.diff(energy) <= 0):
        raise ValueError("Rounding destroyed the ordered support")
    return energy, n/SIZE


def check(panel, start, rho):
    _, e, p, dual = solve(panel, start, rho)
    upper = dual_upper(start, rho, dual)
    lower, _, terminal = progress(panel, start, e, p)
    if p[e == PEAK].sum() < rho-1e-10 or terminal > .05 or not lower <= upper <= lower+.0001:
        raise ValueError("Check the primal and dual bounds")
    rounded, probability = quantize(e, p)
    feasible, _, count = progress(panel, start, rounded, probability)
    if probability[-1] < rho or count > .05 or feasible > upper:
        raise ValueError("Check rounded profile")
    print(f"panel {panel} z0={start} rho={rho:.6f} continuous [{lower:.8f}, {upper:.8f}]")
    print(f"  prefix counts {(probability*SIZE).astype(int)}, levels {rounded}, t lower {feasible:.8f}, terminal {count:.6f}")
    return feasible


def main():
    for start, name in ((.03, "steady"), (.04, "rungs")):
        _, e, p, _ = solve(TARGETS, start, steps=0)
        rounded, probability = quantize(e, p, 1024)
        np.testing.assert_allclose(np.repeat(rounded, (probability*SIZE).astype(int)), powers(name), atol=1e-12, rtol=0.)
        for k, db in ((250, 2.2), (320, 3.5)):
            z = np.ones(1)
            for _ in range(5):
                f = blocked(z, k, db, rounded)
                z = f@(rounded*probability)
            print(f"{name} K={k} at {db} dB, predicted five-round count {k*(1.-f[0]@probability):.2f}")
        for profile in ("original", "new", "lattice", name):
            levels, counts = np.unique(powers(profile), return_counts=True)
            lower, upper, terminal = progress(TARGETS, start, levels, counts/SIZE)
            print(f"{profile} z0={start} t=[{lower:.6f}, {upper:.6f}], terminal {terminal:.6f}")
        check(TARGETS, start, RHO)
    check(((225, 1.8),)+TARGETS, .04, RHO)
    four = check(TARGETS, .04, 0.)
    # A law with at most three atoms misses one of four disjoint open windows.
    cuts = [0., .69, .94, 1.13, 2.]
    for gap in zip(cuts, cuts[1:]):
        _, _, _, dual = solve(TARGETS, .04, 0., steps=0, gap=gap)
        upper = dual_upper(.04, 0., dual, gap)
        if upper >= four:
            raise ValueError("Inconclusive support count")
        print(f"  excluding {gap} t upper {upper:.8f}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--fit", action="store_true", help="also reproduce the calibration from local Job 049 records")
    if parser.parse_args().fit:
        calibrate()
    main()
