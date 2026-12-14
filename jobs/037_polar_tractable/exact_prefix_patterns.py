"""Exact full-source pattern probabilities on an independent-sign common resource prefix, for h=1 or 2."""

import math
import time

import numpy as np
from scipy.special import logsumexp


def prepare(structure):
    """Index retained incidences by pattern and by resource. Input is the rank-checked minimum-group geometry."""
    positions, amplitudes, included = (structure[name] for name in ('positions', 'amplitudes', 'included'))
    length, p = structure['length'], len(positions)
    if list(structure['ranks']) != list(range(int(included.max()))):
        raise ValueError('The selected nonconstant rows must be independent in every pattern')
    order = np.argsort(positions[:, 0], kind='stable')
    maximum = int(included.max())
    support = positions[order, :maximum]
    pattern, chip = np.nonzero(support < length)
    resource = support[pattern, chip]
    amplitude = amplitudes[order[pattern], chip]
    degree = np.bincount(resource, minlength=length)
    resource_order = np.argsort(resource, kind='stable')
    pattern_starts = np.r_[0, np.cumsum(included[order])]
    group_starts = np.r_[0, np.cumsum(structure['sizes'])]
    resource_starts = np.r_[0, np.cumsum(degree)]
    return dict(order=order, pattern=pattern, pilot=chip == 0, resource=resource, amp=amplitude,
                degree=degree, jorder=resource_order, jstart=resource_starts, pstart=pattern_starts,
                gstart=group_starts, group=np.repeat(np.arange(len(group_starts)-1), structure['sizes']),
                length=length, p=p)


def sign_logs(field, pilot):
    return (np.where(pilot, 0., -np.logaddexp(0., -2*field)),
            np.where(pilot, -np.inf, -np.logaddexp(0., 2*field)))


def overlap_delta(lp_a, lm_a, lp_b, lm_b, interaction):
    same = np.logaddexp(lp_a+lp_b, lm_a+lm_b)
    opposite = np.logaddexp(lp_a+lm_b, lm_a+lp_b)
    return np.logaddexp(same-interaction, opposite+interaction)


def pair_blocks(g, single, plus, minus, noise, block_rows):
    """Yield ordered-pair log BFs in group-sorted pattern order. Simultaneous incidences accumulate on one pair."""
    for lo in range(0, g['p'], block_rows):
        hi = min(lo+block_rows, g['p'])
        block = single[lo:hi, None]+single[None, :]
        left_incidence = np.arange(g['pstart'][lo], g['pstart'][hi])
        resource = g['resource'][left_incidence]
        widths = g['degree'][resource]
        starts = np.cumsum(widths)-widths
        left = np.repeat(left_incidence, widths)
        offsets = np.repeat(g['jstart'][resource]-starts, widths)+np.arange(widths.sum())
        right = g['jorder'][offsets]
        interaction = g['amp'][left]*g['amp'][right]/noise
        delta = overlap_delta(plus[left], minus[left], plus[right], minus[right], interaction)
        np.add.at(block, (g['pattern'][left]-lo, g['pattern'][right]), delta)
        yield lo, block
        del block


def calculate(g, observation, noise, h, block_rows=128):
    started = time.perf_counter()
    observation = np.asarray(observation, dtype=float)
    if h not in (1, 2) or type(block_rows) is not int or block_rows < 1 or not np.isfinite(noise) or noise <= 0:
        raise ValueError('Require h=1,2, positive finite variance and a positive block size')
    if observation.shape != (g['length'],) or not np.isfinite(observation).all():
        raise ValueError('Require a finite observation for the entire common prefix')
    field = g['amp']*observation[g['resource']]/noise
    symbol = np.where(g['pilot'], field, np.logaddexp(field, -field)-math.log(2.))
    single = np.add.reduceat(symbol-.5*g['amp']**2/noise, g['pstart'][:-1])
    gstart, p = g['gstart'][:-1], g['p']
    pure = -.5*(g['length']*math.log(2*math.pi*noise)+float(observation@observation)/noise)
    pair_diagonal = None
    if h == 1:
        pattern = single
        cells = np.logaddexp.reduceat(single, gstart)
    else:
        plus, minus = sign_logs(field, g['pilot'])
        ordered = np.full((len(gstart), len(gstart)), -np.inf)
        pattern = np.empty(p)
        diagonal = np.empty(p)
        for lo, block in pair_blocks(g, single, plus, minus, noise, block_rows):
            rows = np.arange(len(block))
            diagonal[lo+rows] = block[rows, lo+rows]
            reduced = np.logaddexp.reduceat(block, gstart, axis=1)
            pattern[lo+rows] = logsumexp(reduced, axis=1)
            groups = g['group'][lo:lo+len(block)]
            start = np.r_[0, np.flatnonzero(np.diff(groups))+1]
            grouped = np.logaddexp.reduceat(reduced, start, axis=0)
            ordered[groups[start]] = np.logaddexp(ordered[groups[start]], grouped)
            del block
        if not np.allclose(ordered, ordered.T, rtol=1e-12, atol=5e-11):
            raise ArithmeticError('Ordered group evidence violates user exchangeability')
        i, j = np.triu_indices(len(gstart))
        cells = np.where(i == j, ordered[i, j], np.logaddexp(ordered[i, j], ordered[j, i]))
        pair_diagonal = float(np.exp(logsumexp(diagonal)-logsumexp(pattern)))
    logz = float(logsumexp(pattern))
    if not np.isfinite(logz) or not np.isclose(logsumexp(cells), logz, rtol=1e-12, atol=5e-11):
        raise ArithmeticError('Pattern and group normalizers must agree')
    original = np.empty(p)
    original[g['order']] = pattern-logz
    return dict(pattern_log=original, cell_log=cells-logz, duplicate_pattern_probability=pair_diagonal,
                log_evidence=pure+logz-h*math.log(p), seconds=time.perf_counter()-started,
                pattern_tuple_terms=p**h, overlap_terms=int(g['degree']@g['degree']) if h == 2 else 0,
                peak_pair_score_bytes=8*min(p, block_rows)*p if h == 2 else 0)


def group_joint(result):
    """All one/two-user compositions in O(T^2) or O(T); zero transitions include physical gaps and prior."""
    h, tr = result['h'], result['transition']
    pref = np.vstack((np.zeros(h+1), np.cumsum(tr[:, :, 0], axis=0)))
    i = np.arange(len(tr))
    if h == 1:
        logw = pref[i, 0]+tr[i, 0, 1]+pref[-1, 1]-pref[i+1, 1]
    elif h == 2:
        i, j = np.triu_indices(len(tr))
        same = i == j
        logw = pref[i, 0]+pref[-1, 2]-pref[j+1, 2]
        logw[same] += tr[i[same], 0, 2]
        a, b = i[~same], j[~same]
        logw[~same] += tr[a, 0, 1]+pref[b, 1]-pref[a+1, 1]+tr[b, 1, 1]
    else:
        raise ValueError('Require h=1 or 2')
    joint = logw-result['log_partition']
    if not np.isclose(logsumexp(joint), 0., atol=5e-11, rtol=0.):
        raise ArithmeticError('Surrogate group-count composition probabilities fail to sum to one')
    return joint
