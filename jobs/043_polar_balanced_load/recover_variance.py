"""Job 043 numerical recovery for a failed conditional nuisance-mixture subtraction."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from framework.polar_serial_repair import SerialMoments


def direct_llr(moments, pattern):
    """Evaluate the same fold-specific placement PMF, conditional mean and total variance by positive sums."""
    m = moments
    at, amplitude = m.pos[pattern], m.amp[pattern]
    restricted = np.zeros(m.P, dtype=bool)
    restricted[list(m.identified)] = True
    restricted[pattern] = True
    probability = np.full((m.P, 8), 1. / m.P)
    if np.any(~restricted):
        weights = m.pi[~restricted]
        if np.any(weights < 0) or not np.isfinite(weights).all():
            raise ArithmeticError('Invalid stored placement weights')
        scale = weights.max(axis=0)
        if np.any(scale <= 0):
            raise ArithmeticError('Zero unrestricted placement mass in a held-out fold')
        weights = weights / scale
        probability[~restricted] = weights / weights.sum(axis=0) * ((~restricted).sum() / m.P)

    # A random-sign chip has conditional variance a^2. A deterministic chip has conditional mean a.
    # All other placements contribute mean zero at this observation, including those with no overlap.
    local = np.full(len(m.raw), -1, dtype=int)
    local[at] = np.arange(len(at))
    means = np.zeros((m.P, len(at)))
    sign_variance = np.zeros(len(at))
    groups = at % 8
    for start in range(0, m.P, 128):
        locations = local[m.pos[start:start+128]]
        rows, chips = np.nonzero(locations >= 0)
        columns = locations[rows, chips]
        rows += start
        fixed = m.constant[chips]
        means[rows[fixed], columns[fixed]] = m.amp[rows[fixed], chips[fixed]]
        q, j = rows[~fixed], columns[~fixed]
        np.add.at(sign_variance, j, probability[q, groups[j]] * m.amp[q, chips[~fixed]]**2)

    mean = np.empty(len(at))
    variance = sign_variance
    for group in np.unique(groups):
        j = groups == group
        mass = probability[:, group:group+1]
        values = means[:, j]
        mean[j] = np.sum(mass * values, axis=0)
        variance[j] += np.sum(mass * (values - mean[j])**2, axis=0)
    denominator = m.noise + (m.h-1)*variance
    llr = 2*amplitude*(m.raw[at] - (m.h-1)*mean)/denominator
    if not np.isfinite(llr).all() or np.any(denominator < m.noise):
        raise ArithmeticError('Invalid positive-sum conditional mixture')
    return llr


@contextmanager
def recover_on_error():
    """Use only inside an isolated single-process Job 043 worker; successful original calls return directly."""
    original = SerialMoments.llr
    events = []

    def llr(moments, pattern):
        try:
            return original(moments, pattern)
        except ArithmeticError as exc:
            if exc.args != ('Invalid conditional nuisance variance',):
                raise
        result = direct_llr(moments, pattern)
        events.append(dict(pattern=int(pattern), remaining=int(moments.h), identified=len(moments.identified)))
        return result

    with patch.object(SerialMoments, 'llr', llr):
        yield events
