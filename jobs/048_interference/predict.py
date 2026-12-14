"""Oracle diagnostic only. Run projection.py first to certify the independent sign marginals."""
from math import comb

import numpy as np
from scipy.special import logsumexp

from paired import radio
from structure import Derivative


def channel(rng, noise, a, powers):
    """Exact scalar mixtures given rival multiplicities by power class. The true tag is all positive by symmetry."""
    groups, ids = np.unique(powers, axis=0, return_inverse=True)
    ids = ids.ravel()
    obs = a + rng.standard_normal(len(ids))*np.sqrt(noise)
    shifts = np.sqrt(radio.LEVELS/256)
    obs += (2*rng.binomial(powers, .5)-powers) @ shifts
    result = np.zeros(len(ids))
    for j, sizes in enumerate(groups):
        support, weights = np.zeros(1), np.ones(1)
        for n, amp in zip(sizes, shifts):
            if n:
                support = (support[:, None]+(2*np.arange(n+1)-n)*amp).ravel()
                weights = np.kron(weights, [comb(n, k)/2**int(n) for k in range(n+1)])
        loc = ids == j
        y = obs[loc, None]-support
        z = np.stack((y-a, y+a))
        pos, neg = logsumexp(-z*z/(2*noise), b=weights, axis=2)
        result[loc] = pos-neg
    return result


def test(frames=512):
    model = radio.geometry(4601000, 0)
    keep = np.ones(model.n, bool)
    keep[model.positions[:, 0]] = False
    der = [Derivative(False), Derivative(True)]
    noise = 1/(200*10**.24)
    for cls in (0, 1, 2):
        rng = np.random.default_rng([48036, cls])
        tags = rng.choice(np.flatnonzero(radio.GROUP == cls), frames)
        rivals = rng.integers(model.p-1, size=(frames, 249))
        rivals += rivals >= tags[:, None]
        usable = keep[model.positions[tags]]
        for stage in sorted(set([2, cls]), reverse=True):
            counts = np.zeros((frames, 256, 3), int)
            for i, (tag, others) in enumerate(zip(tags, rivals)):
                for c in range(stage+1):
                    pos = model.positions[others[radio.GROUP[others] == c], 1:]
                    counts[i, :, c] = np.bincount(pos.ravel(), minlength=model.n)[model.positions[tag]]
            llr = np.zeros(usable.shape)
            llr[usable] = channel(rng, noise, model.amplitudes[tags[0], 0], counts[usable])
            pred = np.stack([[d.message(v) for d in der] for v in llr])
            gain = ((2*pred-pred**2)*usable[:, None]).sum(2)/usable.sum(1)[:, None]
            diff = gain[:, 0]-gain[:, 1]
            print(cls, "last rival class", stage, "mean gain (22,38)", gain.mean(0),
                  "paired diff / SE", diff.mean(), diff.std(ddof=1)/np.sqrt(frames))


if __name__ == "__main__":
    test()
