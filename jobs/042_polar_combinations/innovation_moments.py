"""Exact first two signed-evidence moments over uniform linear subspaces and fractional Markov bounds."""
from collections import Counter
from itertools import combinations
import json
import math
import numpy as np
from scipy.special import logsumexp

from innovation_join import joined_geometry, joined_scores
from innovation_join_paid import winners
from innovation_trial import OUT, reconstruct
from framework.polar_full_pattern import CountBank


def moments(log_sums, ambient, dimension):
    """Inputs sum nonzero weights to powers 1/2, 1 and 2, respectively, in log space."""
    half, one, two = log_sums
    n, m = (1 << ambient) - 1, (1 << dimension) - 1
    logp = math.log(m) - math.log(n)
    logmean = one + logp
    neff = min(math.log(n), 2 * one - two)
    # Uniform subspace membership indicators have simple random sampling's pairwise inclusion law.
    cv2 = ((n - m) / (m * (n - 1))) * math.expm1(math.log(n) - neff)
    halfmean_bound = min(0., logp + half - .5 * (logmean - math.log(2)))
    return dict(logmean=logmean, log2_ess=neff / math.log(2), cv=math.sqrt(cv2),
                log2_halfmean_upper=halfmean_bound/math.log(2))


def finite():
    rng = np.random.default_rng(420513)
    cases = 0
    for ambient, dimension in ((3,2),(5,2),(5,3)):
        n = (1 << ambient) - 1
        subspaces = set()
        for basis in combinations(range(1, n+1),dimension):
            span = {0}
            for v in basis: span.update([x ^ v for x in span])
            if len(span) == (1 << dimension): subspaces.add(tuple(sorted(span-{0})))
        idx = np.array(sorted(subspaces)) - 1
        for logs in [np.zeros(n),*(rng.normal(0,4,n) for _ in range(20))]:
            a = np.exp(logs); sums = a[idx].sum(axis=1)
            stat = moments([logsumexp(k*logs) for k in (.5,1,2)],ambient,dimension)
            np.testing.assert_allclose(math.exp(stat['logmean']), np.mean(sums), rtol=1e-13)
            np.testing.assert_allclose(stat['cv'],np.std(sums)/np.mean(sums),atol=1e-7,rtol=1e-11)
            assert np.mean(sums >= np.mean(sums)/2) <= 2**stat['log2_halfmean_upper'] + 1e-12
            cases += 1
    return cases


def score(fields, power):
    words, classes = joined_geometry()
    tables = np.empty((1,64,4));tail = np.empty((1,64))
    for j,data in enumerate(classes):
        local = (-power * fields[:,j] @ data.reshape(-1,8).T).reshape(4,data.shape[1])
        tables[0,j] = logsumexp(local,axis=1)
        tail[0,j] = logsumexp(local[0,data[0].any(axis=1)])
    return joined_scores(tables,tail,words)[1].item()


def case(seed,panel):
    s,truth,meta,_,_ = reconstruct(seed,panel)
    old = json.loads((OUT / f'join_{panel}' / f'frame_{seed}.json').read_bytes())
    donor, original = old['scores']['join']
    fit = Counter(dict(meta['cancellation_action'])); bank = CountBank(s,meta['bank'])
    residual = s.y - bank.matrix @ bank.vector(fit)
    ix, phi = bank.atoms[donor]
    variance = s.noise_var + (s.k - fit.total()) / s.model.n
    fields = (2 * (residual[ix] + phi) * phi / variance).reshape(8,64)
    stat = moments([score(fields,k) for k in (.5,1.,2.)],203,87)
    np.testing.assert_allclose(stat['logmean'] + math.log(fit[donor]),original,atol=1e-10)
    return dict(seed=seed,panel=panel,donor=donor,multiplicity=fit[donor],transmitted=donor in truth,**stat)


if __name__ == '__main__':
    n = finite()
    example = {(r['seed'],panel) for panel in ('development','disjoint') for r in winners(panel)}
    inputs = sorted(example.union({(s,'development') for s in range(7101,7117)}))
    rows = [dict(**case(s,p),historical_win=(s,p) in example) for s,p in inputs]
    print(json.dumps(dict(finite=n,rows=rows),indent=2))
