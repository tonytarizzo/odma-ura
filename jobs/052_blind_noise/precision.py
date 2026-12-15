"""Exact risk before clipping, plus an independent small-system check without an IID sign assumption."""
from argparse import ArgumentParser
from itertools import product

import numpy as np

from blind import M, N, geometry


def check_signs(m):
    for code in (m.code,getattr(m,"short",None)):
        if code is None:
            continue
        columns = code.encode(np.eye(code.payload_bits,dtype=np.uint8)).T
        if np.any(columns[0]) or len(np.unique(columns,axis=0))!=M:
            raise ValueError("Need one fixed sign and distinct variable signs")


def site_probs(m, sites, power=1.):
    mass = m.mass if hasattr(m,"mass") else np.full(m.p,1./m.p)
    weights = np.repeat(mass*power,sites.shape[1])
    return np.bincount(sites.ravel(),weights)


def risk(m, k, db):
    return raw_risk(m,k,1/(200*10**(db/10)))


def raw_risk(m, k, v):
    r = len(m.meter)
    a = m.amplitudes[:, 0]
    group = m.positions[:, 0]
    d = m.pattern_energy-a*a
    check_signs(m)
    if np.any(m.positions[:, 1:] < r):
        raise ValueError("Need distinct variable sign characters and isolated measurements")
    np.testing.assert_allclose(m.meter[group]*a, d, atol=2.e-13, rtol=0.)
    mass = m.mass if hasattr(m,"mass") else np.full(m.p,1./m.p)
    np.testing.assert_allclose(mass@(m.count[group]*a), 1., atol=1.e-13, rtol=0.)
    s = site_probs(m,m.positions[:,1:],d/(M-1))
    pieces = np.array([2*(N-r)*v**2,4*v*k*(mass@d),2*k*(k-1)*(s@s),v*(m.meter@m.meter)])
    count = np.sqrt(k*(mass@(a*m.count[group]-1.)**2)+v*(m.count@m.count))
    return np.sqrt(pieces.sum())/((N-r)*v), count, pieces


def exhaustive():
    # The third variable sign is the product of the first two. Two reports share a prefix.
    chars = np.array([(a,b,a*b) for a,b in product([-1., 1.], repeat=2)])
    assert np.array_equal(chars.T@chars, 4*np.eye(3))
    placements = np.array([[0,1,2], [0,1,2], [0,2,3]])
    energy = np.array([.7, .7, 1.4])
    groups = [0,0,1]
    n = 4
    nodes, prob = np.polynomial.hermite.hermgauss(3)
    for v, weights in product((.0025,.04,.2), ([13.,18.], [20.,15.])):
        w = np.array(weights)
        a = (np.sqrt(w[groups]**2+4*energy)-w[groups])/2
        data = energy-a*a
        pilots = np.bincount(groups, a)
        rows = np.zeros((3,n))
        rows[np.arange(3)[:, None], placements] = data[:, None]/3
        # Tensor product evaluation integrates the squared statistic exactly.
        i = np.array(list(product(range(3), repeat=n+2)))
        noise = nodes[i]*np.sqrt(2*v)
        mass = np.prod(prob[i]/np.sqrt(np.pi), axis=1)/64
        first = second = 0.
        for signs in product(chars, repeat=3):
            x = np.bincount(placements.ravel(), (signs*np.sqrt(data[:, None]/3)).ravel())
            obs = x+noise[:, :n]
            est = ((obs*obs).sum(1)-(pilots+noise[:, n:])@w)/n
            first += mass@est
            second += mass@((est-v)**2)
        cross = np.triu(rows@rows.T, 1).sum()
        var = (2*n*v*v+4*v*data.sum()+4*cross+v*(w@w))/n**2
        np.testing.assert_allclose([first, second], [v, var], atol=1.e-12, rtol=1.e-12)
        # A general quadratic can also use linear data, pilot-data and off-diagonal data products.
        # Sum all of these control variates against the errors of both raw readouts.
        cov = 0.
        for signs in product(chars, repeat=3):
            x = np.bincount(placements.ravel(), (signs*np.sqrt(data[:, None]/3)).ravel())
            y, u = x+noise[:, :n], pilots+noise[:, n:]
            i,j = np.triu_indices(n, 1)
            z = np.column_stack([y, y[:,i]*y[:,j], (y[:,:,None]*u[:,None,:]).reshape(len(y),-1)])
            errors = np.column_stack([((y*y).sum(1)-u@w)/n-v, noise[:, n:].sum(1)])
            cov += errors.T@(mass[:, None]*z)
        np.testing.assert_allclose(cov, 0., atol=1.e-12)
    print("Exact quadrature checks passed, including dependent signs and repeated placements.")


def periodic():
    """Independent check of the two possible obstructions in the scalar optimum proof."""
    from fractions import Fraction as F
    from math import isqrt
    from scipy.special import logsumexp

    peak = F(138, 100*256)
    optimum = peak*255**2
    assert isqrt(65537)**2 < 65537 < (isqrt(65537)+1)**2
    # Enumerate every rational candidate near 1/2 up to denominator 4096.
    checked = 0
    for q in range(1,4097):
        for p in range(q//2+1, q//2+2+q//1000):
            x = F(p,q)
            if x.denominator != q:
                continue
            z = (F(1,2)-x*x)/(x-F(1,2))
            if z < 255:
                continue
            assert q > 512 and x-F(1,2) < F(1,1024)
            top = 256*peak/(1+z)
            ratio = z*z*top/optimum
            assert ratio > 1+F(4,q*q)
            assert (ratio*(1-F(1,q*q))) > 1
            checked += 1
    # Gaussian-image sums vs the Fourier series at much smaller s than needed in the bound.
    phase = np.arange(8192)/8192
    z = phase[:, None]+np.arange(-36,37)
    for s in (.5, 2., 4., 8., 12.):
        v = s/(2*np.pi**2)
        ell = -.5*z*z/v
        weight = np.exp(ell-logsumexp(ell, axis=1)[:,None])
        mean = (z*weight).sum(1)
        density = np.exp(logsumexp(ell,axis=1))/np.sqrt(2*np.pi*v)
        j = np.arange(1,30)
        phase_j = 2*np.pi*phase[:,None]*j
        coef = np.exp(-s*j*j)
        exact = 1+2*np.cos(phase_j)@coef
        score = 4*np.pi*v*(np.sin(phase_j)@(coef*j))/exact
        np.testing.assert_allclose(density, exact, atol=1.e-12, rtol=0)
        np.testing.assert_allclose(mean, score, atol=1.e-12, rtol=0)
        if s >= 2:
            assert np.mean(density*mean**2)/v < 4*s*np.sum((j*coef)**2)/(1-2*coef.sum())
    print(checked, "rational alternatives and five wrapped-normal checks passed.")


def compare(profile="new"):
    print("design, max packet, 256 x max chip, mean pilot %, max expected pilot amplitude @250, SD(vhat)/v %, SD(Khat)")
    for design in ("meter", "hot", "classes", "equal", "spread"):
        m = geometry(5201000, profile, design)
        print(design, *np.round([m.pattern_energy.max(), M*np.max(m.amplitudes)**2,
                                100*np.mean(m.amplitudes[:, 0]**2), 250*m.mean.max()], 5))
        for k,db in [(0,2.1), (1,2.1), (250,2.1), (300,3.), (320,3.5)]:
            sd, count, parts = risk(m,k,db)
            print(k, *np.round([100*sd,count,*parts], 4))
        del m


def headroom(m, k, gain=1.):
    """Bracket the received magnitude needed uniformly for 0..k senders and noise SD in (0,sigma]."""
    from scipy.special import ndtr
    from scipy.stats import binom

    tail, sigma = .001, np.sqrt(.005)
    if not 0 < gain <= 1.:
        raise ValueError("Expected a positive gain no greater than one")
    r = len(getattr(m, "count", ()))
    sites = m.positions[:, int(r > 0):]
    q = site_probs(m,sites).max()
    a = m.amplitudes.max()
    # Ordinary 049 may have fixed signs at any site. Separated data signs are unbiased.
    if r:
        check_signs(m)
    factor = np.cosh(30*a)-1 if r else np.expm1(30*a)
    log_bound = np.log(2*(N-r))+450*sigma**2+k*np.log1p(q*factor)
    if r == 0:
        return 0., (log_bound-np.log(tail))/30
    np.testing.assert_allclose(m.count[m.positions[:,0]]*m.amplitudes[:,0],1.,rtol=0.,atol=1.e-13)
    if sites.min() < r:
        raise ValueError("Mixed measurement and data sites")
    p = site_probs(m,m.positions[:,:1])
    j = np.arange(k+1)[:,None]
    mass, mu = binom.pmf(j,k,p).ravel(), (j/m.count).ravel()
    sd = np.linspace(0.,sigma,65)[1:,None]

    def pilot(t, bound):
        x = t/gain
        plus = ndtr((mu-x)/sd)
        both = plus+ndtr((-mu-x)/sd)
        if bound:
            # Maximize each positive and negative tail separately within each interval of noise scales.
            prev = np.vstack([(mu >= x).astype(float),plus[:-1]])
            return ((both+np.maximum(0.,prev-plus))@mass).max()+np.exp(log_bound-30*t)
        total = (both@mass).max()
        # Given one measurement count, another is binomial with that many fewer draws.
        return total/(1.+total)

    def threshold(bound):
        left,right = 0.,k*a+2.
        if pilot(right,bound) > tail:
            raise ArithmeticError("Peak outside bracket")
        for _ in range(22):
            t = (left+right)/2
            if pilot(t,bound) > tail:
                left = t
            else:
                right = t
        return right if bound else left
    return threshold(False),threshold(True)


def receiver_peak():
    print("Amplitude brackets at 0.1% frame risk, K up to 250 and 320, Eb/N0 at least 0 dB")
    for profile,layout in [("new","plain"),("base","balanced"),("capped","balanced"),("slope","balanced")]:
        m = geometry(5201900,profile,layout)
        print(profile,layout,*(np.round(headroom(m,k),6) for k in (250,320)),flush=True)
        if profile == "slope":
            for k in (250,320):
                low, high = headroom(m,k)
                exact = pilot_peak(m,k)
                if not low < exact < high:
                    raise ArithmeticError("Fixed-scale pilot check outside predicted interval")
                print(k,"pilot-only threshold at 0 dB",round(exact,6),flush=True)
            print("Nine samples at gain 0.37, K up to 320",np.round(headroom(m,320,.37),6),flush=True)
        del m


def pilot_peak(m, k):
    """Independent fixed-scale check by conditioning Poisson counts on their sum."""
    from scipy.special import ndtr
    from scipy.stats import poisson
    from scipy.optimize import brentq

    probs = site_probs(m,m.positions[:,:1])
    j = np.arange(k+1)
    poisson_weights = poisson.pmf(j,k*probs[:,None])
    mu = j/m.count[:,None]
    def exceed(t):
        ok = ndtr((t-mu)/np.sqrt(.005))-ndtr((-t-mu)/np.sqrt(.005))
        mass = np.array([1.])
        for row in ok*poisson_weights:
            mass = np.convolve(mass,row)[:k+1]
        return 1.-mass[k]/poisson.pmf(k,k)
    return brentq(lambda t: exceed(t)-.001,0.,k/m.count.min()+2.)


def allocate_sites(m, copies):
    """Keep all packet data and assign prefixes as evenly as possible within each power class."""
    from copy import copy
    levels,group = np.unique(m.pattern_energy,return_inverse=True)
    if hasattr(m,"mass") or len(levels)!=len(copies) or min(copies)<1 or sum(copies)!=len(m.count):
        raise ValueError("Expected a fixed-length prefix and the same measurement budget")
    q = copy(m)
    q.positions = m.positions.copy()
    for i,(start,size) in enumerate(zip(np.cumsum(copies)-copies,copies)):
        ids = np.flatnonzero(group==i)
        q.positions[ids,0] = start+np.arange(len(ids))%size
    a = np.repeat(np.sqrt(levels/M),copies)
    q.count,q.meter = 1/a,(M-1)*a
    q.mean = np.bincount(q.positions[:,0],m.amplitudes[:,0],minlength=N)/m.p
    return q


def placement_tradeoff():
    from itertools import combinations
    from scipy.special import ndtr
    from scipy.stats import binom
    from stable import geometry as design
    m = design(5201900,"shelf")
    copies = np.array([3,1,1,3])
    np.testing.assert_array_equal(np.sort(np.bincount(allocate_sites(m,copies).positions[:,0])),
                                  np.sort(np.bincount(m.positions[:,0])))
    a = np.sqrt(np.unique(m.pattern_energy)/M)
    scores = []
    for cuts in combinations(range(1,len(m.count)),len(a)-1):
        r = np.diff([0,*cuts,len(m.count)])
        q = allocate_sites(m,r)
        scores.append((pilot_peak(q,320),tuple(map(int,r)),r@(1/a**2),r@(255*a)**2))
        del q
    scores.sort()
    for peak,r,s,t in scores:
        print(r,"pilot-only peak, count / energy noise coefficients",*np.round([peak,s,t],6))
    print("best pilot lower bound vs runner up",scores[0][0],scores[1][0])
    # At 4.30 each class has a necessary number of sites, even with arbitrarily uneven assignments.
    optimum = np.array([2,1,2,3])
    assert scores[0][1]==tuple(optimum)
    _,sizes = np.unique(m.pattern_energy,return_counts=True)
    t,k,sd = 4.30,320,np.sqrt(.005)
    for amp,size,r in zip(a,sizes,optimum):
        if r>1:
            least = np.ceil(size/(r-1))/m.p
            n = int(np.ceil(t/amp))
            lower = .5*binom.sf(n-1,k,least)
            print("one fewer site, necessary occupancy, risk lower",n,lower)
            assert lower>.001
    j = np.arange(k+1)
    above = a[:,None]*j-t
    risk_site = np.where(above>=0.,1.,ndtr(above/sd))+ndtr(-t/sd)
    dist = binom.pmf(j,k,np.ceil(sizes/optimum)[:,None]/m.p)
    pilots = optimum@np.sum(dist*risk_site,axis=1)
    p = site_probs(m,m.positions[:,1:]).max()
    other = 2*N*np.exp(-30*t+450*sd**2)*(1+p*(np.cosh(30*a.max())-1))**k
    print("simultaneous upper at 4.30, pilot, data",pilots,other)
    assert pilots+other<.001
    for name,q in [("selected",m),("pilot-optimal",allocate_sites(m,scores[0][1]))]:
        print(name,"K320 full headroom, with gain .32",headroom(q,320),headroom(q,320,.32))
        for k,db in ((225,2.),(250,2.25),(275,2.5),(300,3.),(320,3.5),(250,20.)):
            print(k,db,"relative v SD, absolute K SD",*np.round(risk(q,k,db)[:2],6))


def full_rank(rows, columns, block=10):
    """Test binary column rank with packed integer rows. Eliminate a block by one XOR per remaining row."""
    for high in range(columns, 0, -block):
        width = min(block, high)
        low = high-width
        pivots = [0]*width
        rest = []
        missing = width
        while missing:
            if not rows:
                return False
            x = rows.pop()
            while head := x >> low:
                j = head.bit_length()-1
                if not pivots[j]:
                    pivots[j] = x
                    missing -= 1
                    break
                x ^= pivots[j]
            else:
                rest.append(x)
        table = [0]
        for x in pivots:
            single = x ^ table[(x >> low)-len(table)]
            table += [a ^ single for a in table]
        for i,x in enumerate(rows):
            rows[i] = x ^ table[x >> low]
        rows.extend(rest)
    return True


def binary_rows(m):
    check_signs(m)
    np.testing.assert_allclose(m.amplitudes/np.sqrt(m.pattern_energy[:,None]/M), 1., rtol=0., atol=1.e-13)
    for p in np.array_split(m.positions,32):
        packed = np.zeros((len(p),(N+7)//8),np.uint8)
        np.bitwise_or.at(packed, (np.arange(len(p))[:,None],p//8), 1 << (p%8))
        for row in packed:
            x = int.from_bytes(row, "little")
            if x.bit_count() != M:
                raise ValueError("Repeated chip or bad packing")
            yield x


def certify(seed,profile):
    """Delete the first pilot column. An odd full minor certifies real rank n-1."""
    if profile in ("shelf","range8"):
        from stable import geometry as design
        m = design(seed,profile)
    else:
        m = geometry(seed,profile,"balanced")
    r = len(m.count)
    if np.any(m.positions[:,1:] < r):
        raise ValueError("Overlapping measurement and data")
    np.testing.assert_allclose(m.amplitudes*m.count[m.positions[:,0], None], 1., rtol=0., atol=1.e-13)
    rows = [x >> 1 for x in binary_rows(m)]
    del m
    if not full_rank(rows,N-1):
        raise ArithmeticError("Mod-two minor test inconclusive")
    print(seed,profile,"certified real rank",N-1,flush=True)


def natural(seed):
    """Certificate for 049's original positions. See the scaled augmented matrix in meter.tex."""
    from fractions import Fraction as F
    m = geometry(seed,"new","plain")
    e, group = np.unique(m.pattern_energy,return_inverse=True)
    exact = [F(69,100), F(126976,136525), F(69,50)]
    np.testing.assert_allclose(e, [float(x) for x in exact], atol=1.e-13, rtol=0.)
    np.testing.assert_array_equal(np.bincount(group),[10924,10922,10922])
    # The normalized linear column reduces to 1 at the largest 2-adic valuation in its group.
    def power2(x):
        return (x & -x).bit_length()-1
    orders = np.array([power2(x.numerator)-power2(x.denominator) for x in exact])
    np.testing.assert_array_equal(orders,[-2,12,-1])
    first = m.positions[:,0]
    maximum = np.full(N,-3)
    np.maximum.at(maximum,first,orders[group])
    mask = int.from_bytes(np.packbits(maximum == -3,bitorder="little"),"little")
    rows = []
    for x,t,j in zip(binary_rows(m),first,group,strict=True):
        y = x & mask
        if orders[j] == maximum[t]:
            y |= 1 << int(t)
        if maximum[t] == 12 and orders[j] == -1:
            y |= 1 << N
        rows.append(y)
    del m
    if not full_rank(rows,N+1):
        raise ArithmeticError("Natural bank minor test inconclusive")
    print(seed,"049 unchanged, certified augmented real rank",N+1,flush=True)


def simulate(profile, design, draws):
    m = geometry(5201900,profile,design)
    r = len(m.meter)
    rng = np.random.default_rng(5201910)
    print(profile,design,"mean packet, max packet, max chip × 256, peak per-antenna mean at 250, added receive energy %")
    print(m.pattern_energy.mean(), m.pattern_energy.max(), M*np.max(m.amplitudes)**2,
          250*m.mean.max(), 100*249*(m.mean@m.mean))
    print("K, dB, count SD predicted and observed, relative variance SD predicted and observed %, bias %, floor rate %, "
          "max |sample| 50/99th")
    cases = [(0,2.1), (1,2.1), (50,0.), (250,2.1), (300,3.), (320,3.5), (250,10.), (250,20.)]
    for k,db in cases:
        ratio, sd, _ = risk(m,k,db)
        v = 1/(200*10**(db/10))
        results = []
        for _ in range(draws):
            p = rng.integers(m.p,size=k)
            z = rng.standard_normal(N)*np.sqrt(v)
            if k:
                bits = rng.integers(2,size=(k,m.b),dtype=np.uint8)
                signs = 1.-2*m.code.encode(bits)
                z += np.bincount(m.positions[p].ravel(),(signs*m.amplitudes[p]).ravel(),minlength=N)
            power = z[r:]@z[r:]
            estimate = (power-m.meter@z[:r])/(N-r)
            results.append([m.count@z[:r]-k, estimate/v-1, estimate < np.sqrt(2/N)*power/N, abs(z).max()])
        data = np.array(results)
        print(k,db,*np.round([sd,data[:,0].std(),100*ratio,100*data[:,1].std(),100*data[:,1].mean(),
                              100*data[:,2].mean(),*np.quantile(data[:,3],[.50,.99])],4),flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--rank", type=int, nargs="+")
    parser.add_argument("--draws",type=int)
    parser.add_argument("--headroom",action="store_true")
    args = parser.parse_args()
    if args.rank:
        for seed in args.rank:
            certify(seed,"slope")
            certify(seed,"new")
            natural(seed)
    elif args.headroom:
        receiver_peak()
    elif args.draws:
        for name, design in [("new","meter"),("slope","balanced")]:
            simulate(name,design,args.draws)
    else:
        exhaustive()
        periodic()
        compare()
