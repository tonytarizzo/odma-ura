"""Pilot-free equal-energy Rayleigh opening. The variance here is complex N0, not quadrature N0/2."""
from argparse import ArgumentParser
from itertools import groupby, product

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp
from scipy.stats import poisson


def coefficients(n, length, m, overlap):
    correction = 1/(m*n+1)
    linear = n/length - n*overlap - n*(1-overlap)*correction
    quadratic = (n*overlap-1)*(1-correction)
    return linear, quadratic


def second(r, length, antennas, overlap):
    """Invert the fixed-bank moment equation. Raw estimates can be negative."""
    n, m = len(r), antennas
    first = r.mean()
    observed = n*n*(np.mean(r*r)/(1+1/m) - first**2/(1+1/(m*n)))
    a, b = coefficients(n,length,m,overlap)
    k = 2*observed/(a + np.sqrt(a*a + 4*b*observed))
    return k, first-k/n


def mixture(r, length, antennas):
    """Poisson-Gamma marginal fit using site-mean power r. Returns K and complex N0."""
    n, m = len(r), antennas
    if not np.isfinite(r).all() or np.any(r<=0):
        raise ValueError("Need positive finite site powers")
    mean = r.mean()*length
    freq, edges = np.histogram(np.log(r*length), bins=256)
    centers = np.exp((edges[:-1]+edges[1:])/2)
    q = np.arange(poisson.isf(1.e-15,mean)+1)
    factorial = gammaln(q+1)

    def loss(load):
        scales = mean-load+q
        log_weights = q*np.log(load)-load-factorial-m*np.log(scales)
        return -freq@logsumexp(log_weights-m*centers[:,None]/scales, axis=1)

    fit = minimize_scalar(loss, bounds=(0,mean), method="bounded", options=dict(xatol=1.e-7))
    if not fit.success:
        raise ArithmeticError(fit.message)
    return fit.x*n/length, (mean-fit.x)/length


def check():
    # All ordered two-word choices include repeats, dependent signs and unequal site coverage.
    masks = [[0,1,2,3], [1,2,3,4], [0,1,2,4]]
    words = []
    for mask, a, b in product(masks, [-1,1], [-1,1]):
        x = np.zeros(5)
        x[mask] = np.array([1,a,b,a*b])/2
        words.append(x)
    marginal = np.asarray(words).T@np.asarray(words)/len(words)
    for m, v in product([1,2,8], [.01,.5]):
        a, b = coefficients(5,4,m,np.sum(marginal**2))
        values = []
        for x, y in product(words,repeat=2):
            cov = np.outer(x,x)+np.outer(y,y)+v*np.eye(5)
            mean_square = (np.trace(cov)**2 + np.sum(cov**2)/m)/(1+1/(5*m))
            values.append(5*np.sum(np.diag(cov)**2)-mean_square)
        np.testing.assert_allclose(np.mean(values), 2*a+4*b, atol=1.e-12, rtol=0.)


def study(frames):
    from fading import GEN, L, N, geometry, transmit
    assert not GEN[:,0].any() and len(np.unique(GEN.T,axis=0))==L
    full, quiet = (geometry(5419700,"equal",quiet=q,spread="plain") for q in (0,1024))
    overlap = np.sum((np.bincount(full.sites.ravel(),minlength=N)/full.sites.size)**2)
    grid = [(250,m,db) for m,db in [(1,14),(2,7),(4,2),(8,-3),(1,3),(2,3),(4,3),(8,3)]]
    anchors = [(k,m,db,"rayleigh") for k,m,db in [*grid,(300,1,10),(320,4,3),(0,1,3)]]
    # The final row intentionally fits the wrong channel family.
    for k,m,db,law in [*anchors,(250,1,3,"phase")]:
        for seed in range(5419701,5419701+frames):
            f,labels,h,v = transmit(full,seed,k,db,m,law)
            g,other,h2,v2 = transmit(quiet,seed,k,db,m,law)
            assert labels==other and np.array_equal(h,h2) and v==v2
            r = np.sum(f.y**2,axis=1)/m
            noise = 2*np.mean(g.y[-quiet.quiet:]**2)
            count = np.sum(g.y[:-quiet.quiet]**2)/m-(N-quiet.quiet)*noise
            for name, (raw, var) in [("moment",second(r,L,m,overlap)), ("mixture",mixture(r,L,m)), ("quiet",(count,noise))]:
                yield seed,k,m,db,law,name,raw,var/(2*v),np.sum(h*h)/m


def summarize(rows, frames):
    idx = np.random.default_rng(5419700).integers(frames,size=(10000,frames))
    print("K M dB law | MAE (K, % noise) moment, mixture, quiet | paired 95% limits for mixture minus quiet")
    for point, block in groupby(rows,key=lambda row:row[1:5]):
        errors = np.array([(abs(k-raw),100*abs(ratio-1)) for _,k,_,_,_,_,raw,ratio,_ in block]).reshape(frames,3,2)
        bounds = np.percentile((errors[:,1]-errors[:,2])[idx].mean(1),[2.5,97.5],axis=0)
        print(*point, errors.mean(0).ravel().round(2), bounds.T.ravel().round(2))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    check()
    if args.summary:
        summarize(study(args.frames),args.frames)
    else:
        print("seed,K,M,dB,law,estimator,Khat,N0hat_over_N0,received")
        for row in study(args.frames):
            print(*row,sep=",")
