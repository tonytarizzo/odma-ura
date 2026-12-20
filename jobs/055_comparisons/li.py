"""Independent implementation of Li et al., arXiv 2608.28085. Eqs. 6–14 and Algorithms 1–2."""
from collections import Counter
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix

from common import Frame, draws, pack, patterns, suffix
from baselines.polar import PolarCode, append_crc, polar_transform

SIZE, L = 65536, 256
CODE = PolarCode(68, L, 16, 64)


@dataclass(frozen=True)
class Bank:
    a: np.ndarray
    sites: np.ndarray
    mask: csr_matrix
    seed: int
    code: PolarCode = CODE


def bank(seed, pilot=200, *, bits=100, n=3200, real=False):
    rng = np.random.default_rng([5501, seed])
    if real:
        a = rng.standard_normal((SIZE,pilot), dtype=np.float32)
    else:
        a = rng.standard_normal((SIZE,pilot,2), dtype=np.float32).view(np.complex64).reshape(SIZE,pilot)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    sites = patterns(rng, SIZE, n-pilot, L)
    mask = csr_matrix((np.ones(sites.size,np.float32), sites.ravel(), np.arange(SIZE+1)*L), shape=(SIZE,n-pilot))
    return Bank(a, sites, mask, seed, CODE if bits==100 else PolarCode(bits-32,L,16,64))


def permute(b, ids):
    return np.array([np.random.default_rng([5502,b.seed,int(i)]).permutation(L) for i in ids], int).reshape(-1,L)


def transmit(b, seed, k, db, m):
    payload = b.code.payload_bits
    real = np.isrealobj(b.a)
    if real and m!=1:
        raise ValueError("Expected a single real antenna")
    words,h,z = draws(seed,k,payload+32,b.a.shape[1]+b.mask.shape[1],m,real)
    p = np.array([w>>(payload+16) for w in words], int)
    o = np.array([(w>>payload)&65535 for w in words], int)
    chips = 1. - 2.*b.code.encode(suffix(words,payload))
    chips = np.take_along_axis(chips, permute(b,p), axis=1)
    pilot = b.a.shape[1]
    n0 = (pilot+L)/((payload+32)*10**(db/10))
    y = z*np.sqrt(n0/2)
    y[:pilot] += np.sqrt(pilot)*b.a[p].T@h
    np.add.at(y[pilot:], b.sites[o], chips[:,:,None]*h[:,None,:])
    return Frame(b,y,n0,real=real), words


def amp(frame, iterations=30, scalar=False, step=1.):
    """Unit-norm columns for AMP. Scale received pilots too, preserving 200 units of transmit energy."""
    a = frame.bank.a
    size, n = a.shape
    y = (frame.y[:n]/np.sqrt(n)).astype(np.complex64)
    m = y.shape[1]
    rate = np.clip((np.sum(abs(y)**2)/m - frame.n0)/size, 1/size, .5)
    logodds = np.log(rate/(1-rate))
    x = np.zeros((size,m), np.complex64)
    r = y.copy()
    for _ in range(iterations):
        v = float(np.mean(abs(r)**2))
        if not np.isfinite(v) or v <= 0:
            raise FloatingPointError("Invalid AMP residual variance")
        u = (a@r.conj()).conj() + x
        power = np.einsum('ij,ij->i',u.conj(),u).real
        active = expit(logodds - m*np.log1p(1/v) + power/(v*(1+v))).astype(np.float32)
        gain = active/(1+v)
        previous,x = x,u*gain[:,None]
        derivative = (gain*(1-active)/(v*(1+v)))[:,None]*u
        jac = u.conj().T@derivative
        jac.flat[::m+1] += gain.sum()
        correction = r*(jac.trace().real/(n*m)) if scalar else r@(jac/n)
        r = step*(y-a.T@x+correction) + (1-step)*r
        x = step*x + (1-step)*previous
    ids = np.flatnonzero(active > .5)
    return ids, x[ids].astype(complex)


def unit_amp(frame, iterations=30, step=.7):
    """Real no-fading transfer. Bernoulli pilot presence with a known unit gain."""
    a = frame.bank.a
    size,n = a.shape
    y = frame.y[:n,0]/np.sqrt(n)
    rate = np.clip((y@y-frame.n0/2)/size,1/size,.5)
    odds = np.log(rate/(1-rate))
    r,x = y.copy(),np.zeros(size)
    for _ in range(iterations):
        v = r@r/n
        if not 0<v<np.inf:
            raise FloatingPointError("Invalid real AMP residual variance")
        active = expit(odds+(a@r+x-.5)/v)
        correction = r*(active@(1-active))/(n*v)
        r = step*(y-a.T@active+correction)+(1-step)*r
        x = step*active+(1-step)*x
    ids = np.flatnonzero(active>.5)
    return ids,np.ones((len(ids),1))


def coarse(frame, h, mode):
    b = frame.bank
    y = frame.y[b.a.shape[1]:]
    if frame.real:
        # Every detection has the same positive filter coefficient. Rank the common vector once.
        if mode!="magnitude":
            raise ValueError("The real transfer uses magnitude screening")
        score = b.mask @ abs(y[:,0])
        top = np.argpartition(-score,9)[:10]
        return np.tile(top[np.argsort(-score[top])],(len(h),1))
    w = h.conj()@np.linalg.inv(h.T@h.conj() + frame.n0*np.eye(h.shape[1]))
    x = (w@y.T).real
    if mode == "magnitude":
        x = abs(x)
    elif mode != "signed":
        raise ValueError(mode)
    scores = b.mask @ np.ascontiguousarray(x.T, dtype=np.float32)
    top = np.argpartition(-scores.T,9,axis=1)[:,:10]
    return np.take_along_axis(top,np.argsort(-np.take_along_axis(scores.T,top,axis=1),axis=1),axis=1)


def field(y, h, sites, means, n0):
    a = means[:,:,None]*h[:,None,:]
    u = (1-means**2)[:,:,None]*abs(h[:,None,:])**2
    r, v = y.copy(), np.full(y.shape,n0,dtype=float)
    np.subtract.at(r,sites,a)
    np.add.at(v,sites,u)
    return r, v, a, u


def messages(state, sites, h, overlap, approx):
    """Condition on the other users' top masks. Exclude our own top mask even on partial overlaps."""
    r, v, a, u = state
    who = np.arange(len(sites))[:,None]
    common = overlap >= 0
    z = r[sites] + a[who,overlap]*common[:,:,None]
    var = v[sites] - u[who,overlap]*common[:,:,None]
    if (var<=0).any():
        raise FloatingPointError("Invalid cavity variance")
    proj = z*h[:,None,:].conj()
    evidence = (proj.real/var).sum(2)
    llr = 2*evidence
    power = (abs(h[:,None,:])**2/var).sum(2)
    if approx == "printed":
        score = (abs(proj)/var).sum(2) - .5*power
    elif approx == "real":
        score = np.logaddexp(evidence,-evidence)-np.log(2)-.5*power
    elif approx == "shared":
        # A single unknown sign is observed at all antennas, Eq. 19 with the sign marginalized once.
        llr *= 2
        score = np.logaddexp(2*evidence,-2*evidence)-np.log(2)-power
    else:
        raise ValueError(approx)
    return llr, score.sum(1)


def iterate(frame, ids, h, options, stage, approx, ca=None):
    import soft
    b = frame.bank
    y = frame.y[b.a.shape[1]:]
    sites = b.sites[options].transpose(1,0,2)
    code = b.code
    width = code.payload_bits
    idx = np.arange(len(ids))[:,None]
    mapping = np.full((len(ids),len(y)),-1,int)
    mapping[idx,sites[0]] = np.arange(L)
    order = permute(b,ids)
    inverse = np.argsort(order, axis=1)
    means = np.zeros((len(ids),L))
    for it in range(5):
        state = field(y,h,sites[0],means,frame.n0/2 if frame.real else frame.n0)
        llr, score = messages(state,sites[0],h,mapping[idx,sites[0]],approx)
        if stage == "mp":
            means = np.tanh(llr/2)
        else:
            if ca is not None:
                ca.clear()
            coded = soft.posterior(code,llr[idx,inverse],ca=ca)
            means = coded[idx,order]
            if stage == "data":
                u = polar_transform(coded<=0)
                info = u[:,code.information]
                valid = (info==append_crc(info[:,:width],16)).all(1) & ~(u[:,code.frozen].any(1))
                if valid.all():
                    break
    if stage == "data":
        return info[:,:width], valid, it+1
    # The tested user's messages cancel out of its cavity. Only first choices contribute to other users.
    # The five iterations above supply those shared messages for every alternative.
    scores = [score]
    for candidate in sites[1:]:
        _, score = messages(state,candidate,h,mapping[idx,candidate],approx)
        scores.append(score)
    return np.take_along_axis(options,np.argsort(-np.array(scores).T,axis=1),axis=1)


def run(scenario, *, mode="magnitude", approx="shared", verified=False, scalar=False, step=1.):
    width = scenario.bank.code.payload_bits
    if scenario.real:
        ids,h = unit_amp(scenario)
        approx = "real"
    else:
        ids,h = amp(scenario,scalar=scalar,step=step)
    if not len(ids):
        return Counter(), dict(ids=[], coarse=[], mp=[], joint=[], verified=[], ca=[], cycles=0)
    candidates = coarse(scenario,h,mode)
    mp = iterate(scenario,ids,h,candidates,"mp",approx)
    joint = iterate(scenario,ids,h,mp[:,:5],"joint",approx)
    ca = []
    bits, valid, cycles = iterate(scenario,ids,h,joint[:,:1],"data",approx,ca)
    list_words = [(int(p)<<(width+16))|(int(j)<<width)|pack(row) for p,j,row in zip(ids,joint[:,0],ca) if row is not None]
    words = [(int(p)<<(width+16))|(int(j)<<width)|pack(row) for p,j,row in zip(ids,joint[:,0],bits)]
    return Counter(w for w,ok in zip(words,valid) if ok or not verified), dict(
        ids=ids.tolist(),coarse=candidates.tolist(),mp=mp[:,0].tolist(),joint=joint[:,0].tolist(),
        verified=[w for w,ok in zip(words,valid) if ok],ca=list_words,cycles=cycles)
