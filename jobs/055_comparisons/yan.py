"""Yan et al. Fig. 6 at 300 users. Independent reconstruction and explicit first-pass ambiguity control."""
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from common import Frame, draws, pack, patterns, score, suffix
import gf64

N, L = 30000, 252


@dataclass(frozen=True)
class Bank:
    sites: np.ndarray
    signs: np.ndarray


def bank(seed):
    rng = np.random.default_rng([5503,seed])
    return Bank(patterns(rng,8192,N,L),1-2*rng.integers(2,size=(8,L),dtype=np.int8))


def transmit(b,seed,k,db,real=False):
    words,h,z = draws(seed,k,100,N,1,real)
    p = [x>>87 for x in words]
    signs = b.signs[[(x>>84)&7 for x in words]]
    chips = signs*(1.-2.*gf64.encode(suffix(words,84)))
    n0 = L/(100*10**(db/10))
    y = z[:,0]*np.sqrt(n0/2)
    np.add.at(y,b.sites[p],chips*h)
    return Frame(b,y,n0,k,real),words


def estimate(z,v,prior=0.,g=1/np.pi,steps=6):
    """Equation 27 with the signed inner product of Appendix B. z already includes the tested signs."""
    weighted = z/v
    normal = np.broadcast_to(1/v,z.shape).sum(1)
    g = np.broadcast_to(g,(len(z),)).astype(complex)
    for _ in range(steps):
        signs = np.tanh(2*(weighted*g[:,None].conj()).real+prior)
        g = ((weighted*signs).sum(1)-g)/normal
    return g


def activity(y, v, sites, real):
    # Eq. 16 for an untracked pattern. Its additive log T(1) shifts all thresholds equally.
    if real:
        # Unit gain, real Gaussian noise and a random BPSK sign.
        point = np.logaddexp(y/v,-y/v)-np.log(2)-.5/v
    else:
        point = np.log(v/(1+v))+abs(y)**2/(v*(1+v))
    return point[sites].sum(1)


def channel_scores(z,v,g):
    return 4*(g[:,None].conj()*z).real/v


def active_rows(scores, k, thresholds):
    centre = np.median(scores)
    spread = 1.4826*np.median(abs(scores-centre))
    degree = np.searchsorted(centre+spread*np.asarray(thresholds),scores)
    labels = np.repeat(np.arange(len(scores)), degree)
    rank = np.arange(len(labels))-np.repeat(np.cumsum(degree)-degree,degree)
    keep = np.lexsort((-scores[labels],rank))[:k]
    return labels[keep],rank[keep]


def paper(frame, passes=12):
    """Algorithm 1 control, with empirical Eq. 17 thresholds and the signed Appendix B update."""
    b,y,k = frame.bank,frame.y,frame.known_k
    if frame.real:
        raise ValueError("The original model has unknown complex channels")
    history, previous = [], {}
    residual, var = y.copy(), np.full(N,frame.n0+k*L/N)
    for step in range(passes):
        scores = activity(residual,var,b.sites,False)
        # Eq. 16 tests a single user even when last round's degree exceeded one.
        for (d,rank),(g,j,w,state) in previous.items():
            if rank:
                continue
            loc = b.sites[d]
            x = g*b.signs[j]
            z = residual[loc]+x*w
            v = var[loc]-abs(x)**2*(1-w**2)
            ev = 2*(z*x.conj()).real/v
            scores[d] = (np.logaddexp(ev+np.log(np.maximum(1+w,1e-300)), -ev+np.log(np.maximum(1-w,1e-300)))-np.log(2.) - abs(x)**2/v).sum()
        ids, ranks = active_rows(scores,k,[3.,12.,25.])
        if not len(ids):
            return Counter(),dict(history=history,verified=[])
        z,v = residual[b.sites[ids]],var[b.sites[ids]]
        prior = np.zeros_like(v)
        init = np.full(len(ids),1/np.pi,dtype=complex)
        state = np.ones((len(ids),84,64))
        old = np.full(len(ids),-1)
        for i,key in enumerate(zip(ids,ranks)):
            if key in previous:
                g,j,w,state[i] = previous[key]
                old[i] = j
                z[i] += g*b.signs[j]*w
                v[i] -= abs(g)**2*(1-w**2)
                prior[i] = np.arctanh(np.clip(w,-1+1e-12,1-1e-12))
                init[i] = g
        if (v<=0).any():
            raise ArithmeticError("Nonpositive cavity variance")
        candidates = np.array([estimate(z*sign,v,prior,init) for sign in b.signs]).T
        # All masks tie with unbiased signs. Use the first, then the next for an additional same-mask user.
        choice = np.argmax(abs(candidates),axis=1)
        choice[old<0] = ranks[old<0]
        state[old!=choice] = 1.
        gain = candidates[np.arange(len(ids)),choice]
        llr = channel_scores(z*b.signs[choice],v,gain)
        mean,bits,ok = gf64.decode(llr,1,state)
        if step<3:
            other = np.ones_like(state)
            mu,reverse,valid = gf64.decode(-llr,1,other)
            flip = (~ok)&(valid|(np.abs(mu).sum(1)>np.abs(mean).sum(1)))
            gain[flip] *= -1
            mean[flip],bits[flip],ok[flip],state[flip] = mu[flip],reverse[flip],valid[flip],other[flip]
        previous = dict(zip(zip(ids,ranks),zip(gain,choice,mean,state)))
        residual, var = y.copy(),np.full(N,frame.n0)
        np.subtract.at(residual,b.sites[ids],gain[:,None]*b.signs[choice]*mean)
        np.add.at(var,b.sites[ids],abs(gain[:,None])**2*(1-mean**2))
        history.append([len(ids),int(ok.sum())])
        if ok.sum()==k:
            break
    words = [(int(d)<<87)|(int(j)<<84)|pack(row[:84]) for d,j,row in zip(ids,choice,bits)]
    return Counter(set(words)),dict(verified=sorted(set(x for x,v in zip(words,ok) if v)),history=history)


def run(scenario, *, scan=True, passes=12, threshold=3.5, bp=10):
    """Explicit adaptation for tied masks. Verify parity, refit channels and repeat on the residual."""
    from scipy.sparse import csr_matrix
    b,y,k,real = scenario.bank,scenario.y,scenario.known_k,scenario.real
    if k is None or y.shape!=(N,):
        raise ValueError("Expected known activity and a scalar observation")
    if not scan:
        return paper(scenario,passes)
    noise = scenario.n0/(2 if real else 1)
    res,valid,history,fallback = y.copy(),{},[],{}
    for step in range(passes):
        if len(valid)>=k:
            break
        variance = max(noise,float(np.mean(abs(res)**2))) if step else noise+k*L/N
        scores = activity(res,variance,b.sites,real)
        active,_ = active_rows(scores,k-len(valid),[threshold])
        loc = b.sites[active]
        if not len(active):
            break
        z = res[loc]
        v = np.full_like(z.real,variance)
        gain = np.ones(len(active)) if real else estimate(z,v)
        llr = 2*z/v if real else channel_scores(z,v,gain)
        # With unbiased signs, all eight polarity masks maximize the first-pass channel magnitude.
        signs = b.signs if real else np.vstack((b.signs,-b.signs))
        raw = (llr[:,None,:]*signs).reshape(-1,L)
        mean,bits,ok = gf64.decode(raw,bp)
        confidence = (np.abs(mean).sum(1)+ok*(L+1)).reshape(len(active),len(signs))
        select = confidence.argmax(1)
        ix = np.arange(len(active))*len(signs)+select
        picked = select%8
        fallback = {}
        added = 0
        for i,d in enumerate(active):
            msg = (int(d)<<87)|(int(picked[i])<<84)|pack(bits[ix[i],:84])
            if ok[ix[i]] and msg not in valid:
                valid[msg] = (int(d),b.signs[picked[i]]*mean[ix[i]])
                added += 1
            elif not ok[ix[i]]:
                fallback[msg] = float(confidence[i,select[i]])
        history.append([len(active),added])
        if not added:
            break
        idx,chip = zip(*valid.values())
        x = csr_matrix((np.array(chip).ravel(),b.sites[list(idx)].ravel(),np.arange(len(idx)+1)*L),shape=(len(idx),N))
        h = np.ones(len(idx)) if real else np.linalg.solve((x@x.T).toarray()+noise*np.eye(len(idx)),x@y)
        res = y-x.T@h
    output = list(valid)+sorted(fallback,key=fallback.get,reverse=True)[:k-len(valid)]
    return Counter(output),dict(verified=list(valid),history=history)


def measure(b, seed, k, db, real, control):
    frame,words = transmit(b,seed,k,db,real)
    gf64.build()
    t = perf_counter()
    output,meta = run(frame,scan=not control)
    return words, output, perf_counter()-t, dict(**meta,checked=score(words,meta["verified"]))


def native_case(b,seed,k,db,m,control):
    return measure(b,seed,k,db,False,control)


def real_case(b,seed,k,db,m,control):
    return measure(b,seed,k,db,True,control)
