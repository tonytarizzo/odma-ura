"""Local posterior comparisons on whole physical waveforms. No search allowance enters the score."""
from collections import Counter
from math import lgamma, log

import numpy as np

from blind import radio


def score(energy, n, counts, bits=100):
    """Constants common to all complete hypotheses are omitted. Uniform prior on count."""
    if energy<=0.:
        raise ValueError("The scale likelihood has no finite maximum at zero residual")
    size = sum(counts.values())
    return (lgamma(size+1)-sum(lgamma(v+1) for v in counts.values())-size*bits*log(2.)
            -.5*n*log(energy))


def addition_bound(length, margin=0., duplicate=False, n=radio.N, bits=100):
    """Uniform upper bound at the true multiset, including adaptive choice of the added word."""
    from scipy.special import betainc
    if length==radio.MAX_K or (duplicate and length==0):
        return 0.
    prior = log(length+1)-bits*log(2.)-duplicate*log(2.)
    fraction = np.exp(2*(prior-margin)/n)
    if fraction>=1.:
        return 1.
    cap = .5*betainc((n-1)/2,.5,fraction)
    return min(1.,(length if duplicate else 2**bits)*cap)


def pair_bound(margin=5., prefix=15):
    """Two additions in one prefix, from the true multiset. Include two copies of the same word."""
    from scipy.special import betainc
    size = radio.MAX_K
    a = log(size*(size-1))-200*log(2.)
    q = np.exp(2*(a-margin)/radio.N)
    pairs = (2**100)*(2**(100-prefix)+1)//2
    return min(1.,.5*pairs*betainc((radio.N-1)/2,.5,q))


def projection_rank(g,selected):
    """Rank over F2 on a subset of the coded coordinates."""
    keep = int.from_bytes(np.packbits(selected,bitorder="little"),"little")
    pivots = {}
    for row in g.astype("<u8",copy=False):
        x = int.from_bytes(row.tobytes(),"little") & keep
        while x:
            i = x.bit_length()
            if i not in pivots:
                pivots[i] = x
                break
            x ^= pivots[i]
    return len(pivots)


def pair(code,g,y,a,v):
    """Recover a difference word, then one representative modulo exchange. Pilot already removed."""
    from basis import search
    llr = 2*a*y/v
    folded = np.logaddexp(llr,-llr)-np.log(2.)-2*a*a/v
    delta,_ = search(g,np.r_[0.,folded],100000)
    diff = code.encode(delta)
    if projection_rank(g,diff==0)!=len(g)-int(delta.any()):
        return None
    first,_ = search(g,np.r_[0.,2*llr]*(1.-diff),100000)
    return first,first^delta


def identifies(code,g,proposal,y,a,radius):
    """Any compatible noiseless zero, single or double on this prefix must be the proposed pair."""
    u,w = code.encode(np.stack(proposal))[:,1:]
    different = u!=w
    double = 2*a*(1.-2.*u)
    inside = abs(y-np.where(different,0.,double))<=radius
    blank = abs(y)>radius
    single = abs(abs(y)-a)>radius
    if not np.any(inside&blank) or not np.any(inside&single):
        return False
    forced = inside & np.where(different,abs(abs(y)-2*a)>radius,blank)
    orientation = inside & ~different & (abs(y+double)>radius)
    if min(forced.sum(),orientation.sum()+int(different.any()))<len(g):
        return False
    return (projection_rank(g,np.r_[False,forced])==len(g)
            and projection_rank(g,np.r_[False,orientation])==len(g)-int(different.any()))


def collisions(frame, initial, guard=False):
    """Post-pass on a fixed prefix book. The receiver never sees which placements were shared."""
    from scipy.stats import beta
    from scipy.special import stdtrit
    import basis
    from blind import certificate
    from residual import subtract
    m = frame.model
    if hasattr(m,"mass") or m.B!=100 or m.p!=1<<(100-m.b):
        raise ValueError("Expected a fixed-length B100 prefix")
    counts = initial.copy()
    if counts.total()+2>radio.MAX_K:
        return counts,0
    r = subtract(frame,counts)
    d = m.n-len(m.count)
    data = r[len(m.count):]
    # A fixed 255-coordinate share of pure Gaussian energy has this beta law.
    limit = beta.isf(.001/m.p,255/2,(d-255)/2)*(data@data)
    norm = (r*r)[m.positions[:,1:]].sum(1)
    queue = np.flatnonzero(norm>limit)
    g = basis.generator(m.code)
    calls = 0
    for p in queue[np.argsort(-norm[queue],kind="stable")[:8]]:
        if counts.total()+2>radio.MAX_K:
            break
        calls += 1
        at = m.positions[p]
        v = (data@data)/d
        a = m.amplitudes[p,1]
        y = r[at[1:]]
        proposal = pair(m.code,g,y,a,v)
        if proposal is None:
            continue
        if guard:
            # Under a fixed isolated prefix the omitted data norm is independent of the 255 tested coordinates.
            radius = stdtrit(d-255,1-.01/510)*np.sqrt(max(0.,data@data-y@y)/(d-255))
            if not identifies(m.code,g,proposal,y,a,radius):
                continue
        w,t = (m.word(p,u) for u in proposal)
        single,_ = basis.search(g,np.r_[0.,2*a*y/v],100000)
        prev = score(r@r,m.n,counts)

        def offer(words):
            z = r.copy()
            for word in words:
                z[at] -= m.symbols(word)[1]
            new = counts+Counter(words)
            return score(z@z,m.n,new),new,z

        proposed,new,z = offer((w,t))
        if proposed-prev>=5. and proposed>max(offer([u])[0] for u in {w,t,m.word(p,single)}):
            counts = new
            r[:] = z
    if counts!=initial and not certificate(m,frame.y,counts):
        return initial,calls
    return counts,calls


def review(frame, initial, *, pool=(), mode="full"):
    """Best single-copy coordinate step, restricted to a finite bank. Optional residual descent."""
    if mode not in ("full","descent","prune"):
        raise ValueError(mode)
    m,y = frame.model,frame.y.copy()
    words = sorted(set(initial).union(pool))
    if not words:
        return Counter(),[]
    p,x = map(np.stack,zip(*(m.symbols(w) for w in words)))
    at = m.positions[p]
    energy = np.einsum("ij,ij->i",x,x)
    c = np.array([initial.get(w,0) for w in words],int)
    for i in np.flatnonzero(c):
        y[at[i]] -= c[i]*x[i]
    steps = []
    logm = m.B*log(2.)
    while True:
        length = c.sum()
        r = y@y
        if r<=0.:
            raise ArithmeticError("Degenerate residual")
        corr = 2*np.einsum("ij,ij->i",y[at],x)
        dr = np.stack((energy+corr,energy-corr))
        valid = np.stack((c>0,np.full_like(c,length<radio.MAX_K,dtype=bool)))
        if mode=="descent":
            valid &= dr<0.
        if mode=="prune":
            valid[1] = False
        if np.any(dr[valid]<=-r):
            raise ArithmeticError("Degenerate proposed residual")
        prior = np.stack((logm+np.log(np.maximum(1,c)/max(1,length)),np.log((length+1)/(c+1))-logm))
        gain = prior-len(y)/2*np.log1p(np.where(valid,dr/r,0.))
        gain[~valid] = -np.inf
        side,i = np.unravel_index(gain.argmax(),gain.shape)
        if gain[side,i] <= 1.e-9:
            break
        delta = int(2*side-1)
        y[at[i]] -= delta*x[i]
        c[i] += delta
        steps.append((words[i],delta,float(gain[side,i])))
    return Counter({w:int(v) for w,v in zip(words,c) if v}),steps


def replay(panel):
    from itertools import groupby
    from time import perf_counter
    from blind import Frame, OUT, geometry
    from experiment import verify
    import json

    with (OUT/f"{panel}-locked.jsonl").open() as f:
        rows = [r for r in map(json.loads,f) if r["arm"]=="slope.balanced.safe.blind"]
    totals = Counter()
    for s,group in groupby(sorted(rows,key=lambda r:r["bank_seed"]),key=lambda r:r["bank_seed"]):
        m = geometry(s,"slope","balanced")
        for row in group:
            verify(row)
            k,db = row["k"],row["db"]
            obs,labels = radio.transmit(m,0,row["seed"],k,db/100)
            frame = Frame(m,obs.y)
            original = Counter(dict(row["action"]))
            severe = k>0 and row["final"]["miss"]*2>=k
            for method in ("full","descent"):
                before = perf_counter()
                counts,steps = review(frame,original,mode=method)
                elapsed = perf_counter()-before
                final = radio.score(labels,counts)
                key = (method,k if panel=="range" else db,severe)
                a = np.array([1,original!=counts,sum(v>0 for _,v,_ in steps),len(steps),elapsed,
                              row["final"]["miss"],final["miss"],row["final"]["false"],final["false"]])
                totals[key] += a
    if not totals:
        raise ValueError("Expected saved actions")
    print("mode node severe, n changed adds moves seconds miss before after false before after")
    for key in sorted(totals):
        print(*key,*np.round(totals[key],3))


if __name__=="__main__":
    import sys
    for tag in sys.argv[1:]:
        replay(tag)
