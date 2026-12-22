"""Controlled real GMAC transfer. Use a separate interpreter from the fading jobs."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"052_blind_noise"))
import groups
from blind import Frame, N
from light import certificate
from baselines.polar import _RELIABILITY
from framework.polar_tractable import bits

scl = groups.scl


@dataclass
class Book:
    code: object
    positions: np.ndarray
    power: np.ndarray
    slots: np.ndarray
    B = 100
    n = N

    def symbols(self, w):
        b = self.code.payload_bits
        p = w >> b
        return p, np.sqrt(self.power[p]/self.code.n)*(1.-2.*self.code.encode(bits(w, b)))


def setup(directory):
    groups.OUT = Path(directory)
    scl.BINARY = groups.OUT/"min.so"
    groups.build()
    scl._kernel.cache_clear()


def geometry(seed, j=13, h=512, spread=0., compact=False):
    m = groups.ODMAPolarBaseline(100,N,seed,prefix_bits=j,code_length=h)
    c = m.polar
    c.information = _RELIABILITY[_RELIABILITY<h][-c.k:]
    if np.any(c.encode(np.eye(c.payload_bits,dtype=np.uint8))[:,0]):
        raise ValueError("Meter requires the constant sign")
    p = m.num_patterns
    sizes = np.diff(np.rint(np.array([0.,10924,16385,21846,32768])*p/32768).astype(int))
    levels = np.array([.695,0.,.955,1.44])
    levels[1] = (p-sizes@levels)/sizes[1]
    levels = 1.+spread*(levels-1.)
    copies = np.array([3,1,2,3])
    if compact:
        if spread:
            raise ValueError("One meter slot requires equal powers")
        sizes,levels,copies = np.array([p]), np.ones(1), np.ones(1,dtype=int)
    power = np.repeat(levels,sizes)
    positions = m.positions
    slots = np.repeat(np.sqrt(levels/h),copies)
    group = np.repeat(np.arange(len(sizes)),sizes)
    positions[:,0] = (np.cumsum(copies)-copies)[group]+np.arange(p)%copies[group]
    rng = np.random.default_rng([52100,seed])
    for rowid in np.flatnonzero(positions[:,1]<len(slots)):
        row = positions[rowid,1:]
        for t in np.flatnonzero(row<len(slots)):
            while (site:=rng.integers(len(slots),N)) in row:
                pass
            row[t] = site
    return Book(c,positions,power,slots)


def transmit(book,seed,k,db):
    data = np.random.default_rng([46101,seed]).integers(2,size=(k,100),dtype=np.uint8)
    labels = [groups.word(x) for x in data]
    v = 1/(200*10**(db/10))
    y = np.random.default_rng([46102,seed]).standard_normal(N)*np.sqrt(v)
    if k:
        c = book.code
        ids = np.array([w>>c.payload_bits for w in labels])
        signal = (1.-2.*c.encode(data[:,-c.payload_bits:]))*np.sqrt(book.power[ids,None]/c.n)
        np.add.at(y,book.positions[ids],signal)
    return Frame(book,y), labels, v


def meter(frame):
    m,y = frame.model,frame.y
    r = len(m.slots)
    total = (m.code.n-1)*(y[:r]@m.slots)
    v = (y[r:]@y[r:]-total)/(N-r)
    return float(y[:r]@(1/m.slots)), max(v,np.sqrt(2/N)*(y[r:]@y[r:])/(N-r))


def soft_load(y,pos,amp,variance,left):
    # Log likelihood ratio for an independent BPSK chip against a Gaussian background.
    if not np.all(amp==amp[0]):
        raise ValueError("Equal packet power required")
    z = variance+max(0,left-1)/N
    x = np.abs(y)*(amp[0]/z)
    score = (x+np.log1p(np.exp(-2*x)))[pos].sum(1)
    # The constant cancels when fitting the common log prior to the measured mass.
    lo,hi = score.min()-40., score.max()+40.
    for _ in range(30):
        mid = (lo+hi)/2
        if expit(score-mid).sum()>left:
            lo = mid
        else:
            hi = mid
    return score, expit(score-hi) if left else np.zeros(len(score))


def run(scenario, *, slack=6, rounds=50, soft=False):
    """Rank placements using one cold observation. The paper comparison runs separately."""
    m,y = scenario.model,scenario.y.copy()
    c = m.code
    raw,v = meter(scenario)
    k = int(np.clip(np.rint(raw),0,320))
    pos = m.positions[:,1:]
    a = np.sqrt(m.power/c.n)
    out, history = Counter(), []
    for it in range(rounds):
        width = k-sum(out.values())+(10 if not it else 0)+slack
        if width<=0 or out.total()>=320:
            break
        if soft:
            score,q = soft_load(y,pos,a,v,max(0,k-out.total()))
            ids = np.argsort(-score,kind="stable")[:width]
            keep = np.flatnonzero(q>1.e-8)
            mass = a*a*q
            mass[q<=1.e-8] = 0.
        else:
            ids = keep = np.argsort(-np.abs(y)[pos].sum(1),kind="stable")[:width]
            mass = a*a
        load = np.bincount(pos[keep].ravel(),weights=np.repeat(mass[keep],pos.shape[1]),minlength=N).astype(float,copy=False)
        count = 0
        for p in ids:
            at = pos[p]
            llr = 2*a[p]*y[at]/(v+load[at]-mass[p])
            llr = np.r_[1024.,llr]
            data,_ = scl.decode_list(c,llr)
            if len(data):
                payload = data[0]
                label = (int(p)<<c.payload_bits)|groups.word(payload)
                if label in out:
                    continue
                out[label] += 1
                count += 1
                y[at] -= a[p]*(1.-2.*c.encode(payload)[1:])
                load[at] -= mass[p]
                if out.total()>=320:
                    break
        history.append(count)
        if not count:
            break
    veto = not certificate(m,scenario.y,out)
    return (Counter() if veto else out),dict(raw=raw,vhat=v,veto=veto,opening=history[0] if history else 0,passes=len(history))


def campaign(panel,seed,tmp):
    from gmac57 import author
    import pair58
    if "resumed" in panel.grid and panel.grid["resumed"]!=panel.grid.get("coupled"):
        raise ValueError("The conditional restart shares the entire first decode")
    for arm,xs in panel.grid.items():
        if arm=="resumed":
            continue
        if arm=="author":
            for name,db,action,seconds,meta in author(panel,seed,tmp):
                yield dict(arm=name,db=db,action=action,seconds=seconds,**meta)
            continue
        options = {"coupled":dict(compact=True),"log13":dict(compact=True),"log12":dict(j=12,compact=True),"abs13":dict(compact=True),
                   "plain":{},"short":dict(h=256),"wide":dict(h=256,spread=1.),"shaped":dict(spread=1.)}
        book = geometry(seed,**options[arm])
        soft = arm.startswith("log")
        for db in xs:
            frame,_,v = transmit(book,seed,panel.k,db)
            start = perf_counter()
            out,meta = pair58.run(frame) if arm=="coupled" else run(frame,soft=soft)
            duration = perf_counter()-start
            yield dict(arm=arm,db=db,action=list(out.elements()),seconds=duration,noise=meta["vhat"]/v,**meta)
            if arm=="coupled" and "resumed" in panel.grid:
                start = perf_counter()
                out,meta = pair58.resume(frame,out,meta)
                duration += perf_counter()-start
                yield dict(arm="resumed",db=db,action=list(out.elements()),seconds=duration,noise=meta["vhat"]/v,**meta)
