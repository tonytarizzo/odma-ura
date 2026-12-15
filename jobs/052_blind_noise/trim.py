"""Optional deletion test for the seven-level study and a count interval used by the later fixed design."""
from collections import Counter, defaultdict
from itertools import groupby
from time import perf_counter

import numpy as np
from scipy.special import stdtrit

from blind import Frame, N, OUT, certificate, geometry, radio, run as decode
from evidence import load_panel
from experiment import BLIND, CAL, measure, read
from residual import subtract


def trim(frame, counts):
    if not counts:
        return counts
    # Invert the one-sided Student tail of the angle with the residual.
    z = stdtrit(N-1, 1.-.001/radio.MAX_K)
    cosine = z/np.sqrt(N-1+z*z)
    m, y = frame.model, frame.y.copy()
    keep = counts.copy()
    words = sorted(keep)
    p, x = map(np.stack,zip(*(m.symbols(w) for w in words)))
    at = m.positions[p]
    energy = np.einsum("ij,ij->i",x,x)
    for i,w in enumerate(words):
        y[at[i]] -= keep[w]*x[i]
    active = np.ones(len(words),bool)
    while active.any():
        neg = -np.einsum("ij,ij->i",y[at],x)
        gain = 2*neg-energy
        eligible = active & (gain>0.) & (neg>cosine*np.sqrt(energy*(y@y)))
        if not eligible.any():
            break
        i = np.argmax(np.where(eligible,gain,-np.inf))
        y[at[i]] += x[i]
        keep[words[i]] -= 1
        active[i] = keep[words[i]] > 0
    keep = +keep
    if counts != keep and not certificate(m,frame.y,keep):
        return Counter()
    return keep


def count_limits(frame):
    """99.9% interval simultaneous over all possible receiver actions on this frame."""
    m,y = frame.model,frame.y
    r = len(m.count)
    if not np.allclose(m.count[m.positions[:,0]]*m.amplitudes[:,0],1.,rtol=0.,atol=1.e-12):
        raise ValueError("Each packet must have a unit count response")
    # A deterministic signal can only increase the norm in stochastic order. Avoid residual selection bias.
    scale = np.linalg.norm(m.count)*np.linalg.norm(y[r:])/np.sqrt(N-r)
    half = stdtrit(N-r,.9995)*scale
    k = m.count@y[:r]
    return tuple(map(float,np.clip([k-half,k+half],0.,radio.MAX_K)))


def finish(frame,counts):
    action = trim(frame,counts)
    residual = subtract(frame,action)
    return action, dict(removed=counts.total()-action.total(),residual_variance=float(residual@residual)/N,
                        count_limits=count_limits(frame))


def run(scenario, *, method="safe"):
    """Optional receiver. The final residual variance is diagnostic and never guides the search."""
    counts,meta = decode(scenario,method=method)
    action,extra = finish(scenario,counts)
    return action, dict(meta,**extra)


def bright(run):
    jobs = {5224001+i: (k,{BLIND:[1000,2000]},5224001+i) for i,k in enumerate([250,320]*32)}
    path = OUT/"bright-locked.jsonl"
    if run:
        measure(path,jobs,1)
    return read(path,jobs)


def calibrated_stress(run):
    # Match the intended-count interior of the stress panel. Supplied variance only.
    jobs = {5224001+2*i: (250,{CAL:[2000]},5224001+2*i) for i in range(32)}
    path = OUT/"bright-supplied.jsonl"
    if run:
        measure(path,jobs,1)
    return read(path,jobs)


def margin():
    """Oracle mechanism diagnostic. Compare the actual objective with its one-copy difference at truth."""
    from blind import meter
    from framework.polar_full_pattern import CountBank
    from scipy.optimize import brentq

    def threshold(db):
        h, d = 6, N-9
        noise = 150*256/255*10**(-db/10)
        a = noise+h
        return (a-1)*np.log(a/(a-1))-d/N*noise/a+2*(a-1)/N*np.log(3/2**100)

    print("Weak duplicate expected break-even dB",brentq(lambda b:threshold(b)-.69,10.,30.))
    for db in (2.2,10.,20.):
        print(db,"duplicate threshold",threshold(db))
    gains = []
    for seed in range(5224001,5224065,2):
        m = geometry(seed,"slope","balanced")
        row = []
        for db in (10.,20.):
            obs,words = radio.transmit(m,0,seed,250,db)
            data,y,_,c,_ = meter(Frame(m,obs.y))
            v = obs.noise_var/c
            bank = CountBank(radio.PolarScenario(data,y,256,v),words)
            counts = bank.vector(Counter(words))
            r = y-bank.matrix@counts-6*bank.mean
            x = v+6*bank.kappa
            z = v+5*bank.kappa
            delta = N/2*np.log(x/z)-bank.kappa*(r@r)/(2*x*z)+np.log(6/(counts+1))-bank.log_outside
            delta += (bank.matrix.T@r-bank.mean@r-.5*bank.centered_norms)/z
            j = int(np.argmax(delta))
            copy = counts.copy()
            copy[j] += 1
            np.testing.assert_allclose(delta[j],bank.objective(copy)-bank.objective(counts),atol=1.e-7,rtol=0.)
            row.append(delta[j])
            del bank,data
        gains.append(row)
        del m
    print("10 and 20 dB, at least one positive duplicate gain", (np.array(gains)>0).sum(0),
          "max gain per frame, min / median / max",np.quantile(gains,[0,.5,1],axis=0))


def replay(panel,rows,arm=BLIND):
    groups = defaultdict(list)
    bounds = defaultdict(list)
    rows = sorted([r for r in rows if r["arm"]==arm],key=lambda r:r["bank_seed"])
    for bank, block in groupby(rows,key=lambda r:r["bank_seed"]):
        m = geometry(bank,"slope","balanced")
        for r in block:
            obs,labels = radio.transmit(m,0,r["seed"],r["k"],r["db"]/100)
            before = Counter(dict(r["action"]))
            start = perf_counter()
            after,info = finish(Frame(m,obs.y),before)
            seconds = perf_counter()-start
            if after-before or radio.score(labels,before) != r["final"]:
                raise ValueError("Invalid comparison")
            s = radio.score(labels,after)
            lo,hi = info["count_limits"]
            length = before.total()
            lost = max(0,int(np.ceil(lo))-length)
            extra = max(0,length-int(np.floor(hi)))
            miss = r["final"]["miss"]
            frac = miss/max(1,r["k"])
            flag = lost > .05*max(1,np.ceil(lo)) or extra > .02*length
            fails = frac > .05 or r["final"]["false"] > .02*length
            bounds[r["k"],r["db"]].append([lo<=r["k"]<=hi,miss,lost,extra,flag,fails,flag and fails,
                                            frac>=.5,flag and frac>=.5])
            groups[r["k"],r["db"]].append([r["final"]["miss"],s["miss"],r["final"]["false"],s["false"],
                                            s["false"]/max(s["length"],1),int(after!=before),seconds,
                                            abs(r["relative"]-1.),abs(info["residual_variance"]/obs.noise_var-1.)])
        del m
    print(panel,"K db n | misses before/after, false before/after, changed frames | false %, extra mean/p95 s, v MAE %")
    for (k,db),a in sorted(groups.items()):
        x = np.array(a)
        print(k,db,len(x),*x[:,[0,1,2,3,5]].sum(0).astype(int),
              *np.round([100*x[:,4].mean(),x[:,6].mean(),np.quantile(x[:,6],.95),*(100*x[:,7:].mean(0))],4),flush=True)
    print("Before deletion: K db n | covered, misses, lower missed/extra, flags, fail, flagged fail, severe, flagged severe")
    for (k,db),a in sorted(bounds.items()):
        print(k,db,len(a),*np.sum(a,axis=0).astype(int))
    print(panel,"total",len(rows),*np.sum([z for a in bounds.values() for z in a],axis=0).astype(int),flush=True)


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("panels",nargs="+")
    parser.add_argument("--measure-bright",action="store_true")
    args = parser.parse_args()
    for panel in args.panels:
        if panel == "margin":
            margin()
        elif panel == "supplied":
            replay(panel,calibrated_stress(args.measure_bright),CAL)
        else:
            replay(panel,bright(args.measure_bright) if panel == "bright" else load_panel(panel,"locked")[1])
