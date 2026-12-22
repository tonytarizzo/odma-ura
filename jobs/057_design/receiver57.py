"""The public configuration is fixed for an installation. Only the simulator gets the traffic load and energy."""
from collections import Counter
from dataclasses import replace
from time import perf_counter
from unittest.mock import patch

import numpy as np

import study57 as t
import feedback
import repeat57
import scramble
from risk import install

s = t.s
PAPERS = ("pilot","li","yan")


def plan(key,arm):
    base = t.prior.design(key,"rule")
    if arm=="strict":
        return t.prev.design("anchor","cert19")
    if arm=="strict_wide":
        return replace(t.prev.design("anchor","cert19"),spread=base.spread)
    if arm=="narrow":
        return replace(base,spread=.375)
    if arm=="flat":
        return replace(base,spread=0.)
    if arm=="limited" and key==(128,3200,8):
        return replace(base,spread=0.)
    if arm=="limited_old":
        return t.design("four","limited")
    if arm=="even":
        return t.design("long","even")
    if arm in ("finite","split","limited"):
        u = {"finite":{(100,3200,4):.425,(100,3200,8):.75,(128,3200,8):.60},
             "split":{(100,3200,4):.45},"limited":{(100,3200,4):.85}}[arm][key]
        return install(base,(.5,.5),(u,2-u))
    return base


def successive(soft,polar,width):
    # Literal list-one polar decoding with the same last-bit convention as service54.paths.
    n = polar.n
    if soft.shape!=(n,) or not np.isfinite(soft).all():
        raise ValueError("Invalid SC input")
    u,metric = np.empty((1,n),np.uint8),np.empty(1)
    size = s.f.fast_scl._kernel()(np.ascontiguousarray(soft,float),polar.frozen.view(np.uint8),n,1,1,u,metric)
    return u[:size,polar.information],metric[:size]


def run(scenario,*,arm):
    if arm=="pair":
        return repeat57.run(scenario,pairs=True,resume=True)
    if arm=="sc":
        with patch.object(s,"paths",successive):
            return s.run(scenario)
    if arm=="no_review":
        with patch.object(feedback.arr,"revisit",lambda *a,**kw:()):
            return feedback.proposed(scenario)
    if arm=="plain":
        return s.run(scenario)
    if arm in ("screen","no_fit"):
        with patch.object(feedback,"joint",lambda *args:None):
            if arm=="screen":
                with patch.object(feedback.ref,"proposals",lambda *a,**kw:()):
                    out,meta = feedback.run(scenario,direct=True)
                return Counter(list(out)[:len(out)-len(meta["extra"])]),meta
            return feedback.proposed(scenario)
    if arm in ("no_retry","one_fit"):
        with patch.object(feedback.ref,"proposals",lambda *a,**kw:()):
            if arm=="one_fit":
                return feedback.run(scenario,mode="leave_once")
            return feedback.proposed(scenario)
    if arm not in ("new","narrow","flat","original","strict","strict_wide","shared","ridge","finite","limited","split","limited_old","even"):
        raise ValueError(arm)
    return feedback.proposed(scenario,profile=arm in ("strict","strict_wide"),ridge=arm in ("ridge","shared"),group=2 if arm=="shared" else 0)


def without_tail(labels,tail):
    if tail and labels[-len(tail):]!=tail:
        raise ValueError("Expected an append-only review")
    return labels[:len(labels)-len(tail)]


def derived(panel,arm,labels,meta):
    # Every reported prefix was fixed before the subsequent additions were considered.
    if arm=="pair":
        cleaned = meta.get("cleanup",[])
        reviewed = without_tail(labels,cleaned)
        yield "scalar_base",without_tail(reviewed,meta["extra"])
        yield "review",reviewed
        yield "pairs_only",reviewed+cleaned[:meta.get("paired",0)]
    if panel.name.startswith("steps") and arm in ("new","no_retry","one_fit"):
        prefix = without_tail(labels,meta.get("terminal",[]))
        if arm=="new":
            yield "no_last",prefix
        yield {"new":"with_retry","no_retry":"fit","one_fit":"once"}[arm],without_tail(prefix,meta["extra"])


def contributions(means,h):
    return means[:,:,None]*h[:,None,:],(1-means**2)[:,:,None]*abs(h[:,None,:])**2


def field(y,h,sites,means,n0):
    # A dense user x chip x antenna tensor can exceed PBS memory on unstable pilot frames.
    r,v = y.copy(),np.full(y.shape,n0,dtype=float)
    for j in range(0,len(sites),128):
        sl = slice(j,j+128)
        a,u = contributions(means[sl],h[sl])
        np.subtract.at(r,sites[sl],a)
        np.add.at(v,sites[sl],u)
    return r,v,means


def bounded_messages(original):
    def messages(state,sites,h,overlap,approx):
        r,v,means = state
        parts = []
        for j in range(0,len(sites),128):
            sl = slice(j,j+128)
            a,u = contributions(means[sl],h[sl])
            parts.append(original((r,v,a,u),sites[sl],h[sl],overlap[sl],approx))
        return tuple(np.concatenate(x) for x in zip(*parts))
    return messages


def coarse(frame,h,mode):
    # Only the matrix product with all 65,536 placements is blocked. Include every detected pilot in the inverse.
    if mode!="magnitude" or frame.real:
        raise ValueError("Expected complex Li magnitude screening")
    b = frame.bank
    y = frame.y[b.a.shape[1]:]
    w = h.conj()@np.linalg.inv(h.T@h.conj()+frame.n0*np.eye(h.shape[1]))
    scores = abs((w@y.T).real)
    result = []
    for j in range(0,len(w),128):
        z = (b.mask@np.ascontiguousarray(scores[j:j+128].T,dtype=np.float32)).T
        top = np.argpartition(-z,9,axis=1)[:,:10]
        result.append(np.take_along_axis(top,np.argsort(-np.take_along_axis(z,top,axis=1),axis=1),axis=1))
    return np.concatenate(result)


def other(panel,arm,bank,seed,db):
    st = t.prior
    if panel.kind=="real" and arm=="yan":
        frame,_ = st.yan.transmit(bank,seed,panel.k,db,real=True)
        tic = perf_counter()
        out,meta = st.run(frame,arm=arm)
        return list(out),dict(seconds=perf_counter()-tic,passes=len(meta["history"]))
    if arm=="li" and panel.key[2]>=12:
        with (patch.object(st.li,"coarse",coarse),patch.object(st.li,"field",field),
              patch.object(st.li,"messages",bounded_messages(st.li.messages))):
            return st.decision(panel,arm,bank,seed,db)
    return st.decision(panel,arm,bank,seed,db)


def evaluate(panel,i,tmp):
    seed,public = panel.seeds(i)
    if any(a!="yan" for a in panel.grid):
        t.job.pbs.build(tmp)
    if "li" in panel.grid or "shared" in panel.grid or "strict" in panel.grid:
        import soft
        soft.build()
    if "yan" in panel.grid:
        t.prior.yan.gf64.build()
    book = None
    for arm in np.random.default_rng(seed).permutation(list(panel.grid)).tolist():
        if arm in PAPERS:
            bank = t.prior.bank(panel,arm,public)
            for db in panel.grid[arm]:
                labels,meta = other(panel,arm,bank,seed,db)
                yield arm,db,labels,meta.pop("seconds"),meta
            del bank
            continue
        p = plan(panel.key,arm)
        if book is None:
            book = s.geometry(p,public)
        bank = replace(book,energy=s.energy(p),r=p.r)
        if arm=="shared":
            bank = scramble.grouped(bank,2)
        for db in panel.grid[arm]:
            frame,truth,v = s.transmit(p,bank,seed,panel.k,db)
            start = perf_counter()
            out,meta = run(frame,arm=arm)
            elapsed = perf_counter()-start
            labels = list(out)
            if meta["spent"]>p.allowance+1.e-8 or len(labels)>320 or len(labels)!=out.total():
                raise ValueError("Over budget or duplicate verification")
            diag = dict(noise=meta["vhat"]/v,raw=meta["raw"],spent=meta["spent"],exhausted=meta["exhausted"],
                        veto=meta["veto"],passes=len(meta["rounds"]),opening=meta["rounds"][0][1],calls=meta["calls"])
            yield arm,db,labels,elapsed,diag
            for name,subset in derived(panel,arm,labels,meta):
                yield name,db,subset,None,dict(parent=arm)
