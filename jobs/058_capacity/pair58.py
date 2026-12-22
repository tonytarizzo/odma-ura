"""Blind sign-pair feedback and residual review for the equal-power 512-sign Gaussian service."""
from collections import Counter
from copy import copy
from functools import lru_cache

import numpy as np
from scipy.special import expit

import gm58 as g
from baselines.polar import polar_transform


@lru_cache(maxsize=4)
def patterns(index):
    if len(index)!=11 or min(index)<192 or max(index)>=256:
        raise ValueError("Expected the 11 free left-input bits of the compact 512-sign code")
    u = np.zeros((1<<len(index),64),np.uint8)
    u[:,np.array(index)-192] = (np.arange(len(u))[:,None]>>np.arange(len(index)))&1
    return 1.-2.*polar_transform(u)


def feedback(x,table):
    """Half-LLRs on data signs. Integrate the repeated product mask, leaving out each target's observation."""
    t = np.empty((len(x),2,256))
    t[:,0,0] = 1.
    t.reshape(len(x),-1)[:,1:] = np.tanh(x)
    pair = np.clip(t[:,0]*t[:,1],-1+1.e-13,1-1.e-13)
    fields = np.arctanh(pair).reshape(-1,4,64).sum(1)
    scores = fields@table.T
    peak = scores.max(1)
    weights = np.exp(scores-peak[:,None])
    total = weights.sum(1)
    z = peak+np.log(total/len(table))+.5*np.log1p(-pair**2).sum(1)
    mean = np.tile(np.clip((weights/total[:,None])@table,-1,1),4)
    remove = 1-mean*pair
    rel = np.log(remove)-np.log1p(-pair**2)
    cavity = (mean-pair)/remove
    signs = t[:,::-1]*cavity[:,None]
    return signs.reshape(len(x),512)[:,1:],np.tile(rel,(1,2))[:,1:],z


def cutoff(value,left):
    lo,hi = value.min()-30,value.max()+30
    for _ in range(25):
        mid = (lo+hi)*.5
        if expit(value-mid).sum()>left:
            lo = mid
        else:
            hi = mid
    return hi


def background(pos,a,v,prob,ids):
    others = prob.copy()
    others[ids] = 0.
    keep = others>1.e-7
    noise = v+np.bincount(pos[keep].ravel(),weights=np.repeat(a*a*others[keep],pos.shape[1]),minlength=g.N)
    return noise,others.sum()


def fit(y,pos,a,v,left,initial,score,table,refresh):
    ids = np.argsort(-score,kind="stable")[:2*left+35]
    at = pos[ids]
    res,unlisted = background(pos,a,v,initial,ids)
    mu = np.zeros(at.shape)
    var = np.broadcast_to(initial[ids,None],at.shape)
    for step in range(4):
        # Exclude the candidate's own predicted mean and variance at each chip.
        ys = y-a*np.bincount(at.ravel(),weights=mu.ravel(),minlength=g.N)
        vs = res+a*a*np.bincount(at.ravel(),weights=var.ravel(),minlength=g.N)
        r = ys[at]+a*mu
        u = np.maximum(v,vs[at]-a*a*var)
        x = a*r/u
        info = np.abs(x)+np.log1p(np.exp(-2*np.abs(x)))-np.log(2.)-.5*a*a/u
        ex,rel,z = feedback(x,table)
        value = info.sum(1)+z
        if refresh and step==1:
            # Reopen the public placement search on the soft residual. Keep all earlier candidates.
            ll = np.abs(a*ys/vs)
            field = ll+np.log1p(np.exp(-2*ll))-np.log(2.)-.5*a*a/vs
            revised = field[pos].sum(1)
            revised[ids] = value
            cut = cutoff(revised,left)
            prob = expit(revised-cut)
            added = np.argsort(-revised,kind="stable")[:2*left+35]
            added = added[~np.isin(added,ids)]
            ids = np.r_[ids,added]
            res,unlisted = background(pos,a,v,prob,ids)
        else:
            cut = cutoff(value,max(0,left-unlisted))
        pr = expit(value[:,None]-cut-info+rel)
        mu = pr*ex
        var = pr-mu**2
        if refresh and step==1:
            at = pos[ids]
            shape = len(added),pos.shape[1]
            mu = np.r_[mu,np.zeros(shape)]
            var = np.r_[var,np.broadcast_to(prob[added,None],shape)]
    order = np.argsort(-value,kind="stable")
    return ids[order],x[order],z[order],value[order]


def finish(frame,action):
    m,y = frame.model,frame.y.copy()
    c = m.code
    raw,v = g.meter(frame)
    a = 1/np.sqrt(c.n)
    out = action.copy()
    attempts = removed = swaps = adds = 0
    if incomplete(out,raw):
        return out,dict(attempts=0,removed=0,swaps=0,adds=0)
    for w in out:
        p,x = m.symbols(w)
        y[m.positions[p]] -= x

    def offer(w):
        p,x = m.symbols(w)
        return x@y[m.positions[p]]

    # With unit-energy packets, a swap improves the residual iff the new correlation is higher.
    for _ in range(2):
        v0 = max(v,float(y[1:]@y[1:])/(m.n-1))
        for w in sorted(out,key=offer):
            if offer(w)>-1.4*np.sqrt(v0):
                continue
            p,x = m.symbols(w)
            at = m.positions[p]
            r = y[at]+x
            data,_ = g.scl.decode_list(c,np.r_[1024.,2*a*r[1:]/v0])
            attempts += 1
            label,best = w,r@x
            for cand in data:
                alt = (int(p)<<c.payload_bits)|g.groups.word(cand)
                if alt in out:
                    continue
                _,wave = m.symbols(alt)
                sc = r@wave
                if sc>best:
                    label,best = alt,sc
            if label!=w:
                y[at] = r-m.symbols(label)[1]
                out[label] = 1
                del out[w]
                swaps += 1
            elif best-.5<v*(m.B*np.log(2.)-np.log(len(out))):
                y[at] = r
                del out[w]
                removed += 1
        if len(out)>=320:
            continue
        v0 = max(v,float(y[1:]@y[1:])/(m.n-1))
        ll = np.abs(y)*a/v0
        strength = (ll+np.log1p(np.exp(-2*ll)))[m.positions[:,1:]].sum(1)
        for p in np.argsort(-strength)[:max(12,min(64,int(raw)-len(out)+6))]:
            at = m.positions[p]
            data,_ = g.scl.decode_list(c,np.r_[1024.,2*a*y[at[1:]]/v0])
            attempts += 1
            for cand in data:
                label = (int(p)<<c.payload_bits)|g.groups.word(cand)
                if label in out:
                    continue
                _,x = m.symbols(label)
                if x@y[at]-.5>v*(m.B*np.log(2.)-np.log(1+len(out))):
                    out[label] = 1
                    y[at] -= x
                    adds += 1
                    break
            if len(out)==320:
                break
    return out,dict(attempts=attempts,removed=removed,swaps=swaps,adds=adds)


def decode(scenario,*,review=True,retry=True,refresh=False):
    m,y = scenario.model,scenario.y.copy()
    c = m.code
    if (c.n,c.payload_bits,len(m.slots))!=(512,87,1) or np.any(m.power!=1.) or np.any(c.information[c.payload_bits:]<256):
        raise ValueError("Expected the compact equal-power J=13 service")
    table = patterns(tuple(c.information[c.information<256]))
    raw,v = g.meter(scenario)
    k = int(np.clip(np.rint(raw),0,320))
    amp = np.sqrt(m.power/c.n)
    a = amp[0]
    pos = m.positions[:,1:]
    out,history = Counter(),[]
    tests = skips = wides = 0
    medium = copy(c)
    medium.list_size = 256
    strong = copy(c)
    strong.list_size = 512
    for it in range(32):
        left = max(k-len(out),0)
        width = k-len(out)+(10 if not it else 0)+6
        if width<=0 or len(out)>=320:
            break
        score,q = g.soft_load(y,pos,amp,v,left)
        ids,x,z,value = fit(y,pos,a,v,left,q,score,table,refresh)
        widen = refresh and left>120 and (not it or history[-1]<max(3,.025*left))
        ordinary = medium if widen else c
        success = 0
        for wide in (False,True):
            if wide and (success or not retry or left<15):
                break
            for j in range(min(width,96) if wide else width):
                p = ids[j]
                data,_ = g.scl.decode_list(strong if wide else ordinary,np.r_[1024.,2*x[j]])
                tests += 1
                wides += int(wide)
                if not len(data):
                    continue
                payload = data[0]
                label = (int(p)<<c.payload_bits)|g.groups.word(payload)
                if label in out:
                    continue
                wave = 1.-2.*c.encode(payload)[1:]
                evidence = (x[j]*wave-np.logaddexp(x[j],-x[j])+np.log(2.)).sum()-c.payload_bits*np.log(2.)-z[j]
                weak = refresh and evidence+value[j]-np.log(len(pos)/max(1,left))<.4
                if evidence < -2. or weak:
                    skips += 1
                    continue
                out[label] = 1
                success += 1
                y[pos[p]] -= a*wave
                if len(out)>=320 or success>=max(7,left//6):
                    break
        history.append(success)
        if not success:
            break
    extra = dict(attempts=0,removed=0,swaps=0,adds=0)
    veto = not g.certificate(m,scenario.y,out)
    if review and not veto:
        out,extra = finish(scenario,out)
        veto = not g.certificate(m,scenario.y,out)
    meta = dict(vhat=v,veto=veto,passes=len(history),skips=skips,raw=raw,opening=history[0],tests=tests,wides=wides,
                calls=tests+extra["attempts"],trigger=bool(wides),**extra)
    return (Counter() if veto else out),meta


def incomplete(out,raw):
    return len(out)<.70*max(1.,raw-3.)


def resume(scenario,out,meta):
    """One alternate trajectory only for a substantial shortfall. The simulator never selects between lists."""
    raw = meta["raw"]
    if raw<40 or not incomplete(out,raw):
        return out,dict(meta,restarted=False,replaced=False)
    second,info = decode(scenario,refresh=True)
    replace = not incomplete(second,raw)
    combined = dict(info if replace else meta,restarted=True,replaced=replace)
    for field in ("calls","tests","wides","attempts","skips","passes"):
        combined[field] = meta[field]+info[field]
    combined["trigger"] = bool(combined["wides"])
    return (second if replace else out),combined


def run(scenario,*,review=True,retry=True,restart=False):
    if restart and not (review and retry):
        raise ValueError("The second trajectory requires a full initial pass")
    out,meta = decode(scenario,review=review,retry=retry)
    return resume(scenario,out,meta) if restart else (out,meta)
