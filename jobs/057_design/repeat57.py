"""A second message at a claimed placement on the scalar Rayleigh channel."""
from collections import Counter
from time import process_time

import numpy as np

from study57 import s
import array54 as arr


def run(scenario,*,pairs=False,resume=False):
    if resume and not pairs:
        raise ValueError("The combined cleanup includes the hidden-pair check")
    plan,bank = scenario.design,scenario.bank
    if (plan.service.m,plan.j,plan.r,plan.width,plan.allowance)!=(1,15,18,32,2560):
        raise ValueError("Use the scalar 15/18 receiver")
    out,meta = s.run(scenario)
    start = process_time()
    labels = list(out)
    extra = []
    if 64<=len(labels)<320 and not meta["exhausted"]:
        r = residual(scenario,labels)
        calls = 0
        for p,llr in arr.revisit(bank,r,labels,plan.payload,plan.cutoff):
            room = int((plan.allowance-meta["spent"])*(1+len(out)))
            if room<=0 or len(out)>=320:
                break
            data,hits = s.query(plan,bank.checks[p],llr,room)
            meta["spent"] += hits/(1+len(out))
            meta["tested"] += hits
            calls += 1
            if data is not None:
                word = (int(p)<<plan.payload)|data
                if word not in out:
                    out[word] = 1
                    extra.append(word)
        meta["calls"] += calls
        meta["rounds"].append((calls,len(extra)))
    meta.update(extra=extra,review_seconds=process_time()-start)
    if pairs:
        more,calls,hits,total,n = unclaimed(scenario,list(out),meta["spent"],resume=resume and bool(extra))
        out.update(more)
        meta["calls"] += calls
        meta["tested"] += hits
        meta["rounds"].append((calls,len(more)))
        meta.update(paired=n,cleanup=more,spent=total)
    return Counter(out),meta


def residual(frame,labels):
    x = s.waveform(frame.design,frame.bank,labels)
    h = np.linalg.solve((x.conj()@x.T).toarray(),x.conj()@s.f.complex_view(frame.y))
    return frame.y-s.f.iq(x.T@h)


def pair_llrs(y,variance):
    # y = a*u + b*v + circular noise, with unknown binary signs u and v.
    # E[y^2] = a^2+b^2 and E[y^4]-E[y^2]^2 = (2ab)^2. Sign and order are immaterial.
    q = y*y
    mid = q.mean()
    gap = np.sqrt(np.mean((q-mid)**2))
    add,sub = np.sqrt(mid+gap),np.sqrt(mid-gap)
    a,b = (add+sub)/2,(add-sub)/2
    def llr(x,z):
        t = 2*(y*z.conjugate()).real/variance
        c = 2*(x*z.conjugate()).real/variance
        return 4*(y*x.conjugate()).real/variance+np.logaddexp(t-c,c-t)-np.logaddexp(t+c,-t-c)
    return llr(a,b),llr(b,a)


def unclaimed(frame,labels,spent,*,control=False,resume=False):
    """Try a pair only on a strong unexplained mask. Accept both or neither, then allow one ordinary cleanup pass."""
    from scipy.special import gammainccinv
    p,b = frame.design,frame.bank
    added = []
    calls,hits = 0,0
    if not 64<=len(labels)<=s.CAP-2:
        return added,calls,hits,spent,0
    r = residual(frame,labels)
    m = p.service.m
    y = s.f.complex_view(r)[:b.n-b.quiet]
    norm = (abs(y)**2).sum(1)
    total = norm.sum()
    strength = np.take(norm,b.sites).sum(1)
    used = {w>>p.payload for w in labels}
    strength[list(used)] = 0.
    cutoff = norm.mean()*gammainccinv(p.length*m,.01/len(strength))/m
    tests = np.flatnonzero(strength>=cutoff)
    proposals = [] if control else tests[np.argsort(-strength[tests])[:4]]
    for j in proposals:
        if len(labels)+len(added)>s.CAP-2:
            break
        z = y[b.sites[j]]*(np.where(b.turn[j],-1j,1.)*b.sign[j])[:,None]
        if m>1:
            # Two real BPSK streams lie in a plane in real IQ space.
            a = s.f.iq(z)
            basis = np.linalg.eigh(a.T@a)[1][:,-2:]
            z = s.f.complex_view(a@basis)
        var = (total-strength[j])/(m*(len(y)-p.length))
        candidate = []
        for llr in pair_llrs(z[:,0],var):
            room = int((p.allowance-spent)*(1+len(labels)+len(added)))
            if room<=0:
                break
            data,n = s.query(p,b.checks[j],llr,room)
            spent += n/(1+len(labels)+len(added))
            hits += n
            calls += 1
            if data is None:
                break
            candidate.append((int(j)<<p.payload)|data)
        if len(set(candidate))==2:
            added.extend(candidate)
            used.add(int(j))
    paired = len(added)
    if (paired or control or resume) and len(labels)+paired<s.CAP:
        if paired:
            r = residual(frame,labels+added)
        prefix,score,soft = s.f.screen(b,r,p.limit,weighted=True,noise=np.mean(frame.y[-b.quiet:]**2),scatter=p.score=="scatter")
        for j,value,llr in zip(prefix,score,soft):
            room = int((p.allowance-spent)*(1+len(labels)+len(added)))
            if value<p.cutoff or room<=0 or len(labels)+len(added)>=s.CAP:
                break
            if j in used:
                continue
            data,n = s.query(p,b.checks[j],llr,room)
            spent += n/(1+len(labels)+len(added))
            hits += n
            calls += 1
            if data is not None:
                added.append((int(j)<<p.payload)|data)
    return added,calls,hits,spent,paired
