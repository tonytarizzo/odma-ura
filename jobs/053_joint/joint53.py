"""Sparse joint inference across different placements, on the fixed 052 waveform."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.special import expit, logsumexp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"052_blind_noise"))
import stable
from stable import Tree, Quick, feedback, radio, subtract, basis, physical_score
from residual import assess
from joint_sites import Sites

EARLY = {"target":"belief","target-control":"control","target-release":"release"}
METHODS = ("belief","control","meter","release","tiered",*EARLY)


def anchors(obs, action, law):
    """Reopen questionable cancellations using a same-placement payload competitor."""
    if not action:
        return Counter()
    words = sorted(action)
    gap = -assess(obs,subtract(obs,action),words,law)[:,3]-obs.model.b*np.log(2.)
    return Counter(w for w,x in zip(words,gap) if x>5. and action[w]==1)


def ternary(q,s):
    return np.stack([.5*q*(1-s),1.-q,.5*q*(1+s)],axis=-1)


def count_feedback(prob, observed, variance):
    """Log message from one noisy count, marginalizing every other Bernoulli variable."""
    if not variance>0. or not np.all((prob>=0.)&(prob<=1.)):
        raise ValueError("Invalid count likelihood")
    weights = np.column_stack((1.-prob,prob))
    logs = np.log(weights,where=weights>0.,out=np.full_like(weights,-np.inf))
    prefix = [np.zeros(1)]
    for off,on in logs:
        prev = prefix[-1]
        prefix.append(np.logaddexp(np.append(prev+off,-np.inf),np.insert(prev+on,0,-np.inf)))
    backward = -.5*(observed-np.arange(len(prob)+1))**2/variance
    out = np.empty(len(prob))
    for j in reversed(range(len(prob))):
        off,on = backward[:-1],backward[1:]
        out[j] = np.logaddexp.reduce(prefix[j]+on)-np.logaddexp.reduce(prefix[j]+off)
        backward = np.logaddexp(logs[j,0]+off,logs[j,1]+on)
    return out


def meter_groups(frame, start, ids, exterior, v):
    """Moment-match off-list contributions at each of the eight measurement positions."""
    m = frame.model
    slot = m.positions[:,0]
    u = frame.y[:len(m.count)]*m.count
    var = v*m.count**2
    for w,n in start.items():
        u[slot[w>>m.b]] -= n
    q = exterior.copy()
    q[ids] = 0.
    u -= np.bincount(slot,q)
    var += np.bincount(slot,q*(1-q))
    return [(np.flatnonzero(slot[ids]==j),mu,s) for j,(mu,s) in enumerate(zip(u,var))]


def channel(obs, raw, start, proposals, law):
    m = obs.model
    scen = radio.PolarScenario(m,obs.y,radio.MAX_K,obs.noise_var)
    y = subtract(obs,start)
    left = max(1,min(int(np.rint(raw)),radio.MAX_K)-start.total())
    width = min(left+6,radio.MAX_K-start.total())
    with patch.object(feedback,"Derivative",lambda maximum:law):
        bank = Quick(scen,y,width,refine=width>=82,method="joint")
    order = np.argsort(-bank.rank,kind="stable")[:width+5]
    ids = np.array(list(dict.fromkeys([*map(int,order),*sorted(proposals)])))
    at,a = m.positions[ids,1:],m.amplitudes[ids,1:]
    q = bank.pi[ids,1:]
    mu = np.array([bank.delta[p][1:] if p in bank.delta else np.zeros(255) for p in ids])
    total = lambda x:np.bincount(at.ravel(),weights=x.ravel(),minlength=m.n)
    u = y-bank.mean+total(mu)
    v = bank.var-total(a*a*q-mu*mu)
    if np.min(v)<obs.noise_var-1.e-11:
        raise ArithmeticError("Invalid background variance")
    sign = np.divide(mu,q*a,out=np.zeros_like(mu),where=q>0.)
    if np.max(np.abs(sign))>1.+1.e-12:
        raise ArithmeticError("Invalid sign expectation")
    return ids,ternary(q,np.clip(sign,-1.,1.)),Sites(at,a,u,v),left,bank.pi[:,0].copy()


def component(law, llr, hypotheses, bits, terms, logprior):
    """Code-to-site messages under a mixture of selected full words and a derivative-code remainder."""
    mean,omitted,z = law.message(llr,evidence=True)
    q = expit(logprior+terms.sum()-terms+omitted[1:])
    if not len(hypotheses):
        return ternary(q,mean[1:]),np.empty(0)
    field = .5*llr[1:]
    terms = hypotheses*field-(np.logaddexp(field,-field)-np.log(2.))
    weight = terms.sum(1)-bits*np.log(2.)
    rest = np.log1p(-len(hypotheses)*2.**(-bits))
    delta = weight[:,None]-terms-omitted[1:]-rest
    logq = np.log(q,where=q>0.,out=np.full_like(q,-np.inf))
    scale = np.maximum(0.,logq+delta.max(0))
    mass = np.exp(logq+delta-scale)
    other = np.exp(-scale)
    norm = other+mass.sum(0)
    pos = .5*(q*other*(1.+mean[1:])+(mass*(1.+hypotheses)).sum(0))
    neg = .5*(q*other*(1.-mean[1:])+(mass*(1.-hypotheses)).sum(0))
    return np.stack([neg,other*(1.-q),pos],axis=1)/norm[:,None],weight-z-rest


@patch.object(feedback,"logsumexp",stable.signed_mixture)
def graph(frame,obs,raw,action,pool,mode,sweeps,variance):
    m = obs.model
    law = Tree(m.code)
    start = anchors(obs,action,law)
    words = defaultdict(dict)
    def add(word):
        p,x = m.symbols(word)
        words[p][word] = np.sign(x[1:])
    for w in sorted(pool-start):
        add(w)
    ids,prob,sites,left,exterior = channel(obs,raw,start,words,law)
    groups = []
    offsets = np.zeros(len(ids))
    if mode=="meter":
        groups = meter_groups(frame,start,ids,exterior,variance)
    g = basis.generator(m.code)
    steps = []
    calls = Counter()
    for step in range(sweeps):
        density = sites(prob)
        messages = np.column_stack((np.zeros(len(ids)),density[:,:,2]-density[:,:,0]))
        winners = []
        for i,p in enumerate(ids):
            llr = messages[i]
            row = words[p]
            if step%2==0:
                llr[0] = 1024.
                data,_ = m.code.decode_list(llr)
                llr[0] = 0.
                calls[128] += 1
                if len(data):
                    add(m.word(p,data[0]))
            if step%2==1 and i<120:
                payload,_ = basis.search(g,llr,100000)
                calls["basis"] += 1
                add(m.word(p,payload))
            x = np.array(list(row.values()))
            terms = np.logaddexp(density[i,:,0],density[i,:,2])-np.log(2.)-density[i,:,1]
            logprior = np.log(left/m.p)+offsets[i]
            extrinsic,gap = component(law,llr,x,m.b,terms,logprior)
            if groups:
                z = law.message(llr,evidence=True)[2]
                evidence = terms.sum()+z+np.logaddexp(0.,logsumexp(gap))
                exterior[p] = expit(evidence+np.log(left/m.p))
            if mode=="control":
                extrinsic,_ = component(law,llr,[],m.b,terms,logprior)
            prob[i] = extrinsic
            if len(gap):
                k = int(gap.argmax())
                word = list(row)[k]
                blank = (np.where(x[k]>0,density[i,:,2],density[i,:,0])-density[i,:,1]).sum()
                blank -= m.B*np.log(2.)-np.log(left)-offsets[i]
                confidence = min(blank,gap[k]-np.logaddexp(0.,logsumexp(np.delete(gap,k))))
                winners.append((float(confidence),word))
        for group,mu,v in groups:
            offsets[group] = count_feedback(exterior[ids[group]],mu,v)
        out = start.copy()
        for margin,w in sorted(winners,reverse=True):
            if margin>0. and out.total()<radio.MAX_K:
                out[w] += 1
        steps.append(out.total())
    return out,dict(steps=steps,calls=dict(calls),anchors=start.total())


def short(lower,length,mode):
    return 19*lower>20*length if mode in EARLY or mode=="tiered" else 3*lower>4*length


def shortage(frame,action,mode="belief"):
    return short(stable.count_limits(frame)[0],action.total(),mode)


@patch.object(feedback,"logsumexp",stable.signed_mixture)
def extend(frame,action,pool,*,mode="belief",sweeps=16):
    """One simultaneous pass sets a new starting point for the ordinary single-user receiver."""
    obs,raw,_,estimate = stable.project(frame)
    mode = EARLY.get(mode,mode)
    if mode=="tiered":
        mode = "belief" if shortage(frame,action) else "release"
    if mode=="release":
        partial = anchors(obs,action,Tree(obs.model.code))
        info = dict(calls={},steps=[],anchors=partial.total())
    else:
        partial,info = graph(frame,obs,raw,action,pool,mode,sweeps,estimate["vhat"])
    calls = Counter(info.pop("calls"))
    probes = calls.pop("basis",0)
    proposal,extra = stable.peel(obs,raw,"quick",False,partial)
    calls.update(extra["calls"])
    probes += extra["basis"]["probes"]
    alt,stats = stable.polish(frame,obs,raw,proposal)
    calls.update(stats["calls"])
    a,b = subtract(frame,alt),subtract(frame,action)
    gain = physical_score.score(a@a,radio.N,alt)-physical_score.score(b@b,radio.N,action)
    keep = alt.total()>action.total() and gain>0. and stable.blind.certificate(frame.model,frame.y,alt)
    info.update(calls=dict(calls),probes=probes,selected=keep,gain=gain,partial=sorted(partial.items()),
                offered=sorted(alt.items()),rounds=extra["rounds"])
    return alt if keep else action,info


def run(scenario, *, method="belief"):
    """Same cold-start interface as 052. No trial information or supplied variance."""
    from time import perf_counter
    if method not in METHODS:
        raise ValueError(method)
    action,meta = stable.run(scenario,method="diverse")
    start = perf_counter()
    if shortage(scenario,action,method):
        pool = Counter(dict(meta["entry"])) | Counter(dict(meta.get("alternative",[])))
        out,info = extend(scenario,action,pool,mode=method)
        meta["joint"] = info
        meta["calls"] = dict(Counter(meta["calls"])+Counter(info["calls"]))
        meta["basis"]["probes"] = meta["basis"].get("probes",0)+info["probes"]
        if out!=action:
            tail = subtract(scenario,out)[len(scenario.model.count):]
            meta.update(updated=float(tail@tail/len(tail)),veto=False)
        action = out
    meta["joint_seconds"] = perf_counter()-start
    return action,meta
