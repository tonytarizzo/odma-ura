"""Diagnostic only. Truth is used after screening for scoring, isolating channel and discovery losses."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import sys
import json
import numpy as np
import array54 as arr
import bench54 as b
import fading as f
import service54 as d
import refine54 as ref

OUT = f.OUT/'close'
CASES = [('anchor',320,-4.6),('four',320,2.),('sixteen',320,-8.5),('anchor',100,-5.4)]


def trial(task):
    case,i,modes = task
    name,k,db = case
    seed = 5900000+i
    plan = b.g.receiver(b.locked(name))
    bank = d.geometry(plan,seed)
    obs,labels,v = d.transmit(plan,bank,seed,k,db)
    p,s,soft = f.screen(bank,obs.y,plan.limit,scatter=True)
    keep = s>=plan.cutoff
    p,s,soft = p[keep],s[keep],soft[keep]
    z,w = arr.whiten(bank,obs.y)
    truth = {x>>plan.payload:x for x in labels}
    h = f.channels(seed,k,plan.service.m,'rayleigh')@w
    idx = {x>>plan.payload:i for i,x in enumerate(labels)}
    use = np.array([j for j,q in enumerate(p) if q in truth])
    u = p[use]
    Y = arr.align(bank,z,u)
    oracle = h[[idx[q] for q in u]]*np.sqrt(bank.energy[u,None]/plan.length)
    true_axes = 2*ref.dot(Y,oracle)*bank.sign[u]
    records = dict(service=name,k=k,db=db,seed=seed,challenged=len(p),true=len(u))
    for mode in modes:
        if mode=='raw':
            x = soft[use]
        elif mode=='oracle':
            x = true_axes
        else:
            proposal = arr.joint(bank,z,p,'guarded') if mode=='adaptive' else ref.update(plan,bank,z,p,mode)
            x = soft[use] if proposal is None else proposal[use]
        count = 0
        for q,y in zip(u,x):
            a,_ = d.query(plan,bank.checks[q],y,plan.width)
            count += a is not None and (int(q)<<plan.payload)+a==truth[q]
        records[mode] = count
    return records


def residual(row):
    name,k,db,seed = (row[key] for key in ('service','k','db','seed'))
    plan = b.g.receiver(b.locked(name))
    bank = d.geometry(plan,seed)
    obs,words,_ = d.transmit(plan,bank,seed,k,db)
    labels = list(row['action'])
    if row['review']:
        labels = labels[:-len(row['review'])]
    residual = obs.y
    if labels:
        x = d.waveform(plan,bank,labels)
        channel = np.linalg.solve((x.conj()@x.T).toarray(),x.conj()@f.complex_view(obs.y))
        residual = obs.y-f.iq(x.T@channel)
    z,w = arr.whiten(bank,residual)
    return plan,bank,residual,words,labels,z,w,seed


def residual_probe(row):
    plan,bank,_,words,labels,z,w,seed = residual(row)
    k = len(words)
    lost = [i for i,x in enumerate(words) if x not in row['action']]
    seen = {x>>plan.payload for x in labels}
    idx = [i for i in lost if words[i]>>plan.payload not in seen]
    p = np.array([words[i]>>plan.payload for i in idx],int)
    axes = f.channels(seed,k,plan.service.m,'rayleigh')[idx]@w*np.sqrt(bank.energy[p,None]/plan.length)
    y = arr.align(bank,z,p)
    s,u = arr.project(y)
    h = 2*np.sqrt(s.clip(0))[:,None]*ref.dot(y,u)
    correct = 2*ref.dot(y,axes)
    def hit(j,x):
        val,_ = d.query(plan,bank.checks[p[j]],x*bank.sign[p[j]],plan.width)
        return val is not None and (int(p[j])<<plan.payload)+val==words[idx[j]]
    raw = np.array([hit(j,x) for j,x in enumerate(h)],bool)
    know = np.array([hit(j,x) for j,x in enumerate(correct)],bool)
    edge = (1+np.sqrt(2*plan.service.m/plan.length))**2-1
    return np.array([len(lost),len(p),np.sum(s>=plan.cutoff),raw.sum(),np.sum(raw & (s>=edge)),know.sum(),
                     np.sum(know & (s>=plan.cutoff)),np.sum(know & (s>=edge))])


def residual_trials(row):
    plan,bank,obs,words,labels,z,w,seed = residual(row)
    p,s,soft = f.screen(bank,obs,plan.limit,scatter=True)
    seen = {x>>plan.payload for x in labels}
    lost = {x>>plan.payload:x for x in words if x not in row['action'] and x>>plan.payload not in seen}
    keep = (s>=plan.cutoff)&np.isin(p,list(lost))
    p,s,soft = p[keep],s[keep],soft[keep]
    out = {'admitted':len(p)}
    if not len(p):
        return out
    def hits(llr,width=32):
        polar = d.code(plan.payload,plan.r,plan.length)
        recovered = set()
        for a,q in zip(llr,p):
            data,metric = d.paths(a,polar,width)
            wanted = lost[q] & ((1<<plan.payload)-1)
            for i in np.flatnonzero(metric<=plan.length*f.LN2-plan.margin):
                if int.from_bytes(np.packbits(data[i,:plan.payload]),'big')>>(-plan.payload%8)!=wanted:
                    continue
                key = d.tag(bank.checks[q],data[i:i+1,:plan.payload])[0]
                if data[i,plan.payload:-1]@(1<<np.arange(plan.r-1,dtype=np.uint32))==key%(1<<(plan.r-1)):
                    recovered.add(int(q))
                    break
        return recovered
    raw = hits(soft)
    wide = hits(soft,128)
    out.update(raw=len(raw),wide=len(wide))
    union = wide|raw
    for label,x in ref.reconnect(plan,bank,z,p):
        subset = hits(x)
        out[label]=len(subset)
        out[label+'+']=len(subset-union)
        union |= subset
    out['union']=len(union)
    return out


def opening(modes):
    OUT.mkdir(parents=True,exist_ok=True)
    tasks = [(case,i,modes) for i in range(1,7) for case in CASES]
    with ProcessPoolExecutor(4,initializer=b.compare.build_worker) as pool:
        data = list(pool.map(trial,tasks))
    (OUT/('opening-'+modes[-1]+'.json')).write_text(json.dumps(data))
    for name,k,db in CASES:
        rows = [r for r in data if (r['service'],r['k'])==(name,k)]
        print(name,k,{key:round(float(np.mean([r[key] for r in rows])),2) for key in rows[0] if key not in ['service','k','db','seed']})


def orientation(z): return f.iq(-1j*f.complex_view(z))

def decode(y,r):
    # Always condition on all true placements here. No other user information enters the direction fit.
    _,c,_ = y.shape
    s,u = arr.project(y)
    if not r:
        return [2*np.sqrt(s.clip(0))[:,None]*ref.dot(y,u)]
    v = orientation(y.mean(1))
    sign = np.where((v*u).sum(1)>0.,1.,-1.)
    a = (np.sqrt(1-r)*y)
    models = []
    for h in (np.sqrt(s.clip(0))[:,None]*u*sign[:,None], v/np.sqrt(r)):
        for _ in range(4):
            mu = np.tanh(ref.dot(a,h))
            h = np.sqrt(r)*v+np.einsum('ijk,ij->ik',a,mu)/c
        models.append(2*ref.dot(a,h))
    return models

def probe(task):
    name,k,db,i = task
    seed = 5900100+i
    p=b.g.receiver(b.locked(name))
    bank=d.geometry(p,seed)
    labels=d.words(seed,k,100)
    x=d.waveform(p,bank,labels)
    masks = np.array([q>>p.payload for q in labels])
    turn = np.where(bank.turn[masks],1j,1.)*bank.sign[masks]
    h=f.complex_view(f.channels(seed,k,p.service.m,'rayleigh'))
    v=1/(2*p.service.bits*10**(db/10))
    noise = np.random.default_rng([46102,seed]).standard_normal((2*p.service.m,p.service.n)).T*np.sqrt(v)
    out = {}
    for r in [0,.03,.08,.15,.25]:
        tx=x.copy()
        tx.data=np.sqrt(1-r)*x.data+1j*np.sqrt(r)*np.abs(x.data)*turn.ravel()
        np.testing.assert_allclose(np.abs(tx.data),np.abs(x.data))
        y=f.iq(tx.T@h)+noise
        z,_=arr.whiten(bank,y)
        rows=arr.align(bank,z,masks)*bank.sign[masks,:,None]
        for j,values in enumerate(decode(rows,r)):
            count=0
            for q,word,soft in zip(masks,labels,values):
                suffix,_=d.query(p,bank.checks[q],soft,p.width)
                count+=suffix is not None and (int(q)<<p.payload)+suffix==word
            out[f'{r}_{j}']=count
    return out


def pilot():
    with ProcessPoolExecutor(3,initializer=b.compare.build_worker) as pool:
        for name,k,db in [('sixteen',320,-8.5),('anchor',320,-4.6),('four',320,2.)]:
            rows=list(pool.map(probe,[(name,k,db,j) for j in range(1,7)]))
            print(name,{key:round(float(np.mean([r[key] for r in rows])),2) for key in rows[0]},flush=True)



def late():
    import trial54
    rows = [r for r in trial54.read("transfer") if r['arm']=='fixed']
    rows += [r for r in trial54.read("energy") if r['arm']=='fixed' and r['db']==-4.25]
    with ProcessPoolExecutor(3,initializer=b.compare.build_worker) as pool:
        for name,k in sorted({(x['service'],x['k']) for x in rows}):
            group = [r for r in rows if (r["service"],r["k"])==(name,k)]
            data = np.array(list(pool.map(residual_probe,group)))
            print(name,k,len(data),data.sum(0),flush=True)
            result = Counter()
            for record in pool.map(residual_trials,group):
                result.update(record)
            print(name,k,dict(result),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["pilot"]:
        pilot()
    elif sys.argv[1:]==["late"]:
        late()
    else:
        opening(sys.argv[1:] or ["raw","oracle","adaptive","scale","risk","rotate","tilt","feedback","bp"])
