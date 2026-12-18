"""Finite-load prediction for Job 054. Uses isolated masks, optional first-round calibration and no operating-frame inputs."""
from dataclasses import replace
from functools import lru_cache
import numpy as np

import bench54 as b
import predict as g


@lru_cache(maxsize=8)
def draws(m,frames):
    rng = np.random.default_rng([59031,m,frames])
    size = frames,g.CAP
    return rng.gamma(m,1/m,size),rng.random(size),rng.integers(128,size=size)


def samples(plan,k,frames):
    s = plan.service
    h = plan.length
    prompt = g.quantiles(g.load(plan.payload,plan.r,h,s.m,plan.width),plan.cutoff)
    fading,mix,rank = draws(s.m,frames)
    w,e = plan.allocation()
    a = fading[:,:k]*e[np.searchsorted(w.cumsum(),mix[:,:k])]
    tolerance = (2*s.m/h)*a/prompt[rank[:,:k]]
    return tolerance,a


def fit(plan,k,db,first,frames=4096):
    """Interference multiplier matching first-pass yield. No cancellation trajectory is used."""
    strength,a = samples(plan,k,frames)
    d = plan.service.n-plan.quiet
    v = 10**(-db/10)/plan.service.bits
    if not (1<k<=g.CAP and 0<first<k):
        raise ValueError("Calibration needs a partially recovered frame")
    exposure = (a.sum(axis=1,keepdims=True)-a)/d
    return float(np.quantile((strength-v)/exposure,1-first/k))


def ordered(plan,k,eta=1.,frames=2048,project=True,coherent=0.):
    if eta<=0 or not 1<=k<=g.CAP or not 0<=coherent<=1:
        raise ValueError("Invalid cancellation model")
    t,a = samples(plan,k,frames)
    d = plan.service.n-plan.quiet
    v,total = g.ordered(t,a,d/eta)
    if project:
        # Charge the shrinkage at each packet's own serial turn, even if a parallel wave could remove it earlier.
        loss = np.arange(k-1,-1,-1)/d
        v *= 1.-loss
        total *= 1.-coherent*loss
    return v,total


def evaluate(plan,k,db,eta=1.,frames=2048,project=True,coherent=0.):
    v,total = ordered(plan,k,eta,frames,project,coherent)
    noise = 10**(-db/10)/plan.service.bits
    q = g.remaining(v,total,noise,plan.passes)
    threshold = (v-total)[:,(k-1)//2:].min(axis=1)
    first = v/(1.-np.arange(k-1,-1,-1)/(plan.service.n-plan.quiet)) if project else v
    return dict(first=np.mean(np.sum(first>=noise+total[:,[-1]],axis=1)),miss=np.mean(q/k),
                severe=np.mean(2*q>=k),blocked=np.mean(threshold<noise))


def frontier(v,total,passes,severe=.05):
    """Largest tolerable noise per realization to finish with strictly less than half missing."""
    frames,k = v.shape
    lo = np.zeros(frames)
    hi = np.min((v-total)[:,(k-1)//2:],axis=1).clip(min=0.)
    if not 0<severe<1 or not 1<=passes:
        raise ValueError("Invalid severity or pass budget")
    if passes<k:
        for _ in range(15):
            mid = .5*(lo+hi)
            fail = 2*g.remaining(v,total,mid,passes)>=k
            hi = np.where(fail,mid,hi)
            lo = np.where(fail,lo,mid)
    else:
        lo = hi
    return float(np.quantile(lo,severe,method="lower"))


def thresholds(plan,k,eta=1.,frames=512,severe=.05,coherent=0.):
    v,total = ordered(plan,k,eta,frames,coherent=coherent)
    allowed = plan.service.target-g.collisions(plan.j,k)
    lo,hi = 0.,v[:,-1].max()
    for _ in range(16):
        mid = .5*(lo+hi)
        if g.remaining(v,total,mid,plan.passes).mean()<=allowed*k:
            lo = mid
        else:
            hi = mid
    mean = lo
    tail = frontier(v,total,plan.passes,severe)
    return np.array([-10*np.log10(plan.service.bits*n) if n>0 else np.inf for n in (mean,tail)])


def multipliers(arm):
    import trial54 as t
    rows = t.read('directions')
    out = {}
    for name in ('four','anchor','sixteen'):
        group = [r for r in rows if r['service']==name and r['arm']==arm and r['k']==320]
        p = g.receiver(b.locked(name))
        out[p.service.m] = fit(p,320,group[0]['db'],np.mean([r['first'] for r in group]))
    return out


def sweep(name,eta,frames=512):
    p = g.receiver(b.locked(name))
    # Freeze discovery, change the polar length, its matching gate and the public levels.
    choices = [replace(x,passes=p.passes,score=p.score,limit=p.limit) for x in g.candidates(p.service)]
    db = np.array([[thresholds(x,k,eta,frames) for k in g.LOADS] for x in choices])
    print(name,"multiplier",round(eta,4),"trials",frames,flush=True)
    for desc,values in [('mean',db[:,:,0]),('joint',db.max(axis=2))]:
        winner,_,loss = g.select(choices,values)
        print(desc,"winner",winner.length,winner.spread,flush=True)
        for i,x in enumerate(choices):
            if x in (p,winner) or x.length==p.length or loss[i]<loss.min()+.10:
                print(x.length,x.spread,round(loss[i],3),np.round(values[i],2),flush=True)
    return choices,db


def alternatives(name,eta,frames=1024):
    import allocation54 as alloc
    p = g.receiver(b.locked(name))
    table,lo,hi,ref,_ = alloc.solve(p,.005,projection_eta=eta)
    mix = replace(p,spread=0.,mix=table)
    print("continuum",name,table,lo,hi,alloc.db(p,ref),flush=True)
    print("finite mean / tail",np.round([thresholds(mix,k,eta,frames) for k in g.LOADS],3),flush=True)
    if name!="anchor":
        return
    choices = [replace(p,spread=x) for x in (0.,.375,.5,.625,.75,.875,1.)]+[mix]
    for factor in (.97,1.,1.03):
        a = factor*eta
        both = np.array([[max(thresholds(x,k,a,frames)) for k in g.LOADS] for x in choices])
        _,_,loss = g.select(choices,both)
        print("sensitivity",a,"heavy",both[:,-1].round(3),"regret",loss.round(3),flush=True)


def projection_check(etas,names):
    import trial54 as t
    for panel in names:
        arm = "fixed" if panel=="transfer" else "adaptive"
        rows = t.read(panel)
        errors = []
        for name,k,db in t.settings(panel)[2]:
            mod = [r for r in rows if (r['service'],r['k'],r['db'],r['arm'])==(name,k,db,arm)]
            p = t.design(name,arm)
            observed = np.mean([[r["miss"]/k,2*r["miss"]>=k] for r in mod],axis=0)
            forecasts = [evaluate(p,k,db,etas[p.service.m],coherent=x) for x in (0.,.5,1.)]
            forecast = np.array([[x["miss"],x["severe"]] for x in forecasts])
            print(panel,name,k,db,observed.round(3),forecast.ravel().round(3),flush=True)
            errors.append(np.abs(forecast-observed))
        print(panel,"MAE at 0, 1/2, 1",np.round(100*np.mean(errors,axis=0),3),flush=True)


def validate(etas):
    import trial54 as t
    errors = []
    for panel,arm in [('transfer','fixed'),('energy','fixed'),('installed','guarded'),('confirm','adaptive')]:
        rows = t.read(panel)
        for name,k,db in t.settings(panel)[2]:
            mod = [r for r in rows if (r['service'],r['k'],r['db'],r['arm'])==(name,k,db,arm)]
            p = t.design(name,arm)
            observed = np.mean([[r['miss']/k,2*r['miss']>=k] for r in mod],axis=0)
            print(panel,name,k,db,len(mod),np.round(observed,4),end=" ")
            predictions = []
            for eta,project in [(1.,False),(etas[p.service.m],False),(etas[p.service.m],True)]:
                stats = evaluate(p,k,db,eta,project=project)
                predictions.append([stats["miss"],stats["severe"]])
                print(np.round(predictions[-1],4),end=" ")
            if panel=="confirm":
                errors.append(np.abs(np.asarray(predictions)-observed))
            print(flush=True)
    print("Mean absolute errors in points, columns miss/severe",np.round(100*np.mean(errors,axis=0),3))


def opening(seed):
    """Price discovery at full load on separate synthetic frames. Stop after a single ordinary pass."""
    import trial54 as t
    import service54 as radio
    out = []
    for name,db,arms in [("four",2.,["finish","revised"]),("anchor",-4.6,["finish","middle","compact"]),
                         ("dense",-3.5,["finish","revised"]),("sixteen",-8.5,["finish"])]:
        bank = None
        for arm in arms:
            p = replace(t.design(name,arm),passes=1)
            if bank is None or bank.sites.shape[1]!=p.length:
                bank = radio.geometry(p,seed)
            book = replace(bank,energy=radio.energy(p))
            obs,labels,_ = radio.transmit(p,book,seed,320,db)
            result,_ = radio.run(obs,combine="adaptive")
            out.append((name,arm,db,len(set(labels)&set(result))))
    return out


def calibration(read=False):
    import json
    import trial54 as t
    from concurrent.futures import ProcessPoolExecutor
    dest = b.compare.f.OUT/"close"/"geometry.json"
    if not read:
        dest.parent.mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(2,initializer=b.compare.build_worker) as pool:
            counts = list(pool.map(opening,range(5930001,5930017)))
        dest.write_text(json.dumps(counts))
    counts = json.loads(dest.read_text())
    if len(counts)!=16:
        raise ValueError("Incomplete first-pass calibration")
    for col in zip(*counts,strict=True):
        (name,arm,db), = {(n,a,x) for n,a,x,c in col}
        p = t.design(name,arm)
        y = np.array([r[-1] for r in col])
        eta = fit(p,320,db,y.mean())
        k,v = {"four":(320,3.),"anchor":(320,-4.55),"sixteen":(320,-8.65),"dense":(310,-4.)}[name]
        z = evaluate(p,k,v,eta,coherent=.5)
        print(name,arm,"first, SE, eta, forecast miss and severe",np.round(
              [y.mean(),y.std(ddof=1)/np.sqrt(len(y)),eta,z["miss"],z["severe"]],4),flush=True)


if __name__=='__main__':
    import sys
    b.compare.build_worker()
    if sys.argv[1:2]==["calibrate"]:
        calibration(read=sys.argv[2:]==["--read"])
        raise SystemExit
    etas = multipliers("adaptive")
    if sys.argv[1:2]==["check"]:
        projection_check(etas,sys.argv[2:])
        raise SystemExit
    if not sys.argv[1:]:
        validate(etas)
    for name in sys.argv[1:]:
        eta = etas[b.locked(name).service.m]
        sweep(name,eta)
        alternatives(name,eta)

