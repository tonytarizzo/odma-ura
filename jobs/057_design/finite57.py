"""Design-time finite-pass SIC model. The receiver sees none of these draws."""
import ctypes
from dataclasses import replace
from functools import lru_cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from study57 import g, prior, job
from reliability import allowance, limits
from risk import install


@lru_cache
def kernel():
    with TemporaryDirectory() as tmp:
        lib = Path(tmp)/"ranks.so"
        subprocess.run([os.environ.get("CXX","c++"),"-O3","-fPIC","-shared",Path(__file__).with_name("ranks.cpp"),"-o",lib],
                       check=True)
        fn = ctypes.CDLL(str(lib)).rank_limits
        fn.argtypes = [ctypes.c_int]*3+[np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")]*3
        fn.restype = None
        return fn


def thresholds(strength,charge,passes):
    if (type(passes)!=int or strength.ndim!=2 or strength.shape!=charge.shape or not 1<=strength.shape[1]<=320 or
            not 1<=passes<=320 or not np.isfinite(strength).all() or not np.isfinite(charge).all() or np.any(charge<0)):
        raise ValueError("Invalid finite-pass problem")
    order = np.argsort(strength+charge,axis=1)
    t = np.ascontiguousarray(np.take_along_axis(strength+charge,order,axis=1),dtype=float)
    cost = np.ascontiguousarray(np.take_along_axis(charge,order,axis=1).cumsum(1),dtype=float)
    result = np.empty_like(t)
    kernel()(*t.shape,passes,t,cost,result)
    return result


@lru_cache(maxsize=8)
def draws(m,frames,seed):
    rng = np.random.default_rng([578101,seed,m])
    shape = frames,320
    return rng.gamma(m,1/m,shape),rng.random(shape),rng.integers(128,size=shape)


def forecast(plan,loads,etas,targets,frames=512,seed=1):
    h,m = plan.length,plan.service.m
    gain,u,index = draws(m,frames,seed)
    q = g.quantiles(g.load(plan.payload,plan.r,h,m,plan.width),plan.cutoff)
    w,p = plan.allocation()
    power = gain*p[np.searchsorted(w.cumsum(),u)]
    strength = (2*m/h)*power/q[index]
    pred = np.empty((len(etas),len(loads),len(targets)))
    for j,k in enumerate(loads):
        allowed = np.asarray(targets)-g.collisions(plan.j,k)
        if np.any(allowed<=0):
            raise ValueError("Target below the one-answer collision cost")
        for i,eta in enumerate(etas):
            charge = eta*power[:,:k]/(plan.service.n-plan.quiet)
            y = thresholds(strength[:,:k],charge,plan.passes)
            # N0 equal to a rank limit still passes. Allow exactly floor(alpha * size) misses.
            idx = np.floor(allowed*y.size).astype(int)
            n0 = np.partition(y.ravel(),idx)[idx]
            pred[i,j] = np.where(n0>0,-10*np.log10(plan.service.bits*np.maximum(n0,1e-20)),np.inf)
    return pred


def menu(base):
    yield "original",base
    for spread in (0.,.375,.5,.625,.75,.875,1.,1.25,1.5,1.75,2.):
        p = replace(base,spread=spread)
        if spread!=base.spread and max(p.allocation()[1])*256/p.length<=3.:
            yield f"spread{spread:g}",p
    for i in (15,16,17,18,19,20,22,24,26,28,30,32,34,36,38):
        u = i/40
        if (2-u)*256/base.length<=3.:
            yield f"split{u:g}",install(base,(.5,.5),(u,2-u))
    if base.service.m==8 and base.service.bits==100 and base.service.n==3200:
        yield "linear",replace(base,spread=0.,mix=((8356,.85),(12097,.9),(12315,1.2)))


def rank(base,capacity,target,frames=1024,seed=1):
    if not (type(capacity)==int and 1<=capacity<=320 and base.service.m>=4 and target in (.10,.05,.02)):
        raise ValueError("Expected an array service with capacity 1–320 and target .10, .05 or .02")
    if target==.02:
        base = replace(base,r=19)
        base = replace(base,allowance=allowance(base,target))
    reserve = .005 if target==.02 else .02
    if limits(base,320,base.allowance)[0]>reserve:
        raise ValueError("Verification allowance exceeds the reserved false fraction")
    if target<=reserve+g.collisions(base.j,capacity):
        raise ValueError("No miss budget left")
    choices = dict(menu(base))
    score = np.array([forecast(p,(capacity,),(.90,.94,.97),(target-reserve,),frames,seed)[:,0,0] for p in choices.values()])
    if not np.isfinite(score).all(1).any():
        raise ValueError("No common power table reaches this modelled service")
    regret = (score-score.min(0)).max(1)
    return sorted(zip(choices,choices.values(),regret,score),key=lambda row:row[2])


def recommend(base,capacity,target,frames=1024):
    """Minimise the largest capacity regret over both independent design populations and all three multipliers."""
    a,b = (rank(base,capacity,target,frames,seed) for seed in (1,2))
    other = {name:loss for name,_,loss,_ in b}
    pool = sorted([(name,p,max(loss,other[name])) for name,p,loss,_ in a],key=lambda x:x[2])
    incumbent = "spread0.375" if target==.02 and base.spread==.75 else "original"
    name,plan,value = next((r for r in pool if r[0]==incumbent and r[2]<=pool[0][2]+.03),pool[0])
    return plan,dict(choice=name,regret=float(value),shortlist=[(n,round(float(v),4)) for n,_,v in pool[:4]])


def verify():
    import receiver57
    from choose import reference
    for key in prior.RULE:
        if key[2]<4:
            continue
        main = "finite" if key in ((100,3200,4),prior.ANCHOR,(128,3200,8)) else "new"
        cases = [(320,.05 if key[2]==50 else .1,main)]
        if key==prior.ANCHOR:
            cases.append((320,.02,"strict"))
        if key in ((100,3200,4),(128,3200,8)):
            cases.append((200,.1,"limited"))
        base = reference(key)
        for capacity,target,arm in cases:
            p,d = recommend(base,capacity,target)
            print(key,capacity,target,arm,d,flush=True)
            if p!=receiver57.plan(key,arm):
                raise ValueError(f"Frozen PBS plan differs for {key}, {arm}")


if __name__=="__main__":
    from argparse import ArgumentParser
    from choose import reference
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("service",nargs="*",type=int)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--capacity",type=int,default=320)
    parser.add_argument("--target",type=float,default=.1)
    args = parser.parse_args()
    job.compare.build_worker()
    if args.verify:
        verify()
    else:
        if len(args.service)!=3:
            parser.error("Supply message bits, complex uses, receive antennas")
        p,d = recommend(reference(tuple(args.service)),args.capacity,args.target)
        print(d,p,p.allocation(),sep="\n")
