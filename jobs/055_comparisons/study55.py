"""Job 055. One frozen installation and source per frame, reused over receivers and energies."""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from common import ROOT, score, s
import bench54
import final54
import li
import paper
import predict as g
import yan

HERE = Path(__file__).resolve().parent
OUT = ROOT/"results/dec55/cluster"
# (B, n, M) -> (coded signs, power spread). Recompute with check_designs, never with test frames.
RULE = {
    (100,3200,4):(256,2.), (100,3200,8):(256,.75), (100,3200,12):(256,0.),
    (100,3200,16):(256,0.), (100,3200,50):(256,0.), (100,4000,8):(256,0.),
    (100,6400,8):(256,0.), (64,3200,8):(128,0.), (128,3200,8):(512,1.25), (100,30000,1):(512,0.),
}
ANCHOR = (100,3200,8)
SINGLE = (100,30000,1)


def release():
    files = [HERE/name for name in ("study55.py","common.py","li.py","soft.py","yan.py","gf64.py","gf64.cpp","payload55.py")]
    digest = sha256(final54.release().encode())
    for path in files:
        digest.update(path.name.encode()+sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@lru_cache
def design(key,arm):
    if arm not in ("fixed","rule"):
        raise ValueError(arm)
    service = g.Service(*key)
    h,spread = RULE[ANCHOR if arm=="fixed" else key]
    # Both use the same analytic dimension-dependent detection gate and receiver budget.
    return replace(final54.design("anchor","final"), service=service, length=h, spread=spread,
                   quiet=109 if arm=="fixed" else round(service.n*1024/30000), cutoff=g.gate(service.m,h),
                   score="energy" if service.m==1 else "scatter", passes=20 if service.m in (1,50) else 32)


def check_designs():
    for key,pair in RULE.items():
        plan,_,_ = g.recommend(g.Service(*key))
        if (plan.length,plan.spread)!=pair:
            raise ValueError((key,plan,pair))
        print(key,pair,flush=True)


@dataclass(frozen=True)
class Panel:
    name: str
    key: tuple
    k: int
    frames: int
    first: int
    public: int
    grid: dict
    old: str = ""

    def seeds(self,i):
        j = i*2 if self.name=="unit300" else i
        return self.first+j,self.public+j

    @property
    def local(self):
        return self.real or self.name in ("load10","load50")

    @property
    def real(self):
        return self.name.startswith("unit")


def panels():
    # Add only missing energies. Prior 054 and paired local 055 rows are read on the laptop, never required on PBS.
    extra = {
        10:  ([-4.,-3.,-2.],[-7.,-6.3,-5.8,-5.4,-5.,-4.4,-3.5,-2.,0.],[-7.,-5.,-4.,-3.,-2.,0.,3.]),
        50:  ([-4.3,-3.7,-2.8],[-6.5,-5.9,-5.6,-5.3,-5.,-4.4,-3.8,-3.,-2.],[-6.,-5.,-4.5,-4.,-3.5,-3.,-2.,0.,3.]),
        100: ([-4.3,-3.8,-3.],[-4.4,-3.9,-3.4,-2.6],[1.,3.,6.,10.]),
        150: ([-4.2,-3.7,-3.],[-4.,-3.5,-3.,-2.],[-5.,-3.,-1.,1.,3.,6.,9.,12.]),
        200: ([-4.1,-3.6,-3.],[-3.7,-3.2,-2.7,-1.7],[-5.3,-2.,1.,5.,12.]),
        250: ([-3.6,-3.2,-2.7],[-3.2,-2.7,-2.2,-1.4],[-5.,-2.,1.,5.,12.]),
        300: ([-3.6,-3.3],[-1.7,-1.2,-.5,.5],[-5.,-2.,1.,5.,12.]),
        320: ([-3.6,-3.3,-3.,-2.5],[-3.,-2.4,-2.,-1.6,-1.2,-.6,0.,1.,2.],[-5.,-2.,1.,5.,12.]),
    }
    for j,(name,k,count,_) in enumerate(final54.panels()):
        if name=="anchor" and k:
            rule,pilot,soft = extra[k]
            yield Panel(f"load{k}",ANCHOR,k,count,5970001+j*100,5980001,dict(rule=rule,pilot=pilot,li=soft),"anchor")
        if name=="large" and k==200:
            yield Panel("m50k200",(100,3200,50),200,count,5970001+j*100,5980001,
                        dict(rule=[-13.25],pilot=[-13.1,-11.8],fixed=[-13.3,-12.8,-12.4,-12.,-11.6,-11.],
                             li=[-14.,-12.,-10.,-8.,-5.,0.,6.]),"large")

    yield Panel("m16k100",(100,3200,16),100,18,6001001,6003001,
                dict(fixed=[-10.,-9.5,-9.,-8.6,-8.2,-7.8,-7.],pilot=[-10.,-9.,-8.5,-8.,-7.6,-7.2,-6.5]),"li16")
    # Common draws across the other service slices at each load. Each curve is fixed before the first draw.
    for k in (100,200):
        for m,ours,pilot,soft in [
            (4,[-3,-1,1,3,5,8,12],[-4,-2,0,2,4,7,12],[-3,0,3,6,12]),
            (12,[-8.8,-8.2,-7.8,-7.4,-7,-6.5,-5.7],[-8.5,-7.8,-7.3,-6.8,-6.3,-5.6,-4.5],[-8,-6.5,-5.5,-4.5,-3,-1,2,8]),
            (16,[-10,-9.5,-9,-8.6,-8.2,-7.8,-7],[-9.5,-9,-8.5,-8,-7.5,-7,-6],[-8,-6,-4,-2,0,4,10]),
            (50,[-13.8,-13.3,-12.9,-12.5,-12.1,-11.6,-11],[-13.7,-13.1,-12.7,-12.3,-11.9,-11.4],
             [-14,-13,-12,-11.5,-11,-10.5,-10,-9,-8]),
        ]:
            if (m,k) in ((16,100),(50,200)):
                continue
            yield Panel(f"m{m}k{k}",(100,3200,m),k,8,6100001+k,6110001,dict(fixed=ours,rule=ours,pilot=pilot,li=soft))
    # Low-load slice where discovery can succeed, paired with the high-load stress below.
    for name,bits,n in [("n4000",100,4000),("n6400",100,6400),("b64",64,3200),("b128",128,3200)]:
        ours = [-7.4,-6.7,-6.2,-5.8,-5.3,-4.6,-3.7,-2.6]
        yield Panel(name+"k100",(bits,n,8),100,8,6100101,6110001,dict(fixed=ours,rule=ours,
                    pilot=[-7,-6,-5.5,-5,-4.5,-4,-3.5,-2.6,-1],li=[-6,-5,-4,-3,-2,-1,1,4,9]))
    for n in (4000,6400):
        ours = [-7.3,-6.7,-6.2,-5.8,-5.4,-5,-4.4,-3.6,-2.8]
        yield Panel(f"n{n}",(100,n,8),200,10,6100201,6110001,dict(fixed=ours,rule=ours,
                    pilot=[-6.5,-5.9,-5.4,-5,-4.5,-4,-3.4,-2.6],li=[-6,-3,0,4,10]))
    for bits in (64,128):
        ours = [-7,-6,-5.5,-5,-4.5,-4,-3,-2,0] if bits==64 else [-6,-5,-4,-3,-2,-1,1,4,8]
        yield Panel(f"b{bits}",(bits,3200,8),200,10,6100201,6110001,dict(fixed=ours,rule=ours,
                    pilot=[-6,-5,-4,-3,-2,-1,0,2,5],li=[-5,-2,1,5,12]))

    for k in (100,200,300):
        old = k==300
        grid = [7,8.5,9.5,10.5,12,14,16,18,21]
        yield Panel(f"single{k}",SINGLE,k,24 if old else 8,6011001 if old else 6120001+k,6013001 if old else 6130001,
                    dict(fixed=grid,rule=[12,14,16,18,21] if old else grid,li=[6,10,15,21],
                         pilot=grid,yan=[14.5,16,18,21] if old else grid),"yan" if old else "")
    for k in (10,100,300):
        seed = 5150001 if k==300 else 6140001+k
        yield Panel(f"unit{k}",SINGLE,k,6,seed,seed,dict(li=[0,2.8,3,3.4,6,12]),"real" if k==300 else "")


def run(scenario, *, arm, k=None, n0=None):
    """Keep simulation truth out of the receiver. Only the pilot reconstruction gets explicit K and N0."""
    if arm in ("fixed","rule"):
        return s.run(scenario,**(final54.receiver("final") if scenario.design.service.m>1 else {}))
    if arm=="pilot":
        return paper.run(scenario,k=k,n0=n0)
    if arm=="li":
        small = scenario.y.shape[1]<16
        _,meta = li.run(scenario,scalar=small,step=.7 if small else 1.)
        return Counter(meta["ca"]),meta
    if arm=="yan":
        _,meta = yan.run(scenario)
        return Counter(meta["verified"]),meta
    raise ValueError(arm)


def li_stats(meta,words,bits):
    shift = bits-32
    pilots = set(meta["ids"])
    pairs = {w>>shift for w in words}
    def hits(rows):
        return sum(any((p<<16|int(j)) in pairs for j in opts) for p,opts in zip(meta["ids"],rows))
    return dict(detected=len(pilots & {w>>(shift+16) for w in words}),kept=hits(meta["coarse"]),
                selected=hits([[o] for o in meta["joint"]]),candidates=len(pilots))


def bank(panel,arm,public):
    bits,n,m = panel.key
    if arm=="li":
        return li.bank(public,bits=bits,n=n,real=panel.real)
    if arm=="pilot":
        return paper.geometry(public,m=50 if m==50 else 8,n=n,fraction=.30 if m==50 else .25)
    if arm=="yan":
        return yan.bank(public)
    return s.geometry(design(panel.key,arm),public)


def decision(panel,arm,b,seed,db):
    bits,n,m = panel.key
    k = panel.k
    params = {}
    if arm=="li":
        frame,words = li.transmit(b,seed,k,db,m)
    elif arm=="pilot":
        if bits!=100:
            import payload55
            return payload55.decision(b,seed,k,db,bits,m)
        frame,words,n0 = paper.transmit(b,seed,k,db,m)
        params = dict(k=k,n0=n0)
    elif arm=="yan":
        frame,words = yan.transmit(b,seed,k,db)
    else:
        frame,words,_ = s.transmit(design(panel.key,arm),b,seed,k,db)
    t = perf_counter()
    out,meta = run(frame,arm=arm,**params)
    stats = dict(seconds=perf_counter()-t)
    if arm=="li":
        stats.update(li_stats(meta,words,bits))
        if panel.real:
            top = set(li.coarse(frame,np.ones((1,1)),"magnitude")[0])
            stats["eligible"] = sum(((w>>(bits-32))&65535) in top for w in words)
    else:
        rounds = meta["history"] if arm=="yan" else meta["rounds"]
        first = list(out)[:rounds[0][1]] if rounds else []
        stats.update(first=len(set(first)&set(words)),passes=len(rounds))
        if arm=="pilot":
            stats.update(detected=len(set(meta["detected"]) & {w>>85 for w in words}))
        elif arm!="yan":
            stats.update(exhausted=int(meta["exhausted"]),veto=int(meta["veto"]))
    return sorted(out),stats
