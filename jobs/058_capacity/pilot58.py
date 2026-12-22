"""Local paired tests with simulation truth kept outside both receivers. Redirect stdout to JSONL."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

import grid58 as g
import grid57


def gaussian(tmp,mode):
    import gm58 as m
    import pair58
    m.setup(tmp)
    if mode=="alternate":
        for base,points in [(89100000,((150,.75),(200,1.77))),(89400000,((150,.65),(200,1.95)))]:
            for k,db in points:
                for i in range(12):
                    seed = base+100*k+i
                    obs,truth,_ = m.transmit(m.geometry(seed,compact=True),seed,k,db)
                    start = perf_counter()
                    out,meta = pair58.decode(obs,refresh=True)
                    yield result(i,k,seed,seed,mode,db,truth,out,meta,start)
        return
    repeats = {"reference":[(89100000,12)],"restart":[(89600000,16)],"stability":[(89400000,12),(89600000,16)]}
    if mode in ("midpoint","matched"):
        repeats[mode] = ([(89100000,12)] if mode=="midpoint" else []) + repeats["stability"]
    if mode in repeats:
        for base,n in repeats[mode]:
            for k in (150,200):
                if mode=="reference":
                    xs = (.55,.75,.9,.98,1.05,1.15,1.25,1.4,1.65,1.9) if k==150 else (1.45,1.6,1.77,1.85,1.95,2.15,2.4,2.8)
                    grid = dict(author=xs)
                elif mode=="matched":
                    grid = dict(author=(.75,1.05) if k==150 else (1.95,2.05))
                else:
                    xs = {"restart":{150:(.65,),200:(1.85,)}, "stability":{150:(.65,.75),200:(1.95,)},
                          "midpoint":{150:(.70,),200:(2.05,)}}
                    if mode=="midpoint" and k==200 and base==89100000:
                        continue
                    grid = dict.fromkeys(("coupled","resumed"),xs[mode][k])
                first = base+100*k
                panel = g.Panel(f"g{k}",(100,30000,1),k,n,first,first,grid,"compact")
                for i in range(n):
                    seed,bank = panel.seeds(i)
                    for r in m.campaign(panel,seed,tmp):
                        if r["arm"] in grid:
                            yield dict(i=i,k=k,seed=seed,bank=bank,**r)
        return
    def independent(x,table):
        return np.zeros_like(x),np.zeros_like(x),np.zeros(len(x))

    if mode=="ablate":
        cases = {100:dict(pre=(.4,)),150:dict.fromkeys(("pre","independent","no_retry"),(.75,.98))}
    elif mode=="light":
        cases = {k:dict(coupled=(-.1,.05,.15,.25,.4,.55,.75)) for k in (50,100)}
    else:
        cases = {50:dict.fromkeys(("log13","coupled"),(.25,)),100:dict.fromkeys(("log13","coupled"),(.4,)),
                 150:dict(log13=(.75,.98,1.15,1.35,1.6,1.9,2.2),coupled=(.45,.55,.65,.75,.85,.98,1.15)),
                 200:dict(log13=(1.77,2.15),coupled=(1.77,1.84,1.92,2.02,2.15))}
    for i in range(16 if mode=="light" else 12):
        for k,arms in cases.items():
            seed = (81000000 if mode=="light" else 89100000)+100*k+i
            book = m.geometry(seed,compact=True)
            for name,xs in arms.items():
                for db in xs:
                    obs,truth,_ = m.transmit(book,seed,k,db)
                    start = perf_counter()
                    if name=="log13":
                        out,meta = m.run(obs,soft=True)
                    elif name=="independent":
                        with patch.object(pair58,"feedback",independent):
                            out,meta = pair58.run(obs)
                    else:
                        out,meta = pair58.run(obs,review=name!="pre",retry=name!="no_retry")
                    row = result(i,k,seed,seed,name,db,truth,out,meta,start)
                    yield row
                    if name=="coupled" and k>=150 and db>=.55:
                        start = perf_counter()
                        out,meta = pair58.resume(obs,out,meta)
                        yield result(i,k,seed,seed,"resumed",db,truth,out,meta,start-row["seconds"])


def result(i,k,seed,bank,arm,db,truth,out,meta,start):
    elapsed = perf_counter()-start
    miss,false = sum(w not in out for w in truth),(out-Counter(truth)).total()
    if out.total()!=len(out) or len(out)>320:
        raise ValueError("Invalid list")
    return dict(i=i,k=k,seed=seed,bank=bank,arm=arm,db=db,seconds=elapsed,action=list(out),miss=miss,false=false,
                combined=miss/k+false/max(1,len(out)),**meta)


def stages(mode):
    panels = {p.name:p for p in [*grid57.ablations(),*g.arrays(),*g.anchor()]}
    p = panels["steps8"]
    if mode=="replay":
        bands = {"flat":(-4.9,-4.75,-4.6,-4.4),"new":(-5.1,-4.9,-4.75,-4.6)}
        return 24,[(p,arm,x,("adaptive",)) for arm,xs in bands.items() for x in xs]
    if mode=="cost":
        return 6,[(p,arm,x,("adaptive","profile","always")) for arm,x in (("flat",-4.75),("flat",-4.6),("new",-4.9))]
    if mode=="fresh":
        n,base = 8,89200000
        cases = [(0,"steps8","flat",-4.75),(2,"steps8","new",-4.9),(3,"m4k320","split",2.),
                 (4,"steps8","flat",-4.6),(10,"steps8","strict",-4.1)]
    else:
        n,base = 6,89300000
        cases = [(8,"m4k200","split",.7),(9,"m4k100","split",.3),(21,"m8k100","new",-5.65),
                 (24,"m8k100","flat",-6.),(25,"m8k200","flat",-5.75),(26,"m8k10","flat",-6.)]
    tasks = []
    for offset,name,arm,x in cases:
        first = base+offset*100
        panel = replace(panels[name],first=first,public=first+5000,repeats=2)
        tasks.append((panel,arm,x,("base","adaptive")))
    return n,tasks


def opening(a,ad,p,arm,db,i):
    """Opening opportunities only. This diagnostic uses the simulated channel and true placements."""
    s,arr = a.s,ad.arr
    seed,public = p.seeds(i)
    plan = a.plan(p.key,arm)
    bank = s.geometry(plan,public)
    obs,truth,_ = s.transmit(plan,bank,seed,p.k,db)
    code = s.code(plan.payload,plan.r,plan.length)
    masks = np.array([w>>plan.payload for w in truth])
    h = s.f.channels(seed,p.k,p.key[2],"rayleigh")
    z,w = arr.whiten(bank,obs.y)
    channel = (h@w)*np.sqrt(bank.energy[masks,None]/plan.length)
    informed = 2*bank.sign[masks]*np.einsum("nij,nj->ni",arr.align(bank,z,masks),channel)
    ids,strength,_ = s.f.screen(bank,obs.y,plan.limit,scatter=True)
    ranked = ids[strength>=plan.cutoff]
    original,refined,raw = ad.directions(plan,bank,z,ranked)

    def recover(prefixes,soft,depths=None):
        labels = set()
        for q,x in zip(prefixes,soft,strict=True):
            data,_ = ad.shortlist(x,code,s.paths,32,depths) if depths else s.paths(x,code,32)
            suffix,_ = s.verify(plan,bank.checks[q],data)
            if suffix is not None:
                labels.add((int(q)<<plan.payload)|suffix)
        return labels.intersection(truth)

    active = set(ranked)
    eligible = {w for w in truth if w>>plan.payload in active}
    oracle = recover(masks,informed)
    base = recover(ranked,original)
    views = [ad.Views(x,y,r) for x,y,r in zip(original,refined,raw)]
    dual = recover(ranked,views,(64,64))
    same = recover(ranked,views,(16,16))
    wide = recover(ranked,views,(128,0))
    return dict(seed=seed,bank=public,arm=arm,db=db,eligible=len(eligible),base=len(base),dual=len(dual),
                same=len(same),wide=len(wide),refined=len(recover(ranked,refined)),
                oracle=len(oracle),outside=len(oracle-eligible),extra=len(oracle-dual))


def arrays(tmp,mode):
    import arrays58 as a
    import adaptive58 as ad
    a.t.job.pbs.build(tmp)
    if mode=="opening":
        four = next(p for p in g.arrays() if p.name=="m4k320")
        eight = next(p for p in grid57.ablations() if p.name=="steps8")
        for i in range(6):
            for p,arm,x,j in ((four,"refit",3.,2*i),(four,"split",3.,2*i),(eight,"flat",-4.75,3*i),(eight,"new",-4.75,3*i)):
                yield opening(a,ad,p,arm,x,j)
        return
    n,tasks = stages(mode)
    for i in range(n):
        for p,arm,db,policies in tasks:
            seed,public = p.seeds(i)
            plan = a.plan(p.key,arm)
            bank = a.s.geometry(plan,public)
            obs,truth,_ = a.s.transmit(plan,bank,seed,p.k,db)
            for policy in policies:
                start = perf_counter()
                out,meta = a.run(obs,arm=arm) if policy=="base" else ad.run(obs,policy=policy)
                if meta["spent"]>plan.allowance+1.e-8:
                    raise ValueError("Over budget")
                yield dict(result(i,p.k,seed,public,arm,db,truth,out,meta,start),policy=policy,m=p.key[2])


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    real = ("light","gaussian","ablate","reference","restart","stability","midpoint","matched","alternate")
    cli.add_argument("mode",choices=real+("replay","cost","fresh","transfer","opening"))
    mode = cli.parse_args().mode
    with TemporaryDirectory() as tmp:
        experiment = gaussian if mode in real else arrays
        for row in experiment(Path(tmp),mode):
            print(json.dumps(row,allow_nan=False,default=lambda x:x.item()),flush=True)
