"""Run the older Gaussian stack in its own interpreter. Several prior jobs use the same module names."""
from collections import Counter
from copy import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from grid57 import HERE, PAPER, Panel


def tin(frame,stable,sc):
    """Same transmitter and blind meter, ordinary shortlist interference variance and CRC-SIC."""
    obs,raw,_,meter = stable.project(frame)
    m,y = obs.model,obs.y.copy()
    code = copy(m.code)
    if sc:
        code.list_size = 1
    count = int(np.clip(np.rint(raw),0,320))
    labels,rounds = [],[]
    for _ in range(36):
        width = min(320-len(labels),max(0,count-len(labels))+6)
        if width<=0:
            break
        rank = np.abs(y)[m.positions].sum(1)
        ids = np.argsort(-rank,kind="stable")[:width+5]
        var = np.bincount(m.positions[ids].ravel(),weights=(m.amplitudes[ids]**2).ravel(),minlength=len(y))
        old = len(labels)
        for p in ids:
            idx,a = m.positions[p],m.amplitudes[p]
            llr = 2*a*y[idx]/(obs.noise_var+var[idx]-a*a)
            llr[0] = 1024.
            data,_ = code.decode_list(llr)
            if len(data):
                w = m.word(p,data[0])
                if w not in labels:
                    labels.append(w)
                    y[idx] -= m.symbols(w)[1]
                    var[idx] -= a*a
            if len(labels)-old>=width:
                break
        rounds.append(len(labels)-old)
        if not rounds[-1]:
            break
    ok = stable.blind.certificate(frame.model,frame.y,Counter(labels))
    return labels if ok else [],dict(raw=raw,vhat=meter["vhat"],passes=len(rounds))


def gaussian(panel,seed,tmp):
    sys.path.insert(0,str(HERE.parent/"053_joint"))
    import load53 as old
    from panels53 import stable
    old.install(tmp)
    model,_ = old.bank(panel.k,old.BASE,seed)
    start = perf_counter
    for db in panel.grid["joint"]:
        obs,truth = old.radio.transmit(model,0,seed,panel.k,db)
        frame = old.Frame(model,obs.y)
        tic = start()
        action,info = stable.run(frame,method="diverse")
        elapsed = start()-tic
        meter = dict(raw=info["initial"],noise=info["vhat"]/obs.noise_var)
        yield "primary",db,list(Counter(dict(info["entry"])).elements()),elapsed-info["extra_seconds"],meter
        yield "retry",db,list(action.elements()),elapsed,meter
        fire = old.joint53.shortage(frame,action,"target")
        pool = Counter(dict(info["entry"])) | Counter(dict(info.get("alternative",[])))
        modes = {"joint":"target"}
        if "peel" in panel.grid:
            modes.update(signs="target-control",reopen="target-release")
        for arm,mode in modes.items():
            tic = start()
            out,detail = old.joint53.extend(frame,action,pool,mode=mode) if fire else (action,{})
            yield arm,db,list(out.elements()),elapsed+start()-tic,dict(meter,trigger=fire,selected=detail.get("selected",False))
    for arm in ("peel","tin","sc"):
        for db in panel.grid.get(arm,()):
            obs,truth = old.radio.transmit(model,0,seed,panel.k,db)
            frame = old.Frame(model,obs.y)
            tic = start()
            if arm in ("tin","sc"):
                result,meta = tin(frame,stable,arm=="sc")
            else:
                action,info = stable.run(frame,method="peel")
                result,meta = list(action.elements()),{}
            yield arm,db,result,start()-tic,meta
    if "dec38" in panel.grid:
        bank = old.curves.make_bank(seed)
        for db in panel.grid["dec38"]:
            r = old.curves.evaluate(bank,seed,panel.k,round(db*100),"dec24")
            yield "dec38",db,list(Counter(dict(r["action"])).elements()),r["seconds"],dict(estimate=r["estimate"])


def author(panel,seed,tmp):
    sys.path.insert(0,str(HERE.parent/"052_blind_noise"))
    import groups as m
    m.OUT = tmp
    m.scl.BINARY = tmp/"min.so"
    m.build()
    k = panel.k
    prefix,n,levels,_ = PAPER[k]
    model = m.ODMAPolarBaseline(100,30000,seed,prefix_bits=prefix,code_length=n,power_levels=levels)
    code = model.polar
    code.information = m._RELIABILITY[m._RELIABILITY<n][-code.k:]
    j = np.arange(1,model.num_patterns+1)/model.num_patterns
    if len(levels)>1:
        index = (j>=.5).astype(int) if len(levels)==2 else np.where(j<1/3,0,np.where(j>2/3,2,1))
        model.pattern_energy = np.array(levels)[index]
    bits = np.random.default_rng([46101,seed]).integers(2,size=(k,100),dtype=np.uint8)
    x = model.encode(bits).sum(0)
    z = np.random.default_rng([46102,seed]).standard_normal(30000)
    for db in panel.grid["author"]:
        v = 1/(200*10**(db/10))
        y = x+z*np.sqrt(v)
        tic = perf_counter()
        out,rounds = m.decode(model,y,k,v,"adapt" if len(levels)==1 else "groups")
        elapsed = perf_counter()-tic
        meta = dict(passes=len(rounds),opening=rounds[0])
        yield "author",db,out,elapsed,meta
        yield "capped",db,out[:k],elapsed,meta


if __name__=="__main__":
    task,seed = json.loads(sys.stdin.read())
    panel = Panel(**task)
    with TemporaryDirectory() as tmp:
        fn = gaussian if panel.kind=="gaussian" else author
        with open(sys.argv[1],"w") as f:
            json.dump(list(fn(panel,seed,Path(tmp))),f,allow_nan=False,default=lambda x:x.item())
