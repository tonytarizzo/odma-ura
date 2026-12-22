"""Power-only control for 053. All data positions and count slots stay fixed."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"053_joint"))
import load53 as old
from panels53 import stable


def reweight(book,spread):
    if not 0<=spread<=1:
        raise ValueError("Spread outside the interval from equal to the original powers")
    h = book.code.n
    book.pattern_energy[:] = 1.+spread*(book.pattern_energy-1.)
    amp = np.sqrt(book.pattern_energy/h)
    book.amplitudes[:] = amp[:,None]
    slots = book.positions[:,0]
    book.count[slots] = 1./amp
    book.meter[slots] = (h-1)*amp
    if not np.allclose(book.count[slots]*amp,1.) or not np.isclose(book.pattern_energy.mean(),1.):
        raise ValueError("Inconsistent meter or energy")
    book.mean[:] = np.bincount(book.positions[:,0],book.amplitudes[:,0],minlength=book.n)/book.p
    return book


def run(scenario, **params):
    if params:
        raise ValueError("Fixed 053 policy")
    action,info = stable.run(scenario,method="diverse")
    fire = old.joint53.shortage(scenario,action,"target")
    if fire:
        pool = Counter(dict(info["entry"])) | Counter(dict(info.get("alternative",[])))
        action,_ = old.joint53.extend(scenario,action,pool,mode="target")
    return action,dict(trigger=fire,raw=info["initial"],vhat=info["vhat"])


def evaluate(seed,k,grid,spread=0.):
    model = reweight(stable.geometry(seed,"shelf"),spread)
    for db in grid:
        obs,_ = old.radio.transmit(model,0,seed,k,db)
        start = perf_counter()
        out,meta = run(old.Frame(model,obs.y))
        yield dict(arm="half053" if spread else "equal053",db=db,action=list(out.elements()),seconds=perf_counter()-start,
                   noise=meta.pop("vhat")/obs.noise_var,**meta)
