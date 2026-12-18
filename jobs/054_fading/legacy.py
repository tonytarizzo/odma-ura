"""Unchanged receiver from 052 with positive real channel error. Compare on the same messages and real noise."""
from collections import Counter
import json
import sys
from time import perf_counter

import numpy as np

import fading
sys.path.insert(0,str(fading.JOB.parent/"052_blind_noise"))
import stable


def evaluate(seed, law, k=250, db=3.):
    t = perf_counter()
    bank = stable.geometry(seed,"shelf")
    setup = perf_counter()-t
    original, labels = stable.radio.transmit(bank,0,seed,k,db)
    assert labels == fading.words(seed,k)
    y = original.y.copy()
    h = fading.channels(seed,k,1,law)[:,0]
    for g,w in zip(h,labels):
        p,x = bank.symbols(w)
        y[bank.positions[p]] += (g-1)*x
    t = perf_counter()
    action, meta = stable.run(stable.Frame(bank,y),method="diverse")
    seconds = perf_counter()-t
    truth = Counter(labels)
    return dict(seed=seed,k=k,db=db,law=law,setup=setup,seconds=seconds,raw=meta["initial"],v=meta["vhat"]/original.noise_var,
                miss=(truth-action).total(),false=(action-truth).total(),length=action.total(),action=sorted(action.elements()))


def check():
    rows = [json.loads(line) for line in (fading.OUT/"legacy.jsonl").read_text().splitlines()]
    for law in ("unit","gain10","gain25"):
        group = [r for r in rows if r["law"]==law]
        assert sorted(r["seed"] for r in group)==list(range(5408001,5408009))
        for r in group:
            a = Counter(r["action"])
            t = Counter(fading.words(r["seed"],250))
            assert (r["k"],r["db"],r["miss"],r["false"],r["length"])==(250,3.,(t-a).total(),(a-t).total(),a.total())
        print(law,"miss, false, mean seconds",
              np.mean([[r["miss"]/250,r["false"]/max(1,r["length"]),r["setup"]+r["seconds"]] for r in group],axis=0))


if __name__ == "__main__" and sys.argv[1:]==["--check"]:
    check()
elif __name__ == "__main__":
    fading.fast_scl.install()
    for s in range(5408001,5408009):
        for law in ("unit","gain10","gain25"):
            print(json.dumps(evaluate(s,law)),flush=True)
