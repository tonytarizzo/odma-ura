"""Re-score full messages. Read scheduled seeds only. A missing case is not a successful decision."""
import json

import numpy as np

from bench import PANELS, OUT, validate
from common import ROOT, score, s

PREV = ROOT/"results/dec54_fading"
LI = "712b5162df3824358408e8c233652596cad3061cbbcf60d1c42111bb44e60ea0"
# Same 100-bit algorithm after parameterising n, payload width and the separate real-channel experiment.
LI_TRANSFER = "20b12f2698b8670b1225b11e4e7192c0a3f8605976b3f3931db4e1522157fa5b"
YAN = "86a7db05e69297f2ea68bd8456a8e32b4675e3629a2e1b15947fd7b6c1f3c040"
ARRAY = "34f49d22d02057d4b67b1c5bd98784a75b2d5986c68ff6276c71d931be756631"


def panel(name,indices,levels,control=False):
    start,bank,k,m,_ = PANELS[name]
    label = name+"-control" if control else name
    directory = OUT/label/(LI if name.startswith("li") else YAN)
    if name.startswith("li") and not directory.is_dir():
        directory = OUT/label/LI_TRANSFER
    rows = []
    for i in indices:
        off = 2*i if name=="real" else i
        seed = start+off
        frame = []
        for db in levels:
            row = json.loads((directory/f"{seed}_{float(db)}.json").read_text())
            validate(row,seed,bank+off,k,m,db)
            if row['panel']!=label:
                raise ValueError("Unexpected panel")
            frame.append(row)
        rows.append(frame)
    return rows


def paired(name,indices,levels):
    """Rescore the stored reference receiver on precisely the same frame and installation seeds."""
    start,bank,k,m,_ = PANELS[name]
    rows = []
    for i in indices:
        off = 2*i if name=="real" else i
        seed = start+off
        if name=="yan":
            src = PREV/"comparator_checks"
            frame = json.loads((src/f"ours-{i}.json").read_text()) + json.loads((src/f"low-{i}.json").read_text())
        elif name=="real":
            path, = (ROOT/"results/dec51_stalls/cluster/records").glob(f"shelf.diverse.blind*/{seed}.jsonl")
            frame = []
            for r in map(json.loads,path.read_text().splitlines()):
                if r["arm"]!="shelf.diverse.blind":
                    raise ValueError("Expected conditional retry")
                frame.append(dict(seed=r["seed"],bank=r["bank_seed"],db=r["db"]/100,k=r["k"],action=list(dict(r["action"])),
                                  **r["final"]))
        elif name in ("li8","li8low","li8high","li8long"):
            job = json.loads((PREV/"cluster"/ARRAY/f"{seed}.json").read_text())
            if job['release']!=ARRAY:
                raise ValueError("Unexpected 054 release")
            frame = [r for r in job['rows'] if r['arm']=='final']
        elif name=="li16":
            frame = [json.loads((PREV/"li_check/runs"/f"sixteen_{float(x)}_{i}.json").read_text()) for x in levels]
        else:
            raise KeyError(name)
        words = s.words(seed,k,100)
        checked = []
        for db in levels:
            r, = [r for r in frame if r["db"]==db]
            if (r["seed"],r["bank"],r["k"])!=(seed,bank+off,k):
                raise ValueError("Frame mismatch")
            a = score(words,r["action"])
            if (r['membership'],r['false'],r['length'])!=(a['miss'],a['false'],a['length']):
                raise ValueError("Archived score mismatch")
            checked.append(a)
        rows.append(checked)
    return rows


def rates(rows,which=None):
    def values(r):
        a = r[which] if which else r
        return a["miss"]/a["sent"], a["false"]/max(a["length"],1), a["combined"]
    return np.array([[values(r) for r in frame] for frame in rows])


def crossing(grid,error,target=.10):
    """Last linear crossing. Do not extrapolate past the sampled grid."""
    left = np.flatnonzero(error>target)
    if not len(left):
        return -np.inf
    j = left[-1]
    if j+1==len(grid):
        return np.inf
    return grid[j]+(grid[j+1]-grid[j])*(error[j]-target)/(error[j]-error[j+1])


def describe(label,levels,values):
    mean = values.mean(axis=0)
    print(label,len(values),"frames",levels,"\n",np.round(100*mean,3))
    if len(levels)>=4:
        print("10% crossing (miss, combined)",*[round(crossing(levels,mean[:,i]),3) for i in (0,2)])


def contrast(ga,a,gb,b):
    rng = np.random.default_rng(552)
    ix = rng.integers(0,len(a),size=(4000,len(a)))
    x = a[:,:,2]
    y = b[:,:,2]
    delta = [crossing(ga,u)-crossing(gb,v) for u,v in zip(x[ix].mean(1),y[ix].mean(1))]
    print("dB difference",round(crossing(ga,x.mean(0))-crossing(gb,y.mean(0)),3),
          "paired frame bootstrap",np.quantile(delta,[.025,.975],method="nearest").round(3))


def report(name,idx,grid,ours):
    rows = panel(name,idx,grid)
    describe(name+" raw",grid,rates(rows))
    describe(name+" verified",grid,rates(rows,"checked"))
    variant = "list_score" if name.startswith("li") else "checked"
    if name.startswith("li"):
        describe(name+" CRC selection",grid,rates(rows,variant))
        print("Pilot / top-1 / top-10 / MP / joint")
        print(np.round(np.mean([[[r[k] for k in ("pilot","coarse","retained","mp","joint")] for r in f] for f in rows],0),2))
    if ours:
        base = rates(paired(name,idx,ours))
        describe("ours",ours,base)
        if name!="real" and min(base.mean(0)[:,2])<=.10<max(base.mean(0)[:,2]):
            contrast(grid,rates(rows,variant),ours,base)


if __name__=="__main__":
    report("real",range(6),[2.8,3,3.4],[2.8,3,3.4])
    report("yan",range(24),[9.2,9.6,10,10.4,11.6,13.2],[8.8,9.2,9.6,10,10.4])
    report("li16",range(18),[-8,-7.5,-7,-6,-4],[-9.5,-9.,-8.5,-8,-7,-6,-4])
    report("li16",range(30,48),[-8,-6,-4],[-8,-6,-4])
    report("li8",range(16),[-5.6,-4,-3.5,-3,-2,0],[-6.2,-5.9,-5.6,-5.3,-4.9])
    for arm,n,db in [("li8low",6,-5.9),("li8high",4,-5.3),("li8long",4,-5.3)]:
        report(arm,range(n),[db],[db])
    for arm,n,grid in [("li16",3,[-8,-4]),("yan",6,[9.6])]:
        rows = panel(arm,range(n),grid,control=True)
        describe(arm+" control",grid,rates(rows))
        if arm=="li16":
            print("Signed top-10 hits",np.sum([[r["signed"] for r in row] for row in rows],0))
    describe("li50 smoke",[-8.1],rates(panel("li50",range(3),[-8.1]),"list_score"))
