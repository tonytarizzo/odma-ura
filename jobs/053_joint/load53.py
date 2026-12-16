"""Job 053. Matched load curves with independent energy selection and conditional joint recovery."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

JOB = Path(__file__).resolve().parent
sys.path.insert(0,str(JOB.parent/"051_stalls"))
import pbs
from pbs import curves, sweep, verify
from panels53 import Frame, OUT, joint53, possible, radio, stable
import joint_sites
from curve_stats import audit, resample
from baselines.odma_polar import ODMAPolarBaseline

CLUSTER = OUT/"cluster"
DEC, OZ, BASE, TARGET = "dec24", "oz", pbs.SECOND, "joint53"
LABELS = {DEC:"DEC-38 +24", OZ:"Local paper receiver", BASE:"052", TARGET:"053"}
LOADS = (10,25,50,100,150,200,225,250,275,300,320)
# Ozates, Kazemi and Duman, Table I and Fig. 3. Published dB are digitized membership references.
PAPER = {50:(12,512,(1.,),.25), 100:(13,512,(1.,),.40), 150:(13,512,(.87,1.13),.98),
         200:(14,512,(.73,1.27),1.77), 250:(14,256,(.64,.92,1.44),2.70), 300:(14,256,(.50,.92,1.58),3.65)}
# Starting guesses in hundredths of a dB. They affect the scouting grid only.
CENTRES = {DEC:{10:85,25:95,50:100,100:130,150:155,200:205,275:310,300:360,320:410},
           BASE:{10:100,25:100,50:100,100:115,150:140,200:165,225:185,275:245},
           OZ:{50:35,100:55,150:115,200:200,300:415}}
SCOUTS = [(k,f) for k in LOADS for f in CENTRES if k in CENTRES[f]]


def seeds(k):
    if k in pbs.GRID:
        return [s for s,job in pbs.schedule().items() if job[0]==k]
    if k==225:
        return [s for s,v in curves.HIGH.items() if v==225][-32:]
    return list(range(5400000+k*100,5400000+k*100+(64 if k<=25 else 32)))


def chunks(k):
    n = 8 if k<=50 or k==250 else 4
    ids = seeds(k)
    return [ids[j:j+n] for j in range(0,len(ids),n)]


def pilots(k):
    return range(5500000+k*100,5500000+k*100+(8 if k<=50 else 4))


def families(k):
    return [DEC,BASE]+([OZ] if k in PAPER else [])


def arms(f):
    return (BASE,TARGET) if f==BASE else (f,)


@lru_cache
def version():
    src = pbs.sources()+[JOB/f for f in ("curves.sh","load53.py","summary53.py","panels53.py",
                                        "joint53.py","joint_sites.py","sites.cpp")]
    return curves.digest(sorted(p for p in src if p.suffix!=".md"))


@lru_cache
def old_codes():
    return curves.release(pbs.PRIOR)[1]


@lru_cache
def archive(k,f):
    if f==BASE and k in pbs.GRID:
        return pbs.CLUSTER, pbs.release(), pbs.GRID[k]
    if (k,f) in ((225,DEC),(250,DEC),(250,OZ)):
        return curves.CLUSTER,old_codes()[f],pbs.PRIOR[f]


def preflight(waiting):
    for k in LOADS:
        for f in families(k):
            a = archive(k,f)
            if a and not (waiting and f==BASE):
                root,code,grid = a
                for s in seeds(k):
                    path = curves.filename(root,f,s,code,grid)
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing {path}. For a running 051 pass its post-job ID after submit.")


def install(tmp,blind=True):
    curves.install(tmp)
    if blind:
        pbs.basis.build(tmp)
        pbs.convolution.compile_kernel(tmp)
        joint_sites.LIB = tmp/"sites.so"
        joint_sites.build()


def bank(k,f,s):
    if f==DEC:
        return curves.make_bank(s)
    start = perf_counter()
    if f==OZ:
        prefix,n,levels,_ = PAPER[k]
        block = ODMAPolarBaseline(100,radio.N,s,prefix_bits=prefix,code_length=n,crc_bits=16,list_size=128,
                                  power_levels=levels,detector_slack=5,max_iterations=30)
        amp = np.broadcast_to(np.sqrt(block.pattern_energy[:,None]/n),block.positions.shape)
        m = radio.transfer.make_model(block.polar,block.positions,amp,radio.N)
    else:
        m = stable.geometry(s,"shelf")
    return m,perf_counter()-start


def joint(row,model):
    """Only the evaluator reconstructs the channel. The extra search sees the observation and earlier output lists."""
    s,k,d = row["seed"],row["k"],row["db"]
    action = Counter(dict(row["action"]))
    new = dict(row,arm=TARGET,trigger=False,selected=False,extra=0.)
    if not possible(row,action,"target"):
        return new
    obs,labels = radio.transmit(model,0,s,k,d/100)
    frame = Frame(model,obs.y)
    start = perf_counter()
    if joint53.shortage(frame,action,"target"):
        pool = Counter(dict(row["entry"])) | Counter(dict(row.get("alternative",[])))
        out,info = joint53.extend(frame,action,pool,mode="target")
        elapsed = perf_counter()-start
        calls = Counter({int(n):c for n,c in row["calls"].items()})
        calls.update(info["calls"])
        new.update(action=sorted(out.items()),final=radio.score(labels,out),trigger=True,selected=info["selected"],
                   seconds=row["seconds"]+elapsed,extra=elapsed,calls=dict(calls))
    return new


def evaluate(k,f,s,grid,prior=None):
    model = None
    for d in grid:
        if prior is None:
            if model is None:
                model,setup = bank(k,f,s)
            if f==BASE:
                r = sweep.evaluate(model,setup,s,k,d,s,f)
            else:
                r = curves.evaluate((model,setup),s,k,d,f)
        else:
            r = prior[d]
            if f==BASE:
                pbs.first_path(r)
                if r["bank_seed"]!=s:
                    raise ValueError("Mismatched archived bank")
                if model is None and possible(r,Counter(dict(r["action"])),"target"):
                    model,_ = bank(k,f,s)
        verify(r)
        yield r
        if f==BASE:
            yield joint(r,model)


def check(records,k,f,s,grid,code):
    if len(records)!=len(arms(f))*len(grid):
        raise ValueError("Incomplete receiver grid")
    for r in records:
        if (r["release"],r["seed"],r["bank_seed"],r["k"])!=(code,s,s,k):
            raise ValueError("Wrong release, source, bank or load")
    audit(records,dict.fromkeys(arms(f),grid),{s:k})
    return records


def block(root,stage,k,f,s,grid,run=False):
    code = version()
    path = curves.filename(root/stage,f,s,code,grid)
    if path.exists():
        with path.open() as stream:
            return check(list(map(json.loads,stream)),k,f,s,grid,code)
    if not run:
        raise FileNotFoundError(path)
    prior = None
    a = archive(k,f) if stage=="confirm" else None
    if a:
        directory,old,nodes = a
        if grid!=nodes:
            raise ValueError("Wrong archive grid")
        saved = curves.filename(directory,f,s,old,nodes)
        prior = {r["db"]:r for r in curves.read(saved,f,s,k,old,nodes)}
    data = []
    for r in evaluate(k,f,s,grid,prior):
        item = {key:r[key] for key in ("arm","seed","k","db","seconds","setup","estimate","action","final","calls")}
        item.update(bank_seed=s,release=code,source=a[1] if a else code,trigger=r.get("trigger",False),
                    selected=r.get("selected",False),extra=r.get("extra",0.))
        data.append(item)
    check(data,k,f,s,grid,code)
    path.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp)/path.name
        with part.open("x") as stream:
            for r in data:
                print(json.dumps(r,allow_nan=False),file=stream)
        os.link(part,path)
    return data


def scout_grid(root,k,f,run=False):
    """Estimate only a bracket on disjoint pilots. Include all declared criteria and both blind outputs."""
    centre = CENTRES[f][k]
    step = 80 if k>=275 or k<=25 else 60
    ids = list(pilots(k))
    data = []
    grid = []
    group = [centre-step,centre,centre+step]
    for stage in ("scout","widen"):
        for s in ids:
            data.extend(block(root,stage,k,f,s,group,run))
        grid = sorted(grid+group)
        plan = dict.fromkeys(arms(f),grid)
        table = audit(data,plan,dict.fromkeys(ids,k))
        ends = []
        for metric in (False,True):
            for draw in resample(ids,table,plan,membership=metric,draws=0).values():
                ends.extend(draw[0,[0,2]])
        group = []
        if min(ends)==-np.inf:
            group.append(grid[0]-step)
        if max(ends)==np.inf:
            group.append(grid[-1]+step)
        if not group:
            break
    lo = grid[0]-step if min(ends)==-np.inf else int(round(100*min(ends)))
    hi = grid[-1]+step if max(ends)==np.inf else int(round(100*max(ends)))
    # Two interior nodes on a normal bracket. Wider disagreement gets up to two more nodes.
    n = min(6,3+(hi-lo)//step)
    return [int(round(x/5))*5 for x in np.linspace(lo-10,hi+10,n)]


def grids(root,k):
    result = {}
    for f in families(k):
        a = archive(k,f)
        result[f] = a[2] if a else scout_grid(root,k,f)
    return result


def tasks():
    return [(k,part) for k in LOADS for part in chunks(k)]


def worker(root,k,part,grid,stage="confirm"):
    for s in part:
        for f,nodes in grid.items():
            block(root,stage,k,f,s,nodes,run=True)
        print(stage,k,s,"complete",flush=True)


def inspect(root,with_edges=False):
    from summary53 import summarize
    records = {}
    extra = edges(root) if with_edges else {}
    for k in LOADS:
        ids = seeds(k)
        data,plan = [],{}
        for f,nodes in grids(root,k).items():
            more = extra.get(k,{}).get(f,[])
            for s in ids:
                data.extend(block(root,"confirm",k,f,s,nodes))
                if more:
                    data.extend(block(root,"edge",k,f,s,more))
            plan.update(dict.fromkeys(arms(f),sorted(nodes+more)))
        records[k] = ids,plan,data
    dest = root/("extended" if with_edges else "analysis")
    summarize(dest,records,version(),LABELS,PAPER)


def edges(root):
    path = root/"analysis"/"edges.json"
    obj = json.loads(path.read_text())
    if obj["release"]!=version():
        raise ValueError("Wrong release for open endpoints")
    return {int(k):grid for k,grid in obj["extra"].items()}


def edge_tasks(root):
    return [(k,part,grid) for k,grid in edges(root).items() for part in chunks(k)]


def print_plan():
    print("Release",version(),"| independent pilot tasks",len(SCOUTS),"| confirmation tasks",len(tasks()))
    print("K  frames  DEC-38+24    052 + 053    local paper")
    new = cached = probes = 0
    for k in LOADS:
        n = len(seeds(k))
        names = []
        for f in (DEC,BASE,OZ):
            if f not in families(k):
                names.append("-")
                continue
            a = archive(k,f)
            names.append(("051" if f==BASE else "048") if a else "scout")
            if a:
                cached += n*len(a[2])
            else:
                probes += 3*len(pilots(k))
                new += 4*n
        print(f"{k:3d} {n:5d}   "+"".join(f"{name:13s}" for name in names))
    print(cached,"archived decisions reused,",probes,"initial pilot and",new,"nominal new confirmation decodes.")
    print("Pilots widen once if needed. Confirmation uses 4–6 nodes per new family. Joint recovery only on a shortage.")


def bundle():
    src = pbs.sources()+[JOB/f for f in ("curves.sh","load53.py","summary53.py","panels53.py","joint53.py",
                                        "joint_sites.py","sites.cpp","test_load53.py","README.md")]
    CLUSTER.mkdir(parents=True,exist_ok=True)
    dest = CLUSTER/"curves.tar.gz"
    with TemporaryDirectory(dir=CLUSTER) as tmp:
        path = Path(tmp)/dest.name
        with tarfile.open(path,"w:gz") as bag:
            for f in src:
                bag.add(f,arcname=f.relative_to(pbs.ROOT),recursive=False)
        path.replace(dest)
    print(dest)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["plan","manifest","scout","confirm","merge","edges","edge","extended","bundle","smoke"])
    cli.add_argument("--index",type=int)
    cli.add_argument("--release")
    cli.add_argument("--waiting",action="store_true")
    a = cli.parse_args()
    if a.release and a.release!=version():
        cli.error("Job 053 sources changed since submission")
    root = CLUSTER/version()[:16]
    if a.stage=="plan":
        print_plan()
    elif a.stage=="manifest":
        preflight(a.waiting)
        print(len(SCOUTS),len(tasks()),version())
    elif a.stage=="edges":
        print(len(edge_tasks(root)),version())
    elif a.stage=="bundle":
        bundle()
    elif a.stage=="smoke":
        from test_load53 import smoke
        smoke()
    elif a.stage in ("merge","extended"):
        inspect(root,a.stage=="extended")
    else:
        work = SCOUTS if a.stage=="scout" else tasks() if a.stage=="confirm" else edge_tasks(root)
        if not a.release or not a.index or not 1<=a.index<=len(work):
            cli.error("Expected the submitted release and a valid array index")
        k,item,*more = work[a.index-1]
        with TemporaryDirectory() as tmp:
            if a.stage=="scout":
                install(Path(tmp),item==BASE)
                print("Confirmation grid",k,item,scout_grid(root,k,item,True))
            else:
                grid = more[0] if more else grids(root,k)
                install(Path(tmp),BASE in grid)
                worker(root,k,item,grid,a.stage)


if __name__=="__main__":
    main()
