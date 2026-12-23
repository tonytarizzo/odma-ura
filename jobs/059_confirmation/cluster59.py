"""Complete the two 058 load curves and test the frozen choices on independent installations."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"058_capacity"))
import cluster58 as previous
from grid58 import Panel, anchor, panels as earlier
import arrays58 as array
import adaptive58
import grid57

c = previous.c
OUT = grid57.ROOT/"results/dec59_confirmation/cluster"
PRIOR = "91d9a65569fc71000b09bff729dce136ce53c9fec59b19c91a36b96102c7ee94"


def release():
    if previous.release()!=PRIOR:
        raise ValueError("Receiver or source archive differs from Job 058")
    h = sha256(PRIOR.encode())
    for name in ("cluster59.py","curves.sh"):
        h.update((HERE/name).read_bytes())
    return h.hexdigest()


def panels():
    # Mirror the exact messages and public books of the 057/058 deployment curves.
    wide = {10:-6.10,50:-5.60,100:-5.70,150:-5.46,200:-5.40,250:-5.16,300:-4.92}
    equal = {10:-6.40,50:-6.13,150:-5.90,250:-5.50,300:-4.84}
    for p in anchor():
        if p.k<10:
            yield replace(p,grid=dict.fromkeys(("adapt_flat","adapt_wide"),(-6.,-3.)),archive="")
            continue
        if p.k not in wide:
            continue
        grid = dict(adapt_wide=grid57.around(wide[p.k],-.55,-.18,.08,.38,.85,1.25,1.60,2.1,2.90))
        if p.k in equal:
            grid["adapt_flat"] = grid57.around(equal[p.k],-.65,-.24,0,.28,.65,.98,1.35,1.85,2.55)
        yield replace(p,grid=grid,archive=p.name)

    # Keep the ablation on the same 24 frames as the 057 receiver ladder.
    p = next(grid57.ablations())
    band = (-5.15,-4.90,-4.75,-4.60,-4.40,-4.10,-3.85,-3.60,-3.30)
    yield replace(p,name="ladder8",archive=p.name,grid=dict(profile=band,adapt_wide=band,always=band[:5]))
    yield Panel("peak8",p.key,320,24,91500000,91501000,
                dict.fromkeys(("adapt_wide","adapt_flat"),(-5.1,-4.9,-4.8,-4.65,-4.4,-4.15,-3.9,-3.6,-3.25)))

    # Test the forecast against the deployed table at an interior load and the promised peak.
    for k in (200,320):
        x = (-.6,0.,.35,.7,1.1,2.3,2.9,3.6) if k==200 else (1.,1.5,1.8,2.,2.4,2.9,3.4,4.,5.)
        yield Panel(f"four{k}",(100,3200,4),k,16,91600000+k,91601000,dict.fromkeys(("adapt_split","adapt_guard"),x))
        x = (-5.6,-5.,-4.6,-4.2,-3.75,-3.25,-2.6) if k==200 else (-4.,-3.55,-3.25,-2.95,-2.7,-2.45,-2.1,-1.65,-1.)
        grid = dict.fromkeys(("finite","guard"),x)
        if k==320:
            grid["new"] = (-3.65,-3.25,-2.95,-2.7,-2.45,-2.1,-1.65,-1.)
        yield Panel(f"long{k}",(128,3200,8),k,16,91700000+k,91701000,grid)

    for p in earlier():
        if p.kind=="shelf" and p.k in (10,50):
            yield replace(p,grid=dict(half053=(.05,.30,.55,.75,.95,1.20,1.65)),archive=p.name)
    seed = 91800000
    p = Panel("g175",(100,30000,1),175,16,seed,seed,{},"shelf")
    yield replace(p,grid=dict.fromkeys(("equal053","half053"),(.65,.80,.95,1.10,1.30,1.55,1.90)))
    yield replace(p,kind="coupled",grid=dict.fromkeys(("coupled","resumed"),(.55,.80,1.,1.20,1.40,1.65,2.)))
    p = next(p for p in grid57.gaussian() if p.name=="g225" and p.kind=="gaussian")
    yield replace(p,kind="shelf",grid=dict(half053=(1.25,1.50,1.65,1.80,1.95,2.10,2.40,2.80)),archive=p.name)


def cost(p):
    # Approximate receiver seconds per frame, including retries. Compilation is per task.
    if p.kind=="array":
        seconds = (45 if p.key[0]==128 else 38)*max(.2,p.k/320)
    elif p.kind=="coupled":
        return 22*len(p.grid["coupled"])
    else:
        seconds = 4 if p.k<100 else 25 if p.k==175 else 45
    return seconds*sum(map(len,p.grid.values()))


def groups():
    result = defaultdict(list)
    for p in panels():
        group = result[p.name]
        if group:
            q = group[0]
            if replace(p,grid=q.grid,kind=q.kind)!=q or any(p.kind==r.kind or set(p.grid)&set(r.grid) for r in group):
                raise ValueError("Inconsistent or overlapping frame sets")
        if not p.grid or p.frames%p.repeats or any(not x or not np.isfinite(x).all() or np.any(np.diff(x)<=0) for x in p.grid.values()):
            raise ValueError(f"Invalid panel {p.name}")
        group.append(p)
    return result


def jobs():
    for group in groups().values():
        for p in group:
            count = min(8,max(1,int(900/cost(p))))
            for i in range(0,p.frames,count):
                yield p,list(range(i,min(i+count,p.frames)))


def trial(dest,p,indices,code):
    # These are unmodified 058 policies. The ablation varies only the widening policy on the same transmitter.
    base = array.run
    def run(scenario,*,arm):
        if arm in ("profile","always"):
            return adaptive58.run(scenario,policy=arm)
        return base(scenario,arm=arm)

    with patch.dict(array.ADAPTIVE,adapt_guard="guard",profile="new",always="new"),patch.object(array,"run",run):
        previous.trial(dest,p,indices,code)


def smoke():
    from readback59 import analyse

    with TemporaryDirectory() as folder:
        dest = Path(folder)
        samples = {}
        for name,group in groups().items():
            if name not in ("ladder8","peak8","four320","long320","g175"):
                continue
            samples[name] = [replace(p,k=48 if name=="ladder8" else 8,frames=1,repeats=1,archive="",
                                     grid={a:(x[-1],) for a,x in p.grid.items()}) for p in group]
        tests = [(p,[0]) for group in samples.values() for p in group]
        for p,ids in tests:
            trial(dest,p,ids,"smoke")
        c.check(dest,tests,"smoke")
        analyse(dest,samples,{},code="smoke")


def main():
    parser = ArgumentParser()
    parser.add_argument("stage",choices="manifest plan run check audit merge smoke".split())
    parser.add_argument("--release")
    parser.add_argument("--index",type=int)
    args = parser.parse_args()
    schedule,code = list(jobs()),release()
    if args.release and args.release!=code:
        raise ValueError("Sources changed after submission")
    dest = OUT/code
    if args.stage=="manifest":
        print(len(schedule),code)
    elif args.stage=="plan":
        hours = sum(10+cost(p)*len(ids) for p,ids in schedule)/3600
        print(len(schedule),"tasks,",sum(len(ids) for _,ids in schedule),"records,",
              sum(len(ids)*sum(map(len,p.grid.values())) for p,ids in schedule),"decisions,",round(hours,1),"estimated CPU hours")
        for name,group in groups().items():
            print(name,group[0].frames,"frames",*(a for p in group for a in p.grid))
        print(dest)
    elif args.stage=="run":
        if not args.release or not args.index or not 1<=args.index<=len(schedule):
            raise ValueError("Require matching release and one-based array index")
        trial(dest,*schedule[args.index-1],code)
    elif args.stage=="smoke":
        smoke()
    else:
        if args.stage!="audit":
            c.check(dest,schedule,code)
        if args.stage!="check":
            from readback59 import archive,analyse
            data = groups()
            cached = archive(data)
            analyse(dest,data,cached,code=code,audit=args.stage=="audit")


if __name__=="__main__":
    main()
