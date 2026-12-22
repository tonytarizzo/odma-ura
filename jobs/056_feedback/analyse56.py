"""Recheck the submitted run, compare installations and remove only the append-only last pass."""
from argparse import ArgumentParser
from csv import DictWriter
from hashlib import sha256
from pathlib import Path

import numpy as np

import cluster56 as job
import measure
import results56 as display
import trials as t


def nodes(rows):
    for x in sorted({r["db"] for r in rows}):
        common = [r for r in rows if r["db"]==x]
        controls = {r["seed"]:r for r in common if r["arm"]=="final"}
        for arm in sorted({r["arm"] for r in common}):
            group = sorted((r for r in common if r["arm"]==arm),key=lambda r:(r["public"],r["seed"]))
            mean = lambda fn: np.mean([fn(r) for r in group])
            wins, ties, banks, saved = None, None, None, None
            if controls:
                improvement = np.array([controls[r["seed"]]["combined"]-r["combined"] for r in group])
                banks = len({r["public"] for r in group})
                by_bank = improvement.reshape(banks,-1).mean(1)
                wins, ties = sum(by_bank>0), sum(by_bank==0)
                saved = sum(2*controls[r["seed"]]["miss"]>=r["k"]>2*r["miss"] for r in group)
            plan = t.design(group[0]["service"],arm)
            energy = t.s.energy(plan)
            losses = []
            for r in group:
                truth = t.s.words(r["seed"],r["k"],plan.service.bits)
                out = set(r["action"])
                losses.extend((energy[w>>plan.payload],w not in out) for w in truth)
            e, miss = np.array(losses).T
            yield dict(db=x,arm=arm,frames=len(group),combined=mean(lambda r:r["combined"]),miss=int(miss.sum()),
                       false=sum(r["false"] for r in group),weak=miss[e==e.min()].mean(),strong=miss[e==e.max()].mean(),
                       severe=sum(2*r["miss"]>=r["k"] for r in group),rescued=saved,wins=wins,ties=ties,banks=banks,
                       first=mean(lambda r:r["rounds"][0][1]),cpu=mean(lambda r:r["cpu"]),seconds=mean(lambda r:r["seconds"]),
                       tested=mean(lambda r:r["tested"]),spent=mean(lambda r:r["spent"]),
                       activity_mae=mean(lambda r:abs(r["raw"]-r["k"])),noise_mae=mean(lambda r:abs(r["noise_ratio"]-1)))


def sensitivity(rows,target):
    banks = sorted({r["public"] for r in rows})
    curves = measure.curves(rows,target)
    for arm,(grid,_,lo,mid,hi) in curves.items():
        data = np.array([[np.mean([r["combined"] for r in rows if (r["arm"],r["public"],r["db"])==(arm,b,x)])
                          for x in grid] for b in banks])
        reduced = (data.sum(0)-data)/(len(banks)-1)
        omitted = t.job.summary.crossing(grid,reduced[:,:,None],(target,))[1]
        before = []
        for r in rows:
            if r["arm"]==arm:
                truth = t.s.words(r["seed"],r["k"],100)
                old = r["action"][:len(r["action"])-len(r.get("terminal",[]))]
                before.append({**r,**t.score(truth,old)})
        raw = measure.curves(before,target)[arm][3][0]
        yield arm,mid[0],omitted,raw


def pilots():
    """Link 056 replays to pilot observations by frame and installation, including 055's extension at 320."""
    import replay
    import cluster55 as old

    panels = dict(replay.selections())
    model = old.st.release()
    code = sha256(model.encode()+Path(old.__file__).read_bytes()+(old.st.HERE/"curves.sh").read_bytes()).hexdigest()
    panel = next(p for p in old.st.panels() if p.name=="load320")
    for name in ("anchor300","anchor320","large200","large300"):
        tasks = panels[name]
        large = name.startswith("large")
        rows = replay.matched(tasks,("fast",) if large else ("new",))
        if name=="anchor320":
            if sorted(p[:2] for p in tasks)!=sorted(panel.seeds(i) for i in range(panel.frames)):
                raise ValueError("Pilot and replay frames differ")
            for i in range(panel.frames):
                seed,public = panel.seeds(i)
                path = old.filename(old.st.OUT/code,panel,i)
                for r in old.read(path,panel,i,code):
                    if r["arm"]=="pilot":
                        rows.append(dict(r,arm="paper",seed=seed,public=public,service="anchor",k=320))
        print(name,len(tasks),"paired frames on the earlier installations")
        measure.compare(rows,.05 if large else .10,"paper")


def main():
    parser = ArgumentParser()
    parser.add_argument("--pilots",action="store_true",help="Also check the local replays against the archived 054/055 pilots")
    args = parser.parse_args()
    spec, code = list(job.panels()), job.release()
    dest = t.OUT/"cluster"/code
    groups = job.check(dest,job.schedule(spec),code)
    points, sets, labels = [], {}, []
    for name,_,k,_,_,target,grid in spec:
        rows = groups[name]
        sets[name] = rows,target
        labels.append((name,f'{rows[0]["m"]} antennas · {k} users · {target:.0%}',list(grid)))
        print(name,len(rows),"decisions, CPU h",round(sum(r["cpu"] for r in rows)/3600,2),
              "vetoes",sum(r["veto"] for r in rows),"exhausted",sum(r["exhausted"] for r in rows))
        points.extend(dict(panel=name,**r) for r in nodes(rows))
        fits = {a:(m,o,b) for a,m,o,b in sensitivity(rows,target)}
        for arm,(mid,omit,before) in fits.items():
            change = fits["final"][1]-omit
            print(arm,"dB, min/max gain leaving one bank out, saving from last pass",
                  np.round([mid,change.min(),change.max(),before-mid],4))
        measure.compare(rows,target,"final")
    with (dest/"diagnostics.csv").open("w",newline="") as file:
        writer = DictWriter(file,fieldnames=points[0])
        writer.writeheader()
        writer.writerows(points)
    display.plot(sets,labels,dest/"comparison.png","Job 056    |    Energy needed on repeated installations",
                 "Independent Rayleigh fading   •   100 bits in 3,200 uses   •   Dashed lines mark the targets. Lower and left is better.")
    if args.pilots:
        pilots()


if __name__=="__main__":
    main()
