"""Reproduce the 055 transfer comparison after the six missing 50-antenna tasks."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import cluster55 as cluster
import report55
import study55 as st


def crossing_limits(panel,rows):
    # An incomplete energy cannot be averaged over survivors. Bound the full twelve-frame
    # mean by allowing every unobserved combined score to lie anywhere in [0, 2].
    grid = np.array(panel.grid["li"])
    limits = []
    for db in grid:
        values = [r["combined"] for r in rows if r["arm"]=="li" and r["db"]==db]
        missing = panel.frames-len(values)
        limits.append([missing,sum(values)/panel.frames,(sum(values)+2*missing)/panel.frames])
    if [x[0] for x in limits]!=[6,1,0,0,0,0,0] or min(x[1] for x in limits[:2])<=max(report55.TARGETS):
        raise ValueError("Unexpected missing points or uncertified low-energy failures")
    bounds = {}
    for target in report55.TARGETS:
        ends = [report55.crossing(grid,rates,target) for rates in np.array(limits).T[1:]]
        if any(x[0]!="bracketed" for x in ends) or ends[0][2:]!=ends[1][2:]:
            raise ValueError("Missing frames could change the crossing bracket")
        bounds[target] = dict(bracket=ends[0][2:],interpolation=[x[1] for x in ends])
    return dict(panel=panel.name,arm="li",error_limits={str(d):x[1:] for d,x in zip(grid,limits)},targets=bounds)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Regenerate the six local supplements if absent")
    args = parser.parse_args()
    model = st.release()
    code = sha256(model.encode()+Path(cluster.__file__).read_bytes()+(st.HERE/"curves.sh").read_bytes()).hexdigest()
    source = st.OUT/code
    local = st.OUT.parent/"local-recovery"/code
    dest = st.OUT.parent/"transfer"
    panels = list(st.panels())
    jobs = list(cluster.schedule([p for p in panels if not p.local]))
    missing = [j for j,(p,i) in enumerate(jobs,1) if not cluster.filename(source,p,i).exists()]
    if missing != [125,126,127,129,130,133] or any(jobs[j-1][0].name!="m50k200" for j in missing):
        raise ValueError(f"Expected the original six missing tasks, found {missing}. Use curves.sh merge for a complete array.")

    p, = [p for p in panels if p.name=="m50k200"]
    if p.grid["li"][:3]!=[-14.,-12.,-10.]:
        raise ValueError("Unexpected pilot grid")
    others = replace(p,grid={a:x for a,x in p.grid.items() if a!="li"})
    reduced = replace(p,grid=others.grid | {"li":p.grid["li"][2:]})
    results, large, received, replayed = {}, [], 0, 0
    for j,(panel,i) in enumerate(jobs,1):
        if j in missing:
            rows = []
            li = ("upper" if j==129 else "li",replace(p,grid={"li":p.grid["li"][2 if j==129 else 1:]}))
            for name,part in (("others",others),li):
                if args.replay:
                    cluster.trial(local/name,part,i,code)
                rows.extend(cluster.read(cluster.filename(local/name,part,i),part,i,code))
            replayed += len(rows)
        else:
            rows = cluster.read(cluster.filename(source,panel,i),panel,i,code)
            received += len(rows)
        if panel==p:
            large.extend(rows)
            rows = [r for r in rows if r["db"] in reduced.grid[r["arm"]]]
        results[panel.name,i] = rows

    audit = dict(release=code, hpc_tasks=len(jobs)-len(missing), hpc_decisions=received, local_tasks=missing,
                 replayed_decisions=replayed, paired_decisions=sum(map(len,results.values())), bounds=crossing_limits(p,large))
    print(audit)
    results.update(cluster.check(st.OUT.parent/"local"/model,[q for q in panels if q.local],model))
    dest.mkdir(exist_ok=True)
    report55.merge(dest,[reduced if q==p else q for q in panels],results)
    (dest/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    main()
