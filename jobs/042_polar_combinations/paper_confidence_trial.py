"""Frozen old-trajectory CRC evidence and admission controls for Study 042."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from paper_confidence import ConfidenceSCL, activity_scores
from paper_native import ROOT, paper_curve, rollback_frames
from baselines.polar import PolarCode
from framework.polar_tractable import Work

PANELS = {4101:(0,4),4102:(2,4),4103:(1,6),4104:(0,2),4105:(1,4),4106:(1,2),4107:(0,1),4108:(2,4)}
FIELDS = {"magnitude":None,"independent":"independent","static":"static_omitted","crc":"crc_omitted"}


def live_call(model, residual, p, v, unresolved, code):
    amp = model.amplitudes[p]
    llr = 2.*amp*residual[model.positions[p]]/v
    payloads, metrics, logs = code.tree(llr)
    words = [model.word(p,v) for v in payloads]
    scores = activity_scores(llr,amp,v,unresolved,model.p,code,logs,metrics[0] if len(metrics) else None)
    return words, scores


def trial(model, geometry_s, row, code, wide):
    start = time.perf_counter()
    s,truth = rollback_frames.make_frame(model,row["seed"],row["frame"])
    if paper_curve.digest(s.y) != row["y_sha256"] or truth != row["truth"]:
        raise ValueError("Prior trajectory start differs")
    accepted = row["accepted"]
    residual = s.y.copy()
    events = []
    processed = 0
    for step,n in enumerate(row["rounds"]):
        h = s.k-processed
        v = s.noise_var+(h-1)/model.n
        batch = accepted[processed:processed+n]
        for w in batch:
            p,_ = model.split(w)
            words, scores = live_call(model,residual,p,v,h,code)
            if not words or words[0] != w:
                raise ValueError(f"Ordinary admitted word diverged at {row['seed']}/{row['frame']}/{step}/{p}")
            events.append(dict(source_id=w,correct=w in truth,step=step,unresolved=h,
                               admitted={k:bool(scores[k+"_admit"]>np.log(.5)) for k in ("hard","static","crc")},
                               log_confidence={k:scores[k+"_admit"] for k in ("hard","static","crc")}))
        for w in batch:
            p,values = model.symbols(w)
            residual[model.positions[p]] -= values
        processed+=n
    assert processed == len(accepted) and row["rounds"][-1]==0 and row["residual_sha256"]==paper_curve.digest(residual)
    admission_s = time.perf_counter()-start
    start = time.perf_counter()
    h = s.k-len(accepted)
    v = s.noise_var+(h-1)/model.n
    order = Work(model).patterns(residual,h+5).tolist()
    rank_s = time.perf_counter()-start
    start = time.perf_counter()
    ab = model.amplitudes[order]
    field = ab*residual[model.positions[order]]/v
    indie = np.sum(np.logaddexp(field,-field)-np.log(2.)-ab**2/(2.*v),axis=1)
    independent_s = time.perf_counter()-start
    start = time.perf_counter()
    scores = {}
    seen = set(accepted)
    for p in order:
        words, estimated = live_call(model,residual,p,v,h,code)
        if words and words[0] not in seen:
            raise ValueError("Supposed native empty round produced a new known-width top word")
        scores[p] = estimated
    score_s = time.perf_counter()-start
    np.testing.assert_allclose(indie,[scores[p]["independent"] for p in order],rtol=0,atol=1e-10)
    selected = {arm: (sorted(order,key=lambda p: -scores[p][key]) if key else order)[:2] for arm,key in FIELDS.items()}
    queries = {}
    for p in sorted(set(p for choice in selected.values() for p in choice)):
        start = time.perf_counter()
        one,_ = wide.decode_list(2.*model.amplitudes[p]*residual[model.positions[p]]/v)
        words = [model.word(p,x) for x in one]
        queries[p] = dict(words=words,seconds=time.perf_counter()-start)
    arms = {}
    base = dict.fromkeys(accepted,1)
    for arm,pair in selected.items():
        action = base.copy()
        calls_s = 0.
        for p in pair:
            words = queries[p]["words"]
            if words:
                action[words[0]]=1
            calls_s += queries[p]["seconds"]
        scoring = score_s if arm in ("crc","static") else (independent_s if arm=="independent" else 0.)
        arms[arm] = dict(action_additions=sorted(set(action)-seen),scores=paper_curve.score(truth,action),
                         wide_s=calls_s, scoring_s=scoring, standalone_s=geometry_s+row["seconds"]+rank_s+scoring+calls_s,
                         extra128=(len(order) if arm in ("crc","static") else 0), extra512=len(pair))
    return dict(seed=row["seed"],frame=row["frame"],y_sha256=row["y_sha256"],deficit=h,native=paper_curve.score(truth,base),
                native_s=row["seconds"],native_calls=row["calls"],geometry_s=geometry_s,rank_s=rank_s,score_s=score_s,
                admission_replay_s=admission_s,admission=events,order=order,chosen=selected,
                rescoring=[dict(p=p,**scores[p]) for p in order],actual_wide=queries,arms=arms)


def summarize(folder):
    rows = [json.loads((folder/f"confidence_{seed}_{f}.json").read_text()) for seed,frames in PANELS.items() for f in frames]
    totals={}
    old_misses=sum(r["native"]["count_misses"] for r in rows)
    old_false=sum(r["native"]["false_copies"] for r in rows)
    for arm in FIELDS:
        tt = [r["arms"][arm] for r in rows]
        totals[arm]=dict(misses=sum(t["scores"]["count_misses"] for t in tt),false=sum(t["scores"]["false_copies"] for t in tt),
                         calls128=sum(t["extra128"] for t in tt), calls512=sum(t["extra512"] for t in tt),
                         standalone_s=sum(t["standalone_s"] for t in tt),score_s=sum(t["scoring_s"] for t in tt))
    comparison={}
    for ctrl in ("magnitude","independent","static"):
        gain=[r["arms"][ctrl]["scores"]["count_misses"]-r["arms"]["crc"]["scores"]["count_misses"] for r in rows]
        by_seed={seed:sum(d for d,r in zip(gain,rows,strict=True) if r["seed"]==seed) for seed in PANELS}
        comparison[ctrl]=dict(gain=sum(gain), best=max(gain), leave_best=sum(gain)-max(gain), positive_frames=sum(x>0 for x in gain),
                              worse_frames=sum(x<0 for x in gain), gain_by_geometry=by_seed,
                              positive_geometries=sum(d>0 for d in by_seed.values()),
                              different_pairs=sum(set(r["chosen"][ctrl])!=set(r["chosen"]["crc"]) for r in rows))
    ordinary=comparison["magnitude"]
    rescue_gate=bool(ordinary["gain"]>=4 and comparison["independent"]["gain"]>=2 and comparison["static"]["gain"]>=2
                     and ordinary["positive_geometries"]>=3 and ordinary["leave_best"]>0
                     and totals["crc"]["false"]-totals["magnitude"]["false"]<=ordinary["gain"]
                     and totals["crc"]["standalone_s"]<2*totals["magnitude"]["standalone_s"])
    selection={}
    for policy in ("hard","static","crc"):
        rejected=[(e["correct"],r["seed"],r["frame"]) for r in rows for e in r["admission"] if not e["admitted"][policy]]
        removed_false=Counter((seed,f) for correct,seed,f in rejected if not correct)
        selection[policy]=dict(rejected_correct=sum(bool(x[0]) for x in rejected), rejected_false=removed_false.total(),
                               n_geometries=len({seed for seed,f in removed_false}),
                               leave_best=removed_false.total()-max(removed_false.values(),default=0))
    c=selection["crc"]
    admit_gate=bool(c["rejected_false"]>=3 and c["n_geometries"]>=3 and c["rejected_correct"]<=1 and c["leave_best"]>0
                    and c["rejected_false"]>selection["hard"]["rejected_false"])
    return dict(selected_frames=len(rows), geometries=len(PANELS), prior_native_misses=old_misses,prior_native_false=old_false,
                admissions=sum(len(r["admission"]) for r in rows), admissions_false=sum(not e["correct"] for r in rows for e in r["admission"]),
                inputs_checked=sum(len(r["admission"])+len(r["order"]) for r in rows),paid_wide_union=sum(len(r["actual_wide"]) for r in rows),
                admission_replay_s=sum(r["admission_replay_s"] for r in rows),totals=totals,comparison=comparison,
                admission=selection,rescue_gate=rescue_gate,admission_gate=admit_gate)



if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=tuple(PANELS),choices=PANELS)
    p.add_argument("--summarize",action="store_true")
    args=p.parse_args()
    if args.summarize:
        out=summarize(args.out)
        (args.out/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
        print(json.dumps(out,indent=2))
        raise SystemExit
    args.out.mkdir(parents=True,exist_ok=True)
    code = ConfidenceSCL(87,512,16,128)
    wide = PolarCode(87,512,16,512)
    for seed in args.seeds:
        rows = [json.loads(s) for s in (ROOT/f"results/polar_rollback_B100_2026-11-03/native_{seed}.jsonl").read_text().splitlines()]
        eligible = [r["frame"] for r in rows if r["rounds"][-1]==0 and len(r["rounds"])<30 and 100-len(r["accepted"])>=2]
        assert tuple(eligible[:2]) == PANELS[seed]
        start = time.perf_counter()
        model,_ = rollback_frames.geometry(seed)
        setup = time.perf_counter()-start
        for frame in PANELS[seed]:
            path = args.out/f"confidence_{seed}_{frame}.json"
            if path.exists():
                continue
            row = trial(model,setup,rows[frame],code,wide)
            temp=path.with_suffix(".tmp")
            temp.write_text(json.dumps(row,allow_nan=False)+"\n")
            temp.replace(path)
            print(seed,frame,"complete",flush=True)
