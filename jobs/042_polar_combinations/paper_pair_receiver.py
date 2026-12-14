"""Matched complete scalar SO receivers, and physical augmentation of DEC-39 by their observed packet proposals."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from paper_native import paper_curve,rollback_frames
from paper_pair_sign import PairSCL
import paper_soft
from baselines.polar import PolarCode
from framework.polar_catalogue import run as registered
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from framework.polar_tractable import PolarModel, PolarScenario

SEEDS = (*range(984009,984017), *range(984109,984117))
FRESH = range(1127001,1127017)


class PairReceiverSCL(PairSCL):
    def decode_means(self,llr):
        _,mean,_,normalizer,tail = self.pair(llr,with_tail=True)
        return mean,normalizer,tail


def stage(scenario, grouped):
    ctx = patch.object(paper_soft,"SoftSCL",PairReceiverSCL) if grouped else nullcontext()
    with ctx:
        return paper_soft.soft_stage(scenario,{})


def augment(scenario, action, additions):
    fresh = set(additions)-set(action)
    if not fresh:
        return action, []
    bank = CountBank(scenario,set(action)|fresh)
    fitted,work = bank.refit(Counter(action))
    if not work["converged"]:
        raise RuntimeError("Incomplete postprocessing count fit")
    candidate,_ = support_completion(scenario,fitted,bank.words)
    included = sorted(fresh.intersection(candidate))
    return (dict(candidate) if included else action), included


def run(scenario, *, grouped=True, with_dec39=False):
    first, final, meta = stage(scenario,grouped)
    if with_dec39:
        strong,strong_meta = registered("DEC-39",scenario)
        final,used = augment(scenario,strong,final)
        meta = dict(soft=meta,dec39=strong_meta,included=used)
    return final,meta


def check_small():
    code = PolarCode(4,16,4,128)
    model = PolarModel(code,np.arange(32).reshape(2,16),np.ones((2,16))/4.,32)
    truth = {5:1,20:1}
    s = PolarScenario(model,model.waveform(5)+model.waveform(20),2,.001)
    assert run(s,grouped=False)[0] == run(s,grouped=True)[0] == truth
    assert augment(s,{5:1},{20:1}) == (truth,[20])
    assert augment(s,truth,{19:1}) == (truth,[])
    print("Both two-user soft receivers recovered both packets. Physical augmentation accepted a missing packet and rejected a false one.")


def case(seed, root):
    start = time.perf_counter()
    model,_ = rollback_frames.geometry(seed)
    setup = time.perf_counter()-start
    s,labels = rollback_frames.make_frame(model,seed,0)
    pane = "A" if seed<984100 else "B"
    strong = json.loads((root/"joined_transfer"/pane/f"{seed}.json").read_text())
    native = json.loads((root/pane/f"prefix_{seed}.json").read_text())
    assert labels==native["labels"] and native["y"]==strong["y"]==paper_curve.digest(s.y)
    base = strong["arms"]["join"]
    original = dict(base["action"])
    ordinary = paper_curve.score(labels,original)
    assert ordinary["count_misses"]==base["misses"] and ordinary["false_copies"]==base["false"]
    base_s = base["seconds"]+strong["geometry_seconds"]
    rows = {}
    for arm in (("paper","pair") if seed%2 else ("pair","paper")):
        start = time.perf_counter()
        first,final,meta = stage(s,arm=="pair")
        elapsed = time.perf_counter()-start
        start = time.perf_counter()
        combined,included = augment(s,original,final)
        addition_s = time.perf_counter()-start
        fresh = set(final)-set(original)
        rows[arm] = dict(first_action=sorted(first.items()),action=sorted(final.items()),aug_action=sorted(combined.items()),
                         first=paper_curve.score(labels,first),final=paper_curve.score(labels,final),
                         augmented=paper_curve.score(labels,combined),new_true=len(fresh.intersection(labels)),
                         new_false=len(fresh.difference(labels)),included=included,rounds=len(meta["rounds"]),
                         narrow_calls=sum(v["scl64_calls"] for v in meta["rounds"]),seconds=elapsed+setup,
                         augmented_seconds=base_s+elapsed+addition_s,positions=meta["patterns"])
    assert rows["paper"]["positions"]==rows["pair"]["positions"]
    return dict(seed=seed,y=strong["y"],strong=ordinary,original_action=sorted(original.items()),strong_s=base_s,arms=rows)


def comparison(new,old):
    delta=[b["count_misses"]-a["count_misses"] for a,b in zip(new,old,strict=True)]
    return dict(saved=sum(delta),wins=sum(v>0 for v in delta),losses=sum(v<0 for v in delta),leave_best=sum(delta)-max(delta),
                a=sum(delta[:8]),b=sum(delta[8:]),extra_false=sum(a["false_copies"]-b["false_copies"] for a,b in zip(new,old,strict=True)))


def qualifies(row):
    return (row["saved"]>=12 and row["a"]>0 and row["b"]>0 and row["wins"]>=8 and row["leave_best"]>0
            and row["extra_false"]<=2 and row["cost_ratio"]<=1.5)


def fresh_case(seed):
    start=time.perf_counter()
    model,_=rollback_frames.geometry(seed)
    setup=time.perf_counter()-start
    s,labels=rollback_frames.make_frame(model,seed,0)
    y=paper_curve.digest(s.y)
    arms={}
    for arm in (("paper","pair") if seed%2 else ("pair","paper")):
        start=time.perf_counter()
        first,final,meta=stage(s,arm=="pair")
        seconds=time.perf_counter()-start
        arms[arm]=dict(first=paper_curve.score(labels,first),final=paper_curve.score(labels,final),first_action=sorted(first.items()),
                       action=sorted(final.items()),positions=meta["patterns"],narrow_calls=sum(r["scl64_calls"] for r in meta["rounds"]),
                       seconds=seconds+setup)
    assert arms["paper"]["positions"]==arms["pair"]["positions"] and paper_curve.digest(s.y)==y
    return dict(seed=seed,y=y,labels=labels,geometry_s=setup,arms=arms)


def fresh_summary(folder):
    rows=[json.loads((folder/f"{s}.json").read_text()) for s in FRESH]
    assert len({r["y"] for r in rows})==len(rows)
    for seed,r in zip(FRESH,rows,strict=True):
        assert r["seed"]==seed and len(r["labels"])==100
        for v in r["arms"].values():
            assert paper_curve.score(r["labels"],dict(v["first_action"]))==v["first"]
            assert paper_curve.score(r["labels"],dict(v["action"]))==v["final"]
    arms={}
    for arm in ("paper","pair"):
        items=[r["arms"][arm] for r in rows]
        rec={n:sum(v[n] for v in items) for n in ("seconds","narrow_calls")}
        rec.update({k:{n:sum(v[k][n] for v in items) for n in ("count_misses","false_copies","output_copies")}
                    for k in ("first","final")})
        arms[arm]=rec
    contrast=comparison([r["arms"]["pair"]["final"] for r in rows],[r["arms"]["paper"]["final"] for r in rows])
    contrast["cost_ratio"]=arms["pair"]["seconds"]/arms["paper"]["seconds"]
    out=dict(frames=len(rows),arms=arms,contrast=contrast,soft_gate=qualifies(contrast))
    (folder/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


def summarize(folder):
    rows=[json.loads((folder/f"{seed}.json").read_text()) for seed in SEEDS]
    totals={}
    for arm in ("paper","pair"):
        items=[v["arms"][arm] for v in rows]
        result={k:sum(v[k] for v in items) for k in ("seconds","augmented_seconds","narrow_calls","new_true","new_false")}
        for endpoint in ("first","final","augmented"):
            result[endpoint]={k:sum(v[endpoint][k] for v in items) for k in ("count_misses","false_copies","output_copies")}
        totals[arm]=result
    original=[v["strong"] for v in rows]
    old=[v["arms"]["paper"]["final"] for v in rows]
    new=[v["arms"]["pair"]["final"] for v in rows]
    new_aug=[v["arms"]["pair"]["augmented"] for v in rows]
    old_aug=[v["arms"]["paper"]["augmented"] for v in rows]
    soft=comparison(new,old);soft["cost_ratio"]=totals["pair"]["seconds"]/totals["paper"]["seconds"]
    augmented={name:comparison(new_aug,ref) for name,ref in (("DEC-39",original),("DEC-39+paper",old_aug))}
    strong_s=sum(r["strong_s"] for r in rows)
    ratio=totals["pair"]["augmented_seconds"]/strong_s
    soft_pass=qualifies(soft)
    strong_pass=ratio<=2. and all(v["saved"]>=2 and v["wins"]>=2 and v["leave_best"]>=0 and v["extra_false"]<=v["saved"] for v in augmented.values())
    out=dict(frames=len(rows),arms=totals,soft=soft,soft_gate=soft_pass,augmented=augmented,augmented_cost_ratio=ratio,
             augmented_gate=strong_pass,strong_s=strong_s,strong_missed=sum(v["count_misses"] for v in original),strong_false=sum(v["false_copies"] for v in original))
    (folder/"summary.json").write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))


def verify(folder, study):
    for seed in SEEDS:
        row=json.loads((folder/f"{seed}.json").read_text())
        group="A" if seed<984100 else "B"
        shared=json.loads((study/group/f"prefix_{seed}.json").read_text())
        assert row["seed"]==seed and row["y"]==shared["y"]
        truth=shared["labels"];base=dict(row["original_action"])
        assert paper_curve.score(truth,base)==row["strong"]
        for arm in row["arms"].values():
            for action,metric in (("first_action","first"),("action","final"),("aug_action","augmented")):
                assert paper_curve.score(truth,dict(arm[action]))==arm[metric]
            extra=set(dict(arm["action"]))-set(base)
            assert all((w>>87) in arm["positions"] for w in dict(arm["action"]))
            assert arm["new_true"]==len(extra.intersection(truth)) and arm["new_false"]==len(extra.difference(truth))
            assert set(arm["included"])<=extra and arm["narrow_calls"]==arm["rounds"]*len(arm["positions"])
    model,_=rollback_frames.geometry(SEEDS[0])
    s,_=rollback_frames.make_frame(model,SEEDS[0],0)
    cold,_=run(s,grouped=True,with_dec39=True)
    archived=json.loads((folder/f"{SEEDS[0]}.json").read_text())
    assert cold==dict(archived["arms"]["pair"]["aug_action"])
    print("Verified all 16 physical cases, 96 rescored outputs and one complete cold DEC-39 plus grouped-SO run.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--study",type=Path,default=Path("results/dec42_study"))
    p.add_argument("--summarize",action="store_true")
    p.add_argument("--check",action="store_true")
    p.add_argument("--verify",action="store_true")
    p.add_argument("--fresh",action="store_true")
    args=p.parse_args()
    if args.check:
        check_small()
        raise SystemExit(0)
    if not json.loads((args.study/"papers/root_pair/summary.json").read_text())["pass"]:
        raise ValueError("Deferred receiver requires a passing historical sign-opportunity gate")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.fresh:
        if not json.loads((args.out/"summary.json").read_text())["soft_gate"]:
            raise ValueError("Fresh standalone receiver check requires a passing development gate")
        folder=args.out/"fresh"
        folder.mkdir(exist_ok=True)
        if args.summarize:
            fresh_summary(folder)
        else:
            for seed in FRESH:
                path=folder/f"{seed}.json"
                if not path.exists():
                    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(fresh_case(seed),allow_nan=False)+"\n");tmp.replace(path)
                print(seed,"complete",flush=True)
    elif args.verify:
        verify(args.out,args.study)
    elif args.summarize:
        summarize(args.out)
    else:
        for seed in SEEDS:
            path=args.out/f"{seed}.json"
            if not path.exists():
                temp=path.with_suffix(".tmp");temp.write_text(json.dumps(case(seed,args.study),allow_nan=False)+"\n");temp.replace(path)
            print(seed,"complete",flush=True)
