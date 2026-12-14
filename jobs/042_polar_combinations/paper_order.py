"""CRC-provisional ordering of the first queue; all decisions and later stages use the actual serial receiver."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from paper_native import paper_curve,rollback_frames
from paper_signed import HeldResourceMoments,RepetitionPolarCode,SoftSCL,Work,apply_signs,remove_direct
from framework import polar_serial_repair as serial

ARMS=("serial","unsigned","signed")
SEEDS={"dev":tuple(range(7113,7129)), "A":tuple(range(991001,991033)), "B":tuple(range(991033,991065))}


def predict(s, mode):
    m=s.model
    constant=np.array(m.keys,dtype=object)==0
    queue=Work(m).patterns(s.y,s.k+5)
    held=HeldResourceMoments(m.positions,m.amplitudes,constant,m.n,s.y,s.noise_var,s.k)
    llrs=np.stack([held.llr(p) for p in queue])
    if mode=="signed":
        code=SoftSCL(m.b,m.code.n,m.code.crc_bits,64)
        rows=[code.decode_means(llr,crc_flag=True) for llr in llrs]
        small=np.array([v[3] for v in rows])
        external=remove_direct(np.stack([v[0] for v in rows]),llrs)
        llrs,_=apply_signs(held,queue,external)
    elif mode=="unsigned":
        code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,64)
        small=np.array([len(code.decode_list(v)[0])>0 for v in llrs])
    else:
        raise ValueError(mode)
    wide=np.array([len(m.code.decode_list(v)[0])>0 for v in llrs])
    ready=small|wide
    return np.concatenate((queue[ready],queue[~ready])),queue[ready].tolist()


def provider(s, mode, log):
    start=time.perf_counter()
    queue,ready=predict(s,mode)
    prep=time.perf_counter()-start

    class FirstWork(Work):
        def __init__(self,model):
            super().__init__(model)
            self.first=True

        def patterns(self,residual,limit):
            if not self.first:
                return super().patterns(residual,limit)
            self.first=False
            if limit!=len(queue) or not np.array_equal(s.y,residual):
                raise ValueError("Unexpected initial native queue context")
            return queue

    with patch.object(serial,"Work",FirstWork):
        accepted,meta=serial.native(s)
    first_words=[w for w,step in accepted.items() if step==0]
    meta["seconds"]+=prep
    log.update(ready=ready,preparation_s=prep,extra64=len(queue),extra128=len(queue),first_words=first_words)
    return accepted,meta


def case(seed):
    start=time.perf_counter()
    m,_=rollback_frames.geometry(seed)
    setup=time.perf_counter()-start
    s,truth=rollback_frames.make_frame(m,seed,0)
    yhash=paper_curve.digest(s.y)
    arms={}
    shift=seed%len(ARMS)
    for arm in ARMS[shift:]+ARMS[:shift]:
        log=dict(ready=[],preparation_s=0.,extra64=0,extra128=0)
        start=time.perf_counter()
        if arm=="serial":
            output,meta=serial.prefix(s)
        else:
            output,meta=serial.prefix(s,provider=lambda sc:provider(sc,arm,log))
        output,meta=serial.finish(s,output,meta)
        elapsed=time.perf_counter()-start
        if paper_curve.digest(s.y)!=yhash or not meta["complete"]:
            raise ValueError("Changed physical input or incomplete receiver")
        if arm=="serial":
            n0=meta["native"]["rounds"][0]
            log["first_words"]=meta["native_accepted"][:n0]
        first=set(log["first_words"])
        ready=set(log["ready"])
        first_patterns={m.split(w)[0] for w in first}
        log.update(first_true=len(first.intersection(truth)),first_false=len(first.difference(truth)),
                   promoted_without_first_hit=len(ready-first_patterns))
        arms[arm]=dict(metrics=paper_curve.score(truth,output),action=sorted(output.items()),
                       native_calls=meta["native"]["calls"],native_rounds=meta["native"]["rounds"],
                       native_seconds=meta["native"]["seconds"],seconds=elapsed,all_in=elapsed+setup,**log)
    return dict(seed=seed,y_sha256=yhash,geometry_s=setup,arms=arms)


def summarize(folder,panel):
    rows=[json.loads((folder/f"order_{seed}.json").read_text()) for seed in SEEDS[panel]]
    totals={}
    for k in ARMS:
        rr=[r["arms"][k] for r in rows]
        totals[k]=dict(misses=sum(v["metrics"]["count_misses"] for v in rr),false=sum(v["metrics"]["false_copies"] for v in rr),
                       seconds=sum(v["all_in"] for v in rr),native_calls=sum(v["native_calls"] for v in rr),
                       extra64=sum(v["extra64"] for v in rr),extra128=sum(v["extra128"] for v in rr),
                       first_true=sum(v["first_true"] for v in rr),first_false=sum(v["first_false"] for v in rr),
                       predicted=sum(len(v["ready"]) for v in rr),unconfirmed=sum(v["promoted_without_first_hit"] for v in rr))
    comparisons={}
    for ctrl in ("serial","unsigned"):
        gains=[r["arms"][ctrl]["metrics"]["count_misses"]-r["arms"]["signed"]["metrics"]["count_misses"] for r in rows]
        comparisons[ctrl]=dict(saved=sum(gains),wins=sum(x>0 for x in gains), losses=sum(x<0 for x in gains),
                               leave_best=sum(gains)-max(gains),added_false=totals["signed"]["false"]-totals[ctrl]["false"])
    ratio=totals["signed"]["seconds"]/totals["serial"]["seconds"]
    error_gate=ratio<=2. and all(c["saved"]>=2 and c["wins"]>=2 and c["leave_best"]>=0 and c["added_false"]<=c["saved"]
                                 for c in comparisons.values())
    weighted={k:v["native_calls"]+v["extra64"]*.5+v["extra128"] for k,v in totals.items()}
    cost_gate=(ratio<=.9 and weighted["signed"]<=.9*weighted["serial"] and all(c["losses"]==0 for c in comparisons.values()))
    return dict(panel=panel, frames=len(rows), totals=totals, comparisons=comparisons, wall_ratio=ratio,
                width_weighted=weighted,error_gate=error_gate,cost_gate=cost_gate)


def validate_flags():
    rr=np.random.default_rng(842990)
    checked=0
    for n in (16,64,512):
        b=4 if n<512 else 87
        c=4 if n<512 else 16
        l=8 if n<512 else 64
        normal=RepetitionPolarCode(b,n,c,l)
        soft=SoftSCL(b,n,c,l)
        for alpha in (.3,1.5,6.):
            payload=rr.integers(2,size=b,dtype=np.uint8)
            z=alpha*(1.-2.*normal.encode(payload))+rr.normal(size=n)
            assert soft.decode_means(z,crc_flag=True)[3]==bool(len(normal.decode_list(z)[0]))
            checked+=1
    print("Matched initial legal flags on",checked,"ordinary and SO trees")


def verify_development(folder, reference):
    confirmed = 0
    for seed in SEEDS["dev"]:
        record = json.loads((folder/f"order_{seed}.json").read_text())
        prior = json.loads((reference/f"online_{seed}.json").read_text())
        assert record["seed"] == prior["seed"] and prior["ebn0"] == .5 and record["y_sha256"] == prior["y"]
        original = record["arms"]["serial"]
        assert original["native_calls"] == prior["prefix"]["native_calls"]
        assert original["native_rounds"] == prior["prefix"]["native_rounds"]
        assert set(original["first_words"]) <= set(dict(prior["native"]["action"]))
        truth = Counter(prior["labels"])
        for arm in ARMS:
            row = record["arms"][arm]
            assert paper_curve.score(prior["labels"], dict(row["action"])) == row["metrics"]
            first = Counter(row["first_words"])
            assert (first & truth).total() == row["first_true"] and (first-truth).total() == row["first_false"]
            confirmed += 1
    print(f"Verified {len(SEEDS['dev'])} observation digests and native trajectories, and {confirmed} complete count actions.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--panel",choices=SEEDS,default="dev")
    p.add_argument("--summarize",action="store_true")
    p.add_argument("--check",action="store_true")
    p.add_argument("--verify-reference",type=Path,metavar="DEVELOPMENT_DIR")
    args=p.parse_args()
    folder=args.out/args.panel
    folder.mkdir(parents=True,exist_ok=True)
    if args.check:
        validate_flags()
    elif args.verify_reference:
        if args.panel != "dev":
            raise ValueError("The independent native-reference check uses the historical development seeds")
        verify_development(folder, args.verify_reference)
    elif args.summarize:
        result=summarize(folder,args.panel)
        (folder/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))
    else:
        if args.panel!="dev":
            gate=json.loads((args.out/"dev"/"summary.json").read_text())
            if not (gate["error_gate"] or gate["cost_gate"]):
                raise ValueError("The frozen development gate did not admit confirmation")
        for seed in SEEDS[args.panel]:
            f=folder/f"order_{seed}.json"
            if f.exists():
                continue
            tmp=f.with_suffix(".tmp")
            tmp.write_text(json.dumps(case(seed),allow_nan=False)+"\n")
            tmp.replace(f)
            print(seed,"complete",flush=True)
