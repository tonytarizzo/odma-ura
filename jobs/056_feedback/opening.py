"""Score first-pass proposals. The true labels are only used after the receiver has chosen its lists."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from time import perf_counter

import numpy as np
from trials import OUT,design,s
import feedback as fb

CASES = [("anchor",320,-4.6),("sixteen",320,-8.7),("four",320,2.5),("anchor",100,-5.6)]
MODES = ["plain","cal","axis","li","li_axis","bp","bp_axis","second","second_axis"]


def trial(args):
    service,k,db,seed,modes = args
    plan = design(service,"final")
    bank = s.geometry(plan,seed+5000)
    obs,truth,_ = s.transmit(plan,bank,seed,k,db)
    p,score,raw = s.f.screen(bank,obs.y,plan.limit,scatter=True)
    n = int((score>=plan.cutoff).sum())
    p,raw = p[:n],raw[:n]
    z = fb.arr.whiten(bank,obs.y)[0]
    records = []
    for mode in modes:
        start = perf_counter()
        llrs = fb.joint(plan,bank,z,p,mode)
        if llrs is None:
            llrs = raw
        seconds = perf_counter()-start
        labels = []
        for q,x in zip(p,llrs):
            data,_ = s.query(plan,bank.checks[q],x,plan.width)
            if data is not None:
                labels.append((int(q)<<plan.payload)+data)
        records.append(dict(service=service,k=k,db=db,seed=seed,mode=mode,n=n,seconds=seconds,
                            correct=len(set(labels)&set(truth)),wrong=len(set(labels)-set(truth))))
    return records


def report(rows):
    print("service K dB mode n correct wrong ms")
    for service,k,db in CASES:
        for mode in sorted({r["mode"] for r in rows}):
            sub = [r for r in rows if (r["service"],r["k"],r["db"],r["mode"])==(service,k,db,mode)]
            if sub:
                print(service,k,db,mode,len(sub),round(np.mean([r["correct"] for r in sub]),2),
                      sum(r["wrong"] for r in sub),round(1000*np.median([r["seconds"] for r in sub]),1))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes",nargs="+",default=MODES)
    parser.add_argument("--frames",type=int,default=8)
    parser.add_argument("--seed",type=int,default=56030000)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--name",default="opening")
    parser.add_argument("--read",action="store_true")
    args = parser.parse_args()
    path = OUT/f"{args.name}.jsonl"
    if not args.read:
        OUT.mkdir(exist_ok=True,parents=True)
        cases = [(*case,args.seed+i,args.modes) for i in range(args.frames) for case in CASES]
        with path.open("w") as dest, ProcessPoolExecutor(args.workers) as pool:
            for sample in pool.map(trial,cases):
                dest.write(json.dumps(sample)+"\n")
                dest.flush()
    report([r for line in path.read_text().splitlines() for r in json.loads(line)])
