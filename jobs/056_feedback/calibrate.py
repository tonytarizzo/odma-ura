"""Can isolated-mask thresholds and an independent first-pass calibration forecast a complete receiver?"""
from argparse import ArgumentParser
from dataclasses import replace
import json

import numpy as np

import trials as t
import feedback
import power
import measure

CASES = [
    ("confirm8","anchor",320,-4.7),("confirm4","four",320,2.25),("confirm16","sixteen",320,-8.8),
    ("old50 new50","large",300,-13.),("six","m6",300,-3.55),("twelve","m12",300,-7.),
    ("short","b64",300,-4.9),("long","b128",300,-5.2)
]


def opening(service,k,db,seed):
    p = replace(t.design(service,"final"),passes=1)
    bank = t.s.geometry(p,seed+5000)
    frame,labels,_ = t.s.transmit(p,bank,seed,k,db)
    control,_ = t.s.run(frame,combine="adaptive")
    direct = p.service.m>=12
    new,meta = feedback.run(frame,mode="fit_joint1" if direct else "leave_thrice",direct=direct)
    first = list(new)[:meta["rounds"][0][1]]
    return len(set(control)&set(labels)),len(set(first)&set(labels))


def predict(service,k,db,counts):
    p = t.design(service,"final")
    forecasts = []
    for count in counts:
        eta = power.stall.fit(p,k,db,count)
        v,total = power.stall.ordered(p,k,eta,frames=2048,coherent=.5)
        b = power.thresholds(v,total,p.passes)
        # Predict misses only. One conventional placement-collision allowance, no double-counting false reports.
        budget = .10-power.g.collisions(p.j,k)
        noise = np.quantile(b,budget,method="lower")
        forecasts.append((float(eta),float(-10*np.log10(p.service.bits*noise)) if noise>0 else None))
    return forecasts


def results():
    for names,service,k,db in CASES:
        path = t.OUT/f"fit-{service}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        frames = sum((measure.archive(a) for a in names.split()),[])
        for r in frames:
            r["combined"] = r["miss"]/k
        measured = measure.curves(frames)
        forecast = np.array([v[1] for v in record["forecasts"]],float)
        actual = np.array([measured[arm][3][0] for arm in ("final","new")])
        print(service,"reads / multiplier / predicted dB / measured dB / predicted vs measured savings",
              np.round(np.r_[np.mean(record["counts"],axis=0),[x[0] for x in record["forecasts"]],forecast,actual,
                             forecast[0]-forecast[1],actual[0]-actual[1]],3))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--read",action="store_true")
    args = parser.parse_args()
    if args.read:
        results()
    else:
        power.g.OUT = t.OUT
        t.OUT.mkdir(parents=True,exist_ok=True)
        t.job.compare.build_worker()
        for i,(_,service,k,db) in enumerate(CASES):
            path = t.OUT/f"fit-{service}.json"
            if path.exists():
                continue
            counts = [opening(service,k,db,56360000+100*i+j) for j in range(12)]
            forecasts = predict(service,k,db,np.mean(counts,axis=0))
            path.write_text(json.dumps(dict(counts=counts,forecasts=forecasts)))
            print(service,np.mean(counts,axis=0),forecasts,flush=True)
