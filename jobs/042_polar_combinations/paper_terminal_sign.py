"""Audit the exact soft-sign contribution of last-split siblings on a width-64 pre-CRC SCL tree."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from paper_signed import HeldResourceMoments, RepetitionPolarCode, SoftSCL, Work, apply_signs, paper_curve, remove_direct, rollback_frames
from paper_soft_checks import finite_prefix_tree
from paper_prefix_sign import SEEDS


def checks():
    rng = np.random.default_rng(832712)
    count, largest = 0, 0.
    for b in (2,3,4):
        for width in (1,2,4,16,128):
            code = SoftSCL(b,8,4,width)
            for _ in range(5):
                llr = rng.normal(0.,2.,code.n)
                old, new, z, tail, last = finite_prefix_tree(code,llr,terminal=True)
                before = code.decode_means(llr,terminal="bound")
                after = code.decode_means(llr,terminal="resolve")
                for got, expected in zip((*before,*after),(old,z,tail,last,new,z,tail-last,last),strict=True):
                    err = np.max(np.abs(got-expected))
                    largest = max(largest,err)
                    assert err<2e-12
                count += 1
    print(json.dumps(dict(terminal_enumerations=count,max_error=float(largest))))


def inputs(seed, original):
    model,_ = rollback_frames.geometry(seed)
    s,labels = rollback_frames.make_frame(model,seed,0)
    constant = np.array(model.keys,dtype=object)==0
    moments = HeldResourceMoments(model.positions,model.amplitudes,constant,model.n,s.y,s.noise_var,s.k)
    queue = Work(model).patterns(s.y,s.k+5)
    assert original["y_sha256"]==paper_curve.digest(s.y) and original["queue"]==queue.tolist()
    llrs = np.stack([moments.llr(p) for p in queue])
    return model,labels,constant,moments,queue,llrs


def case(seed, original, realize):
    start = time.perf_counter()
    model,labels,constant,moments,queue,llrs = inputs(seed, original)
    soft = SoftSCL(model.b,model.code.n,model.code.crc_bits,64)
    hard = RepetitionPolarCode(model.b,model.code.n,model.code.crc_bits,128)
    setup = time.perf_counter()-start
    start = time.perf_counter()
    data = [soft.decode_means(v,terminal="bound") for v in llrs]
    base = np.stack([d[0] for d in data])
    raw = remove_direct(base,llrs)
    base_secs = time.perf_counter()-start
    mass = np.array([d[3] for d in data])[:,None]
    direct = np.tanh(llrs/2.)
    lo = remove_direct(np.clip(base - mass*(1.+direct), -1., 1.),llrs)
    hi = remove_direct(np.clip(base + mass*(1.-direct), -1., 1.),llrs)
    upper = np.maximum(raw-lo,hi-raw)
    upper[:,constant] = 0.
    record = dict(seed=seed,y=original["y_sha256"],queries=len(queue),setup_s=setup,mean_last=float(mass.mean()),
                  mean_omitted=float(np.mean([d[2] for d in data])),mean_upper=float(upper.mean()),
                  above_002=float((upper>=.02).mean()),base_secs=base_secs)
    if realize:
        start = time.perf_counter()
        revised = [soft.decode_means(v,terminal="resolve") for v in llrs]
        actual = remove_direct(np.stack([v[0] for v in revised]),llrs)
        updated_secs = time.perf_counter()-start
        np.testing.assert_allclose([v[1] for v in revised],[v[1] for v in data],atol=2e-12,rtol=0.)
        np.testing.assert_allclose([v[2]+v[3] for v in revised],[v[2] for v in data],atol=2e-12,rtol=0.)
        movement = np.abs(actual-raw)
        movement[:,constant] = 0.
        assert np.all(movement<=upper+5e-12)
        record["mean_change"] = float(movement.mean())
        record["arms"] = {"held":{k:original["arms"]["held"][k] for k in ("correct","false","all_in")}}
        for mode in (("old","new") if seed%2 else ("new","old")):
            start = time.perf_counter()
            updated,_ = apply_signs(moments,queue,raw if mode=="old" else actual)
            words = []
            for p,v in zip(queue,updated,strict=True):
                payload,_ = hard.decode_list(v)
                if len(payload):
                    words.append(model.word(p,payload[0]))
            elapsed = time.perf_counter()-start
            if mode=="old":
                assert words==original["arms"]["extrinsic"]["words"]
            record["arms"][mode] = dict(words=words, correct=len(set(words)&set(labels)),false=len(set(words)-set(labels)),
                                        all_in=setup+(base_secs if mode=="old" else updated_secs)+elapsed)
    return record


def roundoff_check(folder, archive):
    # The de-tilt derivative is at most exp(abs(LLR)). Each placement's mass is at most the sum over its frame.
    result = []
    for seed in SEEDS:
        original = json.loads((archive/f"signed_{seed}.json").read_text())
        row = json.loads((folder/f"{seed}.json").read_text())
        *_,llrs = inputs(seed,original)
        peak = float(np.max(abs(llrs)))
        mean_bound = float(2.*np.nextafter(row["mean_last"],np.inf)*np.exp(peak))
        result.append(dict(seed=seed,max_llr=peak,mean_upper=mean_bound,individual_upper=len(llrs)*mean_bound))
    record=dict(max_abs_llr=max(r["max_llr"] for r in result), mean_upper=float(np.mean([r["mean_upper"] for r in result])),
                largest_individual_upper=max(r["individual_upper"] for r in result),frames=result)
    (folder/"roundoff.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({k:v for k,v in record.items() if k!="frames"}))


def summarize(folder,realize):
    rows = [json.loads((folder/f"{seed}.json").read_text()) for seed in SEEDS]
    result = {k:float(np.mean([r[k] for r in rows])) for k in ("mean_last","mean_omitted","mean_upper","above_002")}
    result.update(frames=len(rows),queries=sum(r["queries"] for r in rows),frame_range=[min(r["mean_upper"] for r in rows),max(r["mean_upper"] for r in rows)])
    result["passing_frames"] = sum(r["mean_upper"]>=.05 and r["above_002"]>=.10 for r in rows)
    result["bound_pass"] = result["passing_frames"]>=6
    if realize:
        result["mean_change"] = float(np.mean([r["mean_change"] for r in rows]))
        arms = {k:{m:sum(r["arms"][k][m] for r in rows) for m in ("correct","false","all_in")} for k in ("held","old","new")}
        result["arms"] = arms
        result["contrasts"] = {}
        for control in ("held","old"):
            gains = [r["arms"]["new"]["correct"]-r["arms"][control]["correct"] for r in rows]
            result["contrasts"][control] = dict(gain=sum(gains),wins=sum(g>0 for g in gains),losses=sum(g<0 for g in gains),
                leave_best=sum(gains)-max(gains),added_false=arms["new"]["false"]-arms[control]["false"],
                cost_ratio=arms["new"]["all_in"]/arms[control]["all_in"])
        held, old = result["contrasts"]["held"], result["contrasts"]["old"]
        eligible = held["gain"]>=8 and held["wins"]>=6 and held["leave_best"]>0 and held["added_false"]<=3 and held["cost_ratio"]<=2.
        improved = (old["gain"]>=8 and old["wins"]>=4) or (old["added_false"]<=-2 and old["gain"]>=-2)
        result["mechanism_pass"] = eligible and improved
    (folder/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--check",action="store_true")
    p.add_argument("--realize",action="store_true")
    p.add_argument("--summarize",action="store_true")
    p.add_argument("--roundoff-check",action="store_true")
    p.add_argument("--archive",type=Path,default=Path("results/dec42_study/papers/signed"))
    args=p.parse_args()
    folder=args.out/("realized" if args.realize else "bound")
    if args.check:
        checks()
    elif args.roundoff_check:
        roundoff_check(args.out/"bound",args.archive)
    elif args.summarize:
        summarize(folder,args.realize)
    else:
        if args.realize and not json.loads((args.out/"bound"/"summary.json").read_text())["bound_pass"]:
            raise ValueError("Terminal mass envelope did not authorize a realized pass")
        folder.mkdir(parents=True,exist_ok=True)
        for seed in SEEDS:
            path=folder/f"{seed}.json"
            if not path.exists():
                original=json.loads((args.archive/f"signed_{seed}.json").read_text())
                tmp=path.with_suffix(".tmp")
                tmp.write_text(json.dumps(case(seed,original,args.realize),allow_nan=False)+"\n")
                tmp.replace(path)
            print(seed,"complete",flush=True)
