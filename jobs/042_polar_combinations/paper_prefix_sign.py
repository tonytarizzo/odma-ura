"""Bound, then conditionally evaluate, CRC-legal signs fixed in discarded SCL subtrees."""

import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np

from paper_confidence import ConfidenceSCL, append_crc, polar_transform
from paper_signed import HeldResourceMoments, RepetitionPolarCode, Work, apply_signs, paper_curve, remove_direct, rollback_frames

SEEDS = range(7101, 7113)


class FixedPrefixSigns:
    def __init__(self, code):
        self.code = code
        g = code.encode(np.eye(code.payload_bits, dtype=np.uint8))
        self.rows = np.packbits(g, axis=1)
        active = np.vstack((np.logical_or.accumulate(g[::-1], axis=0)[::-1], np.zeros(code.n, dtype=bool)))
        self.constant = ~active[0]
        d = np.minimum(np.arange(1, code.k+1), code.payload_bits)
        self.fixed = ~active[d] & ~self.constant

    def base_mean(self, direct, payload, metrics, totals):
        norm = np.logaddexp(totals["listed"], totals["crc_tail"])
        leaf = np.exp(-metrics-norm) @ (1.-2.*self.code.encode(payload)) if len(payload) else np.zeros(self.code.n)
        mean = np.clip(leaf + np.exp(totals["crc_tail"]-norm)*direct, -1., 1.)
        mean[self.constant] = 1.
        return mean, norm

    def decode(self, llr, *, realize=False):
        code = self.code
        logs = np.full(code.k, -np.inf)
        if realize:
            prefix_word = np.zeros((1, self.rows.shape[1]), dtype=np.uint8)
            signs = np.zeros((code.k, code.n))

        def branch(depth, keep, dropped, scores, log_mass):
            nonlocal prefix_word
            logs[depth] = log_mass
            if not realize:
                return

            def words(ids):
                value = prefix_word[ids//2]
                if depth < code.payload_bits:
                    value ^= (ids%2).astype(np.uint8)[:, None]*self.rows[depth]
                return value

            mask = self.fixed[depth]
            if dropped.size and np.any(mask):
                # Listed children have the same legal-suffix factor at this depth.
                prob = np.exp(-scores[dropped] - np.logaddexp.reduce(-scores[dropped]))
                bit = np.unpackbits(words(dropped), axis=1)[:, :code.n][:, mask]
                signs[depth, mask] = prob @ (1.-2.*bit)
            prefix_word = words(keep)

        payload, metrics, totals = code.tree(llr, observe_branch=branch)
        direct = np.tanh(llr/2.)
        base, norm = self.base_mean(direct,payload,metrics,totals)
        weights = np.exp(logs - norm)
        if not np.isclose(weights.sum(), np.exp(totals["crc_tail"]-norm), atol=2e-12):
            raise ArithmeticError("Discarded masses disagree")
        known = weights @ self.fixed
        low = np.clip(base - known*(1.+direct), -1., 1.)
        high = np.clip(base + known*(1.-direct), -1., 1.)
        baseline = remove_direct(base, llr)
        envelope = np.maximum(baseline-remove_direct(low, llr), remove_direct(high, llr)-baseline)
        result = dict(base=base, known=known, envelope=envelope, soft=baseline, tail=weights.sum(),
                      late=weights[np.arange(code.k)>=code.payload_bits-5].sum())
        if realize:
            actual = np.clip(base + weights @ signs - known*direct, -1., 1.)
            result.update(actual=actual, signed=remove_direct(actual,llr))
            if np.any(abs(result["signed"]-baseline) > envelope + 5e-12):
                raise ArithmeticError("Realized recipient-extrinsic sign outside the bound")
        return result


def enumerate_reference(code, llr):
    raw = np.array(list(itertools.product((0,1), repeat=code.n)), dtype=np.uint8)
    x = 1.-2.*polar_transform(raw)
    info = raw[:,code.information]
    legal = np.all(raw[:,code.frozen]==0,axis=1) & np.all(info==append_crc(info[:,:code.payload_bits],code.crc_bits),axis=1)
    globally_constant = np.ptp(x[legal],axis=0)==0
    mass = np.exp(-np.logaddexp(0., -x*llr).sum(axis=1))
    groups, direct = [np.arange(len(raw))], np.tanh(llr/2.)
    z = 0.
    known = np.zeros(code.n)
    raw_mean = np.zeros(code.n)
    changed = np.zeros(code.n)
    for loc in range(code.n):
        kids = [g[raw[g,loc]==b] for g in groups for b in ((0,) if code.frozen[loc] else (0,1))]
        kids.sort(key=lambda g:-mass[g].sum())
        for g in kids[code.list_size:]:
            support = g[legal[g]]
            if not len(support):
                continue
            weight = mass[g].sum()*len(support)/len(g)
            fixed = (np.ptp(x[support],axis=0)==0) & ~globally_constant
            z += weight
            known += weight*fixed
            raw_mean += weight*direct
            changed += weight*np.where(fixed, x[support[0]], direct)
        groups = kids[:code.list_size]
    seen = np.concatenate(groups)
    full = seen[legal[seen]]
    z += mass[full].sum()
    raw_mean = (raw_mean+mass[full]@x[full])/z
    changed = (changed+mass[full]@x[full])/z
    raw_mean[globally_constant] = changed[globally_constant] = 1.
    return raw_mean, changed, known/z


def checks():
    rng = np.random.default_rng(482010)
    count = 0
    largest = 0.
    for b in (2,3,4):
        for width in (1,4,16,128):
            code = ConfidenceSCL(b,8,4,width)
            tracker = FixedPrefixSigns(code)
            for _ in range(6):
                llr = rng.normal(0., 2., code.n)
                row = tracker.decode(llr,realize=True)
                independent = enumerate_reference(code,llr)
                for value, ref in zip((row["base"],row["actual"],row["known"]), independent, strict=True):
                    np.testing.assert_allclose(value,ref,rtol=0.,atol=2e-12)
                    largest = max(largest,np.max(abs(value-ref)))
                count += 1
    print(json.dumps(dict(exhaustive_trees=count,max_error=float(largest))))


def case(seed, archive, realize):
    start = time.perf_counter()
    m,_ = rollback_frames.geometry(seed)
    s, labels = rollback_frames.make_frame(m,seed,0)
    first = json.loads((archive / f"signed_{seed}.json").read_text())
    assert first["y_sha256"] == paper_curve.digest(s.y)
    const = np.array(m.keys,dtype=object)==0
    moments = HeldResourceMoments(m.positions,m.amplitudes,const,m.n,s.y,s.noise_var,s.k)
    queue = Work(m).patterns(s.y,s.k+5)
    assert queue.tolist()==first["queue"]
    llrs = np.stack([moments.llr(p) for p in queue])
    code = ConfidenceSCL(m.b,m.code.n,m.code.crc_bits,64)
    tracker = FixedPrefixSigns(code)
    assert np.array_equal(const,tracker.constant)
    setup = time.perf_counter()-start
    start = time.perf_counter()
    rows = [tracker.decode(llr,realize=realize) for llr in llrs]
    decode_s = time.perf_counter()-start
    envelope = np.stack([v["envelope"] for v in rows])
    record = dict(seed=seed,y=first["y_sha256"],geometry_and_setup=setup,soft_seconds=decode_s,
                  queries=len(queue),mean_upper=float(envelope.mean()),above_002=float((envelope>=.02).mean()),
                  mean_known_mass=float(np.stack([v["known"] for v in rows]).mean()),
                  mean_tail=float(np.mean([v["tail"] for v in rows])),mean_late_mass=float(np.mean([v["late"] for v in rows])))
    if realize:
        truth = set(labels)
        hard = RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128)
        start = time.perf_counter()
        simple = np.stack([remove_direct(tracker.base_mean(np.tanh(v/2.), *code.tree(v))[0],v) for v in llrs])
        plain_seconds = time.perf_counter()-start
        np.testing.assert_allclose(simple,np.stack([r["soft"] for r in rows]),atol=1e-12,rtol=0.)
        record["controls"] = {k:{name:v[name] for name in ("correct","false","all_in")} for k,v in first["arms"].items()}
        record["arms"] = {}
        for arm in ("soft","signed") if seed%2 else ("signed","soft"):
            start = time.perf_counter()
            means = simple if arm=="soft" else np.stack([v[arm] for v in rows])
            updated,_ = apply_signs(moments,queue,means)
            words = []
            for p,llr in zip(queue,updated,strict=True):
                payload,_ = hard.decode_list(llr)
                if len(payload):
                    words.append(m.word(p,payload[0]))
            records = dict(words=words,correct=len(set(words)&truth),false=len(set(words)-truth))
            records["all_in"] = setup+(plain_seconds if arm=="soft" else decode_s)+time.perf_counter()-start
            record["arms"][arm] = records
        record["mean_change"] = float(np.stack([abs(v["signed"]-v["soft"]) for v in rows]).mean())
    return record


def summarize(root, realize):
    folder = root/("realized" if realize else "bound")
    rows = [json.loads((folder/f"{s}.json").read_text()) for s in SEEDS]
    result = {k:float(np.mean([r[k] for r in rows])) for k in ("mean_upper","above_002","mean_known_mass","mean_tail","mean_late_mass")}
    result.update(frames=len(rows), total_queries=sum(r["queries"] for r in rows),
                  passing_frames=sum(r["mean_upper"]>=.05 and r["above_002"]>=.10 for r in rows))
    result["bound_pass"] = result["passing_frames"]>=6
    result["frame_mean_upper_range"] = [min(r["mean_upper"] for r in rows),max(r["mean_upper"] for r in rows)]
    if realize:
        result["mean_change"] = float(np.mean([r["mean_change"] for r in rows]))
        result["arms"] = {a:{k:sum(r["arms"][a][k] for r in rows) for k in ("correct","false","all_in")} for a in ("soft","signed")}
        diff = [r["arms"]["signed"]["correct"]-r["arms"]["soft"]["correct"] for r in rows]
        added_false = result["arms"]["signed"]["false"]-result["arms"]["soft"]["false"]
        held_s = sum(r["controls"]["held"]["all_in"] for r in rows)
        ratio = result["arms"]["signed"]["all_in"]/held_s
        result.update(wins=sum(x>0 for x in diff), losses=sum(x<0 for x in diff), gain=sum(diff), leave_best=sum(diff)-max(diff),
                      added_false=added_false,cost_vs_held=ratio)
        result["mechanism_pass"] = (sum(diff)>=8 and result["wins"]>=6 and result["leave_best"]>0 and added_false<=3 and ratio<=2.)
    (folder/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--archive",type=Path,default=Path("results/dec42_study/papers/signed"))
    p.add_argument("--check",action="store_true")
    p.add_argument("--realize",action="store_true")
    p.add_argument("--summarize",action="store_true")
    args = p.parse_args()
    if args.check:
        checks()
    elif args.summarize:
        print(json.dumps(summarize(args.out,args.realize),indent=2))
    else:
        if args.realize and not json.loads((args.out/"bound"/"summary.json").read_text())["bound_pass"]:
            raise ValueError("Historical envelope failed. Do not run the realized mechanism")
        dest = args.out/("realized" if args.realize else "bound")
        dest.mkdir(parents=True,exist_ok=True)
        for seed in SEEDS:
            target = dest/f"{seed}.json"
            if not target.exists():
                tmp = target.with_suffix(".tmp")
                tmp.write_text(json.dumps(case(seed,args.archive,args.realize),allow_nan=False)+"\n")
                tmp.replace(target)
            print(seed,"complete",flush=True)
