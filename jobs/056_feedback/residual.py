"""Conditional headroom on saved terminal residuals. Oracle labels and channels are for diagnosis only."""
from argparse import ArgumentParser
from collections import Counter
import json

import numpy as np

from trials import ROOT,OUT,design,s
import array54 as arr
import refine54 as ref
import moment


def diagnostics(row):
    plan = design(row["service"],"final")
    k,m = row["k"],row["m"]
    seed = row["seed"]
    bank = s.geometry(plan,row["bank"])
    frame,truth,_ = s.transmit(plan,bank,seed,k,row["db"])
    labels = [a for a in row["action"] if a not in row["extra"]]
    sent = Counter(truth)
    if (sent-Counter(row["action"])).total()!=row["miss"]:
        raise ValueError("Mismatched reference frame")
    seen = {a>>plan.payload for a in labels}
    idx = [i for i,w in enumerate(truth) if w not in row["action"] and w>>plan.payload not in seen]
    stats = dict(seed=seed,m=m,k=k,db=row["db"],lost=row["miss"],unclaimed=len(idx))
    if not idx:
        return stats
    p = np.array([truth[i]>>plan.payload for i in idx])
    x = s.waveform(plan,bank,labels)
    h = np.linalg.solve((x.conj()@x.T).toarray(),x.conj()@s.f.complex_view(frame.y))
    y = frame.y-s.f.iq(x.T@h)
    z,w = arr.whiten(bank,y)
    u0 = s.f.channels(seed,k,m,"rayleigh")[idx]@w*np.sqrt(bank.energy[p,None]/plan.length)
    r = arr.align(bank,z,p)*bank.sign[p,:,None]
    score = s.f.scatter_score(bank,z)
    rank = np.argsort(np.argsort(-score))[p]
    snr,axis = arr.project(r)
    edge = (1+np.sqrt(2*m/plan.length))**2-1
    gate = snr>=plan.cutoff
    active = gate & (rank<plan.limit)
    orig = 2*np.sqrt(np.maximum(snr,0))[:,None]*ref.dot(r,axis)
    oracle = 2*ref.dot(r,u0)
    polar = s.code(plan.payload,plan.r,plan.length)

    def hit(llr,width):
        result = []
        for q,j,v in zip(p,idx,llr):
            data,_ = s.paths(v,polar,width)
            word,_ = s.verify(plan,bank.checks[q],data)
            result.append(word is not None and (int(q)<<plan.payload)+word==truth[j])
        return np.array(result)

    def count(name,hit):
        for suffix,subset in (("",True),("_in",active),("_edge",snr>=edge)):
            stats[name+suffix] = int(np.sum(hit&subset))
    stats.update(gated=int(gate.sum()),seen=int(active.sum()),ranked=int((rank<plan.limit).sum()))
    count("oracle",hit(oracle,32))
    count("raw",hit(orig,32))
    wide = hit(orig,256)
    count("wide",wide)
    # Alternative directions from the same tensor. No true gains or transmitted signs in proposals.
    x = orig.copy()
    norm = (r*r).sum(2)
    union = wide.copy()
    for i in range(3):
        paths,mass,_ = moment.paths(polar,x,32)
        mean = np.einsum("ijk,ij->ik",paths,mass)+(1-mass.sum(1)[:,None])*np.tanh(x/2)
        u = np.einsum("ijk,ij->ik",r,mean)
        leave = ref.dot(r,u)-mean*norm
        x = .5*x+np.sqrt(snr.clip(0))[:,None]*leave/np.maximum(np.linalg.norm(u,axis=1)[:,None],1.)
    extra = hit(x,128)
    count("soft",extra)
    union |= extra
    # Complementary view from the other chips of a polar parity constraint.
    for name,llr in ref.reconnect(plan,bank,z,p[gate]) if gate.any() else []:
        if name in ("iterate","axis1","axis-1"):
            temp = orig.copy()
            temp[gate] = llr
            union |= hit(temp,128)
    count("union",union)
    return stats


CASES = ((6,-5.1),(7,-4.9),(8,-4.6),(10,-8.7),(12,-12.4))


def rows(frames):
    for group,db in CASES:
        for i in range(frames):
            seed = 5970001+group*100+i
            path, = (ROOT/"results/dec54_fading/cluster").glob(f"*/{seed}.json")
            yield next(r for r in json.loads(path.read_text())["rows"] if r["arm"]=="final" and r["db"]==db)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--frames",type=int,default=10)
    parser.add_argument("--read",action="store_true")
    args = parser.parse_args()
    path = OUT/"residual.jsonl"
    if not args.read:
        with path.open("w") as file:
            for r in rows(args.frames):
                file.write(json.dumps(diagnostics(r))+"\n")
                file.flush()
    cases = [json.loads(line) for line in path.read_text().splitlines()]
    print("M K dB frames lost unclaimed ranked gated admitted raw wide coded union true-channel (all and admitted)")
    for m,k,db in sorted(set((r["m"],r["k"],r["db"]) for r in cases)):
        sub = [r for r in cases if (r["m"],r["k"],r["db"])==(m,k,db)]
        totals = sum(map(Counter,sub),Counter())
        print(m,k,db,len(sub),*[totals[a] for a in ("lost","unclaimed","ranked","gated","seen")],
              *[f"{totals[a]}/{totals[a+'_in']}" for a in ("raw","wide","soft","union","oracle")])
