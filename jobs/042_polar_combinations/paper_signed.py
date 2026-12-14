"""One soft-polar signed nuisance update on DEC-36's held first batch; ordinary CRC-list hard decisions."""

import argparse
from collections import Counter
from types import SimpleNamespace
import itertools
import json
from pathlib import Path
import time

import numpy as np

from paper_native import paper_curve, rollback_frames
from paper_soft import SoftSCL
from framework.polar_held_interference import HeldResourceMoments
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import Work


def remove_direct(mean,llr):
    with np.errstate(divide="ignore"):
        log_odds = np.log1p(mean)-np.log1p(-mean)-llr
    return np.tanh(log_odds/2.)


def apply_signs(model, queue, means):
    at, a = model.pos[queue], model.amp[queue]
    delta = means-model.constant
    delta[:,model.constant] = 0.
    additions = model.pi[queue[:,None],at%8]*a*delta
    pool = np.bincount(at.ravel(),weights=additions.ravel(),minlength=len(model.raw))
    weight = model.pi[queue[:,None],at%8]
    other = (1.-1/model.P)/(model.sums[at%8]-weight)
    own = 1./model.P - other*weight
    mean = other*model.mean[at]+own*a*model.constant + other*(pool[at]-additions)
    second = other*model.energy[at]+own*a**2
    variance = model.noise+(model.h-1)*(second-mean**2)
    if np.any(variance<model.noise-1e-13):
        raise ArithmeticError("Invalid chip variance in the signed tagged nuisance law")
    interference = (model.h-1)*mean
    return 2.*a*(model.raw[at]-interference)/variance, interference



def finite():
    rng=np.random.default_rng(908214)
    pos=np.array([[0,1,3,5],[1,2,4,5],[0,2,3,4],[0,1,4,5]])
    amp=rng.uniform(.1,.4,pos.shape)
    const=np.array([True,False,False,False])
    pi=rng.uniform(.2,.9,(4,8))
    mean=np.zeros(6); energy=np.zeros(6)
    for q in range(4):
        wt=pi[q,pos[q]%8]
        mean[pos[q]]+=wt*amp[q]*const
        energy[pos[q]]+=wt*amp[q]**2
    model=SimpleNamespace(pos=pos,amp=amp,constant=const,n=6,P=4,pi=pi,sums=pi.sum(0),mean=mean,
                          energy=energy,noise=.17,h=3,raw=rng.normal(size=6))
    qu=np.array([0,2,3])
    signs=rng.uniform(-.8,.8,(len(qu),4))
    llr,bg=apply_signs(model,qu,signs)
    seen=dict(zip(qu,signs,strict=True))
    for i,p in enumerate(qu):
        for t,j in enumerate(pos[p]):
            atoms=[]
            for q in range(4):
                prob=1/4 if q==p else .75*pi[q,j%8]/(pi[:,j%8].sum()-pi[p,j%8])
                if j not in pos[q]:
                    atoms.append((0.,prob));continue
                ix=int(np.flatnonzero(pos[q]==j)[0])
                prior=float(const[ix])
                if q!=p and q in seen and not const[ix]:
                    prior=seen[q][ix]
                atoms.extend((a*amp[q,ix],prob*(1+a*prior)/2) for a in (-1,1))
            total=[(l+r,pl*pr) for (l,pl),(r,pr) in itertools.product(atoms,repeat=2)]
            mu=sum(x*w for x,w in total)
            var=sum((x-mu)**2*w for x,w in total)+model.noise
            np.testing.assert_allclose(bg[i,t],mu,rtol=0,atol=1e-13)
            np.testing.assert_allclose(llr[i,t],2*amp[p,t]*(model.raw[j]-mu)/var,rtol=0,atol=1e-13)
    # A known intrinsic input alone must yield a uniform extrinsic sign.
    z=rng.uniform(-10.,10.,20)
    np.testing.assert_allclose(remove_direct(np.tanh(z/2.),z),0.,rtol=0,atol=1e-12)
    return dict(tagged_coordinates=llr.size,intrinsic_cancellation=20,repeated_target=True)


def run(seed):
    start=time.perf_counter()
    m,_=rollback_frames.geometry(seed)
    geometry=time.perf_counter()-start
    s,labels=rollback_frames.make_frame(m,seed,0)
    start=time.perf_counter()
    truth=Counter(labels)
    const=np.array(m.keys,dtype=object)==0
    moment=HeldResourceMoments(m.positions,m.amplitudes,const,m.n,s.y,s.noise_var,s.k)
    queue=Work(m).patterns(s.y,s.k+5)
    baseline=np.stack([moment.llr(p) for p in queue])
    ordinary=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128)
    initial_s=time.perf_counter()-start
    start=time.perf_counter()
    soft=SoftSCL(m.b,m.code.n,m.code.crc_bits,64)
    soft_mean=np.stack([soft.decode_means(v)[0] for v in baseline])
    soft_s=time.perf_counter()-start
    traces={}
    order=("held","app","extrinsic") if seed%2 else ("extrinsic","app","held")
    for arm in order:
        start=time.perf_counter()
        if arm=="held":
            llrs,inter=apply_signs(moment,queue,np.broadcast_to(const.astype(float),baseline.shape))
            np.testing.assert_allclose(llrs,baseline,rtol=1e-13,atol=1e-13)
            llrs=baseline
        else:
            means=soft_mean if arm=="app" else remove_direct(soft_mean,baseline)
            llrs,inter=apply_signs(moment,queue,means)
        moment_s=time.perf_counter()-start
        start=time.perf_counter()
        words=[]
        for p,llr in zip(queue,llrs,strict=True):
            payload,_=ordinary.decode_list(llr)
            if len(payload):
                words.append(m.word(p,payload[0]))
        traces[arm]=dict(words=words,inter=inter,soft64=0 if arm=="held" else len(queue),regular128=len(queue),
                         moment_s=0. if arm=="held" else moment_s,hard_s=time.perf_counter()-start)
    noiseless=np.zeros(m.n)
    for w in labels:
        p,values=m.symbols(w)
        noiseless[m.positions[p]]+=values
    index={p:i for i,p in enumerate(queue)}
    for arm,rec in traces.items():
        inter=rec.pop("inter")
        squared=0.
        coords=0
        for w in labels:
            p,values=m.symbols(w)
            if p in index:
                err=inter[index[p]]-(noiseless[m.positions[p]]-values)
                squared+=float(np.dot(err,err))
                coords+=len(err)
        rec.update(correct=sum(w in truth for w in rec["words"]), false=sum(w not in truth for w in rec["words"]),
                   nuisance_sq_error=squared,tagged_coords=coords,
                   all_in=geometry+initial_s+(soft_s if arm!="held" else 0.)+rec["hard_s"]+rec["moment_s"])
    return dict(seed=seed,y_sha256=paper_curve.digest(s.y),queue=queue.tolist(),geometry_s=geometry,initial_s=initial_s,
                soft_s=soft_s,arms=traces)


def summarize(folder):
    rows=[json.loads((folder/f"signed_{seed}.json").read_text()) for seed in range(7101,7113)]
    result={}
    for arm in ("held","app","extrinsic"):
        recs=[r["arms"][arm] for r in rows]
        d=[x["correct"]-r["arms"]["held"]["correct"] for x,r in zip(recs,rows,strict=True)]
        f=sum(x["false"]-r["arms"]["held"]["false"] for x,r in zip(recs,rows,strict=True))
        ratio=sum(x["all_in"] for x in recs)/sum(r["arms"]["held"]["all_in"] for r in rows)
        result[arm]=dict(correct=sum(x["correct"] for x in recs),false=sum(x["false"] for x in recs),
                         wins=sum(y>0 for y in d), losses=sum(y<0 for y in d), gain=sum(d), leave_best=sum(d)-max(d),
                         time_ratio=ratio,all_in_s=sum(x["all_in"] for x in recs),nuisance_mse=sum(x["nuisance_sq_error"] for x in recs)/
                         sum(x["tagged_coords"] for x in recs),scl128=sum(x["regular128"] for x in recs),scl64=sum(x["soft64"] for x in recs),
                         pass_gate=sum(d)>=8 and sum(y>0 for y in d)>=6 and sum(d)-max(d)>0 and f<=3 and ratio<=2.)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",choices=range(7101,7113),default=range(7101,7113))
    p.add_argument("--summarize",action="store_true")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.check:
        print(json.dumps(finite()))
    elif args.summarize:
        out=summarize(args.out)
        (args.out/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
        print(json.dumps(out,indent=2))
    else:
        for seed in args.seeds:
            path=args.out/f"signed_{seed}.json"
            if path.exists():
                continue
            row=run(seed)
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row,allow_nan=False)+"\n")
            tmp.replace(path)
            print(seed,"complete",flush=True)
