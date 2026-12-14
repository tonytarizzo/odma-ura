"""Use a known left Arikan partial sum to pool omitted mass with the same physical sign-pair relation."""

import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np

from paper_terminal_sign import SEEDS, SoftSCL, inputs, remove_direct
from baselines.polar import polar_transform


def pair_fields(left, llr):
    h = len(llr)//2
    eps = 1.-2.*left
    right = np.tanh((eps*llr[:h]+llr[h:])/2.)
    return np.concatenate((eps*right,right),axis=-1)


class PairSCL(SoftSCL):
    def pair(self, llr, *, with_tail=False):
        earlier, bucket = [], np.full(self.list_size, -np.inf)
        pair_mean = None
        def visit(alpha, pm, start, tag):
            nonlocal pair_mean
            paths, width = alpha.shape
            if self._rate_zero[(self.n+start)//width]:
                return np.zeros_like(alpha,dtype=np.uint8), pm+np.logaddexp(0.,-alpha).sum(1), np.arange(paths)
            if width==1:
                scores = (pm[:,None]+np.logaddexp(0.,-alpha*np.array([1.,-1.]))).ravel()
                order=np.argsort(scores,kind="stable")
                drop,keep=order[self.list_size:],order[:self.list_size]
                if len(drop):
                    log_weight=-scores[drop]-self.frozen_after[start]*np.log(2.)
                    if tag is None:
                        earlier.append(np.logaddexp.reduce(log_weight))
                    else:
                        np.logaddexp.at(bucket,tag[drop//2],log_weight)
                return (keep%2).astype(np.uint8)[:,None],scores[keep],keep//2
            half=width//2
            a,b=alpha[:,:half],alpha[:,half:]
            left, first, origin=visit(np.logaddexp(0.,a+b)-np.logaddexp(a,b),pm,start,tag)
            right_alpha=b[origin]+(1.-2.*left)*a[origin]
            if width==self.n:
                pair_mean=pair_fields(left,llr)
                right_tag=np.arange(len(left))
            else:
                right_tag=None if tag is None else tag[origin]
            right,last,end=visit(right_alpha,first,start+half,right_tag)
            return np.concatenate((left[end]^right,right),1),last,origin[end]

        x, metric, _ = visit(llr[None,:],np.zeros(1),0,None)
        seen=np.logaddexp.reduce(-metric)
        before=np.logaddexp.reduce(earlier)
        after=np.logaddexp.reduce(bucket)
        norm=np.logaddexp(seen,np.logaddexp(before,after))
        direct=np.tanh(llr/2.)
        old=np.exp(-metric-norm)@(1.-2.*x)+np.exp(np.logaddexp(before,after)-norm)*direct
        weights=np.exp(bucket[:len(pair_mean)]-norm)
        new=old+weights@(pair_mean-direct)
        result = np.clip(old,-1.,1.),np.clip(new,-1.,1.),float(after-norm),float(norm)
        return (*result,float(np.exp(np.logaddexp(before,after)-norm))) if with_tail else result


def brute(code,llr):
    u=np.array(list(itertools.product((0,1),repeat=code.n)),np.uint8)
    x=1.-2.*polar_transform(u)
    prob=np.exp(-np.logaddexp(0.,-x*llr).sum(1))
    groups=[np.arange(len(u))]
    direct=np.tanh(llr/2.)
    total=after=0.
    signed=np.zeros(code.n)
    for i in range(code.n):
        kids=[g[u[g,i]==v] for g in groups for v in ((0,) if code.frozen[i] else (0,1))]
        kids.sort(key=lambda g:-prob[g].sum())
        for g in kids[code.list_size:]:
            mass=prob[g].sum()*2.**(-int(code.frozen[i+1:].sum()))
            total+=mass
            if i<code.n//2:
                signed+=mass*direct
            else:
                # Direct enumeration of the two physically allowed orientations with the specified pair observations.
                eps=x[g[0],:code.n//2]*x[g[0],code.n//2:]
                weights=np.exp(np.array([-1.,1.])[:,None]*(eps*llr[:len(eps)]+llr[len(eps):])/2.)
                m=(weights[1]-weights[0])/weights.sum(0)
                signed+=mass*np.r_[eps*m,m]
                after+=mass
        groups=kids[:code.list_size]
    leaves=np.concatenate(groups)
    total+=prob[leaves].sum()
    signed+=prob[leaves]@x[leaves]
    return signed/total,after/total,np.log(total)


def checks():
    rng=np.random.default_rng(620913)
    count,err=0,0.
    for b in (2,3,4):
        for width in (1,2,4,16,128):
            code=PairSCL(b,8,4,width)
            for _ in range(5):
                llr=rng.normal(0.,2.,code.n)
                old,new,lw,z=code.pair(llr)
                expected,weight,exact=brute(code,llr)
                plain,plain_z,_=code.decode_means(llr)
                for a,v in ((old,plain),(new,expected),(np.exp(lw),weight),(z,exact),(z,plain_z)):
                    err=max(err,float(np.max(abs(a-v))))
                    np.testing.assert_allclose(a,v,atol=2e-12,rtol=0.)
                count+=1
    print(json.dumps(dict(fully_enumerated_trees=count,max_error=err)))


def case(seed, original):
    model,_,constant,_,queue,llrs=inputs(seed,original)
    code=PairSCL(model.b,model.code.n,model.code.crc_bits,64)
    times={}
    for arm in (("published","pair") if seed%2 else ("pair","published")):
        start=time.perf_counter()
        if arm=="published":
            standard=[code.decode_means(l) for l in llrs]
        else:
            modified=[code.pair(l) for l in llrs]
        times[arm]=time.perf_counter()-start
    lhs=np.stack([v[0] for v in standard]);other=np.stack([v[1] for v in modified])
    np.testing.assert_allclose(lhs,np.stack([v[0] for v in modified]),atol=2e-12,rtol=0.)
    np.testing.assert_allclose([v[1] for v in standard],[v[3] for v in modified],atol=2e-12,rtol=0.)
    displacement=abs(remove_direct(other,llrs)-remove_direct(lhs,llrs))[:,~constant]
    return dict(seed=seed,y=original["y_sha256"],queries=len(queue),mean_right=float(np.mean([np.exp(v[2]) for v in modified])),
                mean_omitted=float(np.mean([v[2] for v in standard])),extrinsic_movement=float(displacement.mean()),
                above_002=float((displacement>=.02).mean()),times=times)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--check",action="store_true")
    p.add_argument("--summarize",action="store_true")
    p.add_argument("--archive",type=Path,default=Path("results/dec42_study/papers/signed"))
    args=p.parse_args()
    if args.check:
        checks()
    elif args.summarize:
        rows=[json.loads((args.out/f"{s}.json").read_text()) for s in SEEDS]
        result={k:float(np.mean([v[k] for v in rows])) for k in ("mean_right","mean_omitted","extrinsic_movement","above_002")}
        result.update(queries=sum(v["queries"] for v in rows),frames=len(rows),times={k:sum(v["times"][k] for v in rows) for k in ("published","pair")})
        result["passing_frames"]=sum(v["mean_right"]>=.10 and v["extrinsic_movement"]>=.05 and v["above_002"]>=.10 for v in rows)
        result["pass"]=result["passing_frames"]>=6
        (args.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))
    else:
        args.out.mkdir(parents=True,exist_ok=True)
        for seed in SEEDS:
            path=args.out/f"{seed}.json"
            if not path.exists():
                source=json.loads((args.archive/f"signed_{seed}.json").read_text())
                tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(case(seed,source),allow_nan=False)+"\n");tmp.replace(path)
            print(seed,"complete",flush=True)
