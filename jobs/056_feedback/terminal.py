"""Optional last list on unclaimed placements only. Replay saved 054/056 decisions without simulation labels."""
from collections import Counter
from time import perf_counter
import json

import numpy as np

from trials import OUT,design,s,read
import array54 as arr
import refine54 as ref
import screen
import moment


def update(rows,raw,strength,code,iterations=2):
    # Re-estimate the line with soft paths, excluding the current chip from its own vote.
    x = raw.copy()
    power = (rows*rows).sum(2)
    for _ in range(iterations):
        signs,w,_ = moment.paths(code,x,16)
        mu = np.einsum("ijk,ij->ik",signs,w)+(1-w.sum(1)[:,None])*np.tanh(x/2)
        h = np.einsum("ijk,ij->ik",rows,mu)
        loo = ref.dot(rows,h)-mu*power
        x = .5*x+np.sqrt(strength)[:,None]*loo/np.maximum(np.linalg.norm(h,axis=1)[:,None],1.)
    return x


def proposals(frame,labels,method,limit):
    plan,bank,y = frame.design,frame.bank,frame.y
    x = s.waveform(plan,bank,labels)
    h = np.linalg.solve((x.conj()@x.T).toarray(),x.conj()@s.f.complex_view(y))
    residual = y-s.f.iq(x.T@h)
    edge = (1+np.sqrt(2*plan.service.m/plan.length))**2-1
    threshold = edge+.4*(plan.cutoff-edge)
    p,strength,raw = screen.screen(plan,bank,residual,threshold)
    ix = np.flatnonzero((strength>=threshold)&~np.isin(p,[a>>plan.payload for a in labels]))[:limit]
    p,strength,raw = p[ix],strength[ix],raw[ix]
    if not len(p):
        return
    z = arr.whiten(bank,residual)[0]
    code = s.code(plan.payload,plan.r,plan.length)
    for start in range(0,len(p),64):
        sl = slice(start,start+64)
        rows = arr.align(bank,z,p[sl])*bank.sign[p[sl],:,None]
        llr = raw[sl] if method=="raw" else update(rows,raw[sl],strength[sl],code)
        for q,r,a in zip(p[sl],rows,llr):
            data,_ = s.paths(a,code,32)
            matched = (1.-2.*code.encode(data))@r
            ratio = np.maximum(1.,np.sum(matched**2,axis=1)/(plan.length*r.shape[1]))
            score = .5*r.shape[1]*(ratio-1.-np.log(ratio))
            order = np.argsort(-score)
            yield q,data[order],score[order]


def append(frame,labels,spent,method,limit=512,cutoff=None):
    """Reuse the remaining allowance. Never change or remove earlier labels."""
    plan = frame.design
    if cutoff is None:
        cutoff = plan.service.bits*np.log(2)-np.log(s.CAP)
    extra,calls,hits = [],0,0
    if 16<=len(labels)<s.CAP and spent<plan.allowance:
        for q,data,score in proposals(frame,labels,method,limit):
            room = int((plan.allowance-spent)*(1+len(labels)+len(extra)))
            if room<=0:
                break
            suffix,count = s.verify(plan,frame.bank.checks[q],data[score>=cutoff][:room])
            calls += 1
            hits += count
            spent += count/(1+len(labels)+len(extra))
            if suffix is not None:
                extra.append((int(q)<<plan.payload)+suffix)
                if len(labels)+len(extra)>=s.CAP:
                    break
    return extra,calls,hits,spent


def trial(r):
    plan = design(r["service"],r["arm"])
    bank = s.geometry(plan,r["bank"] if "bank" in r else r["public"])
    frame,words,_ = s.transmit(plan,bank,r["seed"],r["k"],r["db"])
    if (Counter(words)-Counter(r["action"])).total()!=r["miss"]:
        raise ValueError("Wrong archived actions")
    for method in (("raw","posterior") if "bank" in r else ("posterior",)):
        start = perf_counter()
        new,calls,hits,spent = append(frame,r["action"],r["spent"],method)
        elapsed = perf_counter()-start
        yield dict(k=r["k"],m=r["m"],db=r["db"],arm=r["arm"],method=method,seed=r["seed"],miss=r["miss"],extra=new,
                   found=len(set(words)&set(new)),false=len(set(new)-set(words)),calls=calls,hits=hits,spent=spent,seconds=elapsed)


if __name__=="__main__":
    from argparse import ArgumentParser
    import residual
    parser = ArgumentParser()
    parser.add_argument("--panel",default="")
    parser.add_argument("--read",action="store_true")
    args = parser.parse_args()
    path = OUT/f"terminal{args.panel}.jsonl"
    if not args.read:
        with path.open("w") as dest:
            rows = residual.rows(8) if not args.panel else (r for r in read(args.panel) if r["arm"]=="gate_fit")
            for r in rows:
                for result in trial(r):
                    dest.write(json.dumps(result)+"\n")
                    dest.flush()
    results = [json.loads(line) for line in path.read_text().splitlines()]
    print("M K method frames lost additional true false calls/frame seconds/frame")
    for m,k,mode in sorted(set((r["m"],r["k"],r["method"]) for r in results)):
        sample = [r for r in results if (r["m"],r["k"],r["method"])==(m,k,mode)]
        print(m,k,mode,len(sample),*[sum(r[key] for r in sample) for key in ("miss","found","false")],
              *[round(np.mean([r[key] for r in sample]),2) for key in ("calls","seconds")])
