"""Test Yan-style groups on the polar array independently of soft feedback."""
from dataclasses import replace
import argparse
import json

import numpy as np
from scipy.special import logsumexp

from trials import OUT,design,s
import array54 as arr


def grouped(bank,bits):
    if not 0<=bits<=3:
        raise ValueError("Choose zero to three scrambler bits")
    if not bits:
        return bank
    first = np.arange(len(bank.sites))>>bits<<bits
    return replace(bank,sites=bank.sites[first],turn=bank.turn[first])


def search(plan,bank,y,bits,seen,enabled):
    """One screen and one tentative channel per physical group. Keep all unclaimed sign hypotheses."""
    import screen
    import feedback
    import moment
    import refine54 as ref

    size = 1<<bits
    masks = replace(bank,sites=bank.sites[::size],turn=bank.turn[::size],sign=bank.sign[::size])
    indices,snr,raw = screen.screen(replace(plan,limit=plan.limit//size),masks,y,plan.cutoff)
    options = indices[:,None]*size+np.arange(size)
    open_mask = ~np.isin(options,list(seen))
    good = (snr>=plan.cutoff)&open_mask.any(1)
    options,open_mask = options[good],open_mask[good]
    p = options[:,0]
    skipped = 0
    llr = raw[good]*bank.sign[p]
    if enabled and len(p)>1:
        z = arr.whiten(bank,y)[0]
        rows,strength,axis,g,scale = ref.components(bank,z,p)
        t = ref.dot(rows,axis)*(g/scale)[:,None]
        code = s.code(plan.payload,plan.r,plan.length)
        mu,_,evidence = moment.proposals(np.repeat(t,size,axis=0),bank.sign[options.ravel()],code)
        logits = np.where(open_mask,evidence.reshape(options.shape),-np.inf)
        weights = np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
        votes = np.einsum('ij,ijk->ik',weights,mu.reshape(*options.shape,plan.length))
        channel = moment.fit(bank,p,votes,z,scale)
        clean = feedback.subtract(bank,z,p,rows,votes[:,:,None]*s.f.iq(channel)[:,None,:],1.)
        if clean is None:
            skipped = 1
        else:
            llr = 2*np.sqrt(strength)[:,None]*feedback.rotate(clean,axis,votes,strength)
    return options[open_mask],(llr[:,None,:]*bank.sign[options])[open_mask],skipped


def trial(seed,service,k,db):
    plan = design(service,"final")
    original = s.geometry(plan,seed+5000)
    for bits in (0,1,2,3):
        bank = grouped(original,bits)
        obs,labels,_ = s.transmit(plan,bank,seed,k,db)
        size = 1<<bits
        # Every group member has identical covariance evidence. Budget 1024 sign candidates.
        p,snr,raw = s.f.screen(bank,obs.y,plan.limit,scatter=True)
        inds = np.unique(p[snr>=plan.cutoff]>>bits,return_index=True)[1]
        inds.sort()
        q = p[inds]
        val = arr.joint(bank,arr.whiten(bank,obs.y)[0],q,"guarded")
        llr = (raw[inds] if val is None else val)*bank.sign[q]
        choices = q[:,None]//size*size+np.arange(size)
        cost = np.empty(choices.shape)
        hits = np.zeros(choices.shape,bool)
        false = 0
        for i,group in enumerate(choices):
            for j,idx in enumerate(group):
                soft = llr[i]*bank.sign[idx]
                data,metric = s.paths(soft,s.code(plan.payload,plan.r,plan.length),plan.width)
                # Retained code likelihood only. The iid channel normalizer is identical for all sign choices.
                cost[i,j] = logsumexp(-metric)
                word,_ = s.verify(plan,bank.checks[idx],data[metric<=plan.length*s.f.LN2-plan.margin])
                if word is not None:
                    hits[i,j] = (int(idx)<<plan.payload)+word in labels
                    false += int(not hits[i,j])
        top = np.arange(len(q)),np.argmax(cost,axis=1)
        truth = np.array([w>>plan.payload for w in labels])
        eligible = np.isin(choices,truth)
        yield dict(seed=seed,service=service,bits=bits,k=k,db=db,groups=len(q),selected=int(eligible.sum()),
                   correct_choice=int(eligible[top].sum()),top=int(hits[top].sum()),all=int(hits.sum()),
                   shared=k-len(set(truth>>bits)),false=false)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--read",action="store_true")
    parser.add_argument("--frames",type=int,default=12)
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/"scramble.jsonl"
    if not args.read:
        with path.open("w") as out:
            for i in range(args.frames):
                for name,db in (("anchor",-4.6),("sixteen",-8.7)):
                    for r in trial(56070000+i,name,320,db):
                        out.write(json.dumps(r)+"\n")
                    out.flush()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    keys = ("groups","selected","correct_choice","top","all","shared","false")
    print("service bits frames",*keys)
    for service,bits in sorted(set((r["service"],r["bits"]) for r in rows)):
        sub = [[r[key] for key in keys] for r in rows if (r["service"],r["bits"])==(service,bits)]
        print(service,bits,len(sub),np.round(np.mean(sub,axis=0),2))
