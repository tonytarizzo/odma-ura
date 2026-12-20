"""Truth-assisted diagnostics only. Separate from the public receiver contract and all headline curves."""
import argparse
import json

import numpy as np

from common import ROOT, draws, score, suffix


def known_real(i,db):
    import yan
    import gf64
    seed = 5150001+2*i
    b = yan.bank(seed)
    f,words = yan.transmit(b,seed,300,db,True)
    x = gf64.encode(suffix(words,84))
    sites = b.sites[[w>>87 for w in words]]
    signs = b.signs[[(w>>84)&7 for w in words]]
    noise = f.n0/2
    z = draws(seed,300,100,yan.N,1,True)[2][:,0]*np.sqrt(noise)
    alone = 1.-2.*x + signs*z[sites]
    isolated = gf64.decode(2*alone/noise,10)[1]
    means = np.zeros_like(alone)
    path = []
    for _ in range(10):
        r, v = f.y.copy(),np.full(yan.N,noise)
        np.subtract.at(r,sites,means*signs)
        np.add.at(v,sites,1-means**2)
        llr = 2*(r[sites]*signs+means)/(v[sites]-(1-means**2))
        means,bits,ok = gf64.decode(llr,10)
        path.append(int((bits[:,:84]==x[:,:84]).all(1).sum()))
    return dict(seed=seed,db=db,isolated=int((isolated[:,:84]==x[:,:84]).all(1).sum()),known=path)


def known_li(i,db):
    import li
    seed = 6001001+i
    b = li.bank(6003001+i)
    f,words = li.transmit(b,seed,100,db,16)
    h = draws(seed,100,100,3200,16)[1]
    p = np.array([w>>84 for w in words])
    o = np.array([(w>>68)&65535 for w in words])[:,None]
    ids,g = li.amp(f)
    candidates = li.coarse(f,g,"magnitude")
    fixed = li.iterate(f,ids,g,candidates,"mp","shared")[:,:1]
    target = {int(a):int(q) for a,q in zip(p,o[:,0])}
    oracle = np.array([[target.get(int(a),int(t))] for a,t in zip(ids,fixed[:,0])])
    results = {}
    for name,idx,channels,masks in (("fixed",ids,g,fixed),("known_mask",ids,g,oracle),("ideal",p,h,o)):
        bits,ok,_ = li.iterate(f,idx,channels,masks,"data","shared")
        verified = [(int(a)<<84)|(int(j)<<68)|li.pack(r) for a,j,r,v in zip(idx,masks[:,0],bits,ok) if v]
        results[name] = score(words,verified)
    return dict(seed=seed,db=db,**results)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["real","li"])
    args = p.parse_args()
    fn,db = (known_real,3.) if args.arm=="real" else (known_li,-8.)
    path = ROOT/"results/dec55"
    path.mkdir(parents=True,exist_ok=True)
    with (path/f"oracle_{args.arm}.jsonl").open("w") as out:
        for i in range(6):
            print(json.dumps(fn(i,db)),file=out,flush=True)
