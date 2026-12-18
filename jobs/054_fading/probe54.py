"""First-pass diagnostics and pre-decode exposure measurements. Truth is used offline to locate losses and measure headroom."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import numpy as np

import array54 as a
import bench54 as b
import service54 as d
import fading as f
from limits54 import region_error

OUT = f.OUT/'array'
POINTS = [('anchor',320,-4.2),('four',320,4.),('anchor',100,-5.5),('sixteen',320,-8.5)]


def opening(task):
    name,k,db,i = task
    seed = 5800100+i
    plan = b.g.receiver(b.locked(name))
    bank = d.geometry(plan,seed)
    obs,words,v = d.transmit(plan,bank,seed,k,db)
    p,score,soft = f.screen(bank,obs.y,plan.limit,scatter=True)
    z,w = a.whiten(bank,obs.y)
    u = np.asarray([x>>plan.payload for x in words])
    truth = set(words)
    keep = score>=plan.cutoff
    rows = dict(k=k,service=name,db=db,seed=seed,short=int(np.isin(u,p).sum()),gate=int(np.isin(u,p[keep]).sum()),
                calls=int(keep.sum()))

    def hits(prefix,values):
        good = []
        for j,q in enumerate(prefix):
            if q in u:
                suffix,_ = d.query(plan,bank.checks[q],values[j],plan.width)
                if suffix is not None and (int(q)<<plan.payload)+suffix in truth:
                    good.append(int(q))
        return set(good)

    all_rows = a.align(bank,z,u)
    scores,axes = a.project(all_rows)
    llr = 2*np.sqrt(scores.clip(0))[:,None]*np.einsum('ijk,ik->ij',all_rows,axes)*bank.sign[u]
    rows['all'] = len(hits(u,llr))
    oracle = (f.channels(seed,k,plan.service.m,'rayleigh')@w)*np.sqrt(bank.energy[u,None]/plan.length)
    perfect = 2*np.einsum('ijk,ik->ij',all_rows,oracle)*bank.sign[u]
    rows['oracle'] = len(hits(u,perfect))
    base = hits(p[keep],soft[keep])
    rows['base'] = len(base)
    assert base<=hits(u,llr)
    for mode in ('radial','weak','half','full','fixed'):
        got = hits(p[keep],a.joint(bank,z,p[keep],mode))
        rows[mode] = len(got)
        rows[mode+'_extra'] = len(got-base)
    return rows


def sample(task):
    name,k,db,i = task
    plan = b.locked(name)
    q,c = plan.quiet,plan.length
    public = 5810000+i
    bank = d.geometry(plan,public)
    cases = [(plan,bank,q,0.),(replace(plan,quiet=0),a.light_bank(bank,public),q,1/c)]
    reduced = replace(plan,quiet=32)
    cases.append((reduced,d.geometry(reduced,public),32,0.))
    results = []
    for index in range(32):
        seed = 5820000+i*32+index
        for j,(p,book,n,r) in enumerate(cases):
            obs,truth,v = d.transmit(p,book,seed,k,db)
            raw,noise = a.meter(obs.y,n,r)
            results.append([j,seed,raw-k,noise/v-1])
    return results


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4,initializer=b.compare.build_worker) as pool:
        data = list(pool.map(opening,[(*point,i) for i in range(1,9) for point in POINTS]))
    (OUT/'opening.json').write_text(json.dumps(data))
    for name,k,db in POINTS:
        panel = [x for x in data if (x['service'],x['k'])==(name,k)]
        print(name,k,{key:round(np.mean([r[key] for r in panel]),2) for key in list(data[0])[4:]})
    with ProcessPoolExecutor(2) as pool:
        for name,k,db in [('anchor',320,-4.4),('anchor',250,-4.9),('anchor',0,-4.),('four',320,3.),('sixteen',320,-8.5)]:
            data = np.array(list(pool.map(sample,[(name,k,db,i) for i in range(8)]))).reshape(-1,4)
            np.savetxt(OUT/f'meter_{name}_{k}.csv',data,delimiter=',',header='design,seed,count_error,relative_noise_error')
            for j,key in enumerate(['quiet','light','32']):
                z = data[data[:,0]==j,2:]
                plan = b.locked(name)
                if j==2:
                    plan = replace(plan,quiet=32)
                print(name,k,key,'predicted',region_error(plan,k,db,j==1),'RMS',np.mean(z*z,axis=0)**.5,'bias',z.mean(0),flush=True)
