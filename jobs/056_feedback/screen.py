"""Test a placement against the spectral gate before discarding it by an approximate ranking."""
from time import perf_counter

import numpy as np
from scipy.linalg.lapack import spotrf

from trials import s
import array54 as arr


def survivors(bank,z,threshold):
    """t I - Y^T Y/L is positive definite exactly when lambda_max < t. Align rotations as in 054."""
    L,d = bank.sites.shape[1],z.shape[1]
    samples = np.vstack((z,s.f.iq(-1j*s.f.complex_view(z)))).astype(np.float32)
    batch = min(512,1_500_000//(L*d))
    diag = np.arange(d)
    found = []
    for start in range(0,len(bank.sites),batch):
        sl = slice(start,start+batch)
        rows = samples[bank.sites[sl]+len(z)*bank.turn[sl]]
        gram = rows.transpose(0,2,1)@rows
        gram *= -1
        # Slightly relaxed in float32. All retained masks get the original float64 test.
        gram[:,diag,diag] += (1+threshold-1e-4)*L
        for j,a in enumerate(gram):
            _,info = spotrf(a.T,clean=0,overwrite_a=1)
            if info<0:
                raise ValueError("Invalid leading minor calculation")
            if info>0:
                found.append(start+j)
    return np.array(found,int)


def screen(plan,bank,residual,threshold):
    z,_ = arr.whiten(bank,residual)
    p = survivors(bank,z,threshold)
    score = np.empty(len(p))
    llr = np.empty((len(p),plan.length))
    for start in range(0,len(p),128):
        sl = slice(start,start+128)
        rows = arr.align(bank,z,p[sl])
        strength,axis = arr.project(rows)
        score[sl] = strength
        llr[sl] = 2*np.sqrt(strength.clip(0))[:,None]*np.einsum("ijk,ik->ij",rows,axis)*bank.sign[p[sl]]
    order = np.argsort(-score)[:plan.limit]
    return p[order],score[order],llr[order]


def exhaustive(bank,z,threshold,limit):
    scores = np.empty(len(bank.sites))
    for j in range(0,len(scores),128):
        p = np.arange(j,min(j+128,len(scores)))
        y = arr.align(bank,z,p)
        scores[p] = np.linalg.eigvalsh(y.transpose(0,2,1)@y/y.shape[1])[:,-1]-1.
    return np.argsort(-scores)[:min(limit,np.count_nonzero(scores>=threshold))]


def profile():
    from trials import design
    for name,k,db in (("anchor",320,-4.6),("sixteen",320,-8.7),("large",300,-12.4)):
        p = design(name,"final")
        bank = s.geometry(p,56145000)
        obs,truth,_ = s.transmit(p,bank,56140000,k,db)
        target = {w>>p.payload for w in truth}
        z,_ = arr.whiten(bank,obs.y)
        start = perf_counter()
        s.f.scatter_score(bank,z)
        t1 = perf_counter()
        q,score,_ = s.f.screen(bank,obs.y,p.limit,scatter=True)
        t2 = perf_counter()
        out,values,_ = screen(p,bank,obs.y,p.cutoff)
        t3 = perf_counter()
        short = set(q[score>=p.cutoff])
        full = set(out[values>=p.cutoff])
        print(name,"scatter, old, direct",np.round([t1-start,t2-t1,t3-t2],3),
              "counts old/new",len(short),len(full),"true",len(short&target),len(full&target),"lost",len(short-full),flush=True)
        np.testing.assert_array_equal(out[values>=p.cutoff],exhaustive(bank,z,p.cutoff,p.limit))


if __name__=="__main__":
    profile()
