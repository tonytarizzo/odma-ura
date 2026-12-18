"""Experimental receiver steps for independent arrays. No simulation inputs."""
import numpy as np

import fading as f


def whiten(bank,residual):
    r = residual[:bank.n-bank.quiet]
    rc = f.iq(1j*f.complex_view(r))
    ev,v = np.linalg.eigh((r.T@r+rc.T@rc)/(2*len(r)))
    w = (v/np.sqrt(ev))@v.T
    return r@w,w


def align(bank,z,p):
    return f.iq(f.complex_view(z)[bank.sites[p]]*np.where(bank.turn[p,:,None],-1j,1.))


def project(rows):
    h = rows.shape[1]
    val,basis = np.linalg.eigh(rows.transpose(0,2,1)@rows/h)
    return val[:,-1]-1,basis[:,:,-1]


def joint(bank,z,p,mode):
    """Use tentative axes as interferers. Remove a mask's own prediction from its correction."""
    rows = align(bank,z,p)
    _,h,d = rows.shape
    snr,axis = project(rows)
    dot = lambda a,b: np.einsum('ijk,ik->ij',a,b)
    if mode=='radial':
        weights = np.clip((d+32)/(32+np.sum(rows**2,axis=2)),.45,1.5)
        s,u = project(rows*np.sqrt(weights[:,:,None]))
        return 2*np.sqrt(s.clip(0))[:,None]*dot(rows,u)*weights*bank.sign[p]
    c = d/h
    a = .5*(snr-c+np.sqrt(np.maximum(0.,(snr-c)**2-4*c)))
    # Squared channel strength along the noisy fitted axis in the rectangular spike model.
    power = np.maximum(a*a-c,0.)/(a+c)
    gain = np.sqrt(power)[:,None]
    votes = gain*np.tanh(gain*dot(rows,axis))
    predicted = votes[:,:,None]*axis[:,None,:]
    physical = f.complex_view(predicted)*np.where(bank.turn[p,:,None],1j,1.)
    total = np.zeros((len(z),d//2),complex)
    np.add.at(total,bank.sites[p],physical)
    if mode=="guarded":
        if np.vdot(total,total).real>np.sum(z*z):
            return None
        mode = "fixed"
    rivals = align(bank,f.iq(total),p)-predicted
    step = {'weak':.25,'half':.5,'full':1.,'fixed':.5}[mode]
    clean = rows-step*rivals
    if mode!='fixed':
        _,axis = project(clean)
    return 2*np.sqrt(snr.clip(0))[:,None]*dot(clean,axis)*bank.sign[p]


def revisit(bank,residual,labels,b,cutoff):
    p = np.array([x>>b for x in labels])
    rows = align(bank,whiten(bank,residual)[0],p)
    s,u = project(rows)
    for i in np.argsort(-s):
        if s[i]<cutoff:
            break
        yield p[i],2*np.sqrt(s[i])*(rows[i]@u[i])*bank.sign[p[i]]


def light_bank(bank,seed):
    """Move a uniformly chosen chip per mask to the previously quiet region. No change to packet energy."""
    from dataclasses import replace
    p,c = bank.sites.shape
    q = bank.quiet
    if q*c<=bank.n:
        raise ValueError("The light region must have lower exposure than the rest")
    rng = np.random.default_rng([58000,seed])
    sites = bank.sites.copy()
    sites[np.arange(p),rng.integers(c,size=p)] = rng.integers(bank.n-q,bank.n,size=p)
    return replace(bank,sites=sites,quiet=0)


def meter(y,q,fraction):
    """Raw device count and real-component variance using two known fractions of every packet's energy."""
    n,d = y.shape
    if not (0<=fraction<q/n<1):
        raise ValueError("Exposure contrast required")
    total = 2*np.sum(y*y)/d
    low = 2*np.sum(y[-q:]**2)/d
    noise = (low-fraction*total)/(q-fraction*n)
    return float(total-n*noise),float(noise/2)
