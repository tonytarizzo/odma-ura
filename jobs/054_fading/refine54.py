"""Array refinements. Use only received samples and public frozen positions, never unseen tags."""
import numpy as np

import array54 as arr
import fading as f
from predict import code,paths


def extrinsic(llr,frozen,iterations=3):
    """Right-to-left and left-to-right polar sum-product sweeps. Return only the code-to-channel message."""
    batch,n = llr.shape
    levels = n.bit_length()-1
    left = np.zeros((levels+1,batch,n))
    right = np.zeros_like(left)
    right[0,:,frozen] = 60.
    left[-1] = llr

    def pair(a,i):
        x = a.reshape(batch,-1,2,1<<i)
        return x[:,:,0],x[:,:,1]

    def box(a,b):
        return np.logaddexp(0.,a+b)-np.logaddexp(a,b)

    for _ in range(iterations):
        for i in reversed(range(levels)):
            x,y = pair(left[i+1],i)
            u,v = pair(right[i],i)
            a,b = pair(left[i],i)
            a[:] = box(x,y+v)
            b[:] = box(u,x)+y
        for i in range(levels):
            x,y = pair(left[i+1],i)
            u,v = pair(right[i],i)
            a,b = pair(right[i+1],i)
            a[:] = box(u,y+v)
            b[:] = box(x,u)+v
    return right[-1]


def components(bank,z,p):
    rows = arr.align(bank,z,p)
    _,h,d = rows.shape
    s,u = arr.project(rows)
    c = d/h
    a = .5*(s-c+np.sqrt(np.maximum(0.,(s-c)**2-4*c)))
    if np.any(a<=0):
        raise ValueError("Only screened directions have a positive strength")
    g = np.sqrt(np.maximum(a*a-c,0.)/(a+c))
    return rows,s,u,g,1+c/a


def dot(x,u):
    return np.einsum('ijk,ik->ij',x,u)


def scatter(bank,z,p,pred):
    physical = f.complex_view(pred)*np.where(bank.turn[p,:,None],1j,1.)
    total = np.zeros((len(z),z.shape[1]//2),complex)
    np.add.at(total,bank.sites[p],physical)
    return f.iq(total)


def update(plan,bank,z,p,mode):
    rows,s,u,g,scale = components(bank,z,p)
    base = dot(rows,u)
    t = g[:,None]*base/scale[:,None]
    votes = np.tanh(t)
    if mode in ('bp','turbo','code','decoder'):
        llr = 2*t*bank.sign[p]
        extra = extrinsic(llr,code(plan.payload,plan.r,plan.length).frozen)
        votes = np.tanh(t+.5*extra*bank.sign[p])
    pred = (g[:,None]*votes)[:,:,None]*u[:,None,:]
    total = scatter(bank,z,p,pred)
    norm = np.sum(total*total)
    if norm>np.sum(z*z):
        return None
    alpha = min(1.,float(np.sum(pred*pred))/max(norm,1.e-20))
    others = arr.align(bank,total,p)-pred
    if mode in ('scale','amp','turbo'):
        alpha = .5
    clean = rows-alpha*others
    if mode in ('amp','turbo','code','decoder','refit'):
        # Deflate the self response in both directions of the rank-one fit.
        c = rows.shape[2]/plan.length
        a = c/(scale-1)
        prior = (g[:,None]*u)
        y = dot(clean,u)*g[:,None]/scale[:,None]
        for step in range(2):
            if mode=='decoder':
                extra = extrinsic(2*y*bank.sign[p],code(plan.payload,plan.r,plan.length).frozen)
            posterior = np.tanh(y+.5*extra*bank.sign[p]) if mode in ('turbo','code','decoder') else np.tanh(y)
            q = np.mean(posterior**2,axis=1)
            shrink = 1/(q+c/a)
            estimate = np.einsum('ijk,ij->ik',clean,posterior)/plan.length
            prior = shrink[:,None]*(estimate-(1-q)[:,None]*prior)
            y = dot(clean,prior)-(shrink*c)[:,None]*posterior
        return 2*y*bank.sign[p]
    if mode=='rotate':
        _,u = arr.project(clean)
    if mode=='tilt':
        # First-order rotation in the tangent plane using the measured gap to the isotropic background.
        delta = -alpha*np.einsum('ijk,ij->ik',others,base)
        delta -= alpha*np.einsum('ijk,ij->ik',rows,dot(others,u))
        delta -= (delta*u).sum(1,keepdims=True)*u
        u += .5*delta/(plan.length*s[:,None])
        u /= np.linalg.norm(u,axis=1,keepdims=True)
    if mode in ('bp','feedback'):
        # Each chip receives only the other chips' proposals along axes orthogonal to the original projection.
        t = dot(clean,u)
        mu = votes
        mu = mu-t*np.sum(mu*t,axis=1,keepdims=True)/np.sum(t*t,axis=1,keepdims=True)
        direction = np.einsum('ijk,ij->ik',clean,mu)
        off = dot(clean,direction)-t*np.sum(t*mu,axis=1,keepdims=True)
        off -= mu*(np.sum(clean**2,axis=2)-t*t)
        t += off/(plan.length*s[:,None])
    else:
        t = dot(clean,u)
    return 2*np.sqrt(s)[:,None]*t*bank.sign[p]


def reconnect(plan,bank,z,p):
    """Candidate scores for a final, tag-blind refit after ordinary cancellation stops."""
    rows,s,u,g,scale = components(bank,z,p)
    rows *= bank.sign[p,:,None]
    raw = 2*np.sqrt(s)[:,None]*dot(rows,u)
    h = plan.length
    initial = dot(rows,u)*(g/scale)[:,None]
    frozen = code(plan.payload,plan.r,h).frozen
    x = initial
    energy = np.sum(rows**2,axis=2)
    for j in range(3):
        extra = .5*extrinsic(2*x,frozen,4)
        mu = np.tanh(x+extra)
        est = np.einsum('ijk,ij->ik',rows,mu)
        strength = np.linalg.norm(est,axis=1)
        projected = (dot(rows,est)-mu*energy)/np.maximum(1.,strength[:,None])
        new = projected*np.sqrt(s)[:,None]
        if j==0:
            yield 'thin',2*initial
            yield 'mix',.5*raw+new
            yield 'refit',2*new
            yield 'prior',raw+extra
        x = .5*x+.5*new
    yield 'iterate',2*x
    for sign in (1,-1):
        _,v = np.linalg.eigh(rows.transpose(0,2,1)@rows)
        yield 'axis'+str(sign),raw+sign*.8*dot(rows,v[:,:,-2])


def proposals(plan,bank,residual,p,*,width_only=False):
    """One more attempt per open placement, using no tag values during construction or ranking."""
    if not len(p):
        return
    z = arr.whiten(bank,residual)[0]
    polar = code(plan.payload,plan.r,plan.length)
    rows = arr.align(bank,z,p)*bank.sign[p,:,None]
    s,u = arr.project(rows)
    raw = 2*np.sqrt(s)[:,None]*dot(rows,u)
    refined = raw if width_only else next(x for name,x in reconnect(plan,bank,z,p) if name=="iterate")
    for q,x,y,r in zip(p,raw,refined,rows):
        data = paths(x,polar,256)[0] if width_only else np.concatenate([paths(llr,polar,128)[0] for llr in (x,y)])
        signs = 1.-2.*polar.encode(data)
        matched = signs@r
        power = np.sum(matched**2,axis=1)/(plan.length*r.shape[1])
        # Profile a nonnegative per-antenna signal variance against a white unit null.
        ratio = np.maximum(power,1.)
        score = .5*r.shape[1]*(ratio-1.-np.log(ratio))
        good = np.flatnonzero(score>=plan.service.bits*f.LN2-np.log(320.))
        yield q,data[good[np.argsort(-score[good])]]
