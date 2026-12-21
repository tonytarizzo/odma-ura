"""Soft polar paths for a channel-amplitude fit. No feature table is used in the fit."""
import numpy as np

import soft
import refine54 as ref
from baselines.polar import polar_transform


def paths(polar,llrs,width=16):
    """Job 055 dropped-path model. Keep the sign vectors as well as their approximate probabilities."""
    n = polar.n
    if n not in (128,256,512) or llrs.ndim!=2 or llrs.shape[1]!=n or not np.isfinite(llrs).all():
        raise ValueError("Soft path extraction requires finite 128, 256 or 512 chip observations")
    fn = soft.build()
    frozen = polar.frozen.view(np.uint8)
    penalty = np.cumsum(polar.frozen[::-1])[::-1]*np.log(2)
    costs = np.empty(width+n)
    u = np.empty((len(llrs),width,n),np.uint8)
    weights = np.empty((len(llrs),width))
    logprob = np.empty(len(llrs))
    for i,row in enumerate(np.ascontiguousarray(llrs,dtype=float)):
        costs[width:] = -np.inf
        size = fn(row,frozen,n,width,1,u[i],costs)
        if size!=width:
            raise ValueError("List did not fill")
        lost = np.logaddexp.reduce(costs[width:]-penalty)
        logprob[i] = np.logaddexp(lost,np.logaddexp.reduce(-costs[:width]))
        weights[i] = np.exp(-costs[:width]-logprob[i])
    x = 1.-2.*polar_transform(u.reshape(-1,n)).reshape(u.shape)
    return x,weights,logprob


def waveform(rows,signs,polar,axis,g,scale,mode):
    """Average the fitted waveforms, preserving the within-packet sign correlations of each surviving path."""
    L,d = rows.shape[1:]
    base = ref.dot(rows,axis)
    t = base*(g/scale)[:,None]
    votes = np.tanh(t)
    raw = (g[:,None]*votes)[:,:,None]*axis[:,None,:]
    x,w,_ = paths(polar,2*t*signs)
    x *= signs[:,None,:]
    q = w.sum(1)
    means = np.einsum("ik,ikj->ij",w,x)
    mu = means+(1-q[:,None])*votes
    if mode in ("gain","feedback","only","list"):
        correction = (mu-votes)[:,:,None]*g[:,None,None]*axis[:,None,:]
    else:
        # The whitened per-antenna prior variance is estimated as spike strength / d.
        shrink = 1/(L*scale)
        matched = x@rows
        if mode.startswith("bayes"):
            # Replace the projection likelihood inside the retained list only.
            logw = .5*shrink[:,None]*np.sum(matched**2,axis=2)
            w = q[:,None]*np.exp(logw-np.logaddexp.reduce(logw,axis=1)[:,None])
            mu = np.einsum("ik,ikj->ij",w,x)+(1-q[:,None])*votes
        estimate = x.transpose(0,2,1)@(w[:,:,None]*matched)
        if mode=="off":
            estimate -= q[:,None,None]*rows
        correction = shrink[:,None,None]*estimate-q[:,None,None]*raw
    if mode=="only":
        return raw+3*correction,mu,.5
    if mode in ("list","moment","off","bayes"):
        return raw+correction,mu,.5
    if mode in ("feedback","deep","bayes_deep"):
        return raw+2*correction,mu,.5
    if mode in ("gain","strong","bayes_strong"):
        return raw+correction,mu,.8
    raise ValueError(mode)


def coupled(bank,z,p,rows,signs,polar,axis,g,scale,mode):
    """Fit uncertain channels together with a variance penalty for each untrusted symbol."""
    import array54 as arr

    mu,q = symbols(rows,signs,polar,axis,g,scale)
    if mode=="uncoded":
        mu = np.tanh(ref.dot(rows,axis)*(g/scale)[:,None])
    fitted = fit(bank,p,mu,z,scale)
    pred = mu[:,:,None]*arr.f.iq(fitted)[:,None,:]
    if mode=="joint0":
        return pred,mu,.5
    if mode in ("joint1","uncoded"):
        return pred,mu,1.
    if mode=="joint":
        return pred,mu,float(np.clip(1/(1+mu.size/z.size),.4,.9))
    if mode=="hybrid":
        t = ref.dot(rows,axis)*(g/scale)[:,None]
        fixed = (g[:,None]*np.tanh(t))[:,:,None]*axis[:,None,:]
        return q[:,None,None]*pred+(1-q[:,None,None])*fixed,mu,.5
    raise ValueError(mode)


def symbols(rows,signs,polar,axis,g,scale):
    t = ref.dot(rows,axis)*(g/scale)[:,None]
    mu,q,_ = proposals(t,signs,polar)
    return mu,q


def proposals(t,signs,polar):
    x,w,evidence = paths(polar,2*t*signs)
    q = w.sum(1)
    mu = signs*np.einsum("ik,ikj->ij",w,x)+(1-q[:,None])*np.tanh(t)
    return mu,q,evidence


def fit(bank,p,mu,z,scale,cavity=False):
    from scipy.sparse import csr_matrix
    import array54 as arr

    n,L = mu.shape
    turn = np.where(bank.turn[p],1j,1.)
    field = csr_matrix(((turn*mu).ravel(),bank.sites[p].ravel(),np.arange(n+1)*L),shape=(n,len(z)))
    gram = (field.conj()@field.T).toarray()
    gram[np.diag_indices(n)] = L*scale
    y = arr.f.complex_view(z)
    rhs = field.conj()@y
    if not cavity:
        return np.linalg.solve(gram,rhs)
    # Remove each target from the entire fit by a Schur complement, evaluating only on its own support.
    inv = np.linalg.inv(gram)
    channel = inv@rhs
    residual = y-field.T@channel
    added = (field.T@inv)[bank.sites[p],np.arange(n)[:,None]]/inv.diagonal()[:,None]
    clean = residual[bank.sites[p]]+added[:,:,None]*channel[:,None,:]
    return arr.f.iq(clean*turn.conj()[:,:,None])
