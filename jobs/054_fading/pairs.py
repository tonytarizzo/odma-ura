"""Secondary receiver. Resolve a shared mask by fitting the two pairs of opposite chip means."""
import numpy as np

from fading import L, iq, complex_view


def demap(rows):
    _, v = np.linalg.eigh(rows.T@rows)
    a,b = (rows@v[:,-2:]).T
    # Isometric coordinates of the projected outer product. Each chip sign has disappeared.
    z = np.column_stack((a*a,np.sqrt(2.)*a*b,b*b))
    z -= z.mean(0)
    group = z@np.linalg.eigh(z.T@z)[1][:,-1] > 0
    if min(group.sum(),(~group).sum()) < L//8:
        return None
    centers = []
    for r in (rows[group],rows[~group]):
        values, axis = np.linalg.eigh(r.T@r/len(r))
        centers.append(np.sqrt(max(0.,values[-1]-1.))*axis[:,-1])
    u,v = centers
    # The four states correspond to (++), (--), (+-), (-+). Reverse either line to swap users up to sign.
    for step in range(6):
        c = np.array([u,-u,v,-v])
        logp = rows@c.T-.5*np.sum(c*c,axis=1)
        if step == 5:
            break
        weights = np.exp(logp-logp.max(1,keepdims=True))
        weights /= weights.sum(1,keepdims=True)
        denom = weights.sum(0).reshape(2,2).sum(1)
        if min(denom)<L//8:
            return None
        u,v = ((weights[:,::2]-weights[:,1::2]).T@rows)/denom[:,None]
    pp,mm,pm,mp = logp.T
    return np.array([np.logaddexp(pp,pm)-np.logaddexp(mm,mp),np.logaddexp(pp,mp)-np.logaddexp(mm,pm)])


def queries(bank, residual, patterns, snr, already):
    accepted = {w>>85 for w in already}
    candidates = [p for p,s in zip(patterns,snr) if s>1.7 and p not in accepted][:4]
    slots, logits = [], []
    for p in candidates:
        sites = bank.sites[p]
        n = bank.n-bank.quiet
        rows = residual[sites]
        v = (np.sum(residual[:n]**2)-np.sum(rows**2))/((n-L)*rows.shape[1])
        if bank.turn is not None:
            rows = iq(complex_view(rows)*np.where(bank.turn[p,:,None],-1j,1.))
        if bank.sign is not None:
            rows = rows*bank.sign[p,:,None]
        llr = demap(rows/np.sqrt(v))
        if llr is not None:
            slots.extend([p,p])
            logits.extend(llr)
    return slots,logits
