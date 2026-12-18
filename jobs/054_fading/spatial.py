"""Diagnostic extension of projected interference weighting to a small array."""
import numpy as np

from fading import L, iq, complex_view


def combine(bank, z, masks, snr, axis, thermal):
    pick = snr > .58
    p = masks[pick]
    d = z.shape[1]
    sites = bank.sites[p]
    vectors = axis[pick]
    dirs = np.repeat(vectors[:,None,:],L,axis=1)
    if bank.turn is not None:
        dirs = iq(complex_view(dirs)*np.where(bank.turn[p,:,None],1j,1.))
    dirs = dirs.reshape(-1,d)
    # Use only the excess likely carried in the fitted principal direction.
    c = d/L
    power = .5*(snr[pick]-c+np.sqrt(np.maximum(0.,(snr[pick]-c)**2-4*c)))
    energy = power*np.maximum(0.,1.-c/power**2)/(1.+c/power)
    fitted = L*energy.sum()/(len(z)*d)
    bg = max(.05,min(1.,thermal),1.-fitted)
    weights = np.repeat(energy*(1.-bg)/max(fitted,1.e-10),L)
    cov = np.broadcast_to(bg*np.eye(d),(len(z),d,d)).copy()
    node = sites.ravel()
    for j in range(d):
        w = weights*dirs[:,j]
        for i in range(j+1):
            cov[:,i,j] += np.bincount(node,weights=w*dirs[:,i],minlength=len(z))
            cov[:,j,i] = cov[:,i,j]
    inverse = np.linalg.inv(cov)
    filtered = np.einsum("ijk,ik->ij",inverse,z)
    score = np.sum(filtered[node]*dirs,axis=1)
    # Undo the target covariance by a rank-one downdate.
    leverage = np.einsum("ij,ijk,ik->i",dirs,inverse[node],dirs)
    denom = 1.-weights*leverage
    if np.any(denom<=0):
        raise ArithmeticError("Invalid fitted interference covariance")
    return pick, 2.*np.sqrt(power[:,None])*(score/denom).reshape(-1,L)
