"""Exact small examples for the magnitude likelihood and conditional covariance."""
import itertools
import math

import numpy as np


def check():
    # Three nonconstant signs are pairwise independent character rows with a parity dependency.
    code = np.array([[1, (-1)**a, (-1)**b, (-1)**(a ^ b)] for a,b in itertools.product(range(2), repeat=2)])
    a = np.array([.5,.4,.62,.37])
    y = np.array([-.78,.13,-.28,.86])
    v = .21
    checks = 0
    for use in itertools.product((False, True), repeat=4):
        idx = np.flatnonzero(use)
        sign_choices = [[1] if i==0 else [-1,1] for i in idx]
        signed_data = np.array([y[idx]*z for z in itertools.product(*sign_choices)])
        null = np.exp(-(signed_data**2).sum(axis=1)/(2*v)).sum()
        weights = [np.exp(-((signed_data-a[idx]*word[idx])**2).sum(axis=1)/(2*v)).sum()/null for word in code]
        t = a[idx]*y[idx]/v
        logbf = np.where(idx==0,t,np.logaddexp(t,-t)-np.log(2.)) - a[idx]**2/(2*v)
        np.testing.assert_allclose(weights, math.exp(logbf.sum()), atol=1e-13, rtol=1e-13)
        checks += len(weights)
    pos = np.array([[1,0,2,3],[2,0,1,4],[1,3,4,5]])
    amps = np.vstack((a,a[::-1],np.roll(a,1)))
    def wave(row):
        result = np.zeros((4,6))
        result[:,pos[row]] = amps[row]*code
        return result
    fixed = np.array([True,False,False,False])
    means = []
    covars = []
    atoms = []
    for r,s in itertools.product(range(3),repeat=2):
        samples = (wave(r)[:,None,:]+wave(s)[None,:,:]).reshape(-1,6)
        mu = samples.mean(axis=0)
        cov = (samples-mu).T@(samples-mu)/len(samples)
        diagonal = np.zeros(6)
        for p in (r,s):
            diagonal[pos[p]] += amps[p]**2 * ~fixed
        np.testing.assert_allclose(cov,np.diag(diagonal),atol=1e-14)
        means.append(mu); covars.append(cov); atoms.extend(samples)
        checks += 1
    mu = np.mean(means,axis=0)
    delta = means-mu
    np.testing.assert_allclose(np.cov(np.array(atoms).T,bias=True),np.mean(covars,axis=0)+delta.T@delta/len(means),atol=1e-14)
    return dict(folded_likelihoods=64, conditional_covariances=9, total_covariances=1, checks=checks+1)


if __name__=='__main__':
    print(check())
