"""Finite-load design proxy from isolated lists, evaluated for public packet energy distributions."""
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.special import gammainc, ndtri

from study57 import g


def install(plan,weights,values):
    n = 1<<plan.j
    counts = np.diff(np.rint(np.r_[0.,np.cumsum(weights)]*n).astype(int))
    mix = tuple((int(c),float(v)) for c,v in zip(counts,values) if c)
    return replace(plan,spread=0.,mix=mix)


@lru_cache(maxsize=24)
def moments(payload,r,h,m,width,cutoff):
    q = g.quantiles(g.load(payload,r,h,m,width),cutoff)
    # Tabulate a unit-energy CDF and its first two partial moments at dimensionless thresholds.
    z = np.geomspace(1.e-5,8.,4096)
    x = np.outer(z,q)*(h/2)
    return z,np.stack([gammainc(m+i,x).mean(1) for i in range(3)])*np.array([[1.],[1.],[1.+1/m]])


def atoms(plan,z,p):
    m = plan.service.m
    v,table = moments(plan.payload,plan.r,plan.length,m,plan.width,plan.cutoff)
    return np.array([np.interp(z[:,None]/p,v,row)*p**i for i,row in enumerate(table)])


def curves(plan,z):
    w,p = plan.allocation()
    return atoms(plan,z,p)@w


def axis(plan,loads):
    d = plan.service.n-plan.quiet
    return np.linspace(.00001,max(.28,1.4*(max(loads)/d+2*plan.service.m/plan.length)),640)


def predict(plan,loads,eta,targets=(.10,.02),tail=1.):
    z = axis(plan,loads)
    return tolerance(plan,z,curves(plan,z),loads,eta,targets,tail)


def tolerance(plan,z,values,loads,eta,targets,tail=1.):
    d = plan.service.n-plan.quiet
    c,u,v = values
    k = np.array(loads)[:,None]
    beta = eta*(k-1)/d
    projection = (k-1)*(1-c)/d
    mean = z*(1-projection)-beta*u*(1-projection/2)
    sd = eta*np.sqrt((k-1)*np.maximum(0,v-u*u))/d
    result = []
    for target in targets:
        # Separate the ordinary weak-packet cutoff from the chance of losing half a frame.
        allowed = target-np.array([g.collisions(plan.j,l) for l in loads])
        if min(allowed)<=0:
            raise ValueError("Collision allowance")
        a = np.array([np.interp(x,c,row) for row,x in zip(mean,allowed)])
        a = np.minimum(a,np.where(c[None,:]>=allowed[:,None],mean,np.inf).min(1))
        b = np.where(c>=.5,mean+tail*ndtri(target/2)*sd,np.inf).min(1)
        result.append(np.minimum(a,b))
    return np.array(result)


def db(plan,values):
    return np.where(values>0,-10*np.log10(plan.service.bits*np.maximum(values,1e-20)),np.inf)
