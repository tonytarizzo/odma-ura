"""Adaptive polar proposals for the blind four- and eight-antenna receivers."""
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

import arrays58
import feedback as fb
import moment

s, arr, ref = fb.s, fb.arr, fb.ref


@dataclass
class Views:
    original: np.ndarray
    refined: np.ndarray
    observed: np.ndarray


def directions(plan,bank,z,p):
    """Retain the existing tangent update and independently fit the axis after tentative interference removal."""
    rows,snr,axis,gain,scale = ref.components(bank,z,p)
    signs = bank.sign[p]
    polar = s.code(plan.payload,plan.r,plan.length)
    clean = rows
    for _ in range(3):
        votes,_ = moment.symbols(clean,signs,polar,axis,gain,scale)
        clean = moment.fit(bank,p,votes,z,scale,cavity=True)
    root = np.sqrt(snr)[:,None]
    original = fb.rotate(clean,axis,votes,snr)
    _,u = arr.project(clean)
    u[np.sum(u*axis,axis=1)<0] *= -1
    projected = ref.dot(clean,u)
    for _ in range(3):
        mean = np.tanh(root*projected)
        fitted = np.einsum("ni,nij->nj",mean,clean)
        fitted /= np.linalg.norm(fitted,axis=1,keepdims=True)
        projected = ref.dot(clean,fitted)
    return 2*root*signs*original,2*root*signs*projected,rows*signs[:,:,None]


def shortlist(views,polar,paths,width,depths=(64,64)):
    """Choose at most width distinct polar paths by the profiled raw-channel likelihood before reading any check."""
    beams = [paths(x,polar,k) for x,k in zip((views.original,views.refined),depths,strict=True) if k]
    data,cost = (np.concatenate(pair) for pair in zip(*beams))
    matched = (1.-2.*polar.encode(data))@views.observed
    ix = np.argsort(-np.sum(matched**2,axis=1))
    # Keep one copy of each path even when its projection ties a different path.
    _,first = np.unique(np.packbits(data[ix],axis=1),axis=0,return_index=True)
    ix = ix[np.sort(first)[:width]]
    return data[ix],cost[ix]


def widen(estimate,accepted,gained):
    left = estimate-accepted
    return left>40 and (accepted==0 or gained<.12*left)


def run(scenario,*,policy="adaptive"):
    plan,bank,y = scenario.design,scenario.bank,scenario.y
    m = plan.service.m
    if m not in (4,8) or plan.length!=256 or plan.r not in (18,19) or policy not in ("adaptive","always","profile"):
        raise ValueError("Expected a 256-sign array service or a supported search policy")
    n = bank.n-bank.quiet
    v = np.mean(y[n:]**2)
    estimate = (np.sum(y[:n]**2)-2*n*m*v)/m
    joint,cancel,paths = fb.joint,fb.cancel,s.paths
    counts = [0,0]
    extra = []

    def progress(x,*args):
        counts.append(x.shape[0])
        return cancel(x,*args)

    def fit(plan,bank,z,p,mode):
        active = policy=="always" or (policy=="adaptive" and widen(estimate,counts[-1],counts[-1]-counts[-2]))
        if not active:
            return joint(plan,bank,z,p,mode)
        first,second,raw = directions(plan,bank,z,p)
        extra.append((counts[-1],min(128,len(p))))
        return [Views(a,b,r) if j<128 else a for j,(a,b,r) in enumerate(zip(first,second,raw))]

    def decode(x,polar,width):
        if isinstance(x,Views):
            return shortlist(x,polar,paths,width)
        return paths(x,polar,width)

    # The previous release is immutable. Its acceptance, append-only review, retry, budget and veto all stay in force.
    with patch.object(fb,"cancel",progress),patch.object(fb,"joint",fit),patch.object(s,"paths",decode):
        out,meta = fb.proposed(scenario,profile=True)
    meta.update(widened=extra,extra_paths=sum(96*k for _,k in extra))
    return out,meta
