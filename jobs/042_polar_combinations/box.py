"""Exact restricted count-tail readout on disagreements between two complete receiver actions."""
from collections import Counter
from itertools import product
import math
import numpy as np
from scipy.special import gammaln,logsumexp

from framework.polar_full_pattern import CountBank
from framework.polar_count_feedback import support_completion


def box_action(s,bank,a,b,cap=4096,verify=False):
    a,b=Counter(a),Counter(b);lower=a&b;upper=a|b
    varying=sorted((upper-lower).keys());bounds=np.array([upper[w]-lower[w] for w in varying],dtype=int)
    volume=math.prod(int(z)+1 for z in bounds);h0=s.k-lower.total()
    if not varying:return dict(lower),dict(volume=1,states=1,fallback=False)
    small=volume<=cap
    states=(np.array(list(product(*(range(z+1) for z in bounds))),dtype=int) if small else
            np.array([[x[w]-lower[w] for w in varying] for x in (a,b)],dtype=int))
    h=h0-states.sum(1);states=states[h>=0];h=h[h>=0]
    l=bank.vector(lower);r0=s.y-bank.matrix@l-h0*bank.mean
    columns=bank.matrix[:,[bank.index[w] for w in varying]].toarray()-bank.mean[:,None]
    gram=columns.T@columns;eta=columns.T@r0
    rss=r0@r0-2*(states@eta)+np.einsum('xi,ij,xj->x',states,gram,states)
    v=s.noise_var+h*bank.kappa;fixed=np.array([lower[w] for w in varying])
    increment=(gammaln(states+fixed+1)-gammaln(fixed+1)).sum(1)
    logs=-.5*s.model.n*np.log(v)-.5*rss/v+h*bank.log_outside-gammaln(h+1)-increment
    if verify:
        direct=[bank.objective(bank.vector(lower+Counter(dict(zip(varying,map(int,d),strict=True))))) for d in states]
        np.testing.assert_allclose(logs-logs[0],np.asarray(direct)-direct[0],rtol=2e-10,atol=2e-8)
    tails=[]
    for j,w in enumerate(varying):
        for k in range(1,int(bounds[j])+1):
            chosen=states[:,j]>=k
            if chosen.any():tails.append((float(logsumexp(logs[chosen])-logsumexp(logs)),k,w))
    tails.sort(key=lambda z:(-z[0],z[1],z[2]))
    out=lower.copy();out.update(w for _,_,w in tails[:h0])
    assert out.total()<=s.k
    return dict(out),dict(volume=volume,states=len(states),fallback=not small)


def reconcile(s,a,am,b,bm,mode,verify=False):
    bank=CountBank(s,set(am['bank'])|set(bm['bank']))
    if mode=='box':return box_action(s,bank,a,b,verify=verify)
    seeds=[Counter(dict(m['cancellation_action'])) for m in (am,bm)]
    ends=[bank.refit(c) for c in seeds]
    if not all(log['converged'] for _,log in ends):raise RuntimeError("Union bank did not converge")
    fit=max((a for a,_ in ends),key=lambda c:bank.objective(bank.vector(c)))
    out,_=support_completion(s,fit,bank.words)
    return dict(out),dict(union_bank=len(bank.words))
