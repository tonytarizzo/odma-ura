"""Code-rate information test for spending an occupied-word SCL challenge."""

from collections import Counter
import math
import time

import numpy as np

from provisional import CountBank, PolarCode, added, count_growth, plain, strongest, support_completion
from framework.polar_terminal_query import finish


def rate_score(z,phi,free,variance,payload,copies):
    log_alternatives=payload*math.log(2.)+math.log1p(-math.exp(-payload*math.log(2.)))
    info=free.sum()*math.log(2.)-np.logaddexp(0.,-2*z[free]*phi[free]/variance).sum()
    return float(log_alternatives+math.log(copies)-info)


def attempt(s,incumbent,meta,prior,arm):
    """Arms use the same G trigger, with ungated 'always' as the investment comparator."""
    if arm not in ('gated','always','weak','raw') or not meta['complete']:raise ValueError('Unexpected receiver or incomplete fit')
    start=time.perf_counter()
    m=s.model
    a=Counter(dict(meta['cancellation_action']))
    h=s.k-a.total()
    if not a:
        return dict(incumbent),dict(issued=False,trigger=False,h=h,G=None,bank=meta['bank'],seconds=time.perf_counter()-start)
    bank=CountBank(s,meta['bank'])
    raw=s.y-bank.matrix@bank.vector(a)
    free=np.array(m.keys,dtype=object)!=0
    v=s.noise_var+h/m.n
    scores={}
    for w,c in a.items():
        ix,phi=bank.atoms[w]
        scores[w]=rate_score(raw[ix]+phi,phi,free,v,m.b,c)
    best=min(a,key=lambda w:(-scores[w],w))
    G=scores[best]; trigger=G>=0.
    info=dict(G=G,trigger=trigger,selected=best,h=h,ranking_seconds=time.perf_counter()-start,bank=meta['bank'])
    if not trigger and arm!='always':
        return dict(incumbent),dict(**info,issued=False,seconds=time.perf_counter()-start)
    if arm=='raw':
        tt=meta['terminal_query']
        skip=tt['pattern'] if tt and Counter(dict(prior['cancellation_action']))==a else None
        p=strongest(m,raw,skip)
        llr=plain(s,raw,p,h)
        target=None
    else:
        target=min(a,key=lambda w:(float(raw[bank.atoms[w][0]]@bank.atoms[w][1]),w)) if arm=='weak' else best
        p=m.split(target)[0]; ix,phi=bank.atoms[target]
        llr=2*m.amplitudes[p]*(raw[ix]+phi)/v
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096)
    assert np.array_equal(code.information,m.code.information)
    payload,metric=code.decode_list(llr)
    words=[m.word(p,x) for x in payload]
    final=added(bank,a,words)
    out,completion=support_completion(s,final,bank.words)
    info.update(bank=bank.words,issued=True,target=target,pattern=p,ids=words,list_metrics=metric.tolist(),
                fit=sorted(final.items()),completion=completion,seconds=time.perf_counter()-start)
    return dict(out),info


def run(scenario,*,arm='gated'):
    start=time.perf_counter()
    base,prior=count_growth(scenario)
    incumbent,meta=finish(scenario,base,prior,'magnitude')
    result,extra=attempt(scenario,incumbent,meta,prior,arm)
    return result,dict(base=prior,magnitude=meta,challenge=extra,complete=True,total_seconds=time.perf_counter()-start)
