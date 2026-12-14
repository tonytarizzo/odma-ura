"""Two-wide DEC-35 continuation with a data-dependent second-query destination."""

from collections import Counter
import hashlib
import math
import time

import numpy as np
from scipy.special import expit,logsumexp

from provisional import CountBank, PolarCode, added, count_growth, logcosh, plain, select_word, strongest, support_completion
from provisional_rate import rate_score

RULES=('raw','occupied','original_one','updated_empty','evidence')


def wide(s,bank,counts,code,p,llr):
    words,metric=code.decode_list(llr)
    ids=[s.model.word(p,x) for x in words]
    action=added(bank,counts,ids)
    return action,dict(pattern=p,ids=ids,metrics=metric.tolist(),llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest())


def prefix(s,meta):
    tick=time.perf_counter()
    original=Counter(dict(meta['cancellation_action']))
    if not meta['complete'] or original.total()>=s.k or not original:raise ValueError('Invalid two-query prefix')
    m=s.model
    bank=CountBank(s,meta['bank'])
    raw=s.y-bank.matrix@bank.vector(original)
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096)
    assert np.array_equal(code.information,m.code.information)
    p=strongest(m,raw)
    now,first=wide(s,bank,original,code,p,plain(s,raw,p,s.k-original.total()))
    return dict(original=original,counts=now,bank=bank,code=code,first=first,seconds=time.perf_counter()-tick)


def destination(rule,start_h,h,prob_bad=None,prob_target=None):
    if rule=='raw':return 'raw'
    if rule=='occupied':return 'occupied'
    if rule=='original_one':return 'occupied' if start_h==1 else 'raw'
    if rule=='updated_empty':return 'occupied' if h==0 else 'raw'
    if rule=='evidence':return 'occupied' if prob_bad>prob_target else 'raw'
    raise ValueError('Unknown destination policy')


def choose(s,ctx,rule):
    start=time.perf_counter()
    a,orig,bank=ctx['counts'],ctx['original'],ctx['bank']
    m=s.model; h=s.k-a.total()
    p=w=None; raw=None; bad=target=G=logpi=None
    if a and rule=='evidence':
        raw=s.y-bank.matrix@bank.vector(a)
        w=select_word(s,bank,a,raw)
        ix,phi=bank.atoms[w]
        G=rate_score(raw[ix]+phi,phi,np.array(m.keys,dtype=object)!=0,s.noise_var+h/m.n,m.b,a[w])
        bad=float(expit(G))
        target=0.
        if h:
            p=strongest(m,raw,ctx['first']['pattern'] if a==orig else None)
            v=s.noise_var+(h-1)/m.n
            beta=np.empty(m.p)
            for i in range(0,m.p,128):
                j=min(i+128,m.p)
                amps=m.amplitudes[i:j]
                beta[i:j]=(logcosh(amps*raw[m.positions[i:j]]/v)-amps*amps/(2*v)).sum(axis=1)
            logpi=float(beta[p]-logsumexp(beta))
            pi=math.exp(logpi)
            target=1. if pi>=1. else -math.expm1(h*math.log1p(-pi))
    result=destination(rule,s.k-orig.total(),h,bad,target) if a else 'raw'
    return result,dict(prob_bad=bad,prob_target=target,G=G,log_pi=logpi,selection_seconds=time.perf_counter()-start)


def second(s,ctx,mode):
    tick=time.perf_counter()
    # An independent bank for each reportable endpoint. The full cost is charged to each arm.
    bank=CountBank(s,ctx['bank'].words)
    m=s.model
    a=ctx['counts']; h=s.k-a.total()
    raw=s.y-bank.matrix@bank.vector(a)
    w=None
    if mode=='raw':
        p=strongest(m,raw,ctx['first']['pattern'] if a==ctx['original'] else None)
        llr=plain(s,raw,p,h)
    else:
        w=select_word(s,bank,a,raw);p=m.split(w)[0]
        ix,phi=bank.atoms[w]
        llr=2*m.amplitudes[p]*(raw[ix]+phi)/(s.noise_var+h/m.n)
    final,query=wide(s,bank,a,ctx['code'],p,llr)
    out,completion=support_completion(s,final,bank.words)
    return dict(out),dict(bank=bank.words,fit=sorted(final.items()),query=query,w=w,mode=mode,completion=completion,seconds=time.perf_counter()-tick)


def run(scenario,*,rule='original_one'):
    tick=time.perf_counter()
    if rule not in RULES:raise ValueError('Undeclared two-wide policy')
    baseline,meta=count_growth(scenario)
    a=Counter(dict(meta['cancellation_action']))
    if not a or a.total()==scenario.k:
        return baseline,dict(base=meta,eligible=False,total_seconds=time.perf_counter()-tick)
    ctx=prefix(scenario,meta)
    mode,selection=choose(scenario,ctx,rule)
    out,trace=second(scenario,ctx,mode)
    return out,dict(base=meta,first=ctx['first'],intermediate=sorted(ctx['counts'].items()),second=trace,
                    selection=selection,eligible=True,total_seconds=time.perf_counter()-tick)
