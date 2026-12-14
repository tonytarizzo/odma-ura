"""Complete normal receiver entry for the frozen local-dual terminal hypotheses."""
from collections import Counter
import hashlib
import time
import numpy as np

from innovation_dual import (CountBank, PolarCode, added, cavity_query, components, occupied_choices, raw_choices,
                             support_completion, two_raw, logcosh)
from framework.polar_rate_challenge import _select as independent_rate


def scan_history(scenario, original, scanned):
    """Attach exact raw input hashes when a simultaneous scan retains only patterns and variances."""
    bank=CountBank(scenario,original['bank'])
    fit=Counter(dict(original['cancellation_action']))
    residual=scenario.y-bank.matrix@bank.vector(fit)
    queries=[]
    for q in scanned['terminal_queries']:
        llr,ctx=cavity_query(scenario,fit,residual,q['pattern'])
        if not np.isclose(ctx['variance'],q['variance'],rtol=0,atol=0):raise ValueError('Inconsistent raw scan variance')
        queries.append(dict(**q,llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest()))
    return {**scanned,'terminal_queries':queries}


def finish(scenario, baseline, meta, *, policy='dual_gate'):
    """Extend a complete two-raw prefix on its own fitted state, including an initially saturated state."""
    s=scenario;m=s.model;start=time.perf_counter()
    if not meta['complete'] or policy not in ('raw_dual','folded','magnitude','dual_gate','rate_gate','rate','occ_dual','weak','join_gate','join','repeat_gate','repeat','raw_join','raw_repeat'):
        raise ValueError('Require a complete prefix and a declared local-dual test')
    if policy in ('join_gate','join','repeat_gate','repeat','raw_join','raw_repeat') and (m.b,m.code.n,m.code.crc_bits)!=(87,512,16):
        raise ValueError('The joined law is defined for the balanced B100 polar/CRC information layout')
    fitted=Counter(dict(meta['cancellation_action']));h=s.k-fitted.total()
    if h<0:raise ValueError('Fitted multiplicity exceeds known load')
    raw_policy=policy in ('raw_dual','folded','magnitude','raw_join','raw_repeat')
    trace=dict(policy=policy,h=h,issued=False,bank=meta['bank'],cancellation_action=sorted(fitted.items()),complete=True)
    if (raw_policy and not h) or (not raw_policy and not fitted):
        return dict(baseline),dict(**trace,terminal_seconds=time.perf_counter()-start)
    bank=CountBank(s,meta['bank']);r=s.y-bank.matrix@bank.vector(fitted)
    structure=components(tuple(m.keys)) if policy in ('raw_dual','occ_dual','dual_gate') else None
    if raw_policy:
        previous=[(q['pattern'],q['llr_sha256']) for q in meta['terminal_queries']]
        if policy in ('raw_join','raw_repeat'):
            from innovation_join_raw import select
            candidates,values=select(s,fitted,r,meta['terminal_queries'])
            i=2 if policy=='raw_join' else 1;p=candidates[i];w=None;extra=dict(maximum=values[i])
        elif policy=='raw_dual':
            proposals,extra=raw_choices(s,fitted,r,structure,previous);p,w=proposals[policy]
        else:
            v=s.noise_var+max(0,h-1)/m.n
            if policy=='magnitude':scores=np.abs(r[m.positions]).sum(1)
            else:
                scores=np.empty(m.p);fixed=np.asarray(m.keys,dtype=object)==0
                for j in range(0,m.p,128):
                    sl=slice(j,min(m.p,j+128));a=m.amplitudes[sl];t=a*r[m.positions[sl]]/v
                    logs=logcosh(t);logs[:,fixed]=t[:,fixed]
                    scores[sl]=(logs-a*a/(2*v)).sum(1)
            for q,digest in previous:
                obs,_=cavity_query(s,fitted,r,q)
                if hashlib.sha256(obs.tobytes()).hexdigest()==digest:scores[q]=-np.inf
            p=int(np.argmax(scores));w=None;extra=dict(maximum=float(scores[p]))
    else:
        if policy in ('join','join_gate','repeat','repeat_gate'):
            from innovation_join import occupied
            choice=occupied(s,bank,fitted,r)
            k=policy.split('_')[0];w,G=choice[k]
            p=m.split(w)[0];extra=dict(score=G,mode=k);active=policy==k or G>=0.
        elif policy in ('occ_dual','dual_gate'):
            proposals,extra=occupied_choices(s,bank,fitted,r,structure);p,w=proposals['occ_dual']
            active=policy!='dual_gate' or extra['dual_max']>=0.
        elif policy in ('rate','rate_gate'):
            w,G=independent_rate(s,bank,fitted,r,s.noise_var+h/m.n)
            p=m.split(w)[0];extra=dict(rate_max=G);active=policy!='rate_gate' or G>=0.
        else:
            w=min(fitted,key=lambda w:(float(r[bank.atoms[w][0]]@bank.atoms[w][1]),w))
            p=m.split(w)[0];extra={};active=True
        if not active:
            return dict(baseline),dict(**trace,scores=extra,terminal_seconds=time.perf_counter()-start)
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096)
    if type(m.code) is not PolarCode or not np.array_equal(code.information,m.code.information):
        raise ValueError('The terminal proposal requires the original polar information set')
    llr,_=cavity_query(s,fitted,r,p,word=w);payloads,_=code.decode_list(llr)
    ids=[m.word(p,x) for x in payloads];fit=added(bank,fitted,ids)
    counts,completion=support_completion(s,fit,bank.words)
    trace.update(issued=True,scores=extra,pattern=p,word=w,llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest(),ids=ids,
                 bank=bank.words,cancellation_action=sorted(fit.items()),completion=completion,terminal_seconds=time.perf_counter()-start)
    return dict(counts),trace


def run(scenario, *, policy='dual_gate'):
    start=time.perf_counter()
    counts,base=two_raw(scenario)
    out,extra=finish(scenario,counts,base,policy=policy)
    return out,dict(base=base,continuation=extra,complete=True,total_seconds=time.perf_counter()-start)
