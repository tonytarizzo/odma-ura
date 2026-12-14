"""DEC-35 with an optional joined physical-projection terminal query."""
from collections import Counter
import time
import numpy as np
from alternative_join import search
from legal_repair import syndrome
from baselines.polar import PolarCode
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_count_growth import run as count_growth
from framework.polar_full_pattern import CountBank


def context(s,old):
    model=s.model
    fit=Counter(dict(old['cancellation_action']))
    bank=CountBank(s,old['bank'])
    raw=s.y-bank.matrix@bank.vector(fit)
    p=int(np.argmax(np.abs(raw[model.positions]).sum(axis=1)))
    llr,ctx=cavity_query(s,fit,raw,p)
    if ctx['variance']!=s.noise_var or fit.total()!=s.k-1:
        raise ValueError('Requires one fitted slot left')
    return p,llr,fit


def inner(s,p,llr):
    model=s.model
    code=PolarCode(model.code.k,model.code.n,0,128)
    if not np.array_equal(code.information,model.code.information):
        raise ValueError('Incompatible original polar information set')
    paths,_=code.decode_list(llr)
    valid=syndrome(paths,model.b,model.code.crc_bits)==0
    return paths,[model.word(p,v[:model.b]) for v in paths[valid]]


def wide(s,p,llr,width=4096):
    m=s.model
    payloads,_=PolarCode(m.b,m.code.n,m.code.crc_bits,width).decode_list(llr)
    return [m.word(p,b) for b in payloads]


def candidate(s,p,llr,paths):
    m=s.model; tic=time.perf_counter()
    payload,scores,meta=search(m.code,llr,paths)
    penalty=(m.amplitudes[p]@m.amplitudes[p])/(2*s.noise_var)+m.B*np.log(2.)
    best=None if not len(scores) else int(np.argmax(scores))
    picked=[] if best is None or scores[best]<=penalty else [m.word(p,payload[best])]
    meta.update(best=None if best is None else float(scores[best]-penalty),query_seconds=time.perf_counter()-tic,
                returned=len(scores))
    return picked,payload,meta


def post(s,old,fit,proposed):
    bank=CountBank(s,old['bank'])
    new,_=bank.extend(proposed)
    cur,stats=bank.refit(fit) if new else (fit,None)
    if stats is not None and not stats['converged']:
        raise ValueError('Unconverged count refit')
    out,completion=support_completion(s,cur,bank.words)
    return dict(out),dict(bank=sorted(bank.words),cancellation_action=sorted(cur.items()),support_completion=completion,
                          new_ids=new)


def finish(s,base,old,mode,augment=True):
    if mode not in ('unrestricted','section'):
        raise ValueError('Unknown physical-projection construction')
    start=time.perf_counter()
    if not old['complete']:
        raise ValueError('Incomplete count-growth prefix')
    trace=None
    if sum(c for w,c in old['cancellation_action'])==s.k-1:
        p,llr,fit=context(s,old)
        ids=wide(s,p,llr) if augment else []
        if mode=='section' or not augment:
            paths,narrow=inner(s,p,llr)
            if not augment: ids+=narrow
        else: paths=None
        selected,_,trace=candidate(s,p,llr,paths if mode=='section' else None)
        base,details=post(s,old,fit,ids+selected)
        old={**old,**details}; trace.update(pattern=p,accepted=selected)
    return base,{**old,'projection_query':trace,'finish_seconds':time.perf_counter()-start}


def run(scenario,*,mode='unrestricted',augment=True):
    start=time.perf_counter(); base,old=count_growth(scenario)
    counts,meta=finish(scenario,base,old,mode,augment)
    meta['total_seconds']=time.perf_counter()-start
    return counts,meta
