"""Experimental complete DEC-35 with a two-pass terminal hull-constrained SCL query."""

from collections import Counter
import time
import numpy as np

from legal_hull_scl import query,source
from baselines.polar import PolarCode
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_count_growth import run as count_growth
from framework.polar_full_pattern import CountBank


def run(scenario):
    start=time.perf_counter()
    base,meta=count_growth(scenario)
    if not meta['complete']:
        raise RuntimeError('Incomplete DEC-35 prefix')
    fit=Counter(dict(meta['cancellation_action']))
    trace=None
    if scenario.k-fit.total()==1:
        model=scenario.model
        bank=CountBank(scenario,meta['bank'])
        raw=scenario.y-bank.matrix@bank.vector(fit)
        pattern=int(np.argmax(np.abs(raw[model.positions]).sum(axis=1)))
        llr,_=cavity_query(scenario,fit,raw,pattern)
        tic=time.perf_counter()
        inner=PolarCode(model.code.k,model.code.n,0,128)
        if not np.array_equal(inner.information,model.code.information):
            raise ValueError('Incompatible input polar information set')
        leaves,_=inner.decode_list(llr)
        valid=source.syndrome(leaves,model.b,model.code.crc_bits)==0
        narrow=[model.word(pattern,x[:model.b]) for x in leaves[valid]]
        raw128_seconds=time.perf_counter()-tic
        proposal=query(scenario,pattern,llr,leaves,True)
        new,_=bank.extend(narrow+proposal['accepted'])
        fitted,detail=bank.refit(fit) if new else (fit,None)
        if detail and not detail['converged']:
            raise RuntimeError('Incomplete hull receiver count refit')
        base,complete=support_completion(scenario,fitted,bank.words)
        trace=dict(pattern=pattern,narrow=narrow,proposal=proposal,new_ids=new,raw128_seconds=raw128_seconds)
        meta={**meta,'bank':bank.words,'cancellation_action':sorted(fitted.items()),'support_completion':complete}
    return dict(base),{**meta,'hull_query':trace,'total_seconds':time.perf_counter()-start}
