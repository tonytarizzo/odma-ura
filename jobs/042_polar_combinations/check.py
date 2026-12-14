"""Finite receiver checks on known repeated words and repeated placements."""
from collections import Counter
import numpy as np

from frames import ROOT
from framework.polar_progressive_terminal import finish
from framework.polar_rate_challenge import finish as rate
from framework.polar_tractable import PolarScenario
from tests.polar_count_cavity_test import smoke_scenario


def finite():
    s,_=smoke_scenario()
    tested=0
    for labels in ((209,209,1258),(209,210,1258),(209,209,210,1258)):
        truth=Counter(labels)
        y=sum((n*s.model.waveform(w) for w,n in truth.items()),np.zeros(s.model.n))
        sc=PolarScenario(s.model,y,len(labels),s.noise_var)
        for initial in (Counter(),Counter({209:1}),Counter({209:1,211:1}),truth):
            base=dict(bank=sorted(initial),cancellation_action=sorted(initial.items()),complete=True)
            output,meta=finish(sc,dict(initial),base)
            h=len(labels)-initial.total()
            queries=meta['terminal_queries']
            assert len(queries)<=min(1+h,4)+h and len({(q['pattern'],q['llr_sha256']) for q in queries})==len(queries)
            assert Counter(dict(base['cancellation_action']))==initial and sum(output.values())<=len(labels)
            if h==0:assert output==dict(initial) and not queries
            control,cm=finish(sc,dict(initial),base,fixed_calls=len(queries))
            assert len(cm['terminal_queries'])==len(queries) and sum(control.values())<=len(labels)
            final,rm=rate(sc,output,meta)
            assert sum(final.values())<=len(labels) and set(final)<=set(rm['bank'])
            if initial==truth:assert final==dict(truth)
            assert np.array_equal(y,sc.y)
            tested+=1
    return tested


if __name__=='__main__':
    print(finite(),'finite complete combinations')
