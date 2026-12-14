"""Cold normal-entry checks of the released conditional-serial receiver against the research receipts."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
from frames import ROOT,digest,read,write,frame
from native_serial import OnlineMoments
from native_model import conditional_update
from framework.polar_conditional_serial import prefix,run,update,SerialMoments
from framework.polar_tractable import PolarScenario
from tests.polar_count_cavity_test import smoke_scenario


def finite():
    pos=np.array([[0,2,4],[0,1,3],[1,2,3],[0,1,4]]);amp=np.array([[.3,.4,.7],[.2,.6,.4],[.7,.3,.5],[.4,.2,.9]])
    raw=np.array([.51,-.4,.35,-.1,.76]);noise=.21;fixed=np.array([1,0,0],bool)
    test=SerialMoments(pos,amp,fixed,5,raw.copy(),noise,5);ref=OnlineMoments(pos,amp,fixed,5,raw.copy(),noise,5)
    ranked=update(test);prior=conditional_update(ref);checks=0
    for a,b in [(ranked,prior)]+[(getattr(test,k),getattr(ref,k)) for k in ('energy','mean','pi','sums')]:
        np.testing.assert_array_equal(a,b);checks+=1
    for action in [None,1,1,2,0]:
        if action is not None:
            for m in (test,ref):m.raw[pos[action]]-=amp[action];m.identify(action)
        for p in range(4):np.testing.assert_array_equal(test.llr(p),ref.llr(p));checks+=1
    s,t=smoke_scenario();t[210]+=1;s=PolarScenario(s.model,s.y+s.model.waveform(210),4,s.noise_var)
    output,meta=run(s);assert output==dict(t) and meta['native']['held_rounds']==1 and meta['complete']
    return dict(checks=checks+1,repeated=sorted(output.items()))


def main():
    out=ROOT/'results/dec42_study/native/public';out.mkdir(exist_ok=False)
    write(out/'freeze.json',dict(sources={p.name:digest(p) for p in [Path(__file__),ROOT/'framework/polar_conditional_serial.py',ROOT/'framework/polar_serial_repair.py']},finite=finite()))
    for seed,db,mode in [(7119,.5,'whole'),(7113,.25,'prefix'),(7127,.25,'whole'),(7128,.25,'whole')]:
        s,t,_=frame(seed,db);panel='development' if db==.5 else 'waterfall';prior=read(out.parent/panel/f'combined_{seed}.json')
        a,m=(run if mode=='whole' else prefix)(s);assert t==prior['labels'] and m['complete'] and m['native_demapper']=='conditional_serial'
        assert m['native']['calls']==prior['prefix']['native_calls'] and m['native']['rounds']==prior['prefix']['native_rounds']
        assert sorted(m['native_accepted'])==[w for w,c in prior['native']['action']] and m['continuation']['actual_scl_calls']==prior['prefix']['continuation_calls']
        if mode=='whole':assert a==dict(prior['raw']['action'])
        else:
            assert a==dict(prior['prefix']['output']) and m['bank']==prior['prefix']['bank']
            assert dict(m['cancellation_action'])==dict(prior['prefix']['cancellation_action'])
        row=dict(seed=seed,db=db,mode=mode,native_calls=m['native']['calls'],seconds=m['total_seconds'],misses=(Counter(t)-Counter(a)).total())
        write(out/f'{mode}_{seed}.json',row);print(row,flush=True)


if __name__=='__main__':main()
