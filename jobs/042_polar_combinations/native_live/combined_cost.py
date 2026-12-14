"""Cold compatibility and whole timing of grouped native and repetition-tail kernels on fresh frames."""
from collections import Counter
from contextlib import ExitStack
from functools import partial
import hashlib
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
import frames
from frames import ROOT,digest,read,write
from baselines.polar import PolarCode
from framework.polar_repetition_scl import RepetitionPolarCode
import framework.polar_conditional_serial as decoder
import framework.polar_serial_repair as serial
import rollback_progressive
from grouped import GroupedMoments,group_update


def traced(base,records):
    class Recorded(base):
        def decode_list(self,llr):
            words,metrics=super().decode_list(llr)
            records.append((llr.copy(),words.shape,words.tobytes(),metrics.copy()))
            return words,metrics
    return Recorded


def case(seed):
    g=frames.geometry;gcpu=0.
    def geom(seed):
        nonlocal gcpu
        c=time.process_time();r=g(seed);gcpu=time.process_time()-c;return r
    with patch.object(frames,'geometry',geom):s,truth,wall=frames.frame(seed,.25)
    p0=rollback_progressive.progressive;c0=serial.continue_feedback;data={};logs={};times={}
    for k in (('old','joint') if seed%2 else ('joint','old')):
        logs[k]={'native':[],'rollback':[],'continuation':[]};log=logs[k]
        cls=PolarCode if k=='old' else RepetitionPolarCode
        tic=time.perf_counter();c=time.process_time()
        with ExitStack() as stack:
            if k=='joint':
                stack.enter_context(patch.object(decoder,'SerialMoments',GroupedMoments));stack.enter_context(patch.object(decoder,'update',group_update))
            stack.enter_context(patch.object(serial,'RepetitionPolarCode',traced(RepetitionPolarCode,log['native'])))
            stack.enter_context(patch.object(rollback_progressive,'progressive',partial(p0,code_factory=traced(cls,log['rollback']))))
            stack.enter_context(patch.object(serial,'continue_feedback',partial(c0,code_factory=traced(cls,log['continuation']))))
            a,m=decoder.run(s)
        cpu=time.process_time()-c;elapsed=time.perf_counter()-tic;assert m['complete']
        times[k]=dict(whole_cpu=gcpu+cpu,whole_wall=wall+elapsed,receiver_cpu=cpu,receiver_wall=elapsed)
        data[k]=(a,m['bank'],m['cancellation_action'],m['base_bank'],m['rollback_action'],m['native_accepted'],m['native']['rounds'],
                 m['native']['valid_ids'],m['native']['residual_sha256'],m['terminal_queries'])
    assert data['old']==data['joint'];checks={}
    for stage in ('native','rollback','continuation'):
        n=m_diff=l_diff=0;mx=mp=0.
        for a,b in zip(logs['old'][stage],logs['joint'][stage],strict=True):
            n+=1;assert a[1:3]==b[1:3]
            diff=float(np.max(np.abs(a[0]-b[0]),initial=0.));mx=max(mx,diff);l_diff+=a[0].tobytes()!=b[0].tobytes()
            if stage!='native':assert diff==0.
            md=float(np.max(np.abs(a[3]-b[3]),initial=0.));mp=max(mp,md);m_diff+=a[3].tobytes()!=b[3].tobytes()
        assert mx<1e-9 and mp<1e-8;checks[stage]=dict(calls=n,max_llr=mx,llr_byte_diff=l_diff,max_metric=mp,metric_byte_diff=m_diff)
    a=Counter(data['old'][0]);t=Counter(truth)
    return dict(seed=seed,y=hashlib.sha256(s.y.tobytes()).hexdigest(),geometry_wall=wall,geometry_cpu=gcpu,times=times,checks=checks,
                misses=(t-a).total(),false=(a-t).total(),wide=len(data['old'][-1]))


def main():
    base=ROOT/'results/dec42_study/native';assert read(base/'grouped_receiver/summary.json')['passed'] and read(base/'repetition_tail/summary.json')['passed']
    out=base/'combined_cost';out.mkdir(exist_ok=False);files=[Path(__file__),HERE/'combined_cost_design.md',HERE/'grouped.py',ROOT/'framework/polar_conditional_serial.py',ROOT/'framework/polar_repetition_scl.py']
    write(out/'freeze.json',dict(seeds=[988001,988006],energy=.25,sources={p.name:digest(p) for p in files}));rows=[]
    for seed in range(988001,988007):
        r=case(seed);rows.append(r);write(out/f'frame_{seed}.json',r);print(seed,flush=True)
    sums={k:{v:sum(r['times'][k][v] for r in rows) for v in rows[0]['times'][k]} for k in ('old','joint')}
    checks={st:{v:(sum if v in ('calls','llr_byte_diff','metric_byte_diff') else max)(r['checks'][st][v] for r in rows) for v in rows[0]['checks'][st]} for st in rows[0]['checks']}
    med=float(np.median([r['times']['joint']['whole_cpu']/r['times']['old']['whole_cpu'] for r in rows]));wins=sum(r['times']['joint']['whole_cpu']<r['times']['old']['whole_cpu'] for r in rows)
    passed=med<=.9 and wins>=5 and all(sums['joint'][v]<=.9*sums['old'][v] for v in ('whole_cpu','whole_wall'))
    ans=dict(totals=sums,checks=checks,median_cpu_ratio=med,paired_cpu_wins=wins,passed=passed,misses=sum(r['misses'] for r in rows),
             false=sum(r['false'] for r in rows),wide=sum(r['wide'] for r in rows));write(out/'summary.json',ans);print(ans,flush=True)


if __name__=='__main__':main()
