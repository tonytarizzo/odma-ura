"""Paired DEC-38 tail kernel transfer, with every paid list compared on the physical frame."""
import copy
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
from framework.polar_tractable import PolarScenario
from framework.polar_conditional_serial import native
import framework.polar_serial_repair as serial
from framework.polar_two_raw import finish
import rollback_progressive


def audited(base,logs):
    class Measured(base):
        def decode_list(self,llr):
            words,metrics=super().decode_list(llr)
            logs.append((self.list_size,hashlib.sha256(llr.tobytes()).hexdigest(),words.shape,words.tobytes(),metrics.copy()))
            return words,metrics
    return Measured


def case(seed,db):
    geometry=frames.geometry;geom_cpu=0.
    def construct(seed):
        nonlocal geom_cpu
        start=time.process_time();result=geometry(seed);geom_cpu=time.process_time()-start;return result
    with patch.object(frames,'geometry',construct):s,labels,geom_wall=frames.frame(seed,db)
    dev='waterfall' if db==.25 else 'development';ref=read(ROOT/f'results/dec42_study/native/{dev}/combined_{seed}.json')
    assert ref['labels']==labels and ref['y']==hashlib.sha256(s.y.tobytes()).hexdigest()
    m=copy.copy(s.model);m.code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128);obs=PolarScenario(m,s.y,s.k,s.noise_var,s.sampling)
    tic=time.perf_counter();cpu=time.process_time();accepted,meta=native(obs);ncpu=time.process_time()-cpu;nwall=time.perf_counter()-tic
    assert sorted(accepted)==[w for w,c in ref['native']['action']] and meta['calls']==ref['prefix']['native_calls'] and meta['rounds']==ref['prefix']['native_rounds']
    logs={};states={};arms={};p0=rollback_progressive.progressive;c0=serial.continue_feedback
    for arm in (('old','rep') if seed%2 else ('rep','old')):
        logs[arm]=[];factory=audited(PolarCode if arm=='old' else RepetitionPolarCode,logs[arm])
        tic=time.perf_counter();cpu=time.process_time()
        with patch.object(rollback_progressive,'progressive',partial(p0,code_factory=factory)),patch.object(serial,'continue_feedback',partial(c0,code_factory=factory)):
            fitted,prefix=serial.prefix(s,provider=lambda _: (accepted,meta))
        o,final=finish(s,fitted,prefix);tail_cpu=time.process_time()-cpu;tail_wall=time.perf_counter()-tic
        assert o==dict(ref['raw']['action']) and prefix['complete'] and dict(prefix['cancellation_action'])==dict(ref['prefix']['cancellation_action'])
        assert prefix['bank']==ref['prefix']['bank'] and sorted(fitted.items())==[tuple(x) for x in ref['prefix']['output']]
        states[arm]=(prefix['native_accepted'],prefix['base_bank'],prefix['rollback_action'],prefix['bank'],prefix['cancellation_action'],
                     final['terminal_queries'],final['bank'],final['cancellation_action'],o)
        arms[arm]=dict(tail_cpu=tail_cpu,tail_wall=tail_wall,whole_cpu=geom_cpu+ncpu+tail_cpu,whole_wall=geom_wall+nwall+tail_wall,
                       rollback=sum(v[0]==512 for v in logs[arm]),continuation=sum(v[0]==128 for v in logs[arm]),wide=len(final['terminal_queries']))
    assert states['old']==states['rep'];max_error=0.;metric_differ=0
    for a,b in zip(logs['old'],logs['rep'],strict=True):
        assert a[:4]==b[:4];metric_differ+=a[4].tobytes()!=b[4].tobytes()
        max_error=max(max_error,float(np.max(np.abs(a[4]-b[4]),initial=0.)))
    assert max_error<1e-8 and arms['old']['rollback']==32 and arms['old']['continuation']==ref['prefix']['continuation_calls']
    return dict(seed=seed,db=db,arms=arms,geometry_cpu=geom_cpu,geometry_wall=geom_wall,native_cpu=ncpu,native_wall=nwall,native_calls=meta['calls'],
                whole_missed=ref['raw']['misses'],whole_false=ref['raw']['false'],metric_byte_different_calls=metric_differ,max_metric_abs=max_error)


def main():
    out=ROOT/'results/dec42_study/native/repetition_tail';out.mkdir(exist_ok=False);points=[(s,.25 if s<=7116 else .5) for s in range(7113,7121)]
    files=[Path(__file__),HERE/'repetition_design.md',ROOT/'framework/polar_conditional_serial.py',ROOT/'framework/polar_repetition_scl.py',ROOT/'framework/polar_serial_repair.py']
    write(out/'freeze.json',dict(points=points,sources={p.name:digest(p) for p in files}));rows=[]
    for seed,db in points:
        row=case(seed,db);rows.append(row);write(out/f'frame_{seed}.json',row);print(seed,flush=True)
    def totals(rr):return {a:{v:sum(r['arms'][a][v] for r in rr) for v in rr[0]['arms'][a]} for a in ('old','rep')}
    panels={str(db):totals([r for r in rows if r['db']==db]) for db in (.25,.5)};sums=totals(rows)
    median=float(np.median([r['arms']['rep']['whole_cpu']/r['arms']['old']['whole_cpu'] for r in rows]));ratio=sums['rep']['whole_cpu']/sums['old']['whole_cpu']
    passed=ratio<=.95 and median<=.95 and all(t['rep']['whole_cpu']<t['old']['whole_cpu'] and t['rep']['tail_cpu']<t['old']['tail_cpu'] for t in panels.values())
    res=dict(panels=panels,totals=sums,median_cpu_ratio=median,ratio=ratio,passed=passed,native_calls=sum(r['native_calls'] for r in rows),
             metric_byte_different_calls=sum(r['metric_byte_different_calls'] for r in rows),max_metric_abs=max(r['max_metric_abs'] for r in rows),
             missed=sum(r['whole_missed'] for r in rows),false=sum(r['whole_false'] for r in rows));write(out/'summary.json',res);print(res,flush=True)


if __name__=='__main__':main()
