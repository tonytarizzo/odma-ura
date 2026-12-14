"""Capture two genuinely different signed inputs for a pattern actually queried by DEC-35."""

from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'jobs/037_polar_tractable'),str(ROOT/'jobs/040_polar_repair')]
import rollback_frames
import rollback_progressive
from framework import polar_count_feedback as feedback
from framework.polar_count_growth import run as count_growth

DIFFERENCE=1e-11


@dataclass
class PastInput:
    llr: np.ndarray
    variance: float
    phase: str


class History:
    def __init__(self):
        self.records={}
        self.events=Counter()
        self.seconds=0.
        self.arrays=0

    def observe(self,p,llr,variance,phase):
        # Caller times include its instrumentation (e.g. reproducing the rollback LLR).
        rows=self.records.setdefault(int(p),[])
        obs=PastInput(np.array(llr,copy=True),float(variance),phase)
        numerator=obs.llr*obs.variance
        for i in range(len(rows)-1,-1,-1):
            old=rows[i]
            if np.max(np.abs(numerator-old.llr*old.variance))<=DIFFERENCE:
                rows.pop(i)
                self.arrays-=1
                break
        rows.append(obs);self.arrays+=1
        if len(rows)>2:
            rows.pop(0);self.arrays-=1
        self.events[phase]+=1

    def latest(self,p,llr,variance):
        return next((r for r in reversed(self.records.get(p,[]))
                     if np.max(np.abs(r.llr*r.variance-llr*variance))>DIFFERENCE),None)

    def metadata(self):
        return dict(events=dict(self.events),history_seconds=self.seconds,history_patterns=len(self.records),arrays=self.arrays,
                    stored_llr_bytes=sum(x.llr.nbytes for rec in self.records.values() for x in rec))


def observed_receiver(s):
    memory=History()
    native=rollback_frames.native
    ordinary_work=rollback_frames.Work
    polar_list=rollback_progressive.polar_list
    physical=feedback.cavity_query

    def observed_native(sc):
        schedule=()
        var=None
        inner=sc.model.code.decode_list

        class TracedWork(ordinary_work):
            def patterns(self,residual,count):
                nonlocal schedule,var
                ranked=super().patterns(residual,count)
                tic=time.perf_counter()
                schedule=iter(ranked)
                pending=count-5
                var=sc.noise_var+max(0,pending-1)/sc.model.n
                memory.seconds+=time.perf_counter()-tic
                return ranked

        def decode(llr):
            tic=time.perf_counter()
            p=int(next(schedule))
            memory.observe(p,llr,var,'native')
            memory.seconds+=time.perf_counter()-tic
            return inner(llr)

        with patch.object(rollback_frames,'Work',TracedWork),patch.object(sc.model.code,'decode_list',decode):
            return native(sc)

    def observed_rollback(model,code,p,residual,variance):
        tic=time.perf_counter()
        llr=2*model.amplitudes[p]*residual[model.positions[p]]/variance
        memory.observe(p,llr,variance,'rollback')
        memory.seconds+=time.perf_counter()-tic
        return polar_list(model,code,p,residual,variance)

    def observed_cavity(sc,action,raw,p,*rest,**kw):
        llr,context=physical(sc,action,raw,p,*rest,**kw)
        tic=time.perf_counter()
        memory.observe(p,llr,context['variance'],'continuation')
        memory.seconds+=time.perf_counter()-tic
        return llr,context

    with patch.object(rollback_frames,'native',observed_native),patch.object(rollback_progressive,'polar_list',observed_rollback),\
         patch.object(feedback,'cavity_query',observed_cavity):
        out,meta=count_growth(s)
    n=meta['continuation']
    if (not meta['complete'] or memory.events['native']!=meta['native']['calls'] or
            memory.events['rollback']!=sum(len(b['patterns']) for b in meta['rollback_batches']) or
            memory.events['continuation']!=len(n['queries'])):
        raise RuntimeError('Unobserved paid prefix stage, cache event or incomplete fit')
    return out,meta,memory
