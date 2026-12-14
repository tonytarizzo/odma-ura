"""Paired first-queue interaction, reusing both frozen main-effect measurements."""
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'jobs/037_polar_tractable')]
from frames import read,write,frame
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import PolarScenario
from native_combined import native


def main():
    base=ROOT/'results/dec42_study/native'
    assert read(base/'serial_first/summary.json')['selected']=='online' and read(base/'first/summary.json')['selected']=='both'
    out=base/'combined_first';out.mkdir(exist_ok=False)
    files=[Path(__file__),Path(__file__).with_name('native_combined.py'),Path(__file__).with_name('native_combination_design.md')]
    write(out/'freeze.json',dict(sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
    rows=[]
    for seed in range(7101,7113):
        s,truth,_=frame(seed);m=copy.copy(s.model);m.code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128)
        obs=PolarScenario(m,s.y,s.k,s.noise_var,s.sampling)
        accepted,meta=native(obs,True)
        row={'combined':dict(correct=len(set(accepted)&set(truth)),false=len(set(accepted)-set(truth)),calls=meta['calls'],seconds=meta['seconds'])}
        for path,arm in [('first','both'),('serial_first','online')]:
            old=read(base/path/f'frame_{seed}.json')['arms'][arm]
            row[arm]={k:old[k] for k in ('correct','false','calls','seconds')}
        rows.append(row);write(out/f'frame_{seed}.json',dict(seed=seed,arms=row));print(seed,flush=True)
    totals={arm:{v:sum(r[arm][v] for r in rows) for v in ('correct','false','calls','seconds')} for arm in rows[0]}
    control=max(('both','online'),key=lambda k:(totals[k]['correct'],-totals[k]['false']))
    d=[r['combined']['correct']-r[control]['correct'] for r in rows];f=totals['combined']['false']-totals[control]['false']
    passed=sum(d)>=8 and sum(v>0 for v in d)>=6 and sum(d)-max(d)>0 and f<=3
    res=dict(totals=totals,control=control,delta=d,passed=passed);print(res,flush=True);write(out/'summary.json',res)


if __name__=='__main__':main()
