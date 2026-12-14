"""Unchanged whole-constituent occupied repair on independently selected upstream receivers."""
import hashlib
from pathlib import Path
import time

from frames import OUT,ROOT,PANELS,counts,digest,frame,read,write
from framework.polar_constituent_challenge import finish as join
from framework.polar_signed_restoration import finish as paid
from framework.polar_rate_challenge import finish as gated
from framework.polar_terminal_scan import finish as scan


def stage(group,seed,receipt):
    row=read(receipt)
    if group in ('A','B'):
        cold=read(OUT/group/f'prefix_{seed}.json');truth=cold['labels'];g=cold['geometry_seconds'];expected=row['arms']
    elif group=='extra':
        truth=row['labels'];g=row['geometry_seconds'];expected={}
    else:truth=row['labels'];g=row['geometry_seconds'];expected={}
    s,generated,_=frame(seed,.25 if group.startswith('waterfall') else .5)
    assert truth==generated and hashlib.sha256(s.y.tobytes()).hexdigest()==row['y']
    d=row['prefix'];out=dict(d['output']);meta={k:d[k] for k in ('complete','bank','cancellation_action')}
    start=time.perf_counter();sc,sm=scan(s,out,meta);base=d['seconds']+time.perf_counter()-start
    arms={}
    for name,fn in (('gated',gated),('paid',paid),('join',join)):
        if expected and name in ('gated','paid'):
            key='selected_scan_'+('rate' if name=='gated' else 'always')
            arms[name]=expected[key];continue
        start=time.perf_counter();z,m=fn(s,sc,sm);t=base+time.perf_counter()-start
        assert m['complete'] and set(z)<=set(m['bank'])
        arms[name]=dict(**counts(z,truth),seconds=t,bank_missing=sum(w not in m['bank'] for w in truth))
    return dict(seed=seed,y=row['y'],geometry_seconds=g,arms=arms)


def sources():
    files=[Path(__file__),ROOT/'framework/polar_constituent_challenge.py',ROOT/'framework/polar_signed_restoration.py',
           ROOT/'framework/polar_terminal_scan.py',ROOT/'framework/polar_serial_repair.py',ROOT/'framework/polar_conditional_serial.py']
    return {x.name:digest(x) for x in files}


if __name__=='__main__':
    out=OUT/'joined_transfer';out.mkdir(exist_ok=True)
    groups={'A':PANELS['A'],'B':PANELS['B'],'extra':[*range(997001,997033),*range(997101,997133)],
            'waterfall_a':list(range(989201,989225)),'waterfall_b':list(range(989301,989325))}
    write(out/'freeze.json',dict(groups=groups,sources=sources(),policy='always_joined'))
    todo={}
    for group,seeds in groups.items():
        (out/group).mkdir(exist_ok=True)
        for seed in seeds:
            if group in ('A','B'):p=OUT/'selected'/group/f'{seed}.json'
            elif group=='extra':p=OUT/'transfer'/'extra'/f'{seed}.json'
            else:p=OUT/'native'/group/f'combined_{seed}.json'
            todo[group,seed]=p
    while todo:
        ready=[(group,seed) for (group,seed),p in todo.items() if p.exists()]
        if not ready:time.sleep(2);continue
        for group,seed in ready:
            p=todo.pop((group,seed));r=stage(group,seed,p);write(out/group/f'{seed}.json',r);print(group,seed,flush=True)
