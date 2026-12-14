"""Transfer the independently selected lower-energy receiver to the full balanced primary table."""
from argparse import ArgumentParser
import hashlib
import time

from frames import OUT,PANELS,counts,digest,frame,read,write
from framework.polar_conditional_serial import prefix
from framework.polar_constituent_challenge import finish as joined
from framework.polar_signed_restoration import finish as paid
from framework.polar_rate_challenge import finish as gated
from framework.polar_two_raw import finish as two
from framework.polar_terminal_scan import finish as scan


def run(seed,panel):
    s,labels,g=frame(seed);ref=read(OUT/panel/f'prefix_{seed}.json')
    assert labels==ref['labels'] and hashlib.sha256(s.y.tobytes()).hexdigest()==ref['y']
    t=time.perf_counter();a,m=prefix(s);base=time.perf_counter()-t;arms={}
    def record(k,z,info,t):
        assert info['complete'] and set(z)<=set(info['bank'])
        arms[k]=dict(**counts(z,labels),seconds=t,bank_missing=sum(w not in info['bank'] for w in labels))
    t=time.perf_counter();z,extra=two(s,a,m);record('conditional_two',z,extra,base+time.perf_counter()-t)
    t=time.perf_counter();z,extra=scan(s,a,m);common=base+time.perf_counter()-t
    ops=(('rate',gated),('paid',paid),('join',joined));shift=seed%3
    for k,fn in ops[shift:]+ops[:shift]:
        t=time.perf_counter();out,meta=fn(s,z,extra);record('conditional_scan_'+k,out,meta,common+time.perf_counter()-t)
    return dict(seed=seed,y=ref['y'],geometry_seconds=g,native_calls=m['native']['calls'],arms=arms)


if __name__=='__main__':
    from pathlib import Path
    p=ArgumentParser();p.add_argument('panel',choices=['freeze','A','B']);a=p.parse_args()
    root=OUT/'conditional_transfer';root.mkdir(exist_ok=True);src=Path(__file__).resolve()
    inputs=[src,*[src.parents[2]/'framework'/('polar_'+name+'.py') for name in ('conditional_serial','terminal_scan','two_raw',
               'rate_challenge','signed_restoration','constituent_challenge','serial_repair')]]
    spec=dict(seeds={k:PANELS[k] for k in ('A','B')},nominee='conditional_scan_rate',sources={x.name:digest(x) for x in inputs})
    if a.panel=='freeze':write(root/'freeze.json',spec)
    else:
        assert read(root/'freeze.json')==spec
        out=root/a.panel;out.mkdir(exist_ok=True)
        for seed in PANELS[a.panel]:
            while not (OUT/a.panel/f'prefix_{seed}.json').exists():time.sleep(2)
            r=run(seed,a.panel);write(out/f'{seed}.json',r);print(seed,flush=True)
