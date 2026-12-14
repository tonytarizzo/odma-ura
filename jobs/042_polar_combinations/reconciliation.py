"""A count-level ceiling on any combination confined to two fitted SCL trajectories."""
from collections import Counter
from frames import OUT,PANELS,frame,read,write
from framework.polar_terminal_scan import finish as scan
from framework.polar_rate_challenge import finish as rate


def run(seed):
    pref=read(OUT/'development'/f'prefix_{seed}.json');main=read(OUT/'development'/f'frame_{seed}.json')
    truth=Counter(pref['labels']);a={};bank={};old={}
    s,labels,_=frame(seed)
    for key in ('scalar','held'):
        d=pref['prefix'][key];act,m=scan(s,dict(d['output']),{k:d[k] for k in ('bank','complete','cancellation_action')})
        out,meta=rate(s,act,m);a[key]=Counter(out);bank[key]=set(meta['bank']);old[key]=set(d['bank'])
        assert sorted(out.items())==[tuple(x) for x in main['arms'][key+'_scan_rate']['action']]
    upper=a['scalar']|a['held'];lower=a['scalar']&a['held']
    size=1
    for w,c in (upper-lower).items():size*=c+1
    loss={k:(truth-z).total() for k,z in a.items()}
    return dict(seed=seed,loss=loss,lower_box=(truth-upper).total(),box=size,disputed=(upper-lower).total(),
                lower_bank=sum(c for w,c in truth.items() if w not in bank['held']|bank['scalar']),
                lower_prefix=sum(c for w,c in truth.items() if w not in old['held']|old['scalar']))


if __name__=='__main__':
    out=OUT/'reconciliation';out.mkdir(exist_ok=True)
    for seed in PANELS['development']:
        write(out/f'{seed}.json',run(seed));print(seed,flush=True)
