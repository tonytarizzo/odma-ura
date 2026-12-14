"""Apply the fixed DEC-39 ending to the independently captured plain-serial 0.25-dB prefix."""
import hashlib
import time

from frames import OUT,catalogue,counts,frame,read,write
from framework.polar_constituent_challenge import finish as joined
from framework.polar_terminal_scan import finish as scan


def main():
    root=OUT/'crossed_catalogue';root.mkdir(exist_ok=True)
    todo=[(g,seed) for g,lo in [('waterfall_a',989201),('waterfall_b',989301)] for seed in range(lo,lo+24)]
    while todo:
        ready=[(g,s) for g,s in todo if (OUT/'native'/g/f'online_{s}.json').is_file()]
        if not ready:time.sleep(2);continue
        for g,seed in ready:
            row=read(OUT/'native'/g/f'online_{seed}.json');s,labels,_=frame(seed,.25)
            assert row['labels']==labels and row['y']==hashlib.sha256(s.y.tobytes()).hexdigest()
            t=time.perf_counter();p=row['prefix'];o,m=scan(s,dict(p['output']),{k:p[k] for k in ('bank','cancellation_action','complete')})
            a,m=joined(s,o,m);seconds=p['seconds']+time.perf_counter()-t
            if seed in (989201,989301):
                cold,cm=catalogue('DEC-39',s);assert cold==a and cm['native']['calls']==p['native_calls']
            arm=dict(**counts(a,labels),seconds=seconds)
            write(root/f'{seed}.json',dict(seed=seed,y=row['y'],geometry_seconds=row['geometry_seconds'],arms={'dec39':arm}))
            print(seed,flush=True);todo.remove((g,seed))


if __name__=='__main__':main()
