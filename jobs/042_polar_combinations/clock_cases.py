"""In-process, one-thread complete receiver measurements with CPU and elapsed clocks."""
from functools import partial
import hashlib
import time

from frames import OUT,catalogue,counts,frame,rollback_frames,write
from framework.polar_conditional_serial import prefix as conditional, run as conditional_two
from framework.polar_constituent_challenge import run as joined
from framework.polar_serial_repair import finish,run as serial,run_held


def conditional_scan(s):
    a,m=conditional(s)
    return finish(s,a,m)


def native(s):
    a,m=rollback_frames.native(s)
    return {w:1 for w in a},{'native':m}


def run():
    endpoints=[('native',native),('original',partial(catalogue,'DEC-35')),('held_scan_rate',run_held),
               ('selected_scan_rate',serial),('conditional_two',conditional_two),('conditional_scan_rate',conditional_scan),
               ('scalar_two_join',joined)]
    seeds=[(984001,.5),(989201,.25),(984101,.5),(989301,.25),(984002,.5),(989202,.25),(984102,.5),(989302,.25)]
    root=OUT/'paired_clocks';root.mkdir(exist_ok=True)
    for i,(seed,energy) in enumerate(seeds):
        cpu=time.process_time();wall=time.perf_counter()
        s,labels,_=frame(seed,energy);geo=dict(cpu=time.process_time()-cpu,wall=time.perf_counter()-wall)
        arms={}
        for name,fn in endpoints[i%len(endpoints):]+endpoints[:i%len(endpoints)]:
            cpu=time.process_time();wall=time.perf_counter();a,m=fn(s)
            arms[name]=dict(cpu=time.process_time()-cpu,wall=time.perf_counter()-wall,native_calls=m['native']['calls'],**counts(a,labels))
        write(root/f'{seed}.json',dict(seed=seed,energy=energy,y=hashlib.sha256(s.y.tobytes()).hexdigest(),geometry=geo,arms=arms))
        print(seed,flush=True)


if __name__=='__main__':run()
