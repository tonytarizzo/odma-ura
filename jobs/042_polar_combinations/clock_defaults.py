"""Counterbalanced single-process clocks for both final complete public catalogue receivers."""
import hashlib
import time
from frames import OUT,catalogue,counts,frame,write

if __name__=='__main__':
    root=OUT/'clock_defaults';root.mkdir(exist_ok=True)
    order=[(984001,.5),(989201,.25),(984101,.5),(989301,.25),(984002,.5),(989202,.25),(984102,.5),(989302,.25)]
    for i,(seed,db) in enumerate(order):
        cpu=time.process_time();wall=time.perf_counter();s,labels,_=frame(seed,db)
        g=dict(cpu=time.process_time()-cpu,wall=time.perf_counter()-wall);arms={}
        for name in (('DEC-39','DEC-38') if i//2%2 else ('DEC-38','DEC-39')):
            cpu=time.process_time();wall=time.perf_counter();a,m=catalogue(name,s)
            arms[name]=dict(cpu=time.process_time()-cpu,wall=time.perf_counter()-wall,native_calls=m['native']['calls'],**counts(a,labels))
        write(root/f'{seed}.json',dict(seed=seed,energy=db,y=hashlib.sha256(s.y.tobytes()).hexdigest(),geometry=g,arms=arms))
        print(seed,flush=True)
