"""Cold complete-receiver entry checks, including both energies and alternate terminal queries."""
import hashlib
from pathlib import Path
import sys

from frames import OUT,ROOT,catalogue,frame,read


def check():
    for seed,db,panel in ((989201,.25,'waterfall_a'),(989301,.25,'waterfall_b'),(984001,.5,'A'),(984101,.5,'B')):
        s,labels,_=frame(seed,db);digest=hashlib.sha256(s.y.tobytes()).hexdigest()
        if db==.25:
            baseline=read(OUT/'native'/panel/f'combined_{seed}.json')
            arms=read(OUT/'waterfall_tail'/panel/f'{seed}.json')
            ref=arms['arms']['rate'];two=arms['arms']['two'];calls=baseline['prefix']['native_calls']
        else:
            arms=read(OUT/'conditional_transfer'/panel/f'{seed}.json')
            ref=arms['arms']['conditional_scan_rate'];two=arms['arms']['conditional_two'];calls=arms['native_calls']
        assert arms['y']==digest
        for opt,r in (({},ref),({'terminal_policy':'two_raw'},two)):
            a,m=catalogue('DEC-38',s,**opt)
            assert a==dict(r['action']) and m['catalogue_id']=='DEC-38' and m['complete'] and m['native']['calls']==calls
            assert hashlib.sha256(s.y.tobytes()).hexdigest()==digest and set(a)<=set(m['bank'])
        print(seed,db,'both catalogue actions and native calls agree',flush=True)


if __name__=='__main__':check()
