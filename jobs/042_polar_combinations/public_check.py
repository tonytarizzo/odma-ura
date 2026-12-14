"""Verify the standalone serial prefix against independently frozen native-development receipts."""
import argparse
import numpy as np

from frames import OUT,frame,read
from native_serial import OnlineMoments
from framework.polar_serial_repair import SerialMoments,prefix,finish,run_held


def finite():
    rng=np.random.default_rng(930)
    pos=np.stack([rng.choice(30,7,replace=False) for _ in range(8)]);amp=rng.uniform(.1,.5,pos.shape)
    y=rng.normal(size=30);const=np.arange(7)==6
    a=SerialMoments(pos,amp,const,30,y,.2,10);b=OnlineMoments(pos,amp,const,30,y,.2,10)
    for j in (2,2,3,4,1,0,5,6,7):
        for p in range(8):np.testing.assert_array_equal(a.llr(p),b.llr(p))
        a.identify(j);b.identify(j)
    for p in range(8):np.testing.assert_array_equal(a.llr(p),b.llr(p))
    print('80 bitwise tagged variance and LLR comparisons')


def check(seed):
    s,_,_=frame(seed)
    o,m=prefix(s)
    ref=read(OUT/'native'/'development'/f'online_{seed}.json')
    assert sorted(o.items())==[tuple(i) for i in ref['prefix']['output']]
    assert m['cancellation_action']==[tuple(i) for i in ref['prefix']['cancellation_action']]
    assert m['bank']==ref['prefix']['bank'] and m['native']['calls']==ref['prefix']['native_calls']
    print(seed,'standalone prefix, counts, full bank, cancellations and calls agree',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seeds',nargs='*',type=int);a=p.parse_args()
    finite()
    for seed in a.seeds:check(seed)
