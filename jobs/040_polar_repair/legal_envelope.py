"""Oracle ceiling for splicing any number of contiguous blocks from the same final leaves.

If one target decision is unanimously wrong, no number of donor changes can reconstruct that word. Otherwise the
fewest fragments equal the greedily extended exact matches. Any optimal partition's first cut can be moved to the
rightmost possible match: delete any completely covered blocks and retain the suffix of the next block. This costs
no more fragments and can be iterated. Compare against an independent shortest path over all substring matches.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import legal_repair as parent
from baselines.polar import PolarCode,append_crc
from framework.polar_full_pattern import CountBank
from framework.polar_count_cavity import cavity_query
from rollback_frames import geometry,make_frame


def envelope(path,leaves):
    eq=leaves==path
    unrepresented=np.flatnonzero(~eq.any(axis=0)).tolist()
    start,parts=0,0
    n=len(path)
    reaches=[]
    for j in range(n):
        mismatch=~eq[:,j:]
        reach=int(np.where(mismatch.any(axis=1),np.argmax(mismatch,axis=1),n-j).max())+j
        reaches.append(reach)
        if j==start:
            if reach>start:
                start=reach
                parts+=1
    dist=[n+1]*(n+1)
    dist[0]=0
    for j,reach in enumerate(reaches):
        for i in range(j+1,reach+1):
            dist[i]=min(dist[i],dist[j]+1)
    assert (start==n)==(dist[-1]<=n)==(not unrepresented)
    if not unrepresented:
        assert dist[-1]==parts
    return unrepresented,None if unrepresented else parts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    rng=np.random.default_rng(44066)
    for _ in range(100):
        leaves=rng.integers(2,size=(4,12))
        envelope(rng.integers(2,size=12),leaves)
    records=[]
    for seed in parent.SEEDS:
        r=json.loads((args.reference/f'frame_{seed}.json').read_bytes())
        if not r['eligible'] or not r['missing']:
            continue
        prev=json.loads((parent.BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())
        model,_=geometry(seed)
        s,labels=make_frame(model,seed,0)
        assert parent.input_snapshot(s)==prev['input_snapshot'] and labels==prev['labels']
        old=prev['arms']['count_growth']
        count=Counter(dict(old['cancellation_action']))
        bank=CountBank(s,old['bank'])
        raw=s.y-bank.matrix@bank.vector(count)
        p=int(np.argmax(np.abs(raw[model.positions]).sum(axis=1)))
        assert p==r['pattern']
        llr,_=cavity_query(s,count,raw,p)
        leaves,_=PolarCode(103,512,0,128).decode_list(llr)
        for w in r['missing']:
            bits=np.array([[int(i) for i in format(w%(1<<87),'087b')]],np.uint8)
            target=append_crc(bits,16)[0]
            gaps,minimum=envelope(target,leaves)
            records.append(dict(seed=seed,word=w,uncovered_positions=gaps,min_fragments=minimum))
    result=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),finite=100,
                targets=len(records),arbitrary_fragments_possible=sum(v['min_fragments'] is not None for v in records),
                minimum_fragments=dict(Counter(str(v['min_fragments']) for v in records)),records=records)
    with args.out.open('x') as stream:
        json.dump(result,stream,indent=2)
    print(result['minimum_fragments'])

if __name__=='__main__':
    main()
