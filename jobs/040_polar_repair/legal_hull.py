"""Opportunity gate for XOR combinations of inner leaves.

Freeze all 49 eligible development queries from legal_design.md before computing ranks. Every leaf contributes its
difference from the first to an affine binary space A. Its CRC-valid part is empty or has dimension rank(D)−rank(HD).
Only enumerate when that dimension is at most 12, limiting a query to 4096 explicitly reconstructed legal packets.
Check exact containment of every bank-missing target on the actually selected pattern. Count both unrestricted and
enumerable coverage. If fewer than two new true IDs are accessible under that cap, stop before candidate selection.
The algebra is an opportunity bound; higher-dimensional hulls require a different, justified way to rank legal words.
"""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

import legal_repair as parent
from baselines.polar import PolarCode,append_crc
from framework.polar_full_pattern import CountBank
from framework.polar_count_cavity import cavity_query
from framework.polar_tractable import integer
from rollback_frames import geometry,make_frame


def reduce_int(x,rows):
    while x and x.bit_length() in rows:
        x ^= rows[x.bit_length()]
    return x


def basis(v):
    rows={}
    for x in v:
        x=reduce_int(x,rows)
        if x:
            rows[x.bit_length()]=x
    return rows


def profile(leaves,b,crc):
    anchor=integer(leaves[0])
    D=basis(integer(x)^anchor for x in leaves)
    synd=parent.syndrome(leaves,b,crc)
    checks=basis(int(x^synd[0]) for x in synd)
    legal=reduce_int(int(synd[0]),checks)==0
    return anchor,D,(len(D)-len(checks) if legal else None)


def finite():
    rng=np.random.default_rng(47689)
    b,crc=4,8
    legal=append_crc(np.array(list(itertools.product((0,1),repeat=b)),np.uint8),crc)
    for _ in range(120):
        leaves=rng.integers(2,size=(8,12),dtype=np.uint8)
        anchor,d,dim=profile(leaves,b,crc)
        span={anchor}
        for row in leaves:
            delta=integer(row)^anchor
            span.update(x^delta for x in list(span))
        inside={integer(x) for x in legal if integer(x) in span}
        assert len(span)==1<<len(d) and len(inside)==(0 if dim is None else 1<<dim)
        assert inside=={integer(x) for x in legal if reduce_int(integer(x)^anchor,d)==0}
    return 120


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True)
    args=ap.parse_args()
    n=finite()
    rows=[]
    for seed in parent.SEEDS:
        ref=json.loads((args.reference/f'frame_{seed}.json').read_bytes())
        if not ref['eligible']:
            continue
        oldframe=json.loads((parent.BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())
        old=oldframe['arms']['count_growth']
        model,_=geometry(seed)
        s,labels=make_frame(model,seed,0)
        assert parent.input_snapshot(s)==oldframe['input_snapshot'] and labels==oldframe['labels']
        count=Counter(dict(old['cancellation_action']))
        bank=CountBank(s,old['bank'])
        raw=s.y-bank.matrix@bank.vector(count)
        p=int(np.argmax(np.abs(raw[model.positions]).sum(axis=1)))
        assert p==ref['pattern']
        llr,_=cavity_query(s,count,raw,p)
        leaves,_=PolarCode(103,512,0,128).decode_list(llr)
        anchor,d,dim=profile(leaves,87,16)
        acquired=[]
        for w in ref['missing']:
            bits=np.array([[int(i) for i in format(w%(1<<87),'087b')]],np.uint8)
            target=integer(append_crc(bits,16)[0])
            if reduce_int(target^anchor,d)==0 and w not in ref['arms']['narrow']['ids']:
                assert dim is not None
                acquired.append(w)
        rows.append(dict(seed=seed,rank=len(d),dimension=dim,oracle_new=acquired))
    small=[r for r in rows if r['dimension'] is not None and r['dimension']<=12]
    result=dict(finite=n,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                frequencies=dict(Counter(str(r['dimension']) for r in rows)),enumerable=len(small),
                new_true=sum(len(r['oracle_new']) for r in rows),affordable_new_true=sum(len(r['oracle_new']) for r in small),rows=rows)
    with args.out.open('x') as stream:
        json.dump(result,stream,indent=2)
    print({k:v for k,v in result.items() if k!='rows'})

if __name__=='__main__':
    main()
