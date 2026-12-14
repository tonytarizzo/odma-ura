"""CRC hash join of any prefix and any suffix in the final polar list."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np

import legal_repair as parent
from baselines.polar import PolarCode,append_crc
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from framework.polar_tractable import integer
from rollback_frames import geometry,make_frame


def join(leaves,b,crc):
    k=b+crc
    columns=parent.syndrome(np.eye(k,dtype=np.uint8),b,crc)
    prefix=np.bitwise_xor.accumulate(leaves*columns,axis=1)
    total=prefix[:,-1]
    ints=[integer(v) for v in leaves]
    words=set();matches=0
    for j in range(k-1):
        left=prefix[:,j].tolist()
        right=(total^prefix[:,j]).tolist()
        mask=(1<<(k-j-1))-1
        groups={}
        for s,x in zip(right,ints,strict=True):
            groups.setdefault(s,set()).add(x&mask)
        for s,a in {(s,x&~mask) for s,x in zip(left,ints,strict=True)}:
            for z in groups.get(s,()):
                words.add(a|z)
                matches+=1
    return {w>>crc for w in words},matches


def match(target,paths):
    eq=target==paths
    end=np.any(~eq,axis=1)
    pre=int(np.where(end,np.argmax(~eq,axis=1),len(target)).max())
    post=int(np.where(end,np.argmax(~eq[:,::-1],axis=1),len(target)).max())
    return pre,post


def finite():
    b,crc=4,8
    legal=append_crc(np.array(list(itertools.product((0,1),repeat=b)),np.uint8),crc)
    rng=np.random.default_rng(483175)
    for _ in range(50):
        paths=rng.integers(2,size=(12,b+crc),dtype=np.uint8)
        target=legal[rng.integers(len(legal))]
        j=rng.integers(1,12)
        paths[0,:j]=target[:j]
        paths[1,j:]=target[j:]
        got,_=join(paths,b,crc)
        brute={tuple(np.r_[a[:i],z[i:]]) for a in paths for z in paths for i in range(1,12)}
        assert got=={i for i,x in enumerate(legal) if tuple(x) in brute}
        assert got=={i for i,x in enumerate(legal) if sum(match(x,paths))>=len(x)}
    return 50


def one(seed,ref):
    if not ref['eligible']:
        return dict(seed=seed,eligible=False)
    prev=json.loads((parent.BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())
    old=prev['arms']['count_growth']
    m,_=geometry(seed)
    s,labels=make_frame(m,seed,0)
    assert labels==prev['labels'] and parent.input_snapshot(s)==prev['input_snapshot']
    count=Counter(dict(old['cancellation_action']))
    bank=CountBank(s,old['bank'])
    raw=s.y-bank.matrix@bank.vector(count)
    p=int(np.argmax(np.abs(raw[m.positions]).sum(axis=1)))
    assert p==ref['pattern']
    llr,_=cavity_query(s,count,raw,p)
    tic=time.perf_counter()
    inner=PolarCode(103,512,0,128)
    paths,_=inner.decode_list(llr)
    narrow={m.word(p,v[:87]) for v in paths[parent.syndrome(paths,87,16)==0]}
    assert narrow==set(ref['arms']['narrow']['ids'])
    raw_seconds=time.perf_counter()-tic
    tic=time.perf_counter()
    pool,matches=join(paths,87,16)
    words={(p<<87)|v for v in pool}
    assert narrow<=words
    fresh=sorted(words-narrow)
    payloads=np.array([[int(i) for i in format(w%(1<<87),'087b')] for w in fresh],dtype=np.uint8)
    penalty=m.amplitudes[p]@m.amplitudes[p]/(2*s.noise_var)+100*np.log(2.)
    winner,score=parent.rank(m.code,payloads,llr,penalty)
    selected=[m.word(p,x) for x in winner]
    seconds=time.perf_counter()-tic
    missing=set(ref['missing'])
    oracle=sorted(words&missing-narrow)
    match_lengths={}
    for w in missing:
        bits=np.array([[int(x) for x in format(w%(1<<87),'087b')]],np.uint8)
        match_lengths[str(w)]=match(append_crc(bits,16)[0],paths)
    assert set(oracle)=={int(w) for w,(a,b) in match_lengths.items() if a+b>=103 and int(w) not in narrow}
    return dict(seed=seed,eligible=True,raw_seconds=raw_seconds,join_score_seconds=seconds,matches=matches,proposals=len(fresh),
                oracle=oracle,oracle_beyond_wide=sorted(set(oracle)-set(ref['arms']['wide']['ids'])),
                selected=selected,selected_score=score,match_lengths=match_lengths)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path);ap.add_argument('--reference',type=Path)
    args=ap.parse_args()
    n=finite()
    if not args.out:
        print(n)
        return
    args.out.mkdir(parents=True,exist_ok=False)
    files=[Path(__file__),Path(__file__).with_name('legal_splice_design.md'),Path(parent.__file__),args.reference/'freeze.json']
    (args.out/'freeze.json').write_text(json.dumps(dict(exact_cases=n,sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})))
    rows=[]
    for seed in parent.SEEDS:
        ref=json.loads((args.reference/f'frame_{seed}.json').read_bytes())
        r=one(seed,ref)
        (args.out/f'frame_{seed}.json').write_text(json.dumps(r,allow_nan=False))
        if r['eligible']:
            rows.append(r)
    sums={k:sum(r[k] for r in rows) for k in ('raw_seconds','join_score_seconds','matches','proposals')}
    result=dict(frames=len(parent.SEEDS),eligible=len(rows),**sums,new_true=sum(len(r['oracle']) for r in rows),
        new_true_beyond_wide=sum(len(r['oracle_beyond_wide']) for r in rows),selected=sum(len(r['selected']) for r in rows),
        selected_new_true=sum(len(set(r['selected'])&set(r['oracle'])) for r in rows))
    (args.out/'summary.json').write_text(json.dumps(result,indent=2))
    print(result)

if __name__=='__main__':
    main()
