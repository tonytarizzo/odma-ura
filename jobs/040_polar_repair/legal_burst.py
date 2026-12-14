"""Resolve a localized information-decision error with the full CRC syndrome."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np

import legal_repair as parent
from baselines.polar import PolarCode, append_crc
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from diagnose_native_rate_zero import input_snapshot
from rollback_frames import geometry, make_frame


def maps(b,crc):
    n=b+crc
    h=parent.syndrome(np.eye(n,dtype=np.uint8),b,crc)
    shifts=np.arange(crc-1,-1,-1,dtype=np.uint32)
    ht=((h[:,None]>>shifts)&1).astype(np.uint8)
    inv=[]
    for k in range(b+1):
        matrix=np.hstack((ht[k:k+crc],np.eye(crc,dtype=np.uint8)))
        for col in range(crc):
            pivot=col+np.flatnonzero(matrix[col:,col])[0]
            matrix[[col,pivot]]=matrix[[pivot,col]]
            mask=matrix[:,col].astype(bool)
            mask[col]=False
            matrix[mask]^=matrix[col]
        assert np.array_equal(matrix[:,:crc],np.eye(crc))
        inv.append(matrix[:,crc:])
    return np.stack(inv)


def neighbors(paths,b,crc,inv):
    syn=parent.syndrome(paths,b,crc)
    use=syn!=0
    pattern=paths[use]
    bits=((syn[use,None]>>np.arange(crc-1,-1,-1,dtype=np.uint32))&1).astype(np.uint8)
    candidates=[]
    for k,matrix in enumerate(inv):
        fixed=pattern.copy()
        fixed[:,k:k+crc] ^= (bits@matrix)&1
        candidates.append(fixed[:,:b])
    return np.unique(np.concatenate(candidates),axis=0)


def maxword(code,words,llr,penalty):
    best,score=None,None
    for i in range(0,len(words),256):
        chosen,v=parent.rank(code,words[i:i+256],llr,penalty)
        if score is None or v>score:
            best,score=chosen,v
    return ([] if best is None else best),score


def finite():
    b,crc=4,8
    words=np.array(list(itertools.product((0,1),repeat=b)),np.uint8)
    legal=append_crc(words,crc)
    inv=maps(b,crc)
    n=0
    for data in itertools.product((0,1),repeat=b+crc):
        path=np.array(data,np.uint8)
        diff=legal!=path
        if np.any(~np.any(diff,axis=1)):
            continue
        span=(b+crc)-np.argmax(diff,axis=1)-np.argmax(diff[:,::-1],axis=1)
        got=neighbors(path[None],b,crc,inv)
        assert np.array_equal(got,words[span<=crc])
        n+=1
    return n


def one(seed,inv,reference):
    if not reference['eligible']:
        return reference
    record=json.loads((parent.BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())
    old=record['arms']['count_growth']
    s,labels=make_frame(geometry(seed)[0],seed,0)
    assert labels==record['labels'] and input_snapshot(s)==record['input_snapshot']
    fitted=Counter(dict(old['cancellation_action']))
    bank=CountBank(s,old['bank'])
    raw=s.y-bank.matrix@bank.vector(fitted)
    p=int(np.argmax(np.abs(raw[s.model.positions]).sum(axis=1)))
    assert p==reference['pattern']
    llr,_=cavity_query(s,fitted,raw,p)
    tic=time.perf_counter()
    inner=PolarCode(103,512,0,128)
    assert np.array_equal(inner.information,s.model.code.information)
    paths,_=inner.decode_list(llr)
    narrow=[s.model.word(p,v[:87]) for v in paths[parent.syndrome(paths,87,16)==0]]
    assert narrow==reference['arms']['narrow']['ids']
    raw_time=time.perf_counter()-tic
    tic=time.perf_counter()
    candidates=neighbors(paths,87,16,inv)
    amp=s.model.amplitudes[p]
    penalty=amp@amp/(2*s.noise_var)+100*np.log(2.)
    chosen,score=maxword(s.model.code,candidates,llr,penalty)
    best=[s.model.word(p,v) for v in chosen]
    search_time=time.perf_counter()-tic
    truth=Counter(labels)
    arms={}
    for name,prefix in [('repair',narrow),('wide_repair',reference['arms']['wide']['ids'])]:
        st=time.perf_counter()
        work=CountBank(s,old['bank'])
        ids=prefix+best
        new,_=work.extend(ids)
        counts,meta=work.refit(fitted) if new else (fitted,None)
        assert not meta or meta['converged']
        out,_=support_completion(s,counts,work.words)
        arms[name]=dict(ids=ids,new_true=sorted(set(new)&truth.keys()),new_false=len(set(new)-truth.keys()),
                        action=sorted(out.items()),post_seconds=time.perf_counter()-st,**parent.metrics(out,truth))
    words={s.model.word(p,v) for v in candidates}
    spans={}
    for w in reference['missing']:
        payload=np.array([int(i) for i in format(w%(1<<87),'087b')],np.uint8)[None]
        true=append_crc(payload,16)
        diff=paths!=true
        spans[str(w)]=int(np.where(np.any(diff,axis=1),103-np.argmax(diff,axis=1)-np.argmax(diff[:,::-1],axis=1),0).min())
        assert (w in words or w in narrow)==(spans[str(w)]<=16)
    return dict(seed=seed,eligible=True,arms=arms,min_span=spans,oracle=sorted(words&set(reference['missing'])),
                unique=len(candidates),max_score=score,raw128=raw_time,repair=search_time)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--reference',type=Path)
    args=ap.parse_args()
    n=finite()
    if not args.out:
        print(n)
        return
    args.out.mkdir(parents=True,exist_ok=False)
    tic=time.perf_counter()
    inv=maps(87,16)
    build=time.perf_counter()-tic
    files=[Path(__file__),Path(__file__).with_name('legal_burst_design.md'),Path(parent.__file__),args.reference/'freeze.json']
    (args.out/'freeze.json').write_text(json.dumps(dict(exact_cases=n,construction_seconds=build,stored_inverse_bytes=inv.nbytes,
                                sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}),indent=2))
    rows=[]
    agg=Counter()
    for seed in parent.SEEDS:
        previous=json.loads((args.reference/f'frame_{seed}.json').read_bytes())
        row=one(seed,inv,previous)
        (args.out/f'frame_{seed}.json').write_text(json.dumps(row,allow_nan=False))
        if row['eligible']:
            previous['arms'].update(row['arms'])
            previous['oracle']['radius']=row['oracle']
            previous['joined']=(128-previous['crc_valid'])*88
            previous['unique']=row['unique']
            previous['times'].update(raw128=row['raw128'],repair=row['repair'],repair_post=row['arms']['repair']['post_seconds'],
                                     wide_repair_post=row['arms']['wide_repair']['post_seconds'])
            agg.update(row['min_span'].values())
        rows.append(previous)
    summary=parent.summarize(rows,build)
    summary['min_span']=dict(sorted(agg.items()))
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary))

if __name__=='__main__':
    main()
