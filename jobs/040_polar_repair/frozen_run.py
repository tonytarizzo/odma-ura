"""Compare a width cut after the next run of forced bits with ordinary CRC-SCL."""

import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode, append_crc, polar_transform
from framework.polar_tractable import integer

ARCHIVE = ROOT/'results/polar_dec35_exploration_2026-11-11'


def decode(code, channel, delay=True):
    """Keep both children through forced bits, capping at L before each new split."""
    n, limit = code.n, code.list_size
    peak = 1
    def visit(alpha, pm, i):
        nonlocal peak
        width = alpha.shape[1]
        if width == 1:
            forced = code.frozen[i]
            if forced:
                bit = np.zeros(len(pm), dtype=np.uint8)
                scores = pm + np.logaddexp(0., -alpha[:, 0])
                parents = np.arange(len(pm))
            else:
                bit = np.tile(np.array([0, 1], dtype=np.uint8), len(pm))
                scores = (pm[:, None]+np.logaddexp(0., -alpha * np.array([1., -1.]))).ravel()
                parents = np.repeat(np.arange(len(pm)), 2)
            peak = max(peak, len(scores))
            cut = (i+1==n or not code.frozen[i+1]) if delay else not forced
            if cut:
                order = np.argsort(scores, kind='stable')[:limit]
                bit, scores, parents = bit[order], scores[order], parents[order]
            return bit[:,None], bit[:,None], scores, parents
        half = width//2
        a,b = alpha[:,:half],alpha[:,half:]
        left, u, pm, origins = visit(np.logaddexp(0.,a+b)-np.logaddexp(a,b), pm, i)
        r, v, pm, keep = visit(b[origins]+(1.-2.*left)*a[origins], pm, i+half)
        return np.concatenate((left[keep]^r,r),axis=1), np.concatenate((u[keep],v),axis=1), pm, origins[keep]
    _,u,pm,_ = visit(channel[None,:],np.zeros(1),0)
    data = u[:,code.information]
    words = data[:,:code.payload_bits]
    valid = np.flatnonzero((append_crc(words,code.crc_bits)==data).all(axis=1))
    valid = valid[np.argsort(pm[valid],kind='stable')]
    return words[valid],pm[valid],peak


def finite():
    rng = np.random.default_rng(35401)
    changes = 0
    for k,crc,n in [(3,0,8),(2,4,8),(3,4,8),(6,0,8)]:
        bits = np.array(list(itertools.product([0,1],repeat=n)), dtype=np.uint8)
        for width in (1,2,4,256):
            c = PolarCode(k,n,crc,width)
            for _ in range(6):
                field = rng.normal(size=n)
                logw = -np.logaddexp(0,-(1.-2.*polar_transform(bits))*field).sum(axis=1)
                live = [()]
                for i in range(n):
                    live = [p+(v,) for p in live for v in ((0,) if c.frozen[i] else (0,1))]
                    if i==n-1 or not c.frozen[i+1]:
                        def mass(p):
                            return logsumexp(logw[(bits[:,:i+1]==p).all(axis=1)])
                        live = sorted(live,key=mass,reverse=True)[:width]
                d = np.asarray(live,dtype=np.uint8)[:,c.information]
                w = d[:,:k]; expected = w[(append_crc(w,crc)==d).all(axis=1)]
                actual, metric, peak = decode(c,field)
                np.testing.assert_array_equal(actual,expected)
                if len(actual):
                    np.testing.assert_allclose(metric,np.logaddexp(0,-(1.-2.*c.encode(actual))*field).sum(axis=1),atol=1e-12)
                assert peak<=2*width
                base,_ = c.decode_list(field)
                changes += int(not np.array_equal(base,actual))
                if width==256:
                    np.testing.assert_array_equal(actual,base)
    return dict(exhaustive_cases=96,changed_valid_lists=changes)


def read(path):
    return json.loads(path.read_bytes())


def panel(name):
    if name=='supplied':
        rows=read(ARCHIVE/'maxlog/development/summary.json')['contexts']
        with np.load(ARCHIVE/'crc_tail/opportunity/checkpoints.npz') as f:
            for index,row in enumerate(rows):
                words=[v['word'] for v in row['targets']]
                yield row['seed'],f['llr'][index],row['llr_sha256'],{w>>87 for w in words},set(words),set(),row['payload_ids']
    else:
        for seed in range(7001,7017):
            capture=ARCHIVE/'shortening/capture'/f'frame_{seed}.json'
            frame=read(capture)
            old=read(ARCHIVE/'rate_one_boundary/main'/capture.name)['queries']
            with np.load(capture.with_suffix('.npz')) as f:
                for x,q,a in zip(f['llrs'],frame['actual_calls'],old,strict=True):
                    assert q['llr_sha256']==a['llr_sha256'] and q['occurrences']==a['occurrences']
                    yield seed,x,q['llr_sha256'],{v['pattern'] for v in q['occurrences']},set(frame['labels']),set(frame['primary_final_bank']),dict(ordinary128=q['payload_ids'],ordinary512=a['providers']['ordinary512']['payload_ids'])


def study(name,c):
    frames={}; calls=changed=0; seconds=0.; error=0.
    for seed,llr,h,patterns,truth,bank,ref in panel(name):
        assert hashlib.sha256(llr.tobytes()).hexdigest()==h
        tic=time.perf_counter(); words,metrics,peak=decode(c,llr); ids=list(map(integer,words));seconds+=time.perf_counter()-tic
        assert peak<=256 and len(ids)==len(set(ids))
        if len(metrics):
            direct=np.logaddexp(0,-(1.-2.*c.encode(words))*llr).sum(axis=1)
            error=max(error,float(np.max(abs(direct-metrics))))
            np.testing.assert_allclose(direct,metrics,rtol=0,atol=1e-10)
        calls+=1;changed+=int(ids!=ref['ordinary128'])
        g=frames.setdefault(seed,dict(truth=set(),bank=bank,ordinary128=set(),ordinary512=set(),delayed=set()))
        g['truth'].update(truth)
        for arm,data in [('ordinary128',ref['ordinary128']),('ordinary512',ref['ordinary512']),('delayed',ids)]:
            g[arm].update((p<<87)|w for p in patterns for w in data)
    rows=[]
    for seed,g in frames.items():
        old,wide,d,t=g['ordinary128'],g['ordinary512'],g['delayed'],g['truth']
        rows.append(dict(seed=seed,matched={a:len(t&g[a]) for a in ('ordinary128','ordinary512','delayed')},
            gained=len((d-old)&t),lost=len((old-d)&t),extra_false=len(d-old-t) if name=='paid' else None,
            beyond_wide=sorted((d-old-wide)&t),beyond_bank_and_wide=sorted((d-old-wide-g['bank'])&t)))
    return dict(calls=calls,frames=len(rows),changed_ordered_lists=changed,seconds=seconds,max_metric_error=error,results=rows)


if __name__=='__main__':
    out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=False)
    checks=finite(); print(checks,flush=True)
    c=PolarCode(87,512,16,128)
    source_sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('frozen_design.md')]}
    for panel_name in ['supplied','paid']:
        result=study(panel_name,c)
        (out/(panel_name+'.json')).write_text(json.dumps(dict(**result,checks=checks,source_sha=source_sha),indent=2)+'\n')
        print(panel_name,result['calls'],result['changed_ordered_lists'],flush=True)
