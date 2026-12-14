"""Matched count and cost readback for the secondary populations and projection transfer."""
from collections import Counter
import json
import sys
import numpy as np

from frames import OUT,read,write
from audit import check_counts


def totals(rows):
    names=rows[0]['arms']
    return {k:dict(misses=sum(r['arms'][k]['misses'] for r in rows),false=sum(r['arms'][k]['false'] for r in rows),
                   seconds=sum(r['arms'][k]['seconds']+r['geometry_seconds'] for r in rows)) for k in names}


def paired(rows,arm,ref):
    t=totals(rows);d=[r['arms'][ref]['misses']-r['arms'][arm]['misses'] for r in rows]
    return dict(saved=sum(d),wins=sum(v>0 for v in d),ties=sum(v==0 for v in d),losses=sum(v<0 for v in d),
                largest=max(0,*d),leave_best=sum(d)-max(0,*d),false_added=t[arm]['false']-t[ref]['false'],
                time_ratio=t[arm]['seconds']/t[ref]['seconds'])


def joined():
    src=OUT/'joined_transfer';spec=read(src/'freeze.json');pooled=[];groups={}
    for name,seeds in spec['groups'].items():
        rows=[read(src/name/f'{s}.json') for s in seeds]
        if not name.startswith('waterfall'):pooled.extend(rows)
        for r in rows:
            seed=r['seed']
            if name in ('A','B'):source=read(OUT/name/f'prefix_{seed}.json')
            elif name=='extra':source=read(OUT/'transfer'/name/f'{seed}.json')
            else:source=read(OUT/'native'/name/f'combined_{seed}.json')
            assert source['y']==r['y']
            for arm in r['arms'].values():check_counts(arm,Counter(source['labels']))
        groups[name]=dict(n=len(rows),totals=totals(rows),vs_paid=paired(rows,'join','paid'),vs_gated=paired(rows,'join','gated'))
    assert len({r['y'] for r in pooled})==192
    pair=paired(pooled,'join','paid')
    ok=pair['saved']>=4 and pair['wins']>=3 and pair['leave_best']>0
    for name in ('A','B','extra'):
        c=groups[name]['vs_paid'];ok=ok and c['saved']>=0 and c['false_added']<=c['saved'] and c['time_ratio']<=2
    return dict(groups=groups,pooled=totals(pooled),vs_paid=pair,passed=ok)


def energy():
    spec=read(OUT/'energy_extra'/'freeze.json');groups={};per={}
    for enc,db in spec['cells']:
        rows=[]
        for seed in spec['seeds']:
            p=f'{seed}_{enc}_{db}.json';a=read(OUT/'energy'/p);b=read(OUT/'energy_extra'/p)
            assert a['hashes']==b['hashes']
            arm={**a['arms'],**b['arms']}
            rows.append(dict(seed=seed,geometry_seconds=0,arms={k:{**x,'seconds':x['gross']} for k,x in arm.items()}))
        groups[f'{enc}_{db}']=totals(rows);per[enc,db]=rows
    f=per['flat',40];b=per['balanced',40]
    diffs={};rng=np.random.default_rng(42985);draws=rng.integers(len(f),size=(16000,len(f)))
    for k in f[0]['arms']:
        delta=[x['arms'][k]['misses']-y['arms'][k]['misses'] for x,y in zip(f,b,strict=True)]
        diffs[k]=dict(saved=sum(delta),wins=sum(v>0 for v in delta),losses=sum(v<0 for v in delta),leave_best=sum(delta)-max(0,*delta),
                      pupe_points_95=np.quantile(np.array(delta)[draws].mean(axis=1),[.025,.975]).tolist())
    return dict(groups=groups,paired_balance=diffs)


def k50():
    rows=[]
    for s in range(999001,999025):
        r=read(OUT/'k50'/f'{s}.json');rows.append(r)
    assert len({r['source']['y_sha256'] for r in rows})==24
    return dict(n=24,totals=totals(rows),against_paid=paired(rows,'join','paid'),against_original=paired(rows,'rate','original'))


def collision():
    rows=[read(OUT/'pair_population'/f'{s}.json') for s in range(996001,996041)]
    result={}
    for name in ('same','distinct'):
        part=[r['rows'][name] for r in rows];keys=part[0]['arms']
        result[name]=dict(correct_first=sum(r['detected_first'] for r in part),supplied_partner=sum(r['oracle_partner'] for r in part),
                          totals={k:{v:sum(r['arms'][k][v] for r in part) for v in ('misses','false')} for k in keys})
    return result


if __name__=='__main__':
    which=sys.argv[1];result={'joined':joined,'energy':energy,'k50':k50,'collision':collision}[which]()
    write(OUT/f'{which}_readback.json',result);print(json.dumps(result,indent=2))
