"""Frame-paired DEC-38 readback on both energies, with direct controls and disjoint-paper subset."""
from collections import Counter
import sys
import numpy as np

from frames import OUT,PANELS,read,write
from audit import check_counts,intervals
from trial import totals


def gather(panel,energy):
    if energy==.5:seeds=PANELS[panel]
    else:seeds=range(989201 if panel=='A' else 989301,989225 if panel=='A' else 989325)
    results=[]
    for seed in seeds:
        if energy==.5:
            physical=read(OUT/panel/f'prefix_{seed}.json');base=read(OUT/panel/f'frame_{seed}.json')
            online=read(OUT/'selected'/panel/f'{seed}.json');cond=read(OUT/'conditional_transfer'/panel/f'{seed}.json')
            assert len({r['y'] for r in (physical,base,online,cond)})==1;arms={**base['arms'],**online['arms'],**cond['arms']}
            arms['dec38']=arms['conditional_scan_rate'];arms['dec38_two']=arms['conditional_two']
            # Each receiver pays its own geometry build. Standardize to separate decoder and geometry for totals().
            for key in [*cond['arms'],'dec38','dec38_two']:
                a=arms[key];arms[key]={**a,'seconds':a['seconds']+cond['geometry_seconds']-physical['geometry_seconds']}
            arms.pop('prefix_results',None)
        else:
            group='waterfall_'+panel.lower();src=OUT/'native'/group
            physical=read(src/f'controls_{seed}.json');held=read(src/f'held_{seed}.json');new=read(src/f'combined_{seed}.json')
            t=read(OUT/'waterfall_tail'/group/f'{seed}.json')
            assert len({r['y'] for r in (physical,held,new,t)})==1 and physical['labels']==held['labels']==new['labels']
            def measured(row):return {**row,'seconds':row['all_in']-physical['geometry_seconds']}
            arms={'native':physical['native'],'original':physical['original'],'held_magnitude':measured(held['magnitude']),
                  'held_two':measured(held['raw']),'dec38_two':measured(new['raw']),
                  'dec38':{**t['arms']['rate'],'seconds':t['arms']['rate']['seconds']+t['geometry_seconds']-physical['geometry_seconds']}}
        if energy==.5:
            j=read(OUT/'joined_transfer'/panel/f'{seed}.json');a=j['arms']['join']
        else:
            j=read(OUT/'crossed_catalogue'/f'{seed}.json');a=j['arms']['dec39']
        assert j['y']==physical['y']
        arms['dec39']={**a,'seconds':a['seconds']+j['geometry_seconds']-physical['geometry_seconds']}
        truth=Counter(physical['labels'])
        for a in arms.values():check_counts(a,truth)
        results.append(dict(seed=seed,labels=physical['labels'],y=physical['y'],geometry_seconds=physical['geometry_seconds'],arms=arms))
    return results


def analyze(energy):
    panels=[gather(k,energy) for k in ('A','B')];rows=sum(panels,[])
    assert len({r['y'] for r in rows})==len(rows)
    keys=['native','original','held_magnitude','dec38_two','dec39']
    if energy==.5:keys+=['selected_scan_rate','held_scan_rate','scalar_scan','scalar_two','scalar_magnitude_rate']
    else:keys+=['held_two']
    p={k:intervals(panels,'dec38',k) for k in keys}
    selected=totals(rows)['dec38'];rng=np.random.default_rng(938052)
    sample=np.zeros(16000);condition=[]
    for panel in panels:
        x=np.array([r['arms']['dec38']['misses'] for r in panel]);sample+=rng.choice(x,size=(len(sample),len(x))).sum(axis=1)
        if energy==.5:
            d=[r['arms']['selected_scan_rate']['misses']-r['arms']['dec38']['misses'] for r in panel];t=totals(panel)
            condition.append(dict(saved=sum(d),wins=sum(i>0 for i in d),loses=sum(i<0 for i in d),false_added=t['dec38']['false']-t['selected_scan_rate']['false'],
                time_ratio=t['dec38']['seconds']/t['selected_scan_rate']['seconds']))
    data=dict(energy=energy,n=len(rows),totals=totals(rows),cohorts=[totals(b) for b in panels],paired=p,dec39_paired={k:intervals(panels,'dec39',k) for k in [*keys,'dec38'] if k!='dec39'},
              pupe_pct=selected['misses']/len(rows),pupe_95_pct=np.quantile(sample/len(rows),[.025,.975]).tolist(),
              transfer_vs_ordinary_serial=condition)
    if energy==.5:data['paper16']=totals(panels[0][:8]+panels[1][:8])
    write(OUT/f'catalogue_{int(energy*100)}.json',data)
    print(data['energy'],data['pupe_pct'],data['pupe_95_pct'],{k:(d['misses'],d['false']) for k,d in data['totals'].items()})


if __name__=='__main__':analyze(float(sys.argv[1]))
