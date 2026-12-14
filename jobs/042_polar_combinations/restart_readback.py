"""A separate account of historical, unused sensitivity, and new severe-trigger populations."""
from collections import defaultdict
import hashlib
import sys
import time

from frames import OUT,PANELS,counts,frame,read,write
from certified_restart import choose,restart
from energy import physical


def historical():
    results={}
    for name in ('A','B','waterfall_a','waterfall_b'):
        rows=[]
        seeds=PANELS[name] if name in PANELS else range(989201 if name=='waterfall_a' else 989301,989225 if name=='waterfall_a' else 989325)
        for seed in seeds:
            if name in PANELS:
                a=read(OUT/'conditional_transfer'/name/f'{seed}.json')['arms']['conditional_scan_rate']
                other=read(OUT/'joined_transfer'/name/f'{seed}.json')['arms']['join']
            else:
                a=read(OUT/'waterfall_tail'/name/f'{seed}.json')['arms']['rate']
                other=read(OUT/'crossed_catalogue'/f'{seed}.json')['arms']['dec39']
            if sum(c for _,c in a['action'])>50:continue
            s,labels,_=frame(seed,.5 if name in PANELS else .25)
            b,taken=choose(s,dict(a['action']),dict(other['action']));new=counts(b,labels)
            rows.append(dict(seed=seed,base=[a['misses'],a['false']],new=[new['misses'],new['false']],swapped=taken))
        results[name]=rows
    write(OUT/'restart_historical.json',results);print(results)


def sensitivity():
    root=OUT/'restart_sensitivity';root.mkdir(exist_ok=True)
    for seed in range(985001,985025):
        for enc,db in (('balanced',25),('balanced',40),('flat',40)):
            path=OUT/'energy_extra'/f'{seed}_{enc}_{db}.json'
            while not path.exists():time.sleep(2)
            r=read(path);a=r['arms']['conditional_scan_rate'];out=dict(a['action'])
            record=dict(seed=seed,encoding=enc,db=db,trigger=2*(100-sum(out.values()))>=100,base=[a['misses'],a['false']])
            if record['trigger']:
                s,labels,source,_=physical(seed,enc,db);assert source==r['hashes']
                t=time.perf_counter();b,d=restart(s,out);cost=time.perf_counter()-t;n=counts(b,labels)
                record.update(new=[n['misses'],n['false']],swapped=d['swapped'],added_seconds=cost)
            write(root/path.name,record)


def summarize():
    groups={};delta=defaultdict(int);wins=set()
    for energy in (0.25,0.5):
        rows=[read(OUT/'certified_restart'/str(energy)/f'{s}.json') for s in range(998501,998525)]
        t={k:{j:sum(r[k][j] for r in rows) for j in ('misses','false','seconds')} for k in ('base','new')}
        for r in rows:
            d=r['base']['misses']-r['new']['misses'];delta[r['seed']]+=d
            if d>0:wins.add(r['seed'])
        groups[str(energy)]=dict(frames=24,totals=t,trigger=sum(r['trigger'] for r in rows),swapped=sum(r['swapped'] for r in rows))
    saved=sum(delta.values());passed=len(wins)>=2 and saved>max(0,*delta.values())
    for g in groups.values():
        a=g['totals']['base'];b=g['totals']['new'];passed&=(a['misses']>=b['misses'] and b['false']-a['false']<=a['misses']-b['misses']
                                                             and b['seconds']<=1.15*a['seconds'])
    result=dict(groups=groups,distinct_winning_geometries=len(wins),saved=saved,leave_best=saved-max(0,*delta.values()),passed=passed)
    write(OUT/'restart_fresh.json',result);print(result)


if __name__=='__main__':{'historical':historical,'sensitivity':sensitivity,'reduce':summarize}[sys.argv[1]]()
