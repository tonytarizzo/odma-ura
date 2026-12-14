"""Freeze and then evaluate the paired repair on independently new, still blind physical frames."""
from pathlib import Path
import time

from frames import OUT,PANELS,digest,read,write
from member_trial import stage

out=OUT/'member'
dev=[read(out/'development'/f'{i}.json') for i in PANELS['development']]
d=[r['arms']['base']['misses']-r['arms']['mutual']['misses'] for r in dev]
f=sum(r['arms']['mutual']['false']-r['arms']['base']['false'] for r in dev)
assert sum(d)>=4 and sum(x>0 for x in d)>=2 and f<=sum(d)
source=[Path(__file__).parent/x for x in ('pair_members.py','pair_orbits.py','member_trial.py','collision.py','member_stream.py')]
freeze=dict(panels={k:PANELS[k] for k in ('A','B')},method='mutual',development_saved=sum(d),false_added=f,
            sources={x.name:digest(x) for x in source})
write(out/'confirmation_freeze.json',freeze)
for panel in ('A','B'):(out/panel).mkdir(exist_ok=False)
for seeds in zip(PANELS['A'],PANELS['B'],strict=True):
    for panel,seed in zip(('A','B'),seeds,strict=True):
        while not (OUT/panel/f'frame_{seed}.json').exists():time.sleep(2)
        write(out/panel/f'{seed}.json',stage(panel,seed));print(panel,seed,flush=True)
