"""Run each flat geometry through the three release entries and inventory locally imported source."""
import json
import sys
from pathlib import Path

from paper_curve_extension import CURVE_SEEDS,ROOT,case,check
from frames import OUT,write


if __name__=='__main__':
    results=[]
    for k,db in ((50,30),(100,40)):
        seed=next(iter(CURVE_SEEDS[k]));r=case(k,seed,db,'DEC-38')
        r.update(release='smoke',decoder='DEC-38');check(r,(k,seed,db),'DEC-38','smoke')
        results.append(r);print(k,seed,db,{a:v['metrics']['count_misses'] for a,v in r['arms'].items()},flush=True)
    sources=set()
    for mod in sys.modules.copy().values():
        name=getattr(mod,'__file__',None)
        if not name:continue
        p=Path(name).resolve()
        if p.is_file() and p.is_relative_to(ROOT) and p.suffix=='.py' and '.venv' not in p.parts:sources.add(str(p.relative_to(ROOT)))
    write(OUT/'curve_smoke.json',dict(cases=results,imports=sorted(sources)))
