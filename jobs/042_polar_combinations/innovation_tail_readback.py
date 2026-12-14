"""Locate the lost physical score at the previously attainable conditional suffixes."""
import json
from pathlib import Path
import numpy as np

from innovation_tail_trial import context
from innovation_trial import OUT


if __name__=='__main__':
    c=json.loads((OUT/'tail_soft_development/ceiling.json').read_bytes())
    results=[]
    for row in c['rows']:
        cases=[x for x in row['targets'] if x['parent_retained'] and x['adaptive']<=1]
        if not cases:continue
        seed=row['seed'];s,truth,meta,fit,p,llr,v=context(seed,'development')
        result=json.loads((OUT/'tail_soft_full_development'/f'frame_{seed}.json').read_bytes())
        trace=result['trace']['adaptive']
        for target in cases:
            w=target['id'];_,phi=s.model.symbols(w);score=float(np.sign(phi)@llr/2)
            accepted=w in result['proposals']['adaptive1']
            assert score<=trace['best_values'][1]+1e-9
            results.append(dict(seed=seed,word=w,source_score=score-trace['threshold'],gap_to_best=trace['best_values'][1]-score,
                                selected=accepted,other_emitted=not accepted and bool(result['proposals']['adaptive1'])))
    print(json.dumps(results,indent=2))
