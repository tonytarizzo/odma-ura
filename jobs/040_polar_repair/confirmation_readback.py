"""Reconcile frozen terminal comparisons from complete-frame counts, costs and hashes."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from scipy.stats import binomtest


def audit(folder):
    read=lambda p:json.loads(p.read_bytes())
    summary=read(folder/'summary.json')
    seeds=read(folder/'freeze.json')['seeds']
    arms=('base','ordinary128','ordinary256','ordinary512','wide','crc','hull','wide_crc','wide_hull')
    values={a:[] for a in arms}
    examined=0
    for s in seeds:
        p=folder/f'frame_{s}.json';r=read(p)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==summary['frame_sha256'][p.name] and r['seed']==s
        truth=Counter(r['labels']); fit=dict(r['fitted'])
        assert truth.total()==100 and r['eligible']==(sum(fit.values())==99)
        examined+=int(r['eligible'])
        for arm in arms:
            t=r['times'] if r['eligible'] else {}
            if arm=='base' or not r['eligible']:
                action=Counter(dict(r['base_action']))
                cost=0.
            else:
                v=r['arms'][arm];action=Counter(dict(v['action']))
                assert all(0<wc<=100 for wc in action.values()) and action.total()<=100
                assert action.keys()<=set(r['base_bank']).union(v['ids'])
                if arm in ('hull','crc','wide_hull','wide_crc'):
                    cost=t['raw128']+t[arm.split('_')[-1]]+(t['wide'] if arm.startswith('wide_') else 0.)
                else:
                    cost=t[arm]
                cost+=t['setup']+t[arm+'_post']
            misses=(truth-action).total();false=(action-truth).total()
            values[arm].append((misses,false,cost+r['prefix_seconds']+r['geometry_seconds']))
    assert examined==summary['eligible'] and len(seeds)==64
    totals={}
    for arm,rows in values.items():
        misses,false,wall=map(sum,zip(*rows))
        assert misses==summary['totals'][arm]['misses'] and false==summary['totals'][arm]['false']
        assert abs(wall-summary['seconds_with_geometry'][arm])<1e-7
        totals[arm]=dict(misses=misses,false=false,wall=wall)
    pairs={}
    for a,b in [('ordinary256','hull'),('ordinary512','hull'),('crc','hull'),('wide','wide_hull'),('wide_crc','wide_hull')]:
        delta=[left[0]-right[0] for left,right in zip(values[a],values[b],strict=True)]
        wins=sum(x>0 for x in delta); losses=sum(x<0 for x in delta);save=sum(delta)
        false=totals[b]['false']-totals[a]['false']
        gate=save>=2 and wins>=2 and save-max(0,*delta)>0 and false<=save
        pairs[b+'_vs_'+a]=dict(saved=save,win= wins,tie=len(delta)-wins-losses,loss=losses,
            leave_best=save-max(0,*delta),false_delta=false,meets_accuracy_terms=gate,
            descriptive_two_sided_sign_p=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.)
    assert summary['intermediate_gate']==(pairs['hull_vs_ordinary256']['meets_accuracy_terms'] and
        pairs['hull_vs_crc']['meets_accuracy_terms'] and summary['constrained_to_wide_query_time']<=.5)
    assert summary['accuracy_gate']==(pairs['wide_hull_vs_wide']['meets_accuracy_terms'] and pairs['wide_hull_vs_wide_crc']['meets_accuracy_terms'])
    return dict(frames=len(seeds),eligible=examined,totals=totals,paired=pairs,cold_checked=summary['cold_verified'],
                summary_sha256=hashlib.sha256((folder/'summary.json').read_bytes()).hexdigest(),passed=True)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
