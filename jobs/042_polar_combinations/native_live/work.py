"""Read back paid work at distinct list widths and the native occupancy constructions."""
from collections import Counter
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from frames import read,write
from native_complete import OUT


def summarize(panel,seeds,kinds):
    totals={}
    for k in kinds:
        sums=Counter()
        for seed in seeds:
            r=read(OUT/panel/f'{k}_{seed}.json');pre=r['prefix'];remaining=100
            for accepted in pre['native_rounds']:
                if remaining>=42:sums['high_rounds']+=1
                remaining-=accepted
            assert remaining==100-len(r['native']['action'])
            hfit=100-sum(c for _,c in pre['cancellation_action'])
            sums['native_128']+=pre['native_calls'];sums['rollback_512']+=32;sums['continuation_128']+=pre['continuation_calls']
            # The two_raw code has two unconditionally paid loops iff the initial fit is nonempty and under K.
            sums['terminal_4096']+=2*int(0<hfit<100);sums['whole_seconds']+=r['raw']['all_in']
        sums['all_placement_weight_fits']=sums['high_rounds']*(2 if k in ('both','combined','projected') else 1)
        totals[k]=dict(sums)
    return totals


if __name__=='__main__':
    panel,lo,hi,*kinds=sys.argv[1:];res=summarize(panel,range(int(lo),int(hi)+1),kinds)
    write(OUT/panel/'work_by_width.json',res);print(res,flush=True)
