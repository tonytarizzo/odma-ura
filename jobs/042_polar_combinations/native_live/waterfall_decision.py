"""Apply the predeclared separate-energy selection and native-stall support tests."""
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from frames import read,write
from native_complete import OUT


def main():
    out=OUT/'waterfall';arms=['held','both','online','combined'];r=read(out/f'summary_{"_".join(arms)}.json');t=r['totals']
    nominee=min(arms[1:],key=lambda k:(t[k]['raw']['misses'],t[k]['raw']['false'],t[k]['raw']['all_in']))
    pair=r['comparisons'][nominee]['held'];gate=pair['waterfall']
    eligible=[];severe=[]
    for seed in r['seeds']:
        v=read(out/f'online_{seed}.json');rounds=v['prefix']['native_rounds'];h=100-len(v['native']['action'])
        if rounds[-1]==0 and h>1 and -(h-1)*math.log1p(-512/30000)>=math.log(2.):
            eligible.append(seed)
            if v['raw']['misses']>=10:severe.append(seed)
    info=dict(arm=nominee,advance=gate,contrast=pair,stall_eligible=eligible,stall_severe=severe,stall_gate=len(eligible)>=4 and len(severe)>=3)
    write(out/'decision.json',info);print(info,flush=True)


if __name__=='__main__':main()
