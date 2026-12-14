"""Evaluate each independently frozen arm set as its atomic cold prefix becomes available."""
import argparse
import time

from frames import OUT, PANELS, frame, read, write
from trial import evaluate, sources


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('panels',nargs='+',choices=('A','B'));a=p.parse_args()
    for panel in a.panels:
        f=read(OUT/panel/'decision_freeze.json')
        assert f['sources']==sources() and f['seeds']==PANELS[panel]
    for seeds in zip(*(PANELS[panel] for panel in a.panels),strict=True):
        for panel,seed in zip(a.panels,seeds,strict=True):
            out=OUT/panel;path=out/f'prefix_{seed}.json'
            while not path.exists():time.sleep(2)
            r=read(path);s,labels,_=frame(seed,r['ebn0'])
            assert labels==r['labels'] and r['seed']==seed
            write(out/f'frame_{seed}.json',evaluate(s,r))
            print(panel,seed,flush=True)
