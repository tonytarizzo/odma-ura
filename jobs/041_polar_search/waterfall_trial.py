"""Run the frozen Study 041 receiver and two controls at the secondary energy."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import chip_complete
from chip_trial import geometry, make_frame
from framework.polar_tractable import PolarScenario,integer


PANELS = {'dev': range(975001,975013), 'a': range(975101,975149), 'b': range(975201,975249)}


def channel(model, seed, frame, ebn0=.4):
    rng = np.random.default_rng([671129,seed,frame])
    k, variance = 100, 1 / (200 * 10**(ebn0 / 10))
    messages = [integer(b) for b in rng.integers(2,size=(k,100),dtype=np.uint8)]
    y = rng.normal(0.,np.sqrt(variance),model.n)
    for word in messages:
        p, values = model.symbols(word)
        y[model.positions[p]] += values
    return PolarScenario(model,y,k,variance),messages


def verify_generator():
    model,_ = geometry(975001)
    s, messages = make_frame(model,975001,0)
    generated,labels = channel(model,975001,0,.5)
    assert np.array_equal(generated.y,s.y) and generated.noise_var==s.noise_var and messages==labels


def hashes():
    files = (Path(__file__),Path(__file__).with_name('waterfall_design.md'))
    return chip_complete.sources() | {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('panel',choices=PANELS)
    ap.add_argument('out',type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true')
    group.add_argument('--run',action='store_true')
    group.add_argument('--reduce',action='store_true')
    args = ap.parse_args()
    out = args.out
    seeds = list(PANELS[args.panel])
    if args.prepare:
        verify_generator()
        out.mkdir(exist_ok=False)
        (out/'freeze.json').write_text(json.dumps(dict(seeds=seeds,ebn0_db=.4,sources=hashes()),indent=2))
        return
    receipt = json.loads((out/'freeze.json').read_bytes())
    assert receipt['seeds']==seeds and receipt['sources']==hashes()
    if args.reduce:
        rows = [json.loads((out/f'frame_{seed}.json').read_bytes()) for seed in seeds]
        assert [r['seed'] for r in rows]==seeds and len({r['y'] for r in rows})==len(rows)
        result = chip_complete.summarize(rows)
        if args.panel=='dev':
            result['gate'] = (all(p['wins']>=3 and p['leave_best']>0 and p['false_increase']<=0 for p in result['pairs'].values())
                              and result['totals']['held']['wall_with_geometry']<=2*result['totals']['ordinary']['wall_with_geometry'])
        (out/'summary.json').write_text(json.dumps(result,indent=2))
        print(result,flush=True)
    else:
        with patch.object(chip_complete,'make_frame',channel):
            for seed in seeds:
                path = out/f'frame_{seed}.json'
                if path.exists():
                    raise FileExistsError(path)
                row = chip_complete.frame(seed)
                path.write_text(json.dumps(row,separators=(',',':')))
                print(seed,'complete',flush=True)


if __name__ == '__main__':
    main()
