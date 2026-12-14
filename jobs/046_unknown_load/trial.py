"""Independent public geometry, source, and noise streams. Local, paired CPU trials."""
import argparse
import json
import signal
from time import perf_counter, time

import numpy as np

import radio
import design

OUT = radio.ROOT / "results/dec46_unknown_load"
SLOTS = dict(energy=0, margin=0, known=0, one=1, three=3, classes=3, oracle=3)
DESIGNS = ("uniform", "powers", "placement", "regions")
SLOTS.update(dict.fromkeys(DESIGNS, 3))


def trial(seed, k, db, arm, dictionary=None, fitted=False):
    start = perf_counter()
    slots = SLOTS[arm]
    bank = dictionary if dictionary is not None else seed
    model = design.geometry(bank, arm) if arm in DESIGNS else radio.geometry(bank, slots)
    setup = perf_counter()-start
    obs, labels = radio.transmit(model, slots, seed, k, db)
    truth = np.bincount([int(radio.GROUP[w >> 86]) for w in labels], minlength=3)
    start = perf_counter()
    if arm in ('known', 'oracle'):
        if fitted:
            raise ValueError("Oracle diagnostics use the original readout")
        action, meta = radio.decode(obs, k, truth if arm == 'oracle' else None)
        meta.update(estimate=k, raw=k, idle=False)
    else:
        action, meta = radio.run(obs, use_classes=arm == 'classes' or arm in DESIGNS, slack=6 if arm == 'margin' else 0,
                                 fitted=fitted)
    seconds = perf_counter()-start
    stages = {stage: radio.score(labels, meta.pop(stage)) for stage in ('native', 'fitted') if stage in meta}
    return dict(seed=seed, dictionary=bank, k=k, db=db, arm=arm, setup=setup, seconds=seconds, sent=truth.tolist(), **meta, **stages,
                use_fit=fitted,
                final=radio.score(labels, action), action=sorted(action.items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--arms", nargs="+", choices=SLOTS, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--loads", type=int, nargs="+", required=True)
    p.add_argument("--db", type=float, nargs="+", required=True)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--dictionary", type=int, help="Reuse a public dictionary independent of message and noise seeds")
    p.add_argument("--fitted", action="store_true", help="Return fitted counts before support completion")
    p.add_argument("--until", type=int, help="UTC Unix cutoff for this local worker")
    args = p.parse_args()
    if args.until:
        if args.until <= time():
            raise ValueError("Deadline passed")
        signal.alarm(max(1, int(args.until-time())))
    if args.fast:
        import fast_scl
        fast_scl.install()
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / (args.name+".jsonl")).open("x") as f:
        for i, k in enumerate(args.loads):
            seed = args.start+i
            for db in args.db:
                for arm in np.roll(args.arms, seed % len(args.arms)).tolist():
                    row = trial(seed, k, db, arm, args.dictionary, args.fitted)
                    row["fast"] = args.fast
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    print(seed, k, db, arm, row["estimate"], row["final"]["miss"], row["final"]["false"],
                          round(row["seconds"]+row["setup"], 2), flush=True)


if __name__ == "__main__":
    main()
