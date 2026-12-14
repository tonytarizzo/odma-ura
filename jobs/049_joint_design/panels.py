"""Frozen local confirmation plans. One receiver profile applies across all loads, independent of these strata."""
from argparse import ArgumentParser
import json

from trials import OUT, measure
from curve_stats import audit

WINNER = "code15_16-bridge"
DEC = "base.dec24"
OLD = "base.matched"
SIGNS = "base.matched_sign"
RESCUE = OLD+"+cascade"
ADAPTED = WINNER+".dec24"
JOINT = WINNER+".matched"
WIDE = JOINT+"+wide"
FINAL = JOINT+"+cascade"
NAMES = {DEC: "DEC-38 +24", OLD: "048", RESCUE: "Original + review", SIGNS: "048 signs",
         ADAPTED: "New + DEC-38", JOINT: "New + 048", WIDE: "New + wide", FINAL: "New + review"}


def plan(dec, old, adapted, new, ablate=True):
    arms = {DEC: dec, OLD: old, RESCUE: old, ADAPTED: adapted, JOINT: new, FINAL: new}
    if ablate:
        arms[WIDE] = new
    return arms


PRIMARY = plan((250, 260, 265, 270, 275, 285), (220, 230, 235, 240, 245, 250, 260),
               (230, 240, 250, 260, 270, 285, 300), (200, 210, 215, 220, 225, 230, 240, 250))
REPEAT = plan((252, 262, 267, 272, 282), (222, 232, 237, 242, 247, 257),
              (232, 242, 252, 262, 272, 292), (202, 212, 217, 222, 227, 237, 247))
LOWER = plan((210, 220, 230, 240, 250, 260), (190, 200, 210, 220, 230, 240),
             (190, 205, 220, 235, 250, 265), (170, 180, 190, 200, 210, 220, 230), ablate=False)
SIGN = {SIGNS: (220, 230, 235, 240, 245, 250, 260)}
SMALL = dict.fromkeys((DEC, OLD, ADAPTED, FINAL), (250,))
RANGE = dict.fromkeys((DEC, OLD, JOINT, FINAL), (250,))


def frames(start, n):
    return {start+i: 250 if i%9 != 4 else 249+2*((i//9)%2) for i in range(n)}


PANELS = {
    "primary": (PRIMARY, frames(4901001, 72)),
    "repeat": (REPEAT, frames(4903001, 36)),
    "lower": (LOWER, dict.fromkeys(range(4905001, 4905017), 225)),
    "sign": (SIGN, frames(4901001, 36)),
    "sparse": (SMALL, dict(enumerate([0, 1, 2, 4, 10]*24, 4906001))),
    "range": (RANGE, dict(enumerate([20, 80, 150, 200, 275, 320]*4, 4907001))),
}


def load(panel):
    arms, loads = PANELS[panel]
    with (OUT/f"{panel}.jsonl").open() as stream:
        return audit(map(json.loads, stream), arms, loads)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("names", nargs="+", choices=PANELS)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    for panel in a.names:
        arms, loads = PANELS[panel]
        measure(panel, arms, loads, a.workers)
        print(panel, "audited", len(load(panel)), "complete receiver actions", flush=True)
