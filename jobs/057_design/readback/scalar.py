"""Post-hoc scalar diagnostic. Only the number of ranked masks before the first refit changes."""
from dataclasses import replace
import json
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cluster57 as c
import receiver57 as rx
import report57 as report

s = rx.s


def shorten(frame):
    screen = s.f.screen
    first = True

    def ranked(*args, **kwargs):
        nonlocal first
        ranked_masks = screen(*args, **kwargs)
        if first:
            first = False
            return tuple(x[:64] for x in ranked_masks)
        return ranked_masks

    with patch.object(s.f, "screen", ranked):
        return rx.run(frame, arm="pair")


def decision(panel, i, frame, db, arm):
    labels, meta = shorten(frame) if arm == "early" else rx.run(frame, arm="pair")
    out = list(labels)
    if meta["spent"] > frame.design.allowance + 1.e-8:
        raise ValueError("Verification allowance exceeded")
    return dict(arm=arm, db=db, action=out, exhausted=meta["exhausted"], rounds=meta["rounds"], **c.score(panel, i, out))


def diagnose(panel, levels, fresh=False):
    code = c.release()
    src = c.g.OUT/code
    dest = src/"analysis"/"local"/panel.name
    dest.mkdir(parents=True, exist_ok=True)
    plan = rx.plan(panel.key, "pair")
    frames = []
    for i in range(panel.frames):
        seed, public = panel.seeds(i)
        if i % panel.repeats == 0:
            book = s.geometry(plan, public)
        gains = (s.f.channels(seed, panel.k, 1, "rayleigh")**2).sum(1)
        saved = {} if fresh else {r["db"]: r for r in c.read(src, panel, i, code) if r["arm"] == "pair"}
        rows = []
        for db in levels:
            frame, words, _ = s.transmit(plan, book, seed, panel.k, db)
            ref = decision(panel, i, frame, db, "pair") if fresh else saved[db]
            if not fresh and i == 0 and decision(panel, i, frame, db, "pair")["action"] != ref["action"]:
                raise ValueError("Original scalar replay differs from PBS")
            ref["missed_gains"] = [float(g) for w, g in zip(words, gains) if w not in ref["action"]]
            rows.extend((ref, decision(panel, i, frame, db, "early")))
        (dest/f"{i}.json").write_text(json.dumps(rows, default=lambda x: x.item(), allow_nan=False))
        frames.append(rows)
    nodes, _, _ = report.estimate(panel, frames)
    report.write(dest/"nodes.csv", nodes)
    for r in nodes:
        print(panel.name, r["arm"], r["db"], *[round(r[k], 5) for k in ("miss", "false", "combined", "exhausted")])


if __name__ == "__main__":
    panels = {p.k: p for p in c.g.scalar()}
    with TemporaryDirectory() as tmp:
        c.t.job.pbs.build(tmp)
        diagnose(panels[10], (10.5, 18., 23.))
        diagnose(replace(panels[10], name="s10fresh", first=87000000, public=87001000, frames=48), (18.,), fresh=True)
        diagnose(panels[300], (17.,))
