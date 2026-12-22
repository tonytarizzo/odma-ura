"""Small, separate local extensions of the 057 grids. Run with PYTHONPATH=jobs/057_design."""
from dataclasses import replace
import sys

import cluster57 as c
import report57 as report


EXTRA = {
    "n6400k320": dict(new=(-6.2,)),
    "g50": dict(joint=(2.25,), dec38=(2.4,)),
    "g10": dict(joint=(), dec38=(2.2, 2.6, 3.2)),
    "g25": dict(joint=(), dec38=(2.35,)),
}


def extend(name):
    code = c.release()
    src = c.g.OUT/code
    dest = src/"analysis"/"local"/name
    p = next(p for p, _ in c.schedule() if p.name == name and p.kind in ("gaussian", "array"))
    extra = EXTRA[name]
    arms = {a for a, grid in extra.items() if grid}
    edges = {a: min(p.grid[a]) if name.startswith("n") else max(p.grid[a]) for a in arms}
    frames = []
    for i in range(p.frames):
        original = c.read(src, p, i, code)
        # Check local payload outputs against the adjacent PBS point on the first draw.
        grid = {a: ((edges[a],) + xs if xs and not i else xs) for a, xs in extra.items()}
        rows = c.trial(dest, replace(p, grid=grid), i, code)
        if not i:
            replay = {r["arm"]: r["action"] for r in rows if r["db"] == edges.get(r["arm"])}
            expected = {r["arm"]: r["action"] for r in original if r["db"] == edges.get(r["arm"])}
            if replay != expected:
                raise ValueError((name, "local replay differs from PBS"))
        frames.append([r for r in original if r["arm"] in arms] + [r for r in rows if r["db"] in extra.get(r["arm"], ())])
    nodes, thresholds, _ = report.estimate(p, frames)
    report.write(dest/"nodes.csv", nodes)
    report.write(dest/"thresholds.csv", thresholds)
    for r in thresholds:
        print(name, r["arm"], r["test"], r["status"], r["db"])


if __name__ == "__main__":
    for key in sys.argv[1:] or EXTRA:
        extend(key)
