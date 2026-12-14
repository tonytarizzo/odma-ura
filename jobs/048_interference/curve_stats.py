"""Re-score actions, interpolate persistent crossings and resample whole paired frames."""
from functools import lru_cache
import json

import numpy as np

from paired import MAIN, OUT, load_at, radio

COLUMNS = ("miss", "false", "membership", "idle", "severe", "bias", "mae", "exact", "weak", "mid", "strong",
           "seconds", "scl128", "scl512", "scl4096", "native_miss", "setup_seconds", "scl1", "length", "miss_count",
           "false_count", "weak_misses", "mid_misses", "strong_misses", "overlength", "pupe_cap_upper")


@lru_cache(maxsize=400)
def truth(seed, k):
    bits = np.random.default_rng([46101, seed]).integers(2, size=(k, 100), dtype=np.uint8)
    words = [radio.integer(row) for row in bits]
    return words, np.bincount(radio.GROUP[[w >> 86 for w in words]], minlength=3)


def verify(row):
    seed, k = row["seed"], row["k"]
    labels, sent = truth(seed, k)
    action = dict(row["action"])
    if len(action) != len(row["action"]) or radio.score(labels, action) != row["final"]:
        raise ValueError(f"Wrong score or repeated key at {seed}")
    if not (0 <= row["estimate"] <= radio.MAX_K and 0 < row["seconds"] < np.inf and 0 < row["setup"] < np.inf):
        raise ValueError("Invalid load estimate or timing")
    if row["arm"] in ("known", "oz") and row["estimate"] != k:
        raise ValueError("Malformed oracle reference")
    s = row["final"]
    calls = {int(width): count for width, count in row["calls"].items()}
    if any(type(count) is not int or count < 0 for count in calls.values()):
        raise ValueError("Invalid decoder call count")
    error = row["estimate"]-k
    return np.array([s["miss"]/max(1, k), s["false"]/max(1, s["length"]), s["membership"]/max(1, k),
                     k == 0 and s["length"] > 0, k > 0 and 2*s["miss"] >= k, error, abs(error), error == 0,
                     *(s["by_class"]/np.maximum(sent, 1)), row["seconds"]+row["setup"],
                     *(calls.get(width, 0) for width in (128, 512, 4096)), row.get("native", s)["miss"]/max(1, k),
                     row["setup"], calls.get(1, 0), s["length"], s["miss"], s["false"], *s["by_class"], s["length"] > k,
                     min(1., max(s["miss"], s["false"])/max(k, 1))])


def audit(rows, arms, loads):
    table = {}
    for r in rows:
        seed, name, db = key = r["seed"], r["arm"], r["db"]
        if key in table or r["k"] != loads[seed] or db not in arms[name]:
            raise ValueError(f"Unexpected trial {key}")
        table[key] = verify(r)
    if len(table) != len(loads)*sum(map(len, arms.values())):
        raise ValueError(f"Incomplete panel with {len(table)} rows")
    return table


def local(panel, arms=MAIN, start=4801001, loads=None, step=1):
    if loads is None:
        loads = [load_at(i) for i in range(120)]
    files = sorted(OUT.glob(f"{panel}-*.jsonl"))

    def records():
        for path in files:
            with path.open() as f:
                yield from map(json.loads, f)

    return audit(records(), arms, {start+j*step: k for j, k in enumerate(loads) if k is not None})


def crossing(db, values, targets=(.05, .02)):
    """Rows of (left grid endpoint, interpolated point, right grid endpoint). Retain open sides."""
    x = np.array(db, float)/100.
    if len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("Need increasing energies")
    y = np.asarray(values)-np.asarray(targets)
    if y.ndim != 3 or y.shape[1:] != (len(x), len(targets)) or not np.isfinite(y).all():
        raise ValueError("Expected finite sample x energy x metric values")
    # Exact count averages at a threshold can move by a few ulps in the bootstrap matrix product.
    y[np.abs(y) < 1e-14] = 0
    last = np.where((y > 0).any(2), np.arange(len(x)), -1).max(1)
    lo, hi = np.r_[x, -np.inf][last], np.r_[x, np.inf][last+1]
    point = np.where(last == -1, -np.inf, np.inf)
    i = np.flatnonzero((last >= 0) & (last < len(x)-1))
    a, b = y[i, last[i]], y[i, last[i]+1]
    fraction = np.divide(a, a-b, out=np.zeros_like(a), where=a > 0).max(1)
    point[i] = lo[i] + fraction*(hi[i]-lo[i])
    return np.stack((lo, point, hi), axis=1)


def means(seeds, table, name, db):
    return np.array([[table[s, name, x] for x in db] for s in seeds])


def resample(seeds, table, arms, membership=False, draws=10000):
    """Index 0 is the empirical mean. All subsequent rows share paired multinomial weights."""
    n = len(seeds)
    if not n or len(set(seeds)) != n:
        raise ValueError("Expected distinct independent frame seeds")
    w = np.random.default_rng(48001).multinomial(n, np.full(n, 1/n), size=draws)
    weights = np.insert(w, 0, 1, axis=0)/n
    results = {}
    ix, targets = ([2], (.05,)) if membership else ([0, 1], (.05, .02))
    if membership == "capped":
        ix = [COLUMNS.index("pupe_cap_upper")]
    for name, grid in arms.items():
        y = means(seeds, table, name, grid)[:, :, ix]
        estimates = (weights @ y.reshape(n, -1)).reshape(-1, len(grid), len(ix))
        results[name] = crossing(grid, estimates, targets)
    return results


def interval(left, right):
    return [np.quantile(left, .025, method="lower"), np.quantile(right, .975, method="higher")]


def compare(base, candidate):
    """Gain in dB. Opposite open sides only widen the reported limits."""
    lo, hi = base[:, 0]-candidate[:, 2], base[:, 2]-candidate[:, 0]
    lower = endpoint(base, 0)-endpoint(candidate, 2)
    upper = endpoint(base, 2)-endpoint(candidate, 0)
    return dict(point=lower[0] if lower[0] == upper[0] else np.nan, bracket=[lo[0], hi[0]], linear=interval(lower[1:], upper[1:]),
                grid=interval(lo[1:], hi[1:]), censored=np.count_nonzero(lower[1:] != upper[1:]))


def endpoint(draws, side):
    return np.where(np.isfinite(draws[:, 1]), draws[:, 1], draws[:, side])


def best(draws, controls=None):
    if controls is None:
        controls = ("dec6", "dec12", "dec24") if "dec24" in draws else ("dec6", "dec12")
    return np.minimum.reduce([draws[c] for c in controls])


def summary(table, seeds, arms, candidate="guard"):
    for name, grid in arms.items():
        rows = means(seeds, table, name, grid)
        print(name, "dB | miss false membership severe weak (%) | bias MAE exact | mean & p95 s")
        for db, block in zip(grid, rows.transpose(1, 0, 2)):
            a = block.mean(0)
            print(db/100, *np.round([*(100*a[[0, 1, 2, 4, 8]]), *a[[5, 6, 7, 11]], np.quantile(block[:, 11], .95)], 4))
    for membership in (False, True):
        results = resample(seeds, table, arms, membership)
        print("membership only" if membership else "joint", len(seeds), "frames")
        for name, draws in results.items():
            print(name, draws[0], "linear", interval(endpoint(draws[1:], 0), endpoint(draws[1:], 2)),
                  "grid", interval(draws[1:, 0], draws[1:, 2]))
        for name, draws in {**results, "best": best(results)}.items():
            if name != candidate:
                print(name, "minus", candidate, {k: np.round(v, 5).tolist() for k, v in compare(draws, results[candidate]).items()})


if __name__ == "__main__":
    table = local("primary")
    for k in (250, 225):
        seeds = [4801001+i for i in range(120) if load_at(i) == k]
        summary(table, seeds, MAIN)
        if k == 250:
            for part in (seeds[:48], seeds[48:]):
                r = resample(part, table, MAIN)
                print(part[0], "split", compare(best(r), r["guard"]))
