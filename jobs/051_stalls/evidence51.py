"""Audit saved policy paths and re-score paired frames, including the rejected and retried work."""
from argparse import ArgumentParser
from collections import Counter
import json

import numpy as np

from panel import OUT, CONTROLS, FIXED, campaign, radio, read, schedule, verify
from curve_stats import audit, best, compare, means, resample, truth

MAIN = "unaware.rescue"
BUDGET = "unaware.budget"
SYSTEMS = [MAIN, BUDGET]
ORDERED = "unaware.ordered"
CROSS = ["base.rescue", "unaware.dec24"]
FILES = {
    "curve": {"control": CONTROLS, "systems": SYSTEMS},
    "crowded": {"systems": [campaign.OLD, FIXED, BUDGET, MAIN], "old": ["base.rescue"], "budget14": ["base.budget"]},
    "rank": {"confirm": ["paired.one", "adjacent.one", "unaware.one"]},
    "fresh": {"checks": [campaign.NEW, "new.patch", FIXED, "unaware.patch"]},
    "range": {"control": CONTROLS, "systems": SYSTEMS, "order": [ORDERED], "cross": CROSS, "budget14": ["base.budget"]},
    "repeat": {"systems": [FIXED, MAIN]},
    "sparse": {"all": [*CONTROLS, *SYSTEMS], "old": ["base.rescue"], "budget14": ["base.budget"]},
    "dev": {"convolution": ["unaware.one", "unaware.all"], "reliability": ["unaware.learn", "unaware.force"],
            "layout": ["adjacent.one", "opposite.one"], "rank": ["paired.one", "individual.one"],
            "detector": ["unaware.fast", "unaware.single"],
            "pools": ["isolated.condition", "mixed.condition"], "select": ["unaware.condition", "unaware.stronger"]},
}


def rows(panel, labels):
    components = FILES[panel]
    selected = labels or list(components)
    for file in selected:
        arms = components[file]
        yield from read(OUT/f"{panel}-{file}.jsonl", schedule(panel, arms))


def ablate(row):
    """Recover the actually computed first action before and after correction."""
    if "review" not in row:
        return [row, row]
    rev = row["review"]
    before = Counter(rev["before_calls"])
    charged = before + Counter({"128": rev["calls"]})
    if rev["retry"]:
        charged += Counter(rev["other_calls"])
        assert rev["changed"] == (rev["other_excess"] < rev["excess"])
    assert charged == Counter(row["calls"]) and rev["calls"] == rev["flags"]
    labels, _ = truth(row["seed"], row["k"])
    state = Counter(dict(rev.get("replaced", row["action"])))
    checked = radio.score(labels, state)
    for a, b in reversed(rev["swaps"]):
        assert state[b] >= 1
        state[b] -= 1
        state[a] += 1
    first = radio.score(labels, +state)
    assert first["length"] == checked["length"]
    return [dict(row, final=s, seconds=rev[key]) for s, key in [(first, "base"), (checked, "first")]]


def paired(baseline, new):
    delta = np.asarray(baseline)-np.asarray(new)
    idx = np.random.default_rng(51532).integers(len(delta), size=(10000, len(delta)))
    return 100*np.r_[delta.mean(), np.quantile(delta[idx].mean(1), [.025, .975])]


def prefix():
    names = ["base.budget", "original.budget", BUDGET]
    data = read(OUT/"prefix-matched.jsonl", schedule("prefix", [names[1]]))
    for part, labels in (("range", ["budget14", "systems"]), ("crowded", ["budget14", "systems"])):
        data.extend(r for r in rows(part, labels) if r["seed"] == r["bank_seed"] and r["k"] in (300, 320) and r["arm"] in names)
    for k, seeds, grid in campaign.by_load(schedule("prefix", names)):
        table = audit((r for r in data if r["k"] == k), grid, seeds)
        rates = [means(list(seeds), table, a, grid[a])[:, 0, :] for a in names]
        print(k, "miss %, false %, severe count, median miss %, p95 miss %")
        for name, x in zip(names, rates):
            print(name, np.round([*(100*x[:, :2].mean(0)), x[:, 4].sum(), *np.quantile(100*x[:, 0], [.5,.95])], 4))
        for i, j in [(0, 1), (1, 2), (0, 2)]:
            print(names[i], "minus", names[j], "miss pp, paired 95%", paired(rates[i][:, 0], rates[j][:, 0]).round(3))


def fixed_point(group, lead):
    names = list(dict.fromkeys(r["arm"] for r in group))
    k, db = group[0]["k"], group[0]["db"]
    print("K, dB, N", k, db/100, len(group)//len(names))
    print("miss%, false%, severe n, idle n, mean & p95 s, median & p95 miss%, p95 false%, estimate and reported MAE, calls")
    by_arm = {n: sorted((r for r in group if r["arm"] == n), key=lambda r: r["seed"]) for n in names}
    samples = {n: np.stack(list(map(verify, g))) for n, g in by_arm.items()}
    for name, g in by_arm.items():
        x = samples[name]
        a = x.mean(0)
        mae = np.mean([abs(r.get("rescue", {}).get("reported", r["estimate"])-k) for r in g])
        v = np.r_[a[:2]*100, x[:, [4, 3]].sum(0), a[11], np.quantile(x[:, 11], .95),
                  np.quantile(x[:, 0], [.5, .95])*100, np.quantile(x[:, 1], .95)*100, a[6], mae, a[[17, 12, 13, 14]]]
        print(name, " ".join("%.4g" % t for t in v))
        if name != lead and lead in names:
            assert [r["seed"] for r in g] == [r["seed"] for r in by_arm[lead]]
            print(" savings in points vs", lead, paired(x[:, 0], samples[lead][:, 0]).round(3))
        if any("review" in r for r in g):
            stages = list(zip(*map(ablate, g)))+[g]
            print(" stage miss/false copies", [[sum(r["final"][metric] for r in rows) for metric in ("miss", "false")]
                                                  for rows in stages])
            print(" flags, swaps, retries, changes", np.sum([[r["review"]["flags"], len(r["review"]["swaps"]),
                  r["review"]["retry"], r["review"]["changed"]] for r in g if "review" in r], 0))
    if ORDERED in names:
        print("ordered lists, affected, potential, changed, reversed", np.sum([r["review"]["order_counts"]
              for r in by_arm[ORDERED]], 0))
        print("different actions", sum(a["action"] != b["action"] for a,b in zip(by_arm[BUDGET], by_arm[ORDERED])))


def curve(data):
    g = [r for r in data if r["k"] == 250]
    names = list(dict.fromkeys(r["arm"] for r in g))
    plan = {s: f for s, f in schedule("curve", names).items() if f[0] == 250}
    seeds = list(plan)
    grid = plan[seeds[0]][1]
    table, counts = campaign.measured(g, plan)
    campaign.report(table, counts, 250, seeds, grid, MAIN)
    draws = resample(seeds, table, grid)
    for n in names:
        print(n, "point and grid against 051", compare(draws[n], draws[MAIN]))
    for controls in (CONTROLS, [*CONTROLS, BUDGET]):
        print("best of", controls, compare(best(draws, controls), draws[MAIN]))
    for name, vals in resample(seeds, table, grid, membership="capped").items():
        print(name, "conservative list-capped crossing", vals[0])
    for name in SYSTEMS:
        sub = [r for r in g if r["arm"] == name]
        for stage in range(3):
            stages = [ablate(r)[stage] if stage < 2 else r for r in sub]
            risks = [[[r["final"]["miss"]/250, r["final"]["false"]/max(1, r["final"]["length"])] for r in stages
                      if r["db"] == db] for db in grid[name]]
            print(name, "stage", stage, campaign.crossing(grid[name], np.mean(risks, axis=1)[None]),
                  sum(r["final"]["miss"] for r in stages), sum(r["final"]["false"] for r in stages))
    print("Ablation at each 051 grid point")
    for name in SYSTEMS:
        for db in grid[name]:
            fixed_point([r for r in g if r["db"] == db and r["arm"] == name], name)


def crowded(data):
    names = set(r["arm"] for r in data)
    initial = [r for r in rows("range", []) if r["arm"] in names]
    repeated = list(rows("repeat", []))
    for k in (300, 320):
        current = [r for r in data if r["k"] == k and r["seed"] == r["bank_seed"]]
        print("Fresh replication")
        fixed_point(current, MAIN)
        print("All independent banks")
        fixed_point([r for r in initial if r["k"] == k]+current, MAIN)
        for bank in (5103999,5110991,5110992):
            print("One bank", bank)
            fixed_point([r for r in repeated+data if r["bank_seed"] == bank and r["k"] == k], MAIN)
        combined = [r for r in initial+current if r["k"] == k]
        print("Original transmitter savings")
        def rates(arm):
            group = sorted([r for r in combined if r["arm"] == arm], key=lambda r: r["seed"])
            assert len(group) == 32
            return np.array([verify(r)[:2] for r in group])
        for arm in ("base.rescue", "base.budget"):
            for n in (campaign.OLD, "base.budget", MAIN):
                if arm != n:
                    diff = rates(n)-rates(arm)
                    print(arm, "vs", n, "miss, false", [paired(x, 0.).round(3) for x in diff.T])


def original_curve():
    name = "base.rescue"
    group = list(rows("curve", []))
    for method, label in [(name, "old"), ("base.budget", "budget14")]:
        group.extend(read(OUT/f"curve-{label}.jsonl", schedule("curve", [method])))
    names = list(dict.fromkeys(r["arm"] for r in group))
    g = [r for r in group if r["k"] == 250]
    ss = sorted({r["seed"] for r in g})
    grid = schedule("curve", names)[ss[0]][1]
    table = audit(g, grid, dict.fromkeys(ss, 250))
    draws = resample(ss, table, grid)
    for n, a in draws.items():
        print(n, a[0], "saving of 051 on original waveform", compare(a, draws[name]))
    for method in (name, "base.budget"):
        a = means(ss, table, method, grid[method])
        print(method, "at each grid point, miss and false %, seconds mean & p95, p95 miss and false %")
        for db, data in zip(grid[method], a.transpose(1,0,2)):
            print(db, 100*data.mean(0)[:2], data.mean(0)[11], np.quantile(data[:,11], .95),
                  100*np.quantile(data[:, :2], .95, axis=0))


def timing():
    names = ["unaware.one", "unaware.compiled", "unaware.fast"]
    records = read(OUT/"dev-timing.jsonl", schedule("dev", names))
    controls = {r["seed"]: r for r in records if r["arm"] == names[0]}
    for name in names:
        g = [r for r in records if r["arm"] == name]
        print(name, "actions and call counts unchanged",
              sum(all(r[t] == controls[r["seed"]][t] for t in ("action", "calls")) for r in g), "/", len(g))
        sec = np.array([r["seconds"]+r["setup"] for r in g])
        dif = [controls[r["seed"]]["seconds"]-r["seconds"] for r in g]
        print("mean, p95, mean and median paired saving", sec.mean(), np.quantile(sec, .95), np.mean(dif), np.median(dif))


def standalone():
    """Check that the shared-parent experiment reproduces the blind standalone interface on real corrections."""
    from receiver import run, scl
    from layout import geometry
    scl.install()
    data = list(rows("fresh", []))
    for profile in ("new", "unaware"):
        r = next(v for v in data if v["arm"] == profile+".patch" and v["correction"]["swaps"])
        model = geometry(r["bank_seed"], profile)
        obs, _ = radio.transmit(model, 0, r["seed"], r["k"], r["db"]/100)
        result, meta = run(obs, method="patch")
        assert result == Counter(dict(r["action"]))
        assert {str(i): n for i,n in meta["calls"].items()} == r["calls"]
        assert json.loads(json.dumps(meta["correction"])) == r["correction"]
        print("Reproduced", profile, r["seed"], r["db"], len(r["correction"]["swaps"]), "swaps")


def fresh(data):
    for name in ["new", "unaware"]:
        original, checked = [sorted([r for r in data if r["arm"] == name+"."+method], key=lambda r:(r["seed"],r["db"]))
                             for method in ("matched+cascade", "patch")]
        for a,b in zip(original, checked, strict=True):
            assert (a["seed"], a["db"]) == (b["seed"], b["db"])
            test = Counter(dict(a["action"]))
            for u,v in b["correction"]["swaps"]:
                assert test[u] >= 1
                test[u] -= 1
                test[v] += 1
            assert +test == Counter(dict(b["action"]))
            assert a["calls"]["128"] + b["correction"]["calls"] == b["calls"]["128"]
        delta = np.array([a["final"]["false"]-b["final"]["false"] for a,b in zip(original, checked)])
        for g in (original, checked):
            print(name, "copies missed and false", sum(r["final"]["miss"] for r in g), sum(r["final"]["false"] for r in g))
        print("swaps, net, worse", sum(len(r["correction"]["swaps"]) for r in checked), delta.sum(), (delta < 0).sum())
        print("paired changes per frame (percentage points, 95%)", paired(delta.reshape(-1,2).mean(1)/250, 0.))
        print("extra seconds", np.mean([b["seconds"]-a["seconds"] for a,b in zip(original, checked)]))
    for db in (210, 215):
        fixed_point([r for r in data if r["db"] == db], "new.patch")


if __name__ == "__main__":
    parser = ArgumentParser()
    checks = {"timing": timing, "original": original_curve, "standalone": standalone, "prefix": prefix}
    parser.add_argument("panel", choices=[*FILES, *checks])
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    if args.panel in checks:
        checks[args.panel]()
        raise SystemExit
    data = list(rows(args.panel, args.files))
    if args.panel in ("fresh","crowded"):
        (fresh if args.panel == "fresh" else crowded)(data)
        raise SystemExit
    if args.panel == "curve":
        curve(data)
    for k in sorted({r["k"] for r in data}):
        if k == 250 and args.panel == "curve":
            continue
        fixed_point([r for r in data if r["k"] == k], "paired.one" if args.panel == "rank" else MAIN)
