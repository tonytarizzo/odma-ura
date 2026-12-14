"""Power experiments with the local paper reconstruction (true K), and separate blind receiver checks."""
from argparse import ArgumentParser
import json
from time import perf_counter

import numpy as np

from power import OUT, paired, powers, radio, verify, waveforms
from curve_stats import audit, compare, interval, means, resample
from panels import PANELS

SEEDS = {250: [s for s, k in PANELS["primary"][1].items() if k == 250], 300: list(range(5021001, 5021017))}
GRID = {250: [270, 300, 315, 325, 335, 350, 370], 300: [370, 420, 470, 520]}
ARMS = {250: ["oz", "fixed"], 300: ["oz", "fixed", "paper300"]}


def bank(base, name):
    if name == "oz":
        return base
    model, setup = base
    t = perf_counter()
    # Table I assigns roughly equal shares by pattern index. Normalize once over the finite bank.
    if name == "paper300":
        energy = np.array([.50, .92, 1.58])[radio.GROUP]
        energy /= energy.mean()
    elif name == "fixed":
        e = powers("unaware")
        np.testing.assert_array_equal(e[::2], e[1::2])
        energy = e[::2]
    else:
        raise ValueError(name)
    np.testing.assert_allclose(energy.mean(), 1., rtol=1e-13)
    return waveforms.make(model.code, model.positions, energy), setup+(perf_counter()-t)


def prior():
    with (waveforms.OUT/"references.jsonl").open() as stream:
        return [r for r in map(json.loads, stream) if r["arm"] == "oz" and r["db"] in GRID[250]]


def measure(k, path):
    paired.fast_scl.install()
    if k == 250:
        controls = prior()
        audit(controls, {"oz": GRID[k]}, dict.fromkeys(SEEDS[k], k))
        seed = SEEDS[k][0]
        check = paired.evaluate(paired.make_bank(seed), seed, k, 315, "oz")
        old = next(r for r in controls if r["seed"] == seed and r["db"] == 315)
        for key in ("action", "calls", "final"):
            if json.loads(json.dumps(check[key])) != old[key]:
                raise ValueError(f"Reference replay failed for {key}")
        print("Reproduced the original action and call counts", seed, 315, flush=True)
    names = ARMS[k][1:] if k == 250 else ARMS[k]
    with path.open("x") as stream:
        for seed in SEEDS[k]:
            base = paired.make_bank(seed)
            np.testing.assert_allclose(base[0].amplitudes[:, 0]**2*radio.M, powers("original")[::2], rtol=1e-13)
            banks = {name: bank(base, name) for name in names}
            for name, db in paired.schedule(dict.fromkeys(names, GRID[k]), seed):
                row = paired.evaluate(banks[name], seed, k, db, "oz")
                verify(row)
                print(json.dumps(dict(row, arm=name), allow_nan=False), file=stream, flush=True)


def analyze(k, path):
    seeds, grid = SEEDS[k], GRID[k]
    arms = dict.fromkeys(ARMS[k], grid)
    with path.open() as stream:
        rows = list(map(json.loads, stream))
    if k == 250:
        rows.extend(prior())
    if any(r["estimate"] != k for r in rows):
        raise ValueError("Expected known-count references")
    data = audit(rows, arms, dict.fromkeys(seeds, k))
    draws = resample(seeds, data, arms, membership=True)
    print("Known count", k, len(seeds), "paired frames", grid)
    w = np.random.default_rng(50111).multinomial(len(seeds), np.full(len(seeds), 1/len(seeds)), 10000)/len(seeds)
    for name in arms:
        x = means(seeds, data, name, grid)
        print(name, "membership, false, severe %, seconds incl setup")
        print(np.round(x.mean(0)[:, [2, 1, 4, 11]]*[100, 100, 100, 1], 4))
        a = draws[name]
        print("dB", a[0], "95% grid", interval(a[1:, 0], a[1:, 2]))
        if name != "fixed":
            diff = 100*(x[:, :, 2]-means(seeds, data, "fixed", grid)[:, :, 2])
            print("miss saved by fixed pp with 95% intervals", np.round(np.vstack([diff.mean(0), np.quantile(w@diff, [.025, .975], axis=0)]), 3))
            print("dB saved by fixed", compare(a, draws["fixed"]))


def peak_check(run):
    """Match absolute ceilings at K300. Normalize received samples to recover the same receiver inputs."""
    k = 300
    raw = np.array([.50, .92, 1.58])[radio.GROUP]
    factor = radio.LEVELS.max()/(raw.max()/raw.mean())
    cost = -10*np.log10(factor)
    path = OUT/"paper-peak.jsonl"
    if run:
        paired.fast_scl.install()
        with path.open("x") as stream:
            for seed in SEEDS[k]:
                b = bank(paired.make_bank(seed), "paper300")
                for db in GRID[k]:
                    actual = db-100.*cost
                    row = paired.evaluate(b, seed, k, actual, "oz")
                    verify(row)
                    row.update(arm="paper300_peak", db=db, actual_db=actual)
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    with path.open() as stream:
        rows = list(map(json.loads, stream))
    if any(r["actual_db"] != r["db"]-100.*cost or r["estimate"] != k for r in rows):
        raise ValueError("Mismatched absolute scaling")
    with (OUT/"paper-300.jsonl").open() as stream:
        rows.extend(map(json.loads, stream))
    names = [*ARMS[k], "paper300_peak"]
    table = audit(rows, dict.fromkeys(names, GRID[k]), dict.fromkeys(SEEDS[k], k))
    draws = resample(SEEDS[k], table, dict.fromkeys(names, GRID[k]), membership=True)
    w = np.random.default_rng(50250).multinomial(16, np.full(16, 1/16), 10000)/16
    print("Mean scale, dB peak premium, nominal nodes", factor, cost, GRID[k])
    paid = means(SEEDS[k], table, names[-1], GRID[k])
    for name in names:
        obs = means(SEEDS[k], table, name, GRID[k])
        delta = 100.*(obs[:, :, 2]-paid[:, :, 2])
        print(name, "miss and false %", np.round(100*obs[:, :, [2, 1]].mean(0).T, 3))
        print("paired miss saving in pp by backed off 300 table, 95%", np.round(np.quantile(w@delta, [.025, .975], axis=0), 3))
        print("nominal crossing", draws[name][0], "nominal savings", compare(draws[name], draws[names[-1]]))


def blind_peak(run):
    """One public backoff over all loads. Equal absolute ceilings, different peak relative to the actual mean."""
    import campaign
    from power import coded, trials
    schedule = campaign.plan("information", ["unaware", "free", "push"])
    energy = np.repeat(np.array([.50, .92, 1.58])[radio.GROUP], 2)
    energy /= energy.mean()
    factor = radio.LEVELS.max()/energy.max()
    if not 0. < factor <= 1.:
        raise ValueError("Invalid attenuation")
    cost = -10*np.log10(factor)
    path = OUT/"paper-blind.jsonl"
    if run:
        paired.fast_scl.install()
        with path.open("x") as stream:
            for seed, (k, grid, bank_seed) in schedule.items():
                db = grid[campaign.NEW][0]
                start = perf_counter()
                model = coded(bank_seed, 15, 16, energy)
                setup = perf_counter()-start
                np.testing.assert_allclose(model.pattern_energy.mean(), 1., rtol=0., atol=5.e-14)
                np.testing.assert_allclose(factor*model.pattern_energy.max(), radio.LEVELS.max(), rtol=1.e-13)
                if np.max(model.amplitudes**2)*factor > radio.LEVELS.max()/256.+1.e-14:
                    raise ArithmeticError("Physical chip budget exceeded")
                actual = db-100.*cost
                if seed == min(schedule):
                    obs, truth = radio.transmit(model, 0, seed, k, actual/100.)
                    # Check receiver normalization against direct attenuation in the physical channel.
                    reference = coded(bank_seed, 15, 16, powers("original"))
                    np.testing.assert_array_equal(model.positions, reference.positions)
                    before, _ = radio.transmit(model, 0, seed, 0, db/100.)
                    direct = before.y.copy()
                    for word in truth:
                        prefix, chips = reference.symbols(word)
                        direct[reference.positions[prefix]] += np.sign(chips)*np.sqrt(factor*energy[prefix]/radio.M)
                    np.testing.assert_allclose(direct/np.sqrt(factor), obs.y, atol=1.e-13, rtol=0.)
                    np.testing.assert_allclose(before.noise_var/factor, obs.noise_var, rtol=1.e-13)
                    del reference
                row = trials.evaluate((model, setup), seed, k, actual, "peak.matched+cascade")
                verify(row)
                row.update(db=db, actual_db=actual, bank_seed=bank_seed)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    with path.open() as stream:
        rows = list(map(json.loads, stream))
    with (OUT/"check-information.jsonl").open() as stream:
        previous = list(map(json.loads, stream))
    for row in rows:
        if row["bank_seed"] != schedule[row["seed"]][2] or row["actual_db"] != row["db"]-100.*cost:
            raise ValueError("Mismatched scale or public bank")
    print("Energy budget fraction and dB premium", factor, cost)
    for k, seeds, grid in campaign.by_load(schedule):
        db = grid[campaign.NEW][0]
        names = [campaign.ORIGINAL, "unaware.matched+cascade", "peak.matched+cascade"]
        selected = [r for r in rows+previous if r["arm"] in names and r["k"] == k]
        table = audit(selected, dict.fromkeys(names, [db]), seeds)
        for name in names:
            x = means(seeds, table, name, [db])[:, 0]
            early = np.mean([sum(r["rounds"][:5]) for r in selected if r["arm"] == name])
            print(k, db, name, "miss, false, severe %, first five, seconds", np.round([*(100*x.mean(0)[[0, 1, 4]]), early, x[:, 11].mean()], 3))


def receiver_check(run):
    """Use the 14-bit paper waveforms with the blind signed receiver. Keep the paper data and normalized noise."""
    from power import trials
    k, grid = 300, [370, 470]
    names = ["oz", "paper300_peak"]
    seeds = SEEDS[k]
    previous = []
    for stem in ("300", "peak"):
        with (OUT/f"paper-{stem}.jsonl").open() as stream:
            previous.extend(r for r in map(json.loads, stream) if r["arm"] in names and r["db"] in grid)
    arms = dict.fromkeys(names, grid)
    known = audit(previous, arms, dict.fromkeys(seeds, k))
    dbs = {(r["seed"], r["arm"], r["db"]): r.get("actual_db", r["db"]) for r in previous}
    path = OUT/"paper-receiver.jsonl"
    if run:
        paired.fast_scl.install()
        with path.open("x") as stream:
            for seed in seeds:
                base = paired.make_bank(seed)
                banks = dict(oz=base, paper300_peak=bank(base, "paper300"))
                for name, db in paired.schedule(arms, seed):
                    actual = dbs[seed, name, db]
                    row = trials.evaluate(banks[name], seed, k, actual, name+".matched+cascade")
                    verify(row)
                    row.update(db=db, actual_db=actual)
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    with path.open() as stream:
        records = list(map(json.loads, stream))
    suffix = ".matched+cascade"
    blind = audit(records, {a+suffix: grid for a in names}, dict.fromkeys(seeds, k))
    # Direct trials.evaluate stores the full decision and list calls, but only branch() exports rescue metadata.
    for r in records:
        if r["actual_db"] != dbs[r["seed"], r["arm"].removesuffix(suffix), r["db"]]:
            raise ValueError("Wrong effective energy")
        if "rounds" not in r or "native" not in r or r["budget"] != min(radio.MAX_K, r["estimate"]+6):
            raise ValueError("Expected signed blind receiver with six extra search slots")
    n = len(seeds)
    w = np.random.default_rng(50400).multinomial(n, np.full(n, 1/n), 10000)/n
    differences = []
    for label, table, tail in [("reconstruction", known, ""), ("blind", blind, suffix)]:
        data = [means(seeds, table, a+tail, grid) for a in names]
        for name, x in zip(names, data):
            print(label, name, grid, "membership %, false %, severe %, mean s")
            print(np.round(x.mean(0)[:, [2, 1, 4, 11]]*[100, 100, 100, 1], 3))
        delta = 100*(data[0][:, :, 2]-data[1][:, :, 2])
        print("miss saved in pp", delta.mean(0), np.quantile(w@delta, [.025, .975], axis=0))
        differences.append(delta)
    gap = differences[0]-differences[1]
    print("difference of gains", gap.mean(0), np.quantile(w@gap, [.025, .975], axis=0))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("load", type=int, choices=SEEDS, nargs="?")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--peak", action="store_true", help="Back off the 300-user row to the original peak")
    parser.add_argument("--blind", action="store_true", help="Use the fixed backoff across all six loads on the blind receiver")
    parser.add_argument("--receiver", action="store_true", help="Use the blind receiver on the same 14-bit observations")
    args = parser.parse_args()
    if args.receiver:
        if args.load is not None or args.peak or args.blind:
            parser.error("--receiver uses the preselected 14-bit comparison")
        receiver_check(args.measure)
        raise SystemExit
    if args.blind:
        if args.load is not None or args.peak:
            parser.error("--blind already includes all six loads and fixed backoff")
        blind_peak(args.measure)
        raise SystemExit
    if args.load is None:
        parser.error("Provide a load for the reconstruction")
    if args.peak:
        if args.load != 300:
            parser.error("--peak needs 300 users")
        peak_check(args.measure)
        raise SystemExit
    dest = OUT/f"paper-{args.load}.jsonl"
    if args.measure:
        measure(args.load, dest)
    analyze(args.load, dest)
