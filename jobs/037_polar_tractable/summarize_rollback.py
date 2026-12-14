"""Verify completed paired panels and summarize count risk, candidate coverage, cost and cancellation oracles."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def load_rows(out, pattern, seeds, frames, *, check_observations=True):
    rows = []
    for seed in seeds:
        batch = [json.loads(line) for line in (out / pattern.format(seed)).read_text().splitlines()]
        if [(r["seed"], r["frame"]) for r in batch] != [(seed,i) for i in range(frames)]:
            raise ValueError(f"Incomplete panel in {pattern.format(seed)}")
        rows.extend(batch)
    if check_observations and len({r["y_sha256"] for r in rows}) != len(rows):
        raise ValueError("Repeated physical observation")
    return rows


def differences(rows, delta, k):
    """Positive means fewer misses for the tested intervention. Independent unit for the t interval is the bank."""
    observed = np.array([delta(r) for r in rows])
    by_seed = {s: float(np.mean([delta(r)*100/k for r in rows if r["seed"] == s])) for s in sorted({r["seed"] for r in rows})}
    values = np.array(list(by_seed.values()))
    se = values.std(ddof=1) / np.sqrt(len(values))
    width = float(t.ppf(.975, len(values)-1)*se)
    return {"count_difference": int(observed.sum()), "advantage_pp": float(values.mean()),
            "seed_95_interval_pp": [float(values.mean()-width), float(values.mean()+width)], "by_seed_pp": by_seed,
            "frame_win_tie_loss": [int((observed>0).sum()), int((observed==0).sum()), int((observed<0).sum())]}


def summarize(rows, k, *, progressive=False):
    native_seconds = np.array([r["native_seconds"] for r in rows])
    result = dict(frames=len(rows), copies=k*len(rows), k=k, native_misses=sum(r["native_misses"] for r in rows),
                  mean_native_seconds=float(native_seconds.mean()), native_calls=sum(r["native_calls"] for r in rows),
                  arms={}, contrasts={})
    for name in rows[0]["arms"]:
        arm = [r["arms"][name] for r in rows]
        seconds = np.array([a["extra_seconds"] for a in arm])
        result["arms"][name] = dict(misses=sum(a["misses"] for a in arm), false_copies=sum(a["false_copies"] for a in arm),
            unavailable=sum(k-a["coverage"] for a in arm), new_false_ids=sum(a["new_false_ids"] for a in arm),
            mean_extra_seconds=float(seconds.mean()), mean_total_seconds=float((seconds+native_seconds).mean()),
            total_calls=sum(a.get("calls", 32) for a in arm))
        if progressive:
            result["arms"][name].update(new_true=sum(len(a["new_correct"]) for a in arm),
                rolled_frames=sum(any(b["released"] for b in a["batches"]) for a in arm))
        else:
            result["arms"][name].update(new_true=sum(a["new_true_copies"] for a in arm),
                conditional_frames=sum(a["mode"]=="conditional" for a in arm))
        result["contrasts"][f"{name}_vs_native"] = differences(rows,lambda r:r["native_misses"]-r["arms"][name]["misses"], k)
    pairs = ([("gated","progressive"), ("ungated","progressive"), ("progressive","static"), ("gated","static")] if progressive
             else [("rollback", c) for c in ("old_pool","flat","wide16","wide_clock_lo","wide_clock_hi")])
    for test, control in pairs:
        if test not in result["arms"] or control not in result["arms"]:
            continue
        result["contrasts"][f"{test}_vs_{control}"] = differences(rows,lambda r:r["arms"][control]["misses"]-r["arms"][test]["misses"], k)
        result["contrasts"][f"{test}_pool_ceiling_vs_{control}"] = differences(rows,
            lambda r:r["arms"][control]["misses"] - (k-r["arms"][test]["coverage"]), k)
    if progressive:
        for name in ("gated","ungated"):
            if name not in result["arms"]:
                continue
            result["arms"][name].update(exclusive_true_vs_progressive=sum(len(set(r["arms"][name]["new_correct"]) -
                set(r["arms"]["progressive"]["new_correct"])) for r in rows),
                lost_true_vs_progressive=sum(len(set(r["arms"]["progressive"]["new_correct"]) -
                set(r["arms"][name]["new_correct"])) for r in rows))
    else:
        result["native_false"] = sum(r["native_false"] for r in rows)
        result["false_in_weakest_two"] = sum(r["oracle"]["false_released"] for r in rows)
        missing = [m for r in rows for m in r["oracle"]["missing"]]
        assert sum(m["copies"] for m in missing)==result["native_misses"]
        result["oracle_hits"] = {key:sum(m["copies"] for m in missing if m[key]) for key in missing[0]
                                 if key not in ("word","copies")} if missing else {}
        result["oracle_transition"] = dict(Counter("".join(str(int(m[key])) for key in
            ("terminal","undo_false","remove_other_missing","isolated")) for m in missing for _ in range(m["copies"])))
        result["exclusive_true_vs_same_patterns"] = sum(len(r["causal_control"]["union_exclusive_correct"]) for r in rows)
        result["lost_true_vs_same_patterns"] = sum(len(r["causal_control"]["union_exclusive_lost"]) for r in rows)
    return result


def plot_contrasts(out, panels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparisons = [
        ("One-pass rollback vs more L128 patterns", "primary", "rollback_vs_flat"),
        ("One-pass rollback vs time-matched L512", "primary", "rollback_vs_wide_clock_lo"),
        ("Progressive L512 vs static L512", "progressive", "progressive_vs_static"),
        ("Rollback on stall vs progressive L512", "progressive", "ungated_vs_progressive"),
        ("Same comparison, 16 fresh banks", "replication", "ungated_vs_progressive")]
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    for i, (_, panel, name) in enumerate(comparisons):
        r = panels[panel]["contrasts"][name]
        lo, hi = r["seed_95_interval_pp"]
        color = "#136e68" if panel == "replication" else "#34577a"
        ax.plot([lo,hi], [i,i], color=color, lw=2.2)
        ax.scatter(r["advantage_pp"], i, s=55, color=color, zorder=3)
    ax.axvline(0, color="#444444", lw=1)
    ax.axvline(.5, color="#a35c24", linestyle="--", lw=1.2, label="Predeclared 0.5 pp target")
    ax.set_yticks(range(len(comparisons)),[r[0] for r in comparisons])
    ax.set_ylim(len(comparisons)-.45,-.55)
    ax.set_xlabel("Reduction in count-PUPE (percentage points, paired bank means with 95% t intervals)")
    ax.set_title("B100, K100, 0.5 dB on the balanced Gaussian MAC",loc="left",fontweight="bold")
    ax.legend(loc="lower right",fontsize=8)
    ax.spines[["right","top","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    fig.savefig(out/"paired_rollback_effects.png",dpi=160)
    plt.close(fig)


def main(out):
    primary = load_rows(out,"rescues_{}.jsonl", range(4101,4109), 16)
    progressive = load_rows(out,"progressive_{}.jsonl", [*range(4105,4109),*range(4301,4305)], 16)
    panels = {"primary":summarize(primary,100),"progressive":summarize(progressive,100,progressive=True)}
    for k in (50,100):
        transfer = load_rows(out,f"transfer_K{k}_s{{}}.jsonl",range(4201,4205),8)
        for r in transfer:
            rng = np.random.default_rng([841136,k,r["seed"],r["frame"]])
            bits = rng.integers(2,size=(k,100),dtype=np.uint8)
            # Independent big-endian conversion of the 100-bit labels (four zero pad bits at the end).
            truth = Counter(int.from_bytes(b.tobytes(),"big") >> 4 for b in np.packbits(bits,axis=1))
            for arm in r["arms"].values():
                a = Counter(dict(arm["output"]))
                assert a.total()<=k and all(n>0 for n in a.values())
                assert k-(a & truth).total()==arm["misses"] and (a-truth).total()==arm["false_copies"]
        panels[f"transfer_{k}"] = summarize(transfer,k)
    natives = {(r["seed"],r["frame"]):r for r in load_rows(out,"native_{}.jsonl",[*range(4101,4109),*range(4301,4305)],16)}
    for r in primary+progressive:
        n = natives[r["seed"],r["frame"]]
        assert n["y_sha256"] == r["y_sha256"] and 100-(Counter(n["accepted"]) & Counter(n["truth"])).total()==r["native_misses"]
        for a in r["arms"].values():
            action = Counter(dict(a["output"]))
            matched = (action & Counter(n["truth"])).total()
            assert all(v>0 for v in action.values()) and action.total()<=100
            assert 100-matched==a["misses"] and action.total()-matched==a["false_copies"] and matched<=a["coverage"]
    hard = load_rows(out,"hard_{}.jsonl",range(4301,4305),16)
    confirmation = {(r["seed"],r["frame"]):r for r in progressive}
    for r in hard:
        n = natives[r["seed"],r["frame"]]
        other = confirmation[r["seed"],r["frame"]]
        assert r["y_sha256"] == other["y_sha256"] == n["y_sha256"]
        for field, missed in (("hard","hard_misses"),("counted","count_misses")):
            a = Counter(dict(r[field]))
            assert a.total()<=100 and all(v>0 for v in a.values()) and 100-(a & Counter(n["truth"])).total()==r[missed]
        r["progressive_misses"] = other["arms"]["progressive"]["misses"]
        r["gated_misses"] = other["arms"]["gated"]["misses"]
        r["native_misses"] = other["native_misses"]
    panels["hard_comparison"] = {"frames":len(hard),"misses":{field:sum(r[field] for r in hard) for field in
        ("native_misses","hard_misses","count_misses","progressive_misses","gated_misses")},
        "contrasts_vs_hard":{field:differences(hard, lambda r:r["hard_misses"]-r[field], 100)
                             for field in ("count_misses","progressive_misses","gated_misses")},
        "mean_extra_seconds":float(np.mean([r["extra_seconds"] for r in hard])),
        "mean_readout_seconds":float(np.mean([r["readout_seconds"] for r in hard])),
        "calls":sum(r["calls"] for r in hard)}
    panels["progressive_bank_split"] = {str(lo):{
        "gated_vs_progressive":differences([r for r in progressive if lo<=r["seed"]<=hi],
            lambda r:r["arms"]["progressive"]["misses"]-r["arms"]["gated"]["misses"],100)}
        for lo,hi in ((4105,4108),(4301,4304))}
    replication = load_rows(out,"replication_{}.jsonl",range(4401,4417),16)
    panels["replication"] = summarize(replication,100,progressive=True)
    historical_hashes = {r["y_sha256"] for r in natives.values()}
    for row in replication:
        assert row["y_sha256"] not in historical_hashes
    attempts = Counter()
    for row in replication:
        pool = set(row["native_valid_ids"])
        queried = Counter()
        for batch in row["arms"]["ungated"]["batches"]:
            pool.update(batch["new_ids"])
            queried.update(batch["patterns"])
        # This B100 panel has 13 pattern bits and 87 payload bits. Only rescue-stage queries were recorded.
        for word, copies in Counter(row["truth"]).items():
            if word not in pool:
                attempts[queried[word >> 87]] += copies
    assert sum(attempts.values())==panels["replication"]["arms"]["ungated"]["unavailable"]
    panels["replication"]["posthoc_unavailable_rescue_patterns"] = dict(
        scope="Truth-labelled copies absent from all generated IDs; queries cover only the 32-call rescue stage",
        true_pattern_unqueried=attempts[0], true_pattern_queried=sum(n for q,n in attempts.items() if q),
        copies_by_query_count=dict(sorted(attempts.items())))
    for panel_name, records in (("progressive",progressive),("replication",replication)):
        groups = {}
        for row in records:
            base = natives[row["seed"],row["frame"]] if panel_name=="progressive" else row
            truth = Counter(base["truth"])
            accepted = Counter(base["accepted"]) if panel_name=="progressive" else Counter(dict(base["native_output"]))
            assert 100-(accepted & truth).total()==row["native_misses"]
            rb = row["arms"]["ungated"]
            pg = row["arms"]["progressive"]
            for arm in row["arms"].values():
                a = Counter(dict(arm["output"]))
                pool = set(base["valid_ids"] if panel_name=="progressive" else base["native_valid_ids"])
                for batch in arm["batches"]:
                    assert len(batch["patterns"])==8 and len(set(batch["patterns"]))==8
                    pool.update(batch["new_ids"])
                assert arm["coverage"]==sum(n for w,n in truth.items() if w in pool)
                assert 100-(a & truth).total()==arm["misses"] and (a-truth).total()==arm["false_copies"]
                assert a.total()<=100 and all(n>0 for n in a.values())
            for label, flag in (("false_native",bool(accepted-truth)),
                                ("released_false",any(Counter(b["released"])-truth for b in rb["batches"]))):
                g = groups.setdefault(f"{label}_{flag}",Counter())
                g.update(frames=1,baseline_misses=row["native_misses"],progressive_misses=pg["misses"],rollback_misses=rb["misses"])
        panels[panel_name]["posthoc_subgroups"]=groups
    audit = load_rows(out,"map_audit_{}.jsonl",[*range(4105,4109),*range(4301,4305)],16,check_observations=False)
    for row in audit:
        arm = confirmation[row["seed"],row["frame"]]["arms"]["ungated"]
        assert row["tail_action_misses"]==arm["misses"]
        assert row["conditional_states"]==[b["readout"]["states"] for b in arm["batches"]]
        assert len(row["differs_on_frozen_batches"])==4
    panels["map_vs_tails"] = dict(frames=len(audit),total_batches=4*len(audit),
        conditional_batches=sum(n>0 for r in audit for n in r["conditional_states"]),
        nontrivial_batches=sum(n>1 for r in audit for n in r["conditional_states"]),
        different_frozen_batches=sum(sum(r["differs_on_frozen_batches"]) for r in audit),
        different_final_actions=sum(r["final_action_differs"] for r in audit),
        minimum_dominant_weight=min(r["minimum_dominant_weight"] for r in audit if r["minimum_dominant_weight"] is not None),
        tail_misses=sum(r["tail_action_misses"] for r in audit),map_misses=sum(r["map_action_misses"] for r in audit))
    (out/"summary.json").write_text(json.dumps(panels,indent=2)+"\n")
    plot_contrasts(out, panels)
    paths = sorted(out.glob("*.jsonl"))+[out/"summary.json",out/"paired_rollback_effects.png"]
    (out/"result_hashes.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in paths))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
