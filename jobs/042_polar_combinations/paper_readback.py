"""Validate and summarize the frozen paper controls. Reuse truth only after receiving the saved actions."""

import argparse
from collections import Counter
import json
from pathlib import Path


from paper_native import SEEDS, FLAT, paper_curve


def summarize(study):
    paper = study / "papers"
    summary = {}
    for pane, seeds in (("A", SEEDS[:16]), ("B", SEEDS[16:])):
        stats = {}
        for j, seed in enumerate(seeds):
            native = json.loads((paper/f"native_{seed}.json").read_text())
            main = json.loads((study/pane/f"prefix_{seed}.json").read_text())
            words = [w for w, _ in native["native_order"]]
            base = dict.fromkeys(words, 1)
            assert sorted(base.items()) == [tuple(v) for v in main["native"]["action"]]
            assert native["y_sha256"] == main["y"] and main["native"]["calls"] == native["calls"]
            assert native["metrics"] == paper_curve.score(main["labels"], base)
            assert native["metrics"]["count_misses"] == main["native"]["misses"]
            assert native["metrics"]["false_copies"] == main["native"]["false"]

            def add(name, scores, seconds, overhead=0., wide=0, soft=0):
                row = stats.setdefault(name, Counter())
                row.update(frames=1, users=100, count_misses=scores["count_misses"], false_copies=scores["false_copies"],
                           output_copies=scores["output_copies"], seconds=seconds+overhead, geometry_s=overhead,
                           scl128_calls=wide, soft64_calls=soft)
                return row

            add("native", native["metrics"], native["seconds"], native["geometry_s"], native["calls"])
            if seed in FLAT:
                f = native["flat"]
                assert f["y_sha256"] == f["source"]["y_sha256"] and f["order_equal"] and f["calls_equal"]
                assert paper_curve.score(main["labels"], dict.fromkeys(f["accepted"], 1)) == f["metrics"]
                add("flat_direct", f["metrics"], f["direct_meta"]["runtime_seconds"], f["geometry_s"], f["direct_meta"]["polar_trials"])

            for family in ("soft","full_soft") if j<8 else ("soft",):
                data = json.loads((paper/f"{family}_{seed}.json").read_text())
                assert data["y_sha256"] == main["y"] and data["seed"] == seed
                accepted = [] if family == "full_soft" else words
                wide = 0 if family == "full_soft" else native["calls"]
                missing = Counter(main["labels"])-Counter(accepted)
                recovered = {}
                if family == "full_soft":
                    ref = json.loads((study/pane/f"frame_{seed}.json").read_text())
                    assert ref["y"] == data["y_sha256"]
                    confirmed = json.loads((study/"selected"/pane/f"{seed}.json").read_text())
                    assert confirmed["y"] == data["y_sha256"]
                    conditional = json.loads((study/"conditional_transfer"/pane/f"{seed}.json").read_text())
                    assert conditional["y"] == data["y_sha256"]
                    joined = json.loads((study/"joined_transfer"/pane/f"{seed}.json").read_text())
                    assert joined["y"] == data["y_sha256"]
                    detectors = {name: (ref["arms"][name],ref["geometry_seconds"],main["native"]["calls"])
                                 for name in ("native","original")}
                    detectors["held_scan_rate"] = (ref["arms"]["held_scan_rate"],ref["geometry_seconds"],main["prefix"]["held"]["native_calls"])
                    selected = confirmed["arms"]["selected_scan_rate"]
                    detectors["selected_scan_rate"] = (selected,confirmed["geometry_seconds"],selected["native_calls"])
                    detectors["DEC-38"] = (conditional["arms"]["conditional_scan_rate"],conditional["geometry_seconds"],conditional["native_calls"])
                    detectors["DEC-39"] = (joined["arms"]["join"],joined["geometry_seconds"],selected["native_calls"])
                    for detector,(measure,geo,calls) in detectors.items():
                        comparator = dict(measure["action"])
                        baseline = paper_curve.score(main["labels"],comparator)
                        assert baseline["count_misses"] == measure["misses"] and baseline["false_copies"] == measure["false"]
                        add("full_subset_"+detector, baseline, measure["seconds"], geo, calls)
                        delta = baseline["count_misses"]-conditional["arms"]["conditional_scan_rate"]["misses"]
                        paired = stats.setdefault("paired_DEC38_vs_"+detector,Counter())
                        paired.update(saved=delta,wins=int(delta>0),losses=int(delta<0),frames=1)
                        paired["best"] = max(paired["best"],delta)
                        for end in ("first","final"):
                            extra = set(data[end+"_word_additions"])-set(comparator)
                            new_true = len(extra & set(main["labels"]))
                            stat = stats.setdefault(f"exclusive_{end}_vs_{detector}",Counter())
                            stat.update(new_true=new_true,new_false=len(extra)-new_true,improved_frames=int(new_true>0),frames=1)
                for end in ("first","final"):
                    ids = data[end+"_word_additions"]
                    recovered[end] = paper_curve.score(main["labels"], dict.fromkeys([*accepted,*ids],1))
                    assert recovered[end] == data[end]
                    assert all((w>>87) in data["patterns"] for w in ids) and not set(ids).intersection(accepted)
                    assert len(set(w>>87 for w in ids)) == len(ids)
                possible = {w>>87 for w in missing if w not in set(accepted)} & set(data["patterns"])
                assert len(possible) == data["proposed_distinct_missing_placements"]
                rounds = data["rounds"]
                assert len(data["patterns"]) == 100-len(accepted)
                assert all(q["scl64_calls"] == len(data["patterns"]) for q in rounds)
                for end in ("first","final"):
                    charge = rounds[:1] if end=="first" else rounds
                    tail = ((charge[-1]["seconds"] if charge else data["soft_seconds"]) if end=="first" else data["soft_seconds"])
                    row = add(f"{family}_{end}", recovered[end], data["native_s"]+tail, data["geometry_s"], wide,
                              sum(q["scl64_calls"] for q in charge))
                    row.update(remaining_true_copies=missing.total(), possible_placements=len(possible),
                               proposed_slots=len(data["patterns"]), soft_seconds=tail)
                    if family == "full_soft":
                        pattern_counts = Counter(w >> 87 for w in main["labels"])
                        selected = set(data["patterns"])
                        row.update(distinct_true_placements=len(pattern_counts), distinct_true_words=len(set(main["labels"])),
                                   covered_true_copies=sum(n for p, n in pattern_counts.items() if p in selected))
                delta = (data["first"]["count_misses"] - data["final"]["count_misses"])
                stats[f"{family}_final"].update(improved_over_first=int(delta>0), worsened_over_first=int(delta<0))
                stats[f"{family}_final"]["best_frame_gain"] = max(stats[f"{family}_final"]["best_frame_gain"], delta)
        summary[pane] = {k:dict(v) for k,v in stats.items()}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.study)
    (args.study/"papers"/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print("Validated all 32 scalar native receipts, four actual flat entries, 32 residual and 16 full soft-output cases.")
