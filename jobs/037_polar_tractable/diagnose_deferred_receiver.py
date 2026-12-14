"""Fresh complete DEC-35 cost comparison with one native constructor changed."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from framework import polar_count_growth
from framework.polar_decoders import run
from framework.polar_deferred_readout import DeferredReadoutPolarCode
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import integer
from diagnose_count_growth import semantic
from diagnose_count_growth_confirmation import SOURCES as GROWTH_SOURCES
from diagnose_deferred_readout import BASE as KERNEL, SOURCES as KERNEL_SOURCES, capture
from diagnose_full_pattern import digest, evaluate, write_json
from diagnose_native_rate_zero import NATIVE_KEYS, RecordingMixin, input_snapshot, native_replay
from rollback_frames import geometry, make_frame

BASE = KERNEL/"receiver"
SEEDS = list(range(7701, 7717))
PROVIDERS = {"A": RepetitionPolarCode, "B": DeferredReadoutPolarCode}
OPTIONS = dict(memoize=True, complete_support=True, native_repetition=True, progress_extra_sweep=True, count_growth=True)
SOURCES = sorted(set(GROWTH_SOURCES) | set(KERNEL_SOURCES) | {"framework/polar_decoders.py",
    "jobs/037_polar_tractable/diagnose_count_growth_confirmation.py", "jobs/037_polar_tractable/diagnose_deferred_receiver.py",
    "tests/polar_count_cavity_test.py"})


class RecordedReference(RecordingMixin, RepetitionPolarCode):
    pass


class RecordedCandidate(RecordingMixin, DeferredReadoutPolarCode):
    pass


def manifest():
    evidence = [BASE/"design.json", KERNEL/"kernel_design.json", KERNEL/"finite.json", KERNEL/"preflight.json",
                KERNEL/"main/summary.json", KERNEL/"main/source_freeze.json", KERNEL/"stored_review.json",
                ROOT/"jobs/037_polar_tractable/terminal_confirmation_inputs.json"]
    return dict(sources={n:digest(ROOT/n) for n in SOURCES}, evidence={str(p.relative_to(ROOT)):digest(p) for p in evidence})


def timed(scenario, name):
    provider = PROVIDERS[name]
    assert polar_count_growth.RepetitionPolarCode is RepetitionPolarCode
    with patch.object(polar_count_growth, "RepetitionPolarCode", provider):
        tick = time.perf_counter()
        action, meta = run("DEC-35", scenario, **OPTIONS)
        elapsed = time.perf_counter()-tick
    assert polar_count_growth.RepetitionPolarCode is RepetitionPolarCode
    return dict(provider=provider.__name__, action=sorted(action.items()), meta=meta, wall_seconds=elapsed)


def replay(scenario, arms, snapshot):
    tick = time.perf_counter()
    traces, records = {}, {}
    for key, provider in (("A", RecordedReference), ("B", RecordedCandidate)):
        accepted, meta, traces[key], elapsed = native_replay(scenario, provider)
        records[key] = dict(native=meta, accepted_in_order=list(accepted.items()), replay_seconds=elapsed,
                            matches_timed=all(meta[k] == arms[key]["meta"]["native"][k] for k in NATIVE_KEYS))
    left, right = traces["A"], traces["B"]
    queries = [{"query": i, "llr_sha256": hashlib.sha256(llr).hexdigest(), "payload_ids": [integer(w) for w in words],
                "metrics": pm.tolist()} for i, (llr,words,pm) in enumerate(left)]
    reference = records["A"]
    source = dict(meta=reference["native"], accepted=sorted(reference["accepted_in_order"]), queries=queries,
                  matches_timed_aggregate=reference["matches_timed"])
    proxy = dict(native_audit=dict(arms={"candidate":source}, checks={"timed":reference["matches_timed"]}),
                 arms={"candidate":arms["A"]}, input_snapshot=snapshot)
    contexts = capture(scenario, proxy)
    differences = []
    for i, (a,b) in enumerate(zip(left,right)):
        if a[0] != b[0] or a[1].shape != b[1].shape or a[1].tobytes() != b[1].tobytes() or a[2].tobytes() != b[2].tobytes():
            differences.append(dict(query=i, B_llr_hash=hashlib.sha256(b[0]).hexdigest(),
                                    B_payloads=[integer(w) for w in b[1]], B_metrics=b[2].tolist()))
        pattern,_,ids,_ = contexts[i]
        queries[i].update(pattern=pattern, full_ids=ids)
    equal = (len(left) == len(right) and not differences and reference["accepted_in_order"] == records["B"]["accepted_in_order"]
             and semantic(reference["native"]) == semantic(records["B"]["native"]) and all(rec["matches_timed"] for rec in records.values()))
    return dict(equal=equal, queries_A=len(left), queries_B=len(right), paired_differences=differences, records=records,
                ordered_queries=queries, replay_and_check_seconds=time.perf_counter()-tick)


def check_finite():
    from tests.polar_count_cavity_test import smoke_scenario
    s, _ = smoke_scenario()
    before = input_snapshot(s)
    arms = {key:timed(s,key) for key in PROVIDERS}
    assert all(v["meta"]["complete"] for v in arms.values()) and arms["A"]["action"] == arms["B"]["action"]
    assert semantic(arms["A"]["meta"]) == semantic(arms["B"]["meta"])
    audit = replay(s,arms,before)
    assert audit["equal"] and input_snapshot(s) == before
    try:
        timed(SimpleNamespace(sampling="invalid"), "B")
    except ValueError:
        assert polar_count_growth.RepetitionPolarCode is RepetitionPolarCode
    else:
        raise AssertionError("Expected invalid scenario to fail")
    return dict(tiny_complete_calls=2, native_replay_queries_per_arm=audit["queries_A"], all_semantics_equal=True,
                restored_provider_after_exception=True)


def summary(rows):
    assert [r["seed"] for r in rows] == SEEDS
    cost = np.array([[r["geometry_seconds"]+r["arms"][key]["wall_seconds"] for key in PROVIDERS] for r in rows])
    a,b = cost.T
    delta = b-a
    fast = int(np.count_nonzero(delta < 0))
    totals = {key:{k:sum(r["metrics"][key][k] for r in rows) for k in
        ("matched_copies", "misses", "false_copies", "output_copies", "multiplicity_capable_oracle_bank_miss_floor")} for key in PROVIDERS}
    index = np.random.default_rng(77017716).integers(16, size=(20000,16))
    boot = b[index].sum(1)/a[index].sum(1)
    ratio = float(b.sum()/a.sum())
    gates = dict(pooled_ratio_at_most_point97=ratio<=.97, faster_at_least_12_frames=fast>=12,
                 complete_and_converged=all(r["complete"] for r in rows), same_input=all(r["immutable"] for r in rows),
                 all_semantics=all(r["semantic_equal"] for r in rows), full_native_replay=all(r["native_replay"]["equal"] for r in rows))
    def stage(arm):
        m = arm["meta"]
        return dict(native=m["native"]["seconds"], rollback=m["rollback_seconds"], continuation=m["continuation"]["seconds"],
                    completion=m["support_completion"]["seconds"], native_setup=m["native_repetition_preparation_seconds"])
    stages = {key:dict((k,sum(stage(r["arms"][key])[k] for r in rows)) for k in stage(rows[0]["arms"][key])) for key in PROVIDERS}
    return dict(passed=all(gates.values()), gates=gates, frames=len(rows), totals=totals,
        receiver_with_geometry_seconds={key:float(cost[:,i].sum()) for i,key in enumerate(PROVIDERS)}, stage_seconds=stages,
        pooled_B_over_A=ratio, saving_percent=100*(1-ratio), faster_frames=fast,
        paired_ratio_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(), paired_delta_seconds=delta.tolist(),
        delta_min_median_max=np.quantile(delta,[0,.5,1]).tolist(),
        paired_sign_test_p=binomtest(fast, int(np.count_nonzero(delta)),.5).pvalue if np.any(delta) else 1.,
        native_queries_per_arm={key:sum(r["native_replay"]["queries_"+key] for r in rows) for key in PROVIDERS},
        total_geometry_seconds=sum(r["geometry_seconds"] for r in rows), source_seconds=sum(r["source_seconds"] for r in rows),
        replay_and_check_seconds=sum(r["native_replay"]["replay_and_check_seconds"] for r in rows),
        source_repeats=sum(100-len(set(r["labels"])) for r in rows),
        same_pattern_extra_copies=sum(100-len({w>>87 for w in r["labels"]}) for r in rows))


def main(out):
    start = time.perf_counter()
    checked = json.loads((BASE/"preflight.json").read_bytes())
    frozen = manifest()
    if not checked["passed"] or frozen != checked["manifest"]:
        raise ValueError("Require verified finite preflight on these exact sources, evidence and design")
    out.mkdir(exist_ok=False, parents=True)
    for name in SOURCES:
        dest = out/"source"/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((ROOT/name).read_bytes())
    (out/"design.json").write_bytes((BASE/"design.json").read_bytes())
    write_json(out/"source_freeze.json", dict(**frozen, preflight_sha256=digest(BASE/"preflight.json"), python=sys.version,
                                              numpy=np.__version__, platform=platform.platform()))
    rows, serial = [], 0.
    for seed in SEEDS:
        tick=time.perf_counter()
        model, balance=geometry(seed)
        geom_s=time.perf_counter()-tick
        tick=time.perf_counter()
        s, labels=make_frame(model,seed,0)
        source_s=time.perf_counter()-tick
        before, code=input_snapshot(s), model.code
        arms, immutable={}, True
        order=["A","B"] if seed%2 else ["B","A"]
        for key in order:
            arms[key]=timed(s,key)
            immutable = immutable and s.model is model and model.code is code and input_snapshot(s)==before
        same=arms["A"]["action"]==arms["B"]["action"] and semantic(arms["A"]["meta"])==semantic(arms["B"]["meta"])
        complete=all(v["meta"]["complete"] and all(f["converged"] for f in [v["meta"]["continuation"]["initial_refit"],
                     *(r["meta"] for r in v["meta"]["continuation"]["refits"])]) for v in arms.values())
        audit=replay(s,arms,before)
        metrics={key:evaluate(Counter(dict(v["action"])),v["meta"]["bank"],labels,s.k) for key,v in arms.items()}
        row=dict(seed=seed, frame=0, order=order, balance=balance, labels=labels, input_snapshot=before, geometry_seconds=geom_s,
                 source_seconds=source_s, arms=arms, immutable=immutable and input_snapshot(s)==before, complete=complete,
                 semantic_equal=same, native_replay=audit, metrics=metrics)
        tick=time.perf_counter()
        write_json(out/f"frame_{seed}.json",row)
        serial+=time.perf_counter()-tick
        rows.append(row)
        print(json.dumps(dict(seed=seed, complete=complete, semantics=same, native_equal=audit["equal"],
                              costs=[geom_s+arms[key]["wall_seconds"] for key in PROVIDERS])),flush=True)
    result=summary(rows)
    assert manifest()==frozen
    result.update(sources_evidence_rechecked=True, elapsed_seconds=time.perf_counter()-start, serialization_seconds=serial,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024),
                  scope="One original-system operating point, same registered count-growth policy, native provider substitution only.")
    write_json(out/"summary.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("preflight","run"))
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.mode=="preflight":
        design=json.loads((BASE/"design.json").read_bytes())
        assert design["cost_gate"]=={"maximum_complete_geometry_inclusive_ratio":.97,"minimum_faster_frames":12,"panel_frames":16}
        assert json.loads((KERNEL/"stored_review.json").read_bytes())["passed"]
        finite=check_finite()
        tests=(BASE/"finite_tests.log").read_text()
        assert "Ran 9 tests" in tests and tests.rstrip().endswith("OK") and "skipped" not in tests
        write_json(BASE/"preflight.json", dict(passed=True, finite=finite, tests_sha256=digest(BASE/"finite_tests.log"), manifest=manifest()))
        print(finite)
    elif args.out is None:
        parser.error("--out required for the main run")
    else:
        main(args.out.resolve())
