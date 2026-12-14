"""Prospective large-B candidate-provider gates with original-channel and strong SCL controls."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode
from framework.polar_conditional_projection import ConditionalProjectionCode
from framework.polar_local_syndrome import LocalSyndromeCode
from framework.polar_tractable import bits
from rollback_frames import geometry, make_frame
from diagnose_coordinate_projections import clean, digest


def freeze(out, provider):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "source_freeze.json").exists() or (out / "rows.jsonl").exists():
        raise FileExistsError("Choose a fresh output directory; primary evidence must not be overwritten")
    sources = ["baselines/polar.py", "baselines/odma_polar.py", "benchmarks/polar_energy_geometry.py",
               "framework/polar_tractable.py", "framework/polar_projected_code.py",
               "framework/polar_conditional_projection.py", "framework/polar_local_syndrome.py",
               "jobs/037_polar_tractable/rollback_frames.py", "jobs/037_polar_tractable/diagnose_coordinate_projections.py",
               "jobs/037_polar_tractable/diagnose_large_b_discovery.py",
               "tests/polar_conditional_projection_test.py", "tests/polar_local_syndrome_test.py"]
    for relative in sources:
        target = out / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    shutil.copyfile(ROOT / "results/polar_continued_largeB_2026-11-11/design.json", out / "design.json")
    manifest = dict(provider=provider, design_sha256=digest(out / "design.json"),
                    source_sha256={relative: digest(ROOT / relative) for relative in sources})
    (out / "source_freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")


def summarize(rows, provider):
    arms = [provider, "scl128", "scl512", "scl4096"] + (["gcd"] if provider == "local" else [])
    totals = {}
    for mode in ("mixed", "isolated"):
        selected = [r for r in rows if r["mode"] == mode]
        key = lambda row: (row["seed"], row["frame"], row["target"])
        totals[mode] = {arm: dict(hits=sum(r[arm]["hit"] for r in selected),
                                 first_hits=sum(r[arm]["first_hit"] for r in selected),
                                 seconds=sum(r[arm]["seconds"] for r in selected),
                                 candidates=sum(len(r[arm]["ids"]) for r in selected)) for arm in arms}
        totals[mode]["unique_target_ids"] = len({key(row) for row in selected})
        for control in arms[1:]:
            totals[mode][f"exclusive_vs_{control}"] = len({key(r) for r in selected if r[provider]["hit"] and not r[control]["hit"]})
            totals[mode][f"lost_to_{control}"] = len({key(r) for r in selected if r[control]["hit"] and not r[provider]["hit"]})
        if provider == "local":
            for control in ("scl128", "scl512", "scl4096"):
                totals[mode][f"gcd_exclusive_vs_{control}"] = len({key(r) for r in selected if r["gcd"]["hit"] and not r[control]["hit"]})
                totals[mode][f"gcd_lost_to_{control}"] = len({key(r) for r in selected if r[control]["hit"] and not r["gcd"]["hit"]})
    mixed, isolated = totals["mixed"], totals["isolated"]
    capability = dict(new_vs512=mixed["exclusive_vs_scl512"] >= 2,
                      retained_vs512=mixed[provider]["hits"] >= .9 * mixed["scl512"]["hits"],
                      isolated=isolated[provider]["hits"] >= .9 * isolated["scl128"]["hits"])
    if provider == "local":
        capability["new_vs_gcd"] = mixed["exclusive_vs_gcd"] >= 2
        capability["retained_vs_gcd"] = mixed[provider]["hits"] >= mixed["gcd"]["hits"]
    distinctive = (mixed["exclusive_vs_scl4096"] > 0 or
                   (mixed[provider]["hits"] >= mixed["scl4096"]["hits"] and
                    mixed[provider]["seconds"] < mixed["scl4096"]["seconds"]))
    result = dict(totals=totals, capability_gate=capability, capability_passed=all(capability.values()),
                  distinctive_vs4096=distinctive, integration_eligible=all(capability.values()) and distinctive,
                  exclusive_count_unit="Distinct (seed, frame, target) IDs; repeated slots do not multiply exclusives",
                  scope="Conditional candidate capability only; first-output hits separate; no complete receiver/count-PUPE claim")
    if provider == "local":
        gcd_gate = dict(new_vs512=mixed["gcd_exclusive_vs_scl512"] >= 2,
                        retained_vs512=mixed["gcd"]["hits"] >= .9 * mixed["scl512"]["hits"],
                        isolated=isolated["gcd"]["hits"] >= .9 * isolated["scl128"]["hits"])
        gcd_distinctive = (mixed["gcd_exclusive_vs_scl4096"] > 0 or
                          (mixed["gcd"]["hits"] >= mixed["scl4096"]["hits"] and
                           mixed["gcd"]["seconds"] < mixed["scl4096"]["seconds"]))
        result.update(gcd_capability_gate=gcd_gate, gcd_capability_passed=all(gcd_gate.values()),
                      gcd_distinctive_vs4096=gcd_distinctive,
                      gcd_integration_eligible=all(gcd_gate.values()) and gcd_distinctive)
    return result


def observe(method, llr, truth, payloads, meta):
    """Cheap truth labels after discovery; this does not rerun or alter either candidate search."""
    encoded = method.code.encode(truth)
    hits = np.flatnonzero(np.all(payloads == truth, axis=1))
    if isinstance(method, ConditionalProjectionCode):
        scores = method.prefix_scores(llr)
        prefix = int(truth[:method.prefix_bits] @ (1 << np.arange(method.prefix_bits - 1, -1, -1)))
        value = scores[prefix]
        return dict(truth_prefix_index=prefix,
                    truth_prefix_rank=int(1 + np.count_nonzero(scores > value) + np.count_nonzero(scores[:prefix] == value)),
                    truth_prefix_selected=prefix in {branch["prefix"] for branch in meta["branches"]},
                    truth_in_candidates=bool(len(hits)), truth_physical_score=float((1.0 - 2.0 * encoded) @ llr / 2))
    if isinstance(method, LocalSyndromeCode):
        selected = np.array(meta["selected_coordinates"])
        errors = encoded[selected] ^ (llr[selected] < 0)
        local_weight = float(errors @ np.abs(llr[selected]))
        local_order = np.array(meta["local_order_payload_indices"])
        position = int(np.flatnonzero(local_order == hits[0])[0]) + 1 if len(hits) else None
        return dict(truth_in_candidates=bool(len(hits)), truth_basis_errors=int(errors[:method.b].sum()),
                    truth_local_errors=int(errors.sum()), truth_local_weight=local_weight,
                    truth_full_weight=float((encoded ^ (llr < 0)) @ np.abs(llr)), truth_local_position=position,
                    enumerated_strictly_better_local=int(np.count_nonzero(np.array(meta["local_weights"]) < local_weight)))
    raise TypeError("Unsupported provider for the frozen truth observer")


def main(out, provider):
    started = time.perf_counter()
    freeze(out, provider)
    code = PolarCode(87, 512, 16, 128)
    tick = time.perf_counter()
    method = (ConditionalProjectionCode(code, 64, 128) if provider == "conditional" else
              LocalSyndromeCode(code, 16, 4096, 2_000_000, 2_000_000))
    extra = {} if provider == "conditional" else {"gcd": LocalSyndromeCode(code, 0, 4096, 2_000_000, 2_000_000)}
    provider_setup = time.perf_counter() - tick
    codes = {f"scl{size}": PolarCode(87, 512, 16, size) for size in (128, 512, 4096)}
    (out / "setup.json").write_text(json.dumps(clean(dict(provider=method.metadata,
        controls={name: model.metadata for name, model in extra.items()}, seconds=provider_setup)), indent=2) + "\n")
    rows, frames = [], []
    with (out / "rows.jsonl").open("x") as handle:
        for seed in (5601, 5602, 5603, 5604):
            tick = time.perf_counter()
            model, balance = geometry(seed)
            geometry_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            scenario, labels = make_frame(model, seed, 0)
            frame_generation_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            noise = scenario.y.copy()
            for word in labels:
                p, values = model.symbols(word)
                noise[model.positions[p]] -= values
            noise_extraction_seconds = time.perf_counter() - tick
            frames.append(dict(seed=seed, frame=0, truth=labels, balance=balance, geometry_seconds=geometry_seconds,
                               frame_generation_seconds=frame_generation_seconds, noise_extraction_seconds=noise_extraction_seconds,
                               y_sha256=hashlib.sha256(scenario.y.tobytes()).hexdigest(),
                               repeated_pattern_copies=sum(c for c in Counter(w >> 87 for w in labels).values() if c > 1)))
            for slot, target in enumerate(labels[:8]):
                pattern, value = model.split(target)
                truth = bits(value, 87)
                for mode in ("mixed", "isolated"):
                    tick = time.perf_counter()
                    if mode == "mixed":
                        observation = scenario.y[model.positions[pattern]]
                        variance = scenario.noise_var + 99 / model.n
                    else:
                        _, signal = model.symbols(target)
                        observation = signal + noise[model.positions[pattern]]
                        variance = scenario.noise_var
                    llr = 2 * model.amplitudes[pattern] * observation / variance
                    llr_seconds = time.perf_counter() - tick
                    record = dict(seed=seed, frame=0, slot=slot, target=target, pattern=pattern, mode=mode,
                                  variance=variance, llr_seconds=llr_seconds,
                                  llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest())
                    arms = [provider, *codes, *extra]
                    offset = (seed + slot + (mode == "isolated")) % len(arms)
                    for arm in arms[offset:] + arms[:offset]:
                        tick = time.perf_counter()
                        if arm in codes:
                            payloads, _ = codes[arm].decode_list(llr)
                            meta = {}
                        else:
                            payloads, meta = (method if arm == provider else extra[arm]).query(llr)
                        elapsed = time.perf_counter() - tick
                        observer_seconds = 0.0
                        if arm not in codes:
                            tick = time.perf_counter()
                            meta.update(observe(method if arm == provider else extra[arm], llr, truth, payloads, meta))
                            observer_seconds = time.perf_counter() - tick
                        ids = [model.word(pattern, payload) for payload in payloads]
                        record[arm] = dict(ids=ids, hit=target in ids, first_hit=bool(ids and ids[0] == target),
                                           seconds=elapsed, observer_seconds=observer_seconds, meta=meta)
                    record = clean(record)
                    rows.append(record)
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    print(json.dumps(dict(provider=provider, seed=seed, slot=slot, mode=mode,
                        hits={arm: record[arm]["hit"] for arm in arms}, elapsed=time.perf_counter()-started)), flush=True)
    summary = summarize(rows, provider)
    summary.update(provider=provider, provider_setup_seconds=provider_setup,
                   geometry_seconds=sum(row["geometry_seconds"] for row in frames), frames=frames,
                   frame_generation_seconds=sum(row["frame_generation_seconds"] for row in frames),
                   noise_extraction_seconds=sum(row["noise_extraction_seconds"] for row in frames),
                   llr_seconds=sum(row["llr_seconds"] for row in rows),
                   observer_seconds=sum(row[arm]["observer_seconds"] for row in rows for arm in arms),
                   elapsed_seconds=time.perf_counter()-started, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   source_freeze_sha256=digest(out / "source_freeze.json"))
    (out / "summary.json").write_text(json.dumps(clean(summary), indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("frames", "totals")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=("conditional", "local"), required=True)
    args = parser.parse_args()
    main(args.out, args.provider)
