"""First-pass B100 list-transfer diagnostic in the balanced real GMAC. No cancellation or count decision."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.odma_polar import ODMAPolarBaseline
from baselines.polar import PolarCode, append_crc
from benchmarks.polar_energy_geometry import balanced_energy
from framework.polar_tractable import ParityReference, PolarModel, Work, integer


def lists(model, work, patterns, residual, variance):
    outputs = {s: set() for s in ("basis32", "basis_all_single", "scl128")}
    start = time.perf_counter()
    for p in patterns:
        ref = ParityReference(model, p, residual, variance, work)
        ids = [(int(p) << model.b) | v for v in ref.candidates(1, model.b + 1)]
        outputs["basis32"].update(ids[:32])
        outputs["basis_all_single"].update(ids)
    basis_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for p in patterns:
        payloads, _ = model.code.decode_list(2 * model.amplitudes[p] * residual[model.positions[p]] / variance)
        outputs["scl128"].update(model.word(p, payload) for payload in payloads)
    return outputs, {"basis_seconds": basis_seconds, "scl_seconds": time.perf_counter() - start}


def inspect_sic(model, y, variance, k):
    """Follow hard CRC-SCL/SIC. Re-encoded payloads from failed paths enter only shadow lists."""
    raw_code = PolarCode(model.b + 16, model.code.n, 0, model.code.list_size)
    assert np.array_equal(raw_code.information, model.code.information)
    work, residual, accepted = Work(model), y.copy(), set()
    pools = {name: set() for name in ("valid", "top4", "top16", "all_paths")}
    trace, queries, projected, checked = [], 0, 0, 0
    for _ in range(30):
        remaining = k - len(accepted)
        if not remaining:
            break
        selected = work.patterns(residual, remaining + 5)
        tin = variance + (remaining - 1) / model.n
        current = []
        for p in selected:
            fields = model.amplitudes[p] * residual[model.positions[p]]
            llr = 2. * fields / tin
            data, metrics = raw_code.decode_list(llr)
            payload = data[:, :model.b]
            legal = np.all(append_crc(payload, 16) == data, axis=1)
            valid = [model.word(p, v) for v in payload[legal]]
            if queries == 0 or (not checked and valid):
                native, native_metrics = model.code.decode_list(llr)
                assert valid == [model.word(p, v) for v in native]
                np.testing.assert_array_equal(native_metrics, metrics[legal])
                checked += bool(valid)
            pools["valid"].update(valid)
            unique = np.unique(payload, axis=0)
            words = [model.word(p, v) for v in unique]
            scores = (1. - 2. * model.code.encode(unique)) @ fields
            order = np.argsort(-scores, kind="stable")
            pools["top4"].update(words[i] for i in order[:4])
            pools["top16"].update(words[i] for i in order[:16])
            pools["all_paths"].update(words)
            queries += 1
            projected += len(unique)
            if valid and valid[0] not in accepted:
                accepted.add(valid[0])
                current.append(valid[0])
                if len(accepted) == k:
                    break
        trace.append(len(current))
        if not current:
            break
        for w in current:
            pattern, values = model.symbols(w)
            residual[model.positions[pattern]] -= values
    assert accepted <= pools["valid"]
    return accepted, {name: ids | pools["valid"] for name, ids in pools.items()}, {
        "round_additions": trace, "scl_queries": queries, "shadow_word_scores": projected, "patterns_screened": work.stats["patterns_scored"]}


def terminal_probe(model, y, variance, labels, accepted):
    """Label terminal failures only. Give the decoder the target pattern, then also all other true words."""
    residual, noise = y.copy(), y.copy()
    for w in accepted:
        p, values = model.symbols(w)
        residual[model.positions[p]] -= values
    for w in labels:
        p, values = model.symbols(w)
        noise[model.positions[p]] -= values
    order = Work(model).patterns(residual, model.p)
    ranks = np.empty(model.p, dtype=int)
    ranks[order] = np.arange(1, model.p + 1)
    pending = len(labels) - len(accepted)
    missing = Counter(labels) - Counter(accepted)
    rows = []
    for w, count in missing.items():
        p, values = model.symbols(w)
        idx, amp = model.positions[p], model.amplitudes[p]
        tin = variance + max(0, pending - 1) / model.n
        actual, _ = model.code.decode_list(2 * amp * residual[idx] / tin)
        isolated, _ = model.code.decode_list(2 * amp * (noise[idx] + values) / variance)
        rows.append({"copies": count, "pattern_rank": int(ranks[p]), "current_screen": ranks[p].item() <= pending + 5,
                     "true_pattern_hit": any(model.word(p, v) == w for v in actual),
                     "genie_single_user_hit": any(model.word(p, v) == w for v in isolated)})
    return rows


def run(out, sic=False, terminal=False):
    out.mkdir(parents=True, exist_ok=False)
    inputs = [Path(__file__).resolve(), ROOT / "baselines/polar.py", ROOT / "baselines/odma_polar.py",
              ROOT / "benchmarks/polar_energy_geometry.py", ROOT / "framework/polar_tractable.py", ROOT / "uv.lock"]
    manifest = {"B": 100, "n": 30000, "Nc": 512, "crc": 16, "seed_bank": 3201, "seed_frames": 49377, "ebn0_db": .5,
                "frames_per_load": 4, "sic": sic, "terminal_oracle": terminal, "sic_round_limit": 30, "sic_shadow_caps": [4, 16, 128], "K_Bp": [[50, 12], [100, 13]], "screen": "top K+5 by raw absolute sum",
                "scope": "First-pass full-word inclusion only. IID unit-power balanced synthetic bank. "
                         "Oracle diagnostic also queries the omitted true patterns on the same unpeeled observation. "
                         "Optional SIC panel freezes real CRC acceptance, reconstructs legal words for raw payloads "
                         "and tracks attainable copy coverage without changing any cancellation.",
                "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copyfile(__file__, out / "diagnostic_source.py")
    results = []
    for k, bp in manifest["K_Bp"]:
        block = ODMAPolarBaseline(100, 30000, 3201, prefix_bits=bp, code_length=512, crc_bits=16, list_size=128)
        energies, balance = balanced_energy(block.positions, 30000)
        model = PolarModel(block.polar, block.positions, np.sqrt(energies), 30000)
        variance = 1. / (2 * 100 * 10**(.5 / 10))
        rng = np.random.default_rng([49377, k])
        for frame in range(4):
            messages = rng.integers(2, size=(k, 100), dtype=np.uint8)
            labels = [integer(b) for b in messages]
            patterns = np.array([w >> model.b for w in labels])
            y = rng.normal(0., np.sqrt(variance), model.n)
            for w in labels:
                p, values = model.symbols(w)
                y[model.positions[p]] += values
            if sic:
                start = time.perf_counter()
                accepted, pools, meta = inspect_sic(model, y, variance, k)
                seconds = time.perf_counter() - start
                truth = Counter(labels)
                record = {"k": k, "frame": frame, "y_sha256": hashlib.sha256(y.tobytes()).hexdigest(),
                          "hard_recovered_copies": sum((Counter(accepted) & truth).values()),
                          "hard_false_ids": len(accepted - set(labels)), "hard_list_size": len(accepted),
                          "pools": {name: {"available_copies": sum(w in ids for w in labels), "size": len(ids)}
                                    for name, ids in pools.items()}, "seconds_with_monitoring": seconds, **meta}
                if terminal:
                    record["terminal_oracle"] = terminal_probe(model, y, variance, labels, accepted)
                results.append(record)
                print(json.dumps(record), flush=True)
                continue
            work = Work(model)
            start = time.perf_counter()
            selected = work.patterns(y, k + 5)
            screen_seconds = time.perf_counter() - start
            selected_set = set(selected)
            tin = variance + (k - 1) / model.n
            visible, timing = lists(model, work, selected, y, tin)
            # Truth is introduced only after the receiver lists are frozen. Interference is never subtracted.
            extra = sorted(set(patterns) - selected_set)
            supplements, oracle_timing = lists(model, work, extra, y, tin)
            records = {}
            for name, ids in visible.items():
                records[name] = {"list_size": len(ids), "hit_copies": sum(w in ids for w in labels),
                                 "false_ids": len(ids - set(labels)),
                                 "true_pattern_hit_copies": sum(w in ids or w in supplements[name] for w in labels)}
            counts = Counter(patterns)
            record = {"k": k, "frame": frame, "balance": balance, "noise_var": variance, "tin": tin,
                      "y_sha256": hashlib.sha256(y.tobytes()).hexdigest(), "screen_seconds": screen_seconds, **timing,
                      "screened_patterns": len(selected), "screen_hit_copies": sum(int(p in selected_set) for p in patterns),
                      "oracle_extra_patterns": len(extra), "extra_timing": oracle_timing, "results": records,
                      "shared_pattern_copies": sum(c for c in counts.values() if c > 1)}
            results.append(record)
            print(k, frame, record["screen_hit_copies"], records, flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sic", action="store_true", help="Measure correction headroom over the full native-style SIC path")
    parser.add_argument("--terminal", action="store_true", help="Diagnose remaining misses at SIC termination using oracle information")
    args = parser.parse_args()
    run(args.out, args.sic or args.terminal, args.terminal)
