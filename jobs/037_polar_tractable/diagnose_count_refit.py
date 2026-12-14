"""Frozen candidate-list diagnostic for a joint count proposal on the original balanced B14 panel."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.sparse import csc_matrix
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel, PolarScenario, bits, tractable_beam
from src.decoders.omp import _project_to_integer_total

JOB = Path(__file__).resolve().parent
PANELS = {"discovery": JOB / "results_discovery_2026-11-01/matched/frames.jsonl",
          "screen": JOB / "results_screen_validation_2026-11-02/frames.jsonl"}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sparse_columns(code, positions, amplitudes, n, words):
    ids = list(map(int, words))
    patterns = [w >> code.payload_bits for w in ids]
    mask = (1 << code.payload_bits) - 1
    payloads = np.stack([bits(w & mask, code.payload_bits) for w in ids])
    signs = 1. - 2. * code.encode(payloads)
    return csc_matrix(((amplitudes[patterns] * signs).ravel(), positions[patterns].ravel(),
                       np.arange(len(ids) + 1) * code.n), shape=(n, len(ids)))


def simplex(x, k):
    ordered = np.sort(x)[::-1]
    thresholds = (np.cumsum(ordered) - k) / np.arange(1, len(x) + 1)
    return np.maximum(x - thresholds[np.flatnonzero(ordered > thresholds)[-1]], 0.)


def joint_proposal(matrix, y, k, initial, steps=128):
    """Accelerated projected least squares. Return one legal integer multiset at the fixed budget."""
    x = np.asarray(initial, dtype=float)
    extrapolated, momentum, lipschitz = x.copy(), 1., 1.
    transpose, trials = matrix.T, 0
    for _ in range(steps):
        gradient = transpose @ (matrix @ extrapolated - y)
        while True:
            trials += 1
            updated = simplex(extrapolated - gradient / lipschitz, k)
            delta = updated - extrapolated
            displacement = matrix @ delta
            if displacement @ displacement <= lipschitz * (delta @ delta) + 1e-16:
                break
            lipschitz *= 2.
        next_momentum = (1. + np.sqrt(1. + 4. * momentum**2)) / 2.
        extrapolated = updated + (momentum - 1.) / next_momentum * (updated - x)
        momentum, x = next_momentum, updated
    gradient = transpose @ (matrix @ x - y)
    gap = float(x @ gradient - k * np.min(gradient))
    return _project_to_integer_total(x, k).astype(int), gap, trials


def log_weight(matrix, y, variance, counts):
    residual = y - matrix @ counts
    return float(-(residual @ residual) / (2 * variance) - gammaln(1 + counts).sum())


def improve(matrix, y, variance, initial, limit):
    """Ascend the physical IID count weight on the supplied finite list by the best one-copy exchange."""
    counts, transpose = initial.copy(), matrix.T
    residual, gram, checked = y - matrix @ counts, {}, 0
    for step in range(limit):
        occupied = np.flatnonzero(counts)
        missing = [i for i in occupied if i not in gram]
        if missing:
            gram.update(zip(missing, (transpose @ matrix[:, missing]).toarray().T.copy()))
        projection = transpose @ residual
        gains = np.stack([gram[i] for i in occupied]) + projection - projection[occupied, None] - 1.
        gains /= variance
        gains += np.log(counts[occupied, None]) - np.log1p(counts)
        gains[np.arange(len(occupied)), occupied] = 0.
        checked += len(occupied) * len(counts)
        row, new = np.unravel_index(np.argmax(gains), gains.shape)
        if gains[row, new] <= 1e-9:
            return counts, step, checked, len(gram)
        old = occupied[row]
        counts[old] -= 1
        counts[new] += 1
        residual = y - matrix @ counts
    return counts, limit, checked, len(gram)


def records(paths):
    for panel, path in paths.items():
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                if panel.startswith("validation"):
                    if row["K"] != 26 or row["ebn0_db"] not in (4, 10) or not 12 <= row["frame"] < 20:
                        continue
                    row.update(arm="DEC-26", snr=int(row["ebn0_db"]), pupe=row["metrics"]["pupe"])
                    yield "validation", row
                else:
                    yield panel, row


def run(out, polish=False, thin=False):
    out.mkdir(parents=True, exist_ok=False)
    inputs, encoders, hashes = {}, {}, {}
    for seed in (3201, 3202, 3203):
        root = ROOT / f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{seed}"
        path = root / "encoder.npz"
        hashes[str(path.relative_to(ROOT))] = digest(path)
        with np.load(path) as z:
            encoders[seed] = z["positions"], z["amplitudes"]
        for snr in (4, 10):
            path = root / f"inputs/iid_K26_EbN0{snr}.npz"
            hashes[str(path.relative_to(ROOT))] = digest(path)
            with np.load(path) as z:
                inputs[seed, snr] = z["y"], float(z["noise_var"]), z["message_ids"]
    paths = dict(PANELS)
    if thin:
        paths = {}
    if polish:
        for seed in (3201, 3202, 3203):
            paths[f"validation_{seed}"] = JOB / f"results_tractable/B14_n256_balanced_iid_DEC-26_s{seed}/frames.jsonl"
    for path in [*paths.values(), Path(__file__), ROOT / "baselines/polar.py", ROOT / "framework/polar_tractable.py",
                 ROOT / "src/decoders/omp.py", ROOT / "uv.lock"]:
        hashes[str(path.resolve().relative_to(ROOT))] = digest(path)
    manifest = {"thin": thin, "polish": polish, "polish_limit": 52 if polish else 0, "validation_frames": list(range(12, 20)) if polish else [],
                "source_and_input_sha256": hashes, "steps": 128, "k": 26,
                "design": "All archived discovery and screen panel rows. Frozen receiver IDs and incumbent as supplied. "
                          "One simplex least-squares fit, integer projection and physical IID count rescoring. With polish, "
                          "compare best one-copy exchange from both starts, then select the higher-weight endpoint."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copyfile(__file__, out / "diagnostic_source.py")
    code, groups = PolarCode(6, 32, 8, 16), {}
    models = {s: PolarModel(code, *geometry, 256) for s, geometry in encoders.items()} if thin else {}
    with (out / "frames.jsonl").open("w") as handle:
        for panel, row in records(paths):
            seed, snr, frame = (row[key] for key in ("seed", "snr", "frame"))
            ys, variance, truth_ids = inputs[seed, snr]
            y, incumbent = ys[frame], Counter(dict(row["counts"]))
            assert hashlib.sha256(y.tobytes()).hexdigest() == row["input_sha256"]
            discovery_work = {}
            if thin:
                scenario = PolarScenario(models[seed], y, 26, variance)
                for width in ((1, 32) if frame % 2 == 0 else (32, 1)):
                    started = time.perf_counter()
                    counts, meta = tractable_beam(scenario, width=width, patterns=8, candidate_method="basis")
                    discovery_work[f"width{width}_seconds"] = time.perf_counter() - started
                    discovery_work[f"width{width}_work"] = meta["work"]
                    discovery_work[f"width{width}_cache_bytes"] = meta["cached_waveform_bytes"]
                    if width == 32:
                        assert counts == dict(row["counts"]) and meta["candidate_ids"] == row["meta"]["candidate_ids"]
                    else:
                        thin_counts, thin_words = Counter(counts), meta["candidate_ids"]
                incumbent, words = thin_counts, thin_words
            else:
                words = row["meta"]["candidate_ids"]
            assert words == sorted(set(words)) and set(incumbent) <= set(words) and incumbent.total() == 26
            start = time.perf_counter()
            matrix = sparse_columns(code, *encoders[seed], len(y), words)
            old = np.array([incumbent[w] for w in words], dtype=int)
            proposal, gap, trials = joint_proposal(matrix, y, 26, old)
            gain = log_weight(matrix, y, variance, proposal) - log_weight(matrix, y, variance, old)
            new = proposal if gain > 0 else old
            walk_data = {}
            if polish:
                local, old_steps, old_edges, old_cols = improve(matrix, y, variance, old, 52)
                refit, new_steps, new_edges, new_cols = improve(matrix, y, variance, proposal, 52)
                local_score = log_weight(matrix, y, variance, local)
                refit_score = log_weight(matrix, y, variance, refit)
                new = refit if refit_score > local_score else local
                assert local_score + 1e-8 >= log_weight(matrix, y, variance, old)
                assert refit_score + 1e-8 >= log_weight(matrix, y, variance, proposal)
                walk_data = {"old_steps": old_steps, "new_steps": new_steps, "gain_entries": old_edges + new_edges,
                             "old_gram_columns": old_cols, "new_gram_columns": new_cols, "refit_wins": refit_score > local_score,
                             "final_gain": max(local_score, refit_score) - log_weight(matrix, y, variance, old)}
            seconds = time.perf_counter() - start
            truth = Counter(map(int, truth_ids[frame]))
            actual = np.array([truth[w] for w in words])
            misses = lambda v: int(26 - np.minimum(v, actual).sum())
            if not thin:
                assert np.isclose(misses(old) / 26, row["pupe"])
            assert proposal.sum() == 26 and proposal.min() >= 0
            record = {"panel": panel, "arm": row["arm"], "seed": seed, "snr": snr, "frame": frame,
                      "input_sha256": row["input_sha256"], "candidates": len(words), "unavailable": int(26 - actual.sum()),
                      "old_misses": misses(old), "proposal_misses": misses(proposal), "new_misses": misses(new),
                      "copies_replaced": int(np.abs(old - new).sum() // 2), "proposal_log_gain": gain,
                      "proposal_counts": [[w, int(q)] for w, q in zip(words, proposal) if q], "relaxation_gap": gap,
                      "fit_and_initial_scoring_forward_products": 128 + trials + 3, "fit_transpose_products": 129,
                      "matrix_bytes": matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes,
                      "incremental_seconds": seconds, "archived_search_seconds": row["seconds"]}
            if polish:
                record.update(walk_data, local_misses=misses(local), polished_proposal_misses=misses(refit),
                              final_counts=[[w, int(q)] for w, q in zip(words, new) if q])
            if thin:
                record.update(discovery_work, arm="raw_W1", width32_misses=round(26 * row["pupe"]))
            handle.write(json.dumps(record, allow_nan=False) + "\n")
            group = groups.setdefault(f"{panel}/{record['arm']}/{snr}", Counter())
            for key in ("old_misses", "new_misses", "proposal_misses", "unavailable"):
                group[key] += record[key]
            if polish:
                group["local_misses"] += misses(local)
            group["frames"] += 1
            group["improved"] += int(record["new_misses"] < record["old_misses"])
            group["worsened"] += int(record["new_misses"] > record["old_misses"])
    (out / "summary.json").write_text(json.dumps(groups, indent=2) + "\n")
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--polish", action="store_true", help="Compare both integer starts after up to 2K improving swaps")
    parser.add_argument("--thin", action="store_true", help="Refit width one and time a same-process width-32 control")
    args = parser.parse_args()
    run(args.out, args.polish or args.thin, args.thin)
