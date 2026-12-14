"""Geometry-only readback of the fixed-mask balancing ablation in Report 8."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from baselines.odma_polar import ODMAPolarBaseline
from benchmarks.polar_energy_geometry import balanced_energy


def minimum_relocations(degree):
    low, high_rows = divmod(int(degree.sum()), len(degree))
    target = np.full(len(degree), low)
    if high_rows:
        target[-high_rows:] += 1
    return int(np.maximum(np.sort(degree) - target, 0).sum())


def check_relocations():
    # Exhaust labelled banks so the distance counts changes to the same pattern slot.
    subsets = list(itertools.combinations(range(4), 2))
    banks = list(itertools.permutations(subsets, 3))
    degrees = [np.bincount(np.ravel(bank), minlength=4) for bank in banks]
    near_regular = [bank for bank, degree in zip(banks, degrees) if np.ptp(degree) == 1]
    for bank, degree in zip(banks, degrees):
        actual = min(sum(len(set(a) - set(b)) for a, b in zip(bank, other)) for other in near_regular)
        assert actual == minimum_relocations(degree)
    return len(banks)


def measure(positions, n, exact=None):
    p, nc = positions.shape
    energies, info = balanced_energy(positions, n)
    if exact is not None:
        np.testing.assert_allclose(energies, exact, atol=1e-10, rtol=0)
    degree = np.bincount(positions.ravel(), minlength=n)
    assert len(set(row.tobytes() for row in np.sort(positions, axis=1))) == p
    relative = degree / degree.mean()
    bound = np.mean((np.sqrt(relative) - 1)**2)
    displacement = np.sum((np.sqrt(energies) - nc**-.5)**2) / p
    if displacement < bound - 2e-10:
        raise ArithmeticError("Resource lower bound exceeds the measured waveform displacement")
    # For flat amplitudes the sum of fourth powers equals 1/nc for every packet.
    fourth_ratio = (nc / p) * np.square(energies).sum()
    energy_dev = (nc / p) * np.square(energies - 1 / nc).sum()
    np.testing.assert_allclose(fourth_ratio, 1 + energy_dev, rtol=1e-13)
    fourth_bound = np.mean(1 / relative)
    if fourth_ratio < fourth_bound - 4 * info["max_relative_row_error"] * fourth_bound - 2e-14:
        raise ArithmeticError("Balanced fourth-moment lower bound exceeds its measured value")
    remainder = (p * nc % n) / n
    regular_cv = np.sqrt(remainder * (1 - remainder)) / degree.mean()

    # Track the two diagonal factors directly. The reference routine updates the edge array.
    resource = np.ones(n)
    column = np.full(p, 1 / nc)
    for _ in range(info["iterations"]):
        marginal = resource * np.bincount(positions.ravel(), weights=np.repeat(column, nc), minlength=n)
        resource *= (p / n) / marginal
        column = 1 / resource[positions].sum(axis=1)
    reconstructed = np.sqrt(column)[:, None] * np.sqrt(resource)[positions]
    amplitude_error = float(np.max(np.abs(reconstructed - np.sqrt(energies))))
    if amplitude_error > 2e-12:
        raise ArithmeticError("Factor reconstruction differs from the reference amplitude table")
    return dict(p=p, nc=nc, n=n, degree_mean=degree.mean(), degree_cv=relative.std(),
                ensemble_rms_cv=np.sqrt((1-nc/n)/degree.mean()), mean_square_displacement=displacement,
                row_lower_bound=bound, rms_waveform_displacement=np.sqrt(displacement), max_amplitude_error=amplitude_error,
                fourth_power_ratio_to_flat=fourth_ratio, fourth_ratio_lower_bound=fourth_bound, minimum_flat_cv=regular_cv,
                minimum_support_relocations=minimum_relocations(degree),
                balancing=info, positions_sha256=hashlib.sha256(np.asarray(positions, dtype="<i4").tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tiny_banks = check_relocations()
    toy = measure(np.array([[0, 1], [1, 2]]), 3, np.array([[2/3, 1/3], [1/3, 2/3]]))
    rows = []
    for b in (12, 14):
        for seed in (3201, 3202, 3203):
            path = Path(f"jobs/034_polar_mapping/results/B{b}_n256_polar_energy_joint_d2_s{seed}/checkpoint.pt")
            state = torch.load(path, map_location="cpu", weights_only=True)
            assert state["config"]["B"] == b and state["config"]["seed"] == seed
            positions = state["encoder"]["codebook.positions"].numpy()
            original = Path(f"jobs/035_polar_decoders/results_all_decoders/B{b}_n256_uniform_iid_ODMA_s{seed}/encoder.npz")
            with np.load(original) as archive:
                np.testing.assert_array_equal(positions, archive["positions"])
            rows.append(dict(B=b, seed=seed, **measure(positions, 256)))
    pilot = Path("results/polar_dec35_exploration_2026-11-11/paper_position/benchmark_pilot/main")
    for seed in range(923101, 923107):
        block = ODMAPolarBaseline(100, 30000, seed, prefix_bits=13, code_length=512, crc_bits=16)
        saved = json.loads((pilot / f"frame_{seed}.json").read_bytes())
        signature = hashlib.sha256(block.positions.astype(np.int64).tobytes()).hexdigest()
        assert all(snapshot["positions"] == signature for case in saved["cases"] for snapshot in case["snapshots"].values())
        rows.append(dict(B=100, seed=seed, **measure(block.positions, block.n)))
    with args.out.open("w") as stream:
        json.dump(dict(toy=toy, relocation_banks_checked=tiny_banks, rows=rows), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
