"""Job 044 scalar GMAC. Unit *average* packet energy, real BPSK in circular complex AWGN."""
from copy import copy
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'jobs/039_polar_paper'))
sys.path.insert(0, str(HERE))
from baselines.odma_polar import ODMAPolarBaseline
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import PolarScenario, integer
import paper_quadrature
from transfer import make_model

POWER_LEVELS = (0.64, 0.92, 1.44)
K = 250


def geometry(seed):
    block = ODMAPolarBaseline(100, 30000, seed, prefix_bits=14, code_length=256, crc_bits=16, list_size=128,
                              power_levels=POWER_LEVELS, detector_slack=5, max_iterations=30)
    amp = np.broadcast_to(np.sqrt(block.pattern_energy / block.code_length)[:, None], block.positions.shape)
    return make_model(block.polar, block.positions, amp, block.n)


def frame(model, seed, db):
    # Separate reproducible streams for source + real noise and imaginary noise, paired across Eb/N0.
    if not np.isfinite(db):
        raise ValueError('Expected finite Eb/N0 in dB')
    rng = np.random.default_rng([671129, seed, 0])
    bits = rng.integers(2, size=(K, model.B), dtype=np.uint8)
    labels = [integer(row) for row in bits]
    variance = 1 / (2 * model.B * 10 ** (db / 10))
    y = rng.standard_normal(model.n) * np.sqrt(variance)
    imag = np.random.default_rng([390274, seed, 0]).standard_normal(model.n) * np.sqrt(variance)
    for word in labels:
        pattern, values = model.symbols(word)
        y[model.positions[pattern]] += values
    return PolarScenario(model, y, K, variance), imag, labels


def native(scenario, imag):
    """Independent implementation of Eqs. (5,7). Pass zeros for the real-screen sensitivity arm."""
    imag = np.asarray(imag)
    if imag.shape != scenario.y.shape or np.iscomplexobj(imag) or not np.isfinite(imag).all():
        raise ValueError('Expected the finite real-valued imaginary noise quadrature, one sample per observation')
    local = copy(scenario)
    local.model = copy(scenario.model)
    base = scenario.model.code
    local.model.code = RepetitionPolarCode(base.payload_bits, base.n, base.crc_bits, 128)
    if not np.array_equal(base.information, local.model.code.information):
        raise ValueError('SCL and physical encoder information sets differ')
    accepted, rounds, calls = paper_quadrature.native(local, imag)
    return dict.fromkeys(accepted, 1), dict(calls=calls, rounds=rounds)
