"""Matched K250 transmitters and observation-only full receiver calls for Job 045."""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'jobs/044_polar_matched'), str(ROOT / 'jobs/042_polar_combinations')]
import physical
import paper_soft
import tin_control
import transfer
from baselines.odma_polar import ODMAPolarBaseline

ARMS = ('complex_native', 'shortlist_native', 'transfer38', 'soft')
POWERS = ('equal', 'three')


def setup(seed, power):
    start = time.perf_counter()
    if power == 'three':
        model = physical.geometry(seed)
    elif power == 'equal':
        block = ODMAPolarBaseline(100, 30000, seed, prefix_bits=14, code_length=256, crc_bits=16, list_size=128,
                                  power_levels=(1.,), detector_slack=5, max_iterations=30)
        amps = np.full(block.positions.shape, 1 / np.sqrt(block.code_length))
        model = transfer.make_model(block.polar, block.positions, amps, block.n)
    else:
        raise ValueError(f'Unknown power policy {power}')
    return model, time.perf_counter() - start


def observe(model, seed, cdb):
    if type(cdb) is not int:
        raise ValueError('Expected integer hundredths of a dB')
    return physical.frame(model, seed, cdb / 100)


def run_arm(name, scenario, imag):
    if name in ('complex_native', 'shortlist_native'):
        receiver = physical.native if name == 'complex_native' else tin_control.shortlist_native
        counts, meta = receiver(scenario, imag)
        work = {'128': meta['calls']}
        rounds = meta['rounds']
    elif name == 'transfer38':
        counts, meta = transfer.run(scenario)
        if not meta['complete']:
            raise RuntimeError('DEC-38 transfer did not complete its declared count-fit steps')
        rounds = meta['native']['rounds']
        work = {'128': meta['native']['calls'] + meta['continuation']['actual_scl_calls'],
                '512': sum(len(batch['patterns']) for batch in meta['rollback_batches']),
                '4096': len(meta['terminal_queries']) + int(meta['rate_challenge']['issued'])}
    elif name == 'soft':
        counts, meta = paper_soft.run(scenario, full_user=True)
        soft = meta['soft']
        if meta['native'] is not None or len(soft['patterns']) != scenario.k:
            raise RuntimeError('Expected the full observation-selected soft receiver with K distinct placements')
        rounds = [r['crc_frozen_pass'] for r in soft['rounds']]
        work = {'64': sum(r['scl64_calls'] for r in soft['rounds'])}
    else:
        raise ValueError(f'Unknown Job 045 receiver {name}')
    if any(type(w) is not int or not 0 <= w < 1 << scenario.model.B or type(c) is not int or c < 1 for w, c in counts.items()):
        raise ValueError('Expected positive integer counts of complete legal messages')
    if sum(counts.values()) > scenario.k:
        raise ValueError('Output exceeds known activity')
    return counts, dict(calls=sum(work.values()), calls_by_width=work, rounds=rounds)
