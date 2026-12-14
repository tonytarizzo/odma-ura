"""Procedural square-root two-user likelihood tensor train; conditional diagnostic, not a URA receiver."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.linalg import svd
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, integer

WALSH = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])


def right_canonical(cores):
    for j in range(len(cores) - 1, 0, -1):
        left, physical, right = cores[j].shape
        q, r = np.linalg.qr(cores[j].reshape(left, physical * right).T, mode='reduced')
        cores[j] = q.T.reshape(q.shape[1], physical, right)
        cores[j - 1] = np.einsum('aib,bc->aic', cores[j - 1], r.T)


class PairAmplitude:
    def __init__(self, payload_bits, rank):
        if payload_bits < 1 or rank < 1:
            raise ValueError('Require positive payload size and rank cap')
        self.b, self.rank = int(payload_bits), int(rank)
        self.cores = [np.full((1, 4, 1), .5) for _ in range(self.b)]
        self.log_scale, self.log_error = 0., -math.inf
        self.work = Counter()

    def update(self, first_key, second_key, log_gate):
        """Multiply by one square-root likelihood using its exact four-character expansion, then round."""
        if min(first_key, second_key) < 0 or max(first_key, second_key) >= 1 << self.b:
            raise ValueError('Character outside payload domain')
        log_gate = np.asarray(log_gate, dtype=float)
        if log_gate.shape != (4,) or not np.isfinite(log_gate).all():
            raise ValueError('Require four finite log square-root likelihoods')
        shift = float(log_gate.max())
        coefficients = WALSH @ np.exp(log_gate - shift) / 4
        combined = Counter()
        for keys, value in zip(((0, 0), (first_key, 0), (0, second_key), (first_key, second_key)), coefficients):
            combined[keys] += float(value)
        terms = [(keys, value) for keys, value in combined.items() if value != 0]
        count = len(terms)
        grown = []
        for j, core in enumerate(self.cores):
            left, _, right = core.shape
            target = np.zeros((left if j == 0 else count * left, 4, right if j == self.b - 1 else count * right))
            for t, ((g, h), coefficient) in enumerate(terms):
                index = ((g >> (self.b - j - 1)) & 1) + 2 * ((h >> (self.b - j - 1)) & 1)
                block = core * WALSH[index][None, :, None] * (coefficient if j == 0 else 1)
                ls = slice(None) if j == 0 else slice(t * left, (t + 1) * left)
                rs = slice(None) if j == self.b - 1 else slice(t * right, (t + 1) * right)
                target[ls, :, rs] += block
            grown.append(target)
        self.cores = grown
        self.work['gate_terms'] += count
        self.work['peak_expanded_entries'] = max(self.work['peak_expanded_entries'], sum(c.size for c in grown))
        right_canonical(self.cores)
        discarded_squared = 0.
        for j in range(self.b - 1):
            left, _, right = self.cores[j].shape
            # The divide-and-conquer driver failed on a saved finite, nearly rank-deficient large-case matrix.
            u, s, vh = svd(self.cores[j].reshape(4 * left, right), full_matrices=False, lapack_driver='gesvd')
            keep = min(self.rank, len(s))
            discarded_squared += float(s[keep:] @ s[keep:])
            self.cores[j] = u[:, :keep].reshape(left, 4, keep)
            self.cores[j + 1] = np.einsum('ab,bic->aic', s[:keep, None] * vh[:keep], self.cores[j + 1])
            self.work['svd_calls'] += 1
            self.work['svd_entries'] += 4 * left * right
        norm = float(np.linalg.norm(self.cores[-1]))
        if norm <= 0 or not math.isfinite(norm):
            raise FloatingPointError('Rounded amplitude has invalid norm')
        self.cores[-1] /= norm
        delta = math.sqrt(discarded_squared)
        self.log_error = float(np.logaddexp(self.log_error, math.log(delta) if delta else -math.inf) - math.log(norm))
        self.log_scale += shift + math.log(norm)
        self.work['updates'] += 1
        self.work['qr_calls'] += self.b - 1
        self.work['retained_entries'] = sum(c.size for c in self.cores)
        return dict(discarded_norm=delta, normalization=norm, log_amplitude_error=self.log_error)

    def mass(self, masks=None):
        if masks is None:
            masks = np.ones((self.b, 4))
        masks = np.asarray(masks, dtype=float)
        if masks.shape != (self.b, 4):
            raise ValueError('Expected one four-symbol mask per payload bit')
        state = np.ones((1, 1))
        for core, mask in zip(self.cores, masks):
            following = np.zeros((core.shape[2], core.shape[2]))
            for x in range(4):
                if mask[x]:
                    following += mask[x] * (core[:, x, :].T @ state @ core[:, x, :])
            state = following
        return float(state[0, 0])

    def tails(self, word):
        if word < 0 or word >= 1 << self.b:
            raise ValueError('Word outside payload domain')
        first = np.array([((np.arange(4) >> 1) == bit) for bit in bits(word, self.b)])
        second = np.array([((np.arange(4) & 1) == bit) for bit in bits(word, self.b)])
        diagonal = self.mass(first & second)
        return np.array([self.mass(first) + self.mass(second) - diagonal, diagonal]) / self.mass()

    def beam(self, width):
        if width < 1:
            raise ValueError('Require positive joint-prefix width')
        cores = [core.copy() for core in self.cores]
        right_canonical(cores)
        paths = [(1., 0, 0, np.ones(1))]
        expansions = 0
        for core in cores:
            following = []
            for _, a, b, vector in paths:
                for x in range(4):
                    v = vector @ core[:, x, :]
                    following.append((float(v @ v), (a << 1) | (x >> 1), (b << 1) | (x & 1), v))
            expansions += len(following)
            paths = sorted(following, key=lambda item: (-item[0], item[1], item[2]))[:width]
        return [(a, b, probability) for probability, a, b, _ in paths], dict(expansions=expansions)

    def table(self, max_bits=8):
        """Exhaustive audit only; never used to construct, query selected tails, or search the train."""
        if self.b > max_bits:
            raise ValueError('Full-table audit exceeds explicit payload cap')
        values = self.cores[0][0]
        for core in self.cores[1:]:
            values = np.tensordot(values, core, axes=(-1, 0))
        tensor = values[..., 0].reshape((2, 2) * self.b)
        order = list(range(0, 2 * self.b, 2)) + list(range(1, 2 * self.b, 2))
        return tensor.transpose(order).reshape(1 << self.b, 1 << self.b)


def count_tails(probability):
    diagonal = probability.diagonal()
    return np.column_stack((probability.sum(0) + probability.sum(1) - diagonal, diagonal))


def action(tails):
    selected, counts = [], Counter()
    for _ in range(2):
        word = max(range(len(tails)), key=lambda w: tails[w, counts[w]] if counts[w] < 2 else -math.inf)
        selected.append((word, counts[word]))
        counts[word] += 1
    return selected


def compare(exact, approximate, truth):
    approximate = approximate / approximate.sum()
    exact_tails, approximate_tails = count_tails(exact), count_tails(approximate)
    optimal = sum(exact_tails[w, k] for w, k in action(exact_tails))
    achieved = sum(exact_tails[w, k] for w, k in action(approximate_tails))
    groups = []
    size = len(exact)
    for depth in range(1, size.bit_length()):
        labels = np.arange(size) >> (size.bit_length() - 1 - depth)
        low, high = np.minimum(labels[:, None], labels[None, :]), np.maximum(labels[:, None], labels[None, :])
        indices = (low * (1 << depth) + high).ravel()
        e = np.bincount(indices, weights=exact.ravel(), minlength=1 << (2 * depth))
        a = np.bincount(indices, weights=approximate.ravel(), minlength=len(e))
        x, y = sorted(labels[list(truth)])
        index = x * (1 << depth) + y
        erank, arank = int(1 + np.count_nonzero(e > e[index] + 1e-12)), int(1 + np.count_nonzero(a > a[index] + 1e-12))
        groups.append(dict(depth=depth, tv=float(np.abs(e - a).sum() / 2), exact_truth_rank=erank,
                           approximate_truth_rank=arank, extra_loss_at_32=erank <= 32 < arank))
    return dict(tv=float(np.abs(exact - approximate).sum() / 2), tail_max_error=float(np.max(abs(exact_tails - approximate_tails))),
        count_action_regret=float((optimal - achieved) / 2), swap_tv=float(np.abs(approximate - approximate.T).sum() / 2), groups=groups)


def panel(out, variance_offset=0.):
    if not math.isfinite(variance_offset) or variance_offset < 0:
        raise ValueError('Require a finite nonnegative added Gaussian variance')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'sources').mkdir()
    files = [Path(__file__), ROOT / 'tests/polar_pair_amplitude_test.py', ROOT / 'baselines/polar.py']
    input_files = []
    for seed in (3202, 3203):
        folder = ROOT / f'jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{seed}'
        input_files.extend([folder / 'encoder.npz', *(folder / f'inputs/iid_K26_EbN0{snr}.npz' for snr in (4, 10))])
    design = dict(scope='Known common pattern and exactly two IID users; synthetic observations, original balanced encoder.',
        seeds=[3202, 3203], patterns=[0, 17], snrs=[4, 10], frames=4, ranks=[1, 2, 4, 8, 16, 32],
        prefixes=[8, 16, 24, 32], random_seed=55119, payload_bits=6, code_length=32, crc_bits=8, beam_width=32,
        noise='Archived B14 EbN0 physical variance plus stated synthetic Gaussian variance; not six-bit EbN0.',
        variance_offset=variance_offset,
        controls='Full-table exact prefixes; product of exact user marginals; top32/128 unordered prefix states.',
        continuation='Exact remaining likelihood applied to approximate prefix, reference-only oracle continuation.',
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        input_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files})
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
    for path in files:
        shutil.copy2(path, out / 'sources' / path.name)
    code = PolarCode(6, 32, 8)
    keys = [integer(row) for row in code.encode(np.eye(6, dtype=np.uint8)).T]
    words = np.array([bits(w, 6) for w in range(64)])
    signs = 1 - 2 * code.encode(words).astype(int)
    cases = 0
    with (out / 'cases.jsonl').open('x') as handle:
        for seed in design['seeds']:
            folder = ROOT / f'jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{seed}'
            with np.load(folder / 'encoder.npz') as data:
                amplitudes = data['amplitudes'].copy()
            for pattern in design['patterns']:
                amp = amplitudes[pattern]
                for snr in design['snrs']:
                    with np.load(folder / f'inputs/iid_K26_EbN0{snr}.npz') as data:
                        variance = float(data['noise_var']) + variance_offset
                    for frame in range(design['frames']):
                        rng = np.random.default_rng(np.random.SeedSequence([55119, seed, pattern, snr, frame]))
                        truth = tuple(map(int, rng.integers(64, size=2)))
                        y = amp * signs[list(truth)].sum(0) + rng.normal(0, math.sqrt(variance), 32)
                        start = time.perf_counter()
                        channel = -.5 * (np.log(2 * math.pi * variance) +
                            (y[None, None, :] - amp * (signs[:, None, :] + signs[None, :, :])) ** 2 / variance)
                        full = channel.sum(2)
                        exact_final = np.exp(full - logsumexp(full))
                        reference_seconds = time.perf_counter() - start
                        record = dict(seed=seed, pattern=pattern, snr=snr, frame=frame, truth=truth, y=y.tolist(), variance=variance,
                            exact_log_evidence=float(logsumexp(full) - math.log(4096)), reference_seconds=reference_seconds,
                            reference_channel_entries=channel.size, arms=[])
                        exact_prefixes = {}
                        for prefix in design['prefixes']:
                            prefix_log = channel[:, :, :prefix].sum(2)
                            exact = np.exp(prefix_log - logsumexp(prefix_log))
                            remainder = channel[:, :, prefix:].sum(2)
                            future = np.exp(remainder - remainder.max())
                            exact_prefixes[prefix] = (exact, future)
                            controls = {'marginal_product': exact.sum(1)[:, None] * exact.sum(0)[None, :]}
                            ordered = sorted(((exact[a, b] + (exact[b, a] if a != b else 0), a, b)
                                              for a in range(64) for b in range(a, 64)), reverse=True)
                            for budget in (32, 128):
                                mask = np.zeros((64, 64))
                                for _, a, b in ordered[:budget]:
                                    mask[a, b] = mask[b, a] = 1
                                controls[f'top{budget}_unordered'] = exact * mask
                            for name, probability in controls.items():
                                record['arms'].append(dict(name=name, prefix=prefix,
                                    current=compare(exact, probability, truth), continued=compare(exact_final, probability * future, truth)))
                        for rank in design['ranks']:
                            engine = PairAmplitude(6, rank)
                            construction_seconds = 0.
                            for j in range(32):
                                log_gate = -.25 * (math.log(2 * math.pi * variance) +
                                    (y[j] - amp[j] * np.array([2., 0., 0., -2.])) ** 2 / variance)
                                start = time.perf_counter()
                                engine.update(keys[j], keys[j], log_gate)
                                construction_seconds += time.perf_counter() - start
                                if j + 1 not in exact_prefixes:
                                    continue
                                exact, future = exact_prefixes[j + 1]
                                audit_start = time.perf_counter()
                                probability = engine.table() ** 2
                                current, continued = compare(exact, probability, truth), compare(exact_final, probability * future, truth)
                                audit_seconds = time.perf_counter() - audit_start
                                beam_start = time.perf_counter()
                                beam, beam_work = engine.beam(32)
                                beam_seconds = time.perf_counter() - beam_start
                                pairs = {tuple(sorted((a, b))) for a, b, _ in beam}
                                arm = dict(name=f'tt{rank}', prefix=j + 1, current=current, continued=continued,
                                    construction_seconds=construction_seconds, audit_seconds=audit_seconds, beam_seconds=beam_seconds,
                                    work=dict(engine.work), beam_work=beam_work, truth_in_beam=tuple(sorted(truth)) in pairs,
                                    beam_exact_final_mass=float(sum(exact_final[a, b] + (exact_final[b, a] if a != b else 0) for a, b in pairs)),
                                    log_evidence=2 * engine.log_scale, log_amplitude_error=None if engine.log_error == -math.inf else engine.log_error,
                                    tv_error_bound=min(1., math.exp(min(0., engine.log_error))), formal_numerical_certificate=False)
                                record['arms'].append(arm)
                        handle.write(json.dumps(record, allow_nan=False) + '\n')
                        handle.flush()
                        cases += 1
                        print(dict(cases=cases, seed=seed, pattern=pattern, snr=snr, frame=frame), flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', cases=cases)) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variance-offset', type=float, default=0.)
    args = parser.parse_args()
    panel(args.out, args.variance_offset)
