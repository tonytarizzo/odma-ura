"""One future frozen-input parity in exact positive graded polar prefix sums.

Other future frozen/CRC constraints remain relaxed. The changed finite-list policy is not
beam-dominant; returned metrics restore the original scalar-channel likelihood.
"""

import numpy as np

from baselines.polar import append_crc
from framework.polar_repetition_scl import RepetitionPolarCode


def _xor_product(a, b):
    return np.stack((np.logaddexp(a[..., 0] + b[..., 0], a[..., 1] + b[..., 1]),
                     np.logaddexp(a[..., 0] + b[..., 1], a[..., 1] + b[..., 0])), axis=-1)


def _parity_product(values):
    """Balanced positive product; the final two entries are the total parity grades."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-2] == 0:
        result = np.full(values.shape[:-2] + (2,), -np.inf)
        result[..., 0] = 0.
        return result
    while values.shape[-2] > 1:
        paired = values.shape[-2] // 2 * 2
        combined = _xor_product(values[..., :paired:2, :], values[..., 1:paired:2, :])
        values = np.concatenate((combined, values[..., -1:, :]), axis=-2) if paired < values.shape[-2] else combined
    return values[..., 0, :]


def _normalize(message):
    scale = np.max(message, axis=(-2, -1), keepdims=True)
    # A structurally null factor remains null; it never becomes a fabricated probability law.
    return message - np.where(np.isfinite(scale), scale, 0.)


def _graded_f(a, b):
    zero = np.logaddexp(_xor_product(a[..., 0, :], b[..., 0, :]), _xor_product(a[..., 1, :], b[..., 1, :]))
    one = np.logaddexp(_xor_product(a[..., 1, :], b[..., 0, :]), _xor_product(a[..., 0, :], b[..., 1, :]))
    return _normalize(np.stack((zero, one), axis=-2))


def _graded_g(a, b, left):
    zero = np.where(left[..., None] == 0, a[..., 0, :], a[..., 1, :])
    one = np.where(left[..., None] == 0, a[..., 1, :], a[..., 0, :])
    return _normalize(np.stack((_xor_product(zero, b[..., 0, :]), _xor_product(one, b[..., 1, :])), axis=-2))


def _constituent_masses(alpha):
    denominator = _parity_product(np.logaddexp(alpha[..., 0, :], alpha[..., 1, :]))[..., 0]
    zero = _parity_product(alpha[..., 0, :])[..., 0]
    one = _parity_product(alpha[..., 1, :])[..., 0]
    return denominator, np.stack((zero, one), axis=-1)


def _select(metrics, denominator, numerators, frozen, list_size):
    parents = np.flatnonzero(np.isfinite(denominator))
    if frozen:
        parents = parents[np.isfinite(numerators[parents, 0])]
        return parents, np.zeros(len(parents), dtype=np.uint8), metrics[parents] + denominator[parents] - numerators[parents, 0]
    costs = metrics[parents, None] + denominator[parents, None] - numerators[parents]
    available = np.flatnonzero(np.isfinite(costs.ravel()))
    chosen = available[np.argsort(costs.ravel()[available], kind='stable')[:list_size]]
    return parents[chosen // 2], (chosen % 2).astype(np.uint8), costs.ravel()[chosen]


class ParityPolarCode(RepetitionPolarCode):
    def __init__(self, payload_bits, n, crc_bits=16, list_size=128, *, check_index=399):
        super().__init__(payload_bits, n, crc_bits, list_size)
        if not isinstance(check_index, (int, np.integer)) or isinstance(check_index, (bool, np.bool_)):
            raise ValueError('Require an integer frozen-input check index.')
        self.check_index = int(check_index)
        if not 0 <= self.check_index < self.n or not self.frozen[self.check_index]:
            raise ValueError('Require a selected frozen-input check index inside the code.')
        coordinates = np.arange(self.n)
        self.parity_check = ((coordinates & self.check_index) == self.check_index).astype(np.uint8)
        self.parity_support = np.flatnonzero(self.parity_check)
        generator = self.encode(np.eye(self.payload_bits, dtype=np.uint8))
        if np.any(generator[:, self.parity_support].sum(axis=1) % 2):
            raise ValueError('Selected parity is not a consequence of the actual CRC/polar code.')
        self.last_metadata = None

    def decode_list(self, llr):
        llr = np.asarray(llr, dtype=np.float64)
        if llr.shape != (self.n,) or not np.all(np.isfinite(llr)):
            raise ValueError('Expected one finite LLR per coded bit.')
        if np.max(np.abs(llr)) > np.finfo(np.float64).max / (8*self.n):
            raise ValueError('Finite LLRs exceed the safe accumulated log-mass range.')
        weights = np.stack((-np.logaddexp(0., -llr), -np.logaddexp(0., llr)), axis=-1)
        root_log_mass = float(_parity_product(weights[self.parity_support])[0])
        if not np.isfinite(root_log_mass):
            raise ArithmeticError('The selected parity has no finite positive root mass.')
        factors = np.full((1, self.n, 2, 2), -np.inf)
        factors[0, :, 0, 0] = weights[:, 0]
        factors[0, np.arange(self.n), 1, self.parity_check] = weights[:, 1]
        stats = dict(check_index=self.check_index, parity_support=self.parity_support.tolist(), root_log_mass=root_log_mass,
            f_calls=0, f_factor_updates=0, g_calls=0, g_factor_updates=0, normalized_factors=0,
            rate_zero_nodes=0, rate_zero_paths=0, rate_zero_factor_updates=0,
            repetition_nodes=0, repetition_paths=0, repetition_factor_updates=0,
            excluded_zero_parents=0, excluded_zero_children=0, maximum_paths=1)

        def select(alpha, metrics, frozen, constituent=False):
            if constituent:
                denominator, numerators = _constituent_masses(alpha)
            else:
                numerators = alpha[:, 0, :, 0]
                denominator = np.logaddexp(numerators[:, 0], numerators[:, 1])
            valid = np.isfinite(denominator)
            stats['excluded_zero_parents'] += int(np.count_nonzero(~valid))
            considered = numerators[valid, :1] if frozen else numerators[valid]
            stats['excluded_zero_children'] += int(np.count_nonzero(~np.isfinite(considered)))
            return _select(metrics, denominator, numerators, frozen, self.list_size)

        def visit(alpha, metrics, start):
            paths, width = alpha.shape[:2]
            stats['maximum_paths'] = max(stats['maximum_paths'], paths)
            if paths == 0:
                bits = np.empty((0, width), dtype=np.uint8)
                return bits, bits, metrics, np.empty(0, dtype=np.int64)
            node = (self.n + start) // width
            if width > 1 and self._rate_zero[node]:
                stats['rate_zero_nodes'] += 1
                stats['rate_zero_paths'] += paths
                stats['rate_zero_factor_updates'] += paths*width
                origins, _, updated = select(alpha, metrics, True, True)
                bits = np.zeros((len(origins), width), dtype=np.uint8)
                return bits, bits, updated, origins
            if width > 1 and self._repetition[node]:
                stats['repetition_nodes'] += 1
                stats['repetition_paths'] += paths
                stats['repetition_factor_updates'] += paths*width
                origins, chosen, updated = select(alpha, metrics, False, True)
                beta = np.broadcast_to(chosen[:, None], (len(chosen), width)).copy()
                u = np.zeros_like(beta)
                u[:, -1] = chosen
                return beta, u, updated, origins
            if width == 1:
                origins, chosen, updated = select(alpha, metrics, bool(self.frozen[start]))
                bits = chosen[:, None]
                return bits, bits, updated, origins
            half = width // 2
            a, b = alpha[:, :half], alpha[:, half:]
            stats['f_calls'] += 1
            stats['f_factor_updates'] += paths*half
            stats['normalized_factors'] += paths*half
            left, left_u, left_metrics, origins = visit(_graded_f(a, b), metrics, start)
            a, b = a[origins], b[origins]
            stats['g_calls'] += 1
            stats['g_factor_updates'] += len(origins)*half
            stats['normalized_factors'] += len(origins)*half
            right, right_u, updated, right_origins = visit(_graded_g(a, b, left), left_metrics, start+half)
            beta = np.concatenate((left[right_origins] ^ right, right), axis=1)
            u = np.concatenate((left_u[right_origins], right_u), axis=1)
            return beta, u, updated, origins[right_origins]

        _, u, metrics, _ = visit(factors, np.zeros(1), 0)
        data = u[:, self.information]
        payloads = data[:, :self.payload_bits]
        valid = np.all(append_crc(payloads, self.crc_bits) == data, axis=1)
        selected = np.flatnonzero(valid)
        selected = selected[np.argsort(metrics[selected], kind='stable')]
        restored = metrics[selected] - root_log_mass
        if not np.all(np.isfinite(restored)):
            raise ArithmeticError('Nonfinite restored scalar-channel metric.')
        stats['paths_before_crc'] = len(payloads)
        stats['returned_candidates'] = len(selected)
        self.last_metadata = stats
        return payloads[selected], restored
