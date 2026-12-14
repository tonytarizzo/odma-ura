"""Min-plus polar prefix proposals with the original frozen layout and terminal CRC filter.

Prefix metrics minimize over unconstrained future inputs; they are not prefix probabilities.
Returned complete-word metrics restore the common scalar-channel constant. Future frozen/CRC
constraints and multiuser dependence are not supplied by this relaxation.
"""

import numpy as np

from baselines.polar import append_crc
from framework.polar_repetition_scl import RepetitionPolarCode


class MaxLogPolarCode(RepetitionPolarCode):
    def decode_list(self, llr):
        llr = np.asarray(llr, dtype=np.float64)
        if llr.shape != (self.n,) or not np.all(np.isfinite(llr)):
            raise ValueError("Expected one finite LLR per coded bit")

        def visit(alpha, metrics, start):
            width, paths = alpha.shape[1], len(metrics)
            if width > 1 and self._rate_zero[(self.n + start) // width]:
                bits = np.zeros((paths, width), dtype=np.uint8)
                return bits, bits, metrics + np.maximum(0., -alpha).sum(1), np.arange(paths)
            if width > 1 and self._repetition[(self.n + start) // width]:
                both = metrics[:, None] + np.stack((np.maximum(0., -alpha).sum(1), np.maximum(0., alpha).sum(1)), axis=1)
                chosen = np.argsort(both.ravel(), kind="stable")[:self.list_size]
                bits = (chosen % 2).astype(np.uint8)
                beta = np.broadcast_to(bits[:, None], (len(bits), width)).copy()
                u = np.zeros_like(beta)
                u[:, -1] = bits
                return beta, u, both.ravel()[chosen], chosen // 2
            if width == 1:
                if self.frozen[start]:
                    bits = np.zeros((paths, 1), dtype=np.uint8)
                    return bits, bits, metrics + np.maximum(0., -alpha[:, 0]), np.arange(paths)
                both = metrics[:, None] + np.maximum(0., -alpha * np.array([1., -1.]))
                chosen = np.argsort(both.ravel(), kind="stable")[:self.list_size]
                bits = (chosen % 2).astype(np.uint8)[:, None]
                return bits, bits, both.ravel()[chosen], chosen // 2
            half = width // 2
            a, b = alpha[:, :half], alpha[:, half:]
            f = np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
            left, left_u, left_metric, origins = visit(f, metrics, start)
            a, b = a[origins], b[origins]
            right, right_u, final, right_origins = visit(b + (1. - 2. * left) * a, left_metric, start + half)
            beta = np.concatenate((left[right_origins] ^ right, right), axis=1)
            u = np.concatenate((left_u[right_origins], right_u), axis=1)
            return beta, u, final, origins[right_origins]

        _, u, energy, _ = visit(llr[None, :], np.zeros(1), 0)
        data = u[:, self.information]
        payload = data[:, :self.payload_bits]
        valid = np.all(append_crc(payload, self.crc_bits) == data, axis=1)
        selected = np.flatnonzero(valid)
        selected = selected[np.argsort(energy[selected], kind="stable")]
        metrics = energy[selected] + np.logaddexp(0., -np.abs(llr)).sum()
        if not np.isfinite(metrics).all():
            raise FloatingPointError("Nonfinite completed min-plus metric")
        return payload[selected], metrics
