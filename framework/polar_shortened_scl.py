"""Binary specialization of exact c[0]=0 support conditioning, with terminal CRC filtering.

The selected code must imply this constant output. Future frozen bits and the remaining CRC
constraints stay relaxed in prefix scoring. Legal full-word scalar metrics retain the original
channel factor; changing the prefix law need not improve a finite beam.
"""

import numpy as np

from baselines.polar import append_crc
from framework.polar_repetition_scl import RepetitionPolarCode, _repetition_update


class ShortenedPolarCode(RepetitionPolarCode):
    def __init__(self, payload_bits, n, crc_bits=16, list_size=128):
        super().__init__(payload_bits, n, crc_bits, list_size)
        if self.frozen[-1] or np.any(self.encode(np.eye(self.payload_bits, dtype=np.uint8))[:, 0]):
            raise ValueError("Require a code with constant output c[0]=0 and an information last input.")

    def decode_list(self, llr):
        llr = np.asarray(llr, dtype=np.float64)
        if llr.shape != (self.n,) or not np.all(np.isfinite(llr)):
            raise ValueError("Expected one finite LLR per coded bit.")
        original_constant = np.logaddexp(0., -llr[0])
        working = llr.copy()
        working[0] = 0.

        def visit(alpha, metrics, start, hard=None):
            width, paths = alpha.shape[1], alpha.shape[0]
            node = (self.n + start) // width
            if width > 1 and self._rate_zero[node]:
                if hard is not None:
                    raise AssertionError("A right-spine node cannot be rate-zero when the final input is information.")
                bits = np.zeros((paths, width), dtype=np.uint8)
                return bits, bits, metrics + np.logaddexp(0., -alpha).sum(axis=1), np.arange(paths)
            if width > 1 and self._repetition[node]:
                if hard is None:
                    return _repetition_update(alpha, metrics, self.list_size)
                updated = metrics + np.logaddexp(0., -(1. - 2. * hard[:, None]) * alpha[:, 1:]).sum(axis=1)
                chosen = np.argsort(updated, kind="stable")[:self.list_size]
                beta = np.broadcast_to(hard[chosen, None], (len(chosen), width)).copy()
                u = np.zeros_like(beta)
                u[:, -1] = hard[chosen]
                return beta, u, updated[chosen], chosen
            if width == 1:
                if hard is not None:
                    if self.frozen[start]:
                        raise AssertionError("The only hard input must be the final information leaf.")
                    chosen = np.argsort(metrics, kind="stable")[:self.list_size]
                    bits = hard[chosen, None]
                    return bits, bits, metrics[chosen], chosen
                if self.frozen[start]:
                    bits = np.zeros((paths, 1), dtype=np.uint8)
                    return bits, bits, metrics + np.logaddexp(0., -alpha[:, 0]), np.arange(paths)
                both = metrics[:, None] + np.logaddexp(0., -alpha * np.array([1., -1.]))
                chosen = np.argsort(both.ravel(), kind="stable")[:self.list_size]
                bits = (chosen % 2).astype(np.uint8)[:, None]
                return bits, bits, both.ravel()[chosen], chosen // 2
            half = width // 2
            a, b = alpha[:, :half], alpha[:, half:]
            f = np.logaddexp(0., a + b) - np.logaddexp(a, b)
            if hard is not None:
                f[:, 0] = (1. - 2. * hard) * b[:, 0]
            left, left_u, left_metrics, origins = visit(f, metrics, start)
            a, b = a[origins], b[origins]
            right_alpha = b + (1. - 2. * left) * a
            right_hard = None
            if hard is not None:
                right_hard = hard[origins] ^ left[:, 0]
                right_alpha[:, 0] = 0.
            right, right_u, final_metrics, right_origins = visit(right_alpha, left_metrics, start + half, right_hard)
            beta = np.concatenate((left[right_origins] ^ right, right), axis=1)
            u = np.concatenate((left_u[right_origins], right_u), axis=1)
            return beta, u, final_metrics, origins[right_origins]

        _, u, metrics, _ = visit(working[None, :], np.zeros(1), 0, np.zeros(1, dtype=np.uint8))
        data = u[:, self.information]
        payload = data[:, :self.payload_bits]
        valid = np.all(append_crc(payload, self.crc_bits) == data, axis=1)
        selected = np.flatnonzero(valid)
        selected = selected[np.argsort(metrics[selected], kind="stable")]
        return payload[selected], metrics[selected] + original_constant
