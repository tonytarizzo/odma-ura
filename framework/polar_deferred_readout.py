"""Native repetition SCL with exact CRC and payload readout from the root codeword."""

import numpy as np

from baselines.polar import append_crc, polar_transform
from framework.polar_repetition_scl import RepetitionPolarCode


def _syndrome_table(information, payload_bits, crc_bits):
    crc_basis = append_crc(np.eye(payload_bits, dtype=np.uint8), crc_bits)[:, payload_bits:]
    columns = np.vstack((crc_basis, np.eye(crc_bits, dtype=np.uint8)))
    packed = (columns @ (1 << np.arange(crc_bits - 1, -1, -1))).astype(np.uint16)
    # Solve F[I,I] S = H. F[i,j] is one iff j is a binary submask of i.
    for row, index in enumerate(information):
        lower = (information[:row] & index) == information[:row]
        packed[row] ^= np.bitwise_xor.reduce(packed[:row][lower], initial=np.uint16(0))
    groups = np.pad(packed, (0, -len(packed) % 8)).reshape(-1, 1, 8)
    byte_bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
    return np.bitwise_xor.reduce(groups * byte_bits, axis=2)


class DeferredReadoutPolarCode(RepetitionPolarCode):
    def __init__(self, payload_bits, n, crc_bits=16, list_size=128):
        super().__init__(payload_bits, n, crc_bits, list_size)
        self._syndromes = _syndrome_table(self.information, self.payload_bits, self.crc_bits) if self.crc_bits else None

    def _readout(self, beta, metrics):
        if self._syndromes is None:
            selected = np.arange(len(metrics))
        else:
            packed = np.packbits(beta[:, self.information], axis=1)
            syndrome = np.bitwise_xor.reduce(self._syndromes[np.arange(packed.shape[1]), packed], axis=1)
            selected = np.flatnonzero(syndrome == 0)
        selected = selected[np.argsort(metrics[selected], kind="stable")]
        if not len(selected):
            return np.empty((0, self.payload_bits), dtype=np.uint8), metrics[selected]
        data = polar_transform(beta[selected])[:, self.information[:self.payload_bits]]
        return np.ascontiguousarray(data), metrics[selected]

    def decode_list(self, llr):
        llr = np.asarray(llr, dtype=np.float64)
        if llr.shape != (self.n,) or not np.all(np.isfinite(llr)):
            raise ValueError("Expected one finite LLR per coded bit.")

        def visit(alpha, metrics, start):
            width, paths = alpha.shape[1], alpha.shape[0]
            if width > 1 and self._rate_zero[(self.n + start) // width]:
                beta = np.zeros((paths, width), dtype=np.uint8)
                return beta, metrics + np.logaddexp(0., -alpha).sum(axis=1), np.arange(paths)
            if width > 1 and self._repetition[(self.n + start) // width]:
                both = np.empty((len(metrics), 2), dtype=np.float64)
                both[:, 0] = metrics + np.logaddexp(0., -alpha).sum(axis=1)
                both[:, 1] = metrics + np.logaddexp(0., alpha).sum(axis=1)
                chosen = np.argsort(both.ravel(), kind="stable")[:self.list_size]
                bits = (chosen % 2).astype(np.uint8)
                beta = np.broadcast_to(bits[:, None], (len(bits), width)).copy()
                return beta, both.ravel()[chosen], chosen // 2
            if width == 1:
                if self.frozen[start]:
                    bits = np.zeros((paths, 1), dtype=np.uint8)
                    return bits, metrics + np.logaddexp(0.0, -alpha[:, 0]), np.arange(paths)
                both = metrics[:, None] + np.logaddexp(0.0, -alpha * np.array([1.0, -1.0]))
                chosen = np.argsort(both.ravel(), kind="stable")[:self.list_size]
                bits = (chosen % 2).astype(np.uint8)[:, None]
                return bits, both.ravel()[chosen], chosen // 2
            half = width // 2
            a, b = alpha[:, :half], alpha[:, half:]
            f = np.logaddexp(0.0, a + b) - np.logaddexp(a, b)
            left, left_metrics, origins = visit(f, metrics, start)
            a, b = a[origins], b[origins]
            right_alpha = b + (1.0 - 2.0 * left) * a
            right, final_metrics, right_origins = visit(right_alpha, left_metrics, start + half)
            beta = np.concatenate((left[right_origins] ^ right, right), axis=1)
            return beta, final_metrics, origins[right_origins]

        beta, metrics, _ = visit(llr[None, :], np.zeros(1), 0)
        return self._readout(beta, metrics)
