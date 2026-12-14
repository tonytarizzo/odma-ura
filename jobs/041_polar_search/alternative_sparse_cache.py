"""Keep unfiltered inner paths from the first paid ordinary128 call in each continuation sweep."""
import copy
from collections import Counter
import time
import numpy as np
from baselines.polar import PolarCode, append_crc
from framework.polar_count_feedback import continue_feedback, support_completion
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import PolarScenario
from rollback_frames import native
from rollback_progressive import progressive
from alternative_receiver import inner


class Capture:
    def __init__(self):
        self.saved = {}
        self.arm = True
        self.seconds = 0.
        self.lookups = self.hits = self.captures = 0

    def factory(self, *args):
        code = CapturingCode(*args)
        code.capture = self
        return code

    def reset(self, row):
        started = time.perf_counter()
        if 'sweep_complete' in row:
            self.arm = True
        self.seconds += time.perf_counter() - started

    def save(self, llr, data, metrics, selected):
        start = time.perf_counter()
        self.arm = False
        order = np.argsort(metrics, kind='stable')
        self.saved[llr.tobytes()] = np.packbits(data[order], axis=1), data[selected].copy()
        self.captures += 1
        self.seconds += time.perf_counter() - start

    def query(self, s, p, llr):
        self.lookups += 1
        got = self.saved.get(llr.tobytes())
        if got is None:
            return inner(s, p, llr)
        self.hits += 1
        packed, valid = got
        paths = np.unpackbits(packed, axis=1)[:, :s.model.code.k]
        return paths, [s.model.word(p, v[:s.model.b]) for v in valid]

    def stats(self):
        return dict(captures=self.captures, hits=self.hits, lookups=self.lookups, capture_seconds=self.seconds,
                    bytes=sum(len(k)+p.nbytes+v.nbytes for k,(p,v) in self.saved.items()))


class CapturingCode(PolarCode):
    # The ordinary f/g recursion below matches baselines.polar.PolarCode.decode_list. Recompute no subtree to expose the leaves.
    def decode_list(self, llr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """CRC-valid payload candidates in increasing path metric; empty means CRC failure."""
        if not self.capture.arm:
            return super().decode_list(llr)
        llr = np.asarray(llr, dtype=np.float64)
        if llr.shape != (self.n,) or not np.all(np.isfinite(llr)):
            raise ValueError("Expected one finite LLR per coded bit.")

        def visit(alpha, metrics, start):
            width, paths = alpha.shape[1], alpha.shape[0]
            if width == 1:
                if self.frozen[start]:
                    bits = np.zeros((paths, 1), dtype=np.uint8)
                    return bits, bits, metrics + np.logaddexp(0.0, -alpha[:, 0]), np.arange(paths)
                both = metrics[:, None] + np.logaddexp(0.0, -alpha * np.array([1.0, -1.0]))
                chosen = np.argsort(both.ravel(), kind="stable")[:self.list_size]
                bits = (chosen % 2).astype(np.uint8)[:, None]
                return bits, bits, both.ravel()[chosen], chosen // 2
            half = width // 2
            a, b = alpha[:, :half], alpha[:, half:]
            f = np.logaddexp(0.0, a + b) - np.logaddexp(a, b)
            left, left_u, left_metrics, origins = visit(f, metrics, start)
            a, b = a[origins], b[origins]
            right_alpha = b + (1.0 - 2.0 * left) * a
            right, right_u, final_metrics, right_origins = visit(right_alpha, left_metrics, start + half)
            beta = np.concatenate((left[right_origins] ^ right, right), axis=1)
            u = np.concatenate((left_u[right_origins], right_u), axis=1)
            return beta, u, final_metrics, origins[right_origins]

        _, u, metrics, _ = visit(llr[None, :], np.zeros(1), 0)
        data = u[:, self.information]
        payload = data[:, :self.payload_bits]
        valid = np.all(append_crc(payload, self.crc_bits) == data, axis=1)
        selected = np.flatnonzero(valid)
        selected = selected[np.argsort(metrics[selected], kind="stable")]
        self.capture.save(llr, data, metrics, selected)
        return payload[selected], metrics[selected]


def prefix(s):
    start=time.perf_counter()
    code=s.model.code
    if type(code) is not PolarCode or code.list_size!=128 or s.model.p<32:
        raise ValueError('Require original polar128 count-growth model')
    m=copy.copy(s.model);m.code=RepetitionPolarCode(m.b,code.n,code.crc_bits,128)
    if not np.array_equal(m.code.information,code.information):
        raise ValueError('Inconsistent repetition-code layout')
    base=PolarScenario(m,s.y,s.k,s.noise_var,s.sampling)
    accepted,native_meta=native(base)
    init,fresh,batches,rollback_seconds=progressive(base,list(accepted),native_meta['valid_ids'],'ungated',code_factory=PolarCode)
    ids=set(native_meta['valid_ids']).union(fresh,init)
    t=time.perf_counter(); capture=Capture(); capture.seconds=time.perf_counter()-t
    fit,bank,detail=continue_feedback(base,init,ids,memoize=True,code_factory=capture.factory,progress=capture.reset,
                                     progress_extra_sweep=True,count_growth=True)
    if not detail['complete']:
        raise ValueError('Count-growth stage incomplete')
    action,comp=support_completion(base,fit,bank)
    old=dict(native=native_meta,rollback_action=sorted(init.items()),rollback_batches=batches,base_bank=sorted(ids),
             cancellation_action=sorted(fit.items()),bank=sorted(bank),continuation=detail,support_completion=comp,
             action=sorted(action.items()),complete=detail['complete'],total_seconds=time.perf_counter()-start)
    return dict(action),old,capture
