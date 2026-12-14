"""CRC-compatible uniform-completion estimates on the unchanged ordinary polar SCL tree."""

import numpy as np

from paper_soft import RateZeroPolarCode
from baselines.polar import _CRC_POLYNOMIALS, append_crc, polar_transform


class ConfidenceSCL(RateZeroPolarCode):
    def __init__(self, payload_bits, n, crc_bits=16, list_size=128):
        if not crc_bits:
            raise ValueError("This study requires an appended CRC")
        super().__init__(payload_bits, n, crc_bits, list_size)
        self.after = np.cumsum(self.frozen[::-1])[::-1] - self.frozen
        self.info_idx = np.cumsum(~self.frozen)-1
        self.poly = _CRC_POLYNOMIALS[crc_bits]
        self.mask = (1<<crc_bits)-1

    def tree(self, llr, *, observe_branch=None):
        llr = np.asarray(llr,dtype=float)
        if llr.shape != (self.n,) or not np.all(np.isfinite(llr)):
            raise ValueError("Expected one finite LLR per coded chip")
        ln2 = np.log(2.)
        crc_lost, static_lost, crc_upper = [], [], []

        def visit(alpha, metric, start, crc, compatible):
            paths, width = alpha.shape
            if self._rate_zero[(self.n + start)//width]:
                beta = np.zeros((paths,width),np.uint8)
                return beta,metric+np.logaddexp(0.,-alpha).sum(1),np.arange(paths),crc,compatible
            if width == 1:
                scores = (metric[:,None]+np.logaddexp(0.,-alpha*np.array([1.,-1.]))).ravel()
                order = np.argsort(scores,kind="stable")
                keep = order[:self.list_size]
                drop = order[self.list_size:]
                j = self.info_idx[start]
                index = keep//2
                symbols = keep%2
                permitted = compatible[index]
                if j < self.payload_bits:
                    waiting = self.crc_bits
                    feedback = (crc[index]>>(self.crc_bits-1)) ^ symbols
                    next_crc = ((crc[index]<<1)&self.mask) ^ (self.poly*feedback)
                    legal_drop = drop
                else:
                    waiting = self.k-1-j
                    next_crc = crc[index]
                    permitted = permitted & (symbols == ((next_crc>>waiting)&1))
                    legal_drop = drop[compatible[drop//2] & (drop%2 == ((crc[drop//2]>>waiting)&1))]
                log_tail = -np.inf
                if drop.size:
                    drop_mass = np.logaddexp.reduce(-scores[drop])
                    static_lost.append(drop_mass-(self.after[start]+self.crc_bits)*ln2)
                    if legal_drop.size:
                        legal_mass = drop_mass if j<self.payload_bits else np.logaddexp.reduce(-scores[legal_drop])
                        crc_upper.append(legal_mass)
                        log_tail = legal_mass-(self.after[start]+waiting)*ln2
                        crc_lost.append(log_tail)
                if observe_branch is not None:
                    observe_branch(j, keep, legal_drop, scores, log_tail)
                return symbols.astype(np.uint8)[:,None], scores[keep], index, next_crc, permitted
            half = width//2
            a,b = alpha[:,:half],alpha[:,half:]
            left_alpha = np.logaddexp(0.,a+b)-np.logaddexp(a,b)
            left,left_metric,origin,left_crc,left_valid = visit(left_alpha,metric,start,crc,compatible)
            right_alpha = b[origin]+(1.-2.*left)*a[origin]
            right,end_metric,end_origin,end_crc,end_valid = visit(right_alpha,left_metric,start+half,left_crc,left_valid)
            return np.concatenate((left[end_origin]^right,right),axis=1),end_metric,origin[end_origin],end_crc,end_valid

        c,metric,_,_,valid = visit(llr[None,:],np.zeros(1),0,np.zeros(1,dtype=np.int64),np.ones(1,dtype=bool))
        info = polar_transform(c)[:,self.information]
        payloads = info[:,:self.payload_bits]
        if not np.array_equal(np.all(append_crc(payloads,self.crc_bits)==info,axis=1),valid):
            raise RuntimeError("Streaming CRC validation differs from polynomial division")
        ids = np.flatnonzero(valid)
        ids = ids[np.argsort(metric[ids],kind="stable")]
        logs = {"listed": np.logaddexp.reduce(-metric[ids]), "crc_tail": np.logaddexp.reduce(crc_lost),
                "static_tail": np.logaddexp.reduce(static_lost), "compatible_upper": np.logaddexp.reduce(crc_upper)}
        return payloads[ids],metric[ids],logs


def activity_scores(llr, amplitude, variance, unresolved, pattern_count, code, logs, best_metric=None):
    """The two-state surrogate conditions the global Gaussian nuisance identically under target-on and target-off."""
    field = llr/2.
    independent = np.logaddexp(field,-field).sum()-code.n*np.log(2.)-np.dot(amplitude,amplitude)/(2.*variance)
    d = independent+(code.n-code.payload_bits)*np.log(2.)
    prior = np.log(unresolved/(pattern_count-1))
    scores = dict(independent=float(independent))
    for term in ("crc","static"):
        log_unlisted = logs[term+"_tail"]
        logz = np.logaddexp(logs["listed"],log_unlisted)
        denom = np.logaddexp(0.,prior+d+logz)
        scores[term+"_omitted"] = float(prior+d+log_unlisted-denom)
        if best_metric is not None:
            scores[term+"_admit"] = float(prior+d-best_metric-denom)
    if best_metric is not None:
        scores["hard_admit"] = float(-np.logaddexp(0.,-(prior+d-best_metric)))
    return scores
