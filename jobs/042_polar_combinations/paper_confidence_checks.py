"""Enumerate every suffix of each discarded prefix for a small CRC/polar code, then test the physical odds."""

import itertools
import json

import numpy as np

from paper_confidence import ConfidenceSCL, activity_scores
from baselines.polar import append_crc, polar_transform


def brute(code, llr):
    u = np.array(list(itertools.product((0,1),repeat=code.n)),np.uint8)
    c = polar_transform(u)
    data = u[:,code.information]
    legal = np.all(u[:,code.frozen]==0,axis=1) & np.all(data==append_crc(data[:,:code.payload_bits],code.crc_bits),axis=1)
    q = np.exp(-np.logaddexp(0.,-(1.-2.*c)*llr).sum(1))
    groups = [np.arange(len(u))]
    crc_tail = static_tail = upper = 0.
    for i in range(code.n):
        children = [v[u[v,i]==b] for v in groups for b in ((0,) if code.frozen[i] else (0,1))]
        children.sort(key=lambda v: -q[v].sum())
        for v in children[code.list_size:]:
            mass = q[v].sum()
            crc_tail += mass*legal[v].mean()
            static_tail += mass * 2.**(-int(code.frozen[i+1:].sum())-code.crc_bits)
            if np.any(legal[v]):
                upper += mass
        groups = children[:code.list_size]
    seen = np.concatenate(groups)
    entries = seen[legal[seen]]
    entries = entries[np.argsort(-q[entries],kind="stable")]
    return dict(legal_q=q[legal], selected=data[entries,:code.payload_bits], pm=-np.log(q[entries]),
                masses=np.array([q[entries].sum(),crc_tail,static_tail,upper]))


def main():
    rr = np.random.default_rng(420312)
    error = odds_error = 0.
    count = 0
    raw_error = []
    for k in (1,2,3):
        for width in (1,2,4,128):
            code = ConfidenceSCL(k,8,4,width)
            for _ in range(6):
                llr = rr.normal(0.,3.,8)
                payload,metric,logs = code.tree(llr)
                ref = brute(code,llr)
                masses = np.array([np.exp(logs[s]) for s in ("listed","crc_tail","static_tail","compatible_upper")])
                np.testing.assert_array_equal(payload,ref["selected"])
                np.testing.assert_allclose(metric,ref["pm"],rtol=0,atol=2e-13)
                np.testing.assert_allclose(masses,ref["masses"],rtol=0,atol=2e-13)
                error = max(error,max(abs(masses-ref["masses"])))
                true = sum(ref["legal_q"])
                assert masses[0]-1e-13 <= true <= masses[0]+masses[3]+1e-13
                assert masses[0]+masses[1] <= masses[0]+masses[3]+1e-13
                if width==128:
                    amp = np.ones(code.n)/np.sqrt(code.n)
                    v, p, h = .3, 8, 2
                    actual = activity_scores(llr,amp,v,h,p,code,logs,metric[0])
                    words = np.array(list(itertools.product((0,1),repeat=k)),np.uint8)
                    x = amp*(1.-2.*code.encode(words))
                    y = llr*v/(2*amp)
                    active = np.exp(-np.sum((y-x)**2,axis=1)/(2*v))
                    absent = np.exp(-np.dot(y,y)/(2*v))
                    prior = h/(p-1)
                    target_id = np.flatnonzero(np.all(words==payload[0],axis=1))[0]
                    post = prior*active[target_id]/(absent*len(words)+prior*active.sum())
                    odds_error = max(odds_error,abs(post-np.exp(actual["crc_admit"])))
                    np.testing.assert_allclose(np.exp(actual["crc_admit"]),post,rtol=0,atol=2e-13)
                else:
                    raw_error.append(abs(np.log(max(masses[0]+masses[1],np.finfo(float).tiny))-np.log(true)))
                count+=1
    print(json.dumps(dict(conditional_cases=count,max_mass_error=float(error),max_packet_odds_error=float(odds_error),
                          largest_bounded_width_log_error=float(max(raw_error)))))


if __name__ == "__main__":
    main()
