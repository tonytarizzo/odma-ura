"""Rerank native placements by the exact sparse score change upon cancellation."""
import hashlib
import math
import time

import numpy as np
from scipy.sparse import csr_matrix

from native_serial import OnlineMoments


class MagnitudeQueue:
    def __init__(self, pos, n):
        p, width = pos.shape
        rows = np.arange(p+1, dtype=np.int32)*width
        pattern_incidence = csr_matrix((np.ones(pos.size,dtype=np.uint8),pos.ravel().astype(np.int32,copy=False),rows),shape=(p,n))
        self.inverse = pattern_incidence.tocsc()

    def start(self, r, pos):
        self.score = np.abs(r[pos]).sum(axis=1)
        self.visited = np.zeros(len(pos),dtype=bool)

    def next(self):
        p = int(np.argmax(self.score))
        if self.visited[p]:
            raise ValueError("Placement queue exhausted")
        self.visited[p] = True
        self.score[p] = -np.inf
        return p

    def update(self, at, delta):
        ptr = self.inverse.indptr
        lengths = ptr[at+1]-ptr[at]
        ends = np.cumsum(lengths)
        look = np.arange(ends[-1])+np.repeat(ptr[at]-(ends-lengths),lengths)
        patterns = self.inverse.indices[look]
        self.score += np.bincount(patterns,weights=np.repeat(delta,lengths),minlength=len(self.score))


def native(s, first_only=False, *, folded=False):
    start=time.perf_counter()
    m=s.model; r=s.y.copy(); accepted={}; ids=set(); rounds=[]; calls=high_rounds=0
    constant=np.array(m.keys,dtype=object)==0
    queue=None; build=updates=0.
    for step in range(1 if first_only else 30):
        h=s.k-len(accepted)
        if h==0: break
        density=m.code.n/m.n
        high=h>1 and (density==1 or -(h-1)*math.log1p(-density)>=math.log(2.))
        high_rounds+=int(high)
        if high:
            if queue is None:
                t=time.perf_counter()
                if folded:
                    from folded_queue import FoldedQueue
                    queue=FoldedQueue(m.positions,m.n)
                else:
                    queue=MagnitudeQueue(m.positions,m.n)
                build=time.perf_counter()-t
            moments=OnlineMoments(m.positions,m.amplitudes,constant,m.n,r,s.noise_var,h)
            if folded:queue.set_moments(moments)
            else:queue.start(r,m.positions)
        else:
            queue_order=iter(np.argsort(-np.abs(r[m.positions]).sum(axis=1),kind="stable"))
        current=[]
        for _ in range(min(h+5,m.p)):
            p=queue.next() if high else int(next(queue_order))
            at=m.positions[p]
            llr=moments.llr(p) if high else 2*m.amplitudes[p]*r[at]/(s.noise_var+(h-1)/m.n)
            payloads,_=m.code.decode_list(llr); calls+=1
            valid=[m.word(p,u) for u in payloads]; ids.update(valid)
            if valid and valid[0] not in accepted:
                w=valid[0];accepted[w]=step;current.append(w)
                if high:
                    _,x=m.symbols(w); old=r[at]
                    r[at]=old-x
                    t=time.perf_counter()
                    if folded:queue.replace(at,old,r[at])
                    else:queue.update(at,np.abs(r[at])-np.abs(old))
                    updates+=time.perf_counter()-t
                    moments.identify(p)
                if len(accepted)==s.k: break
        rounds.append(len(current))
        if not current: break
        if not high:
            for w in current:
                p,x=m.symbols(w);r[m.positions[p]]-=x
    return accepted,dict(calls=calls,rounds=rounds,held_rounds=high_rounds,seconds=time.perf_counter()-start,
                         queue_build_seconds=build,queue_update_seconds=updates,valid_ids=sorted(ids),
                         residual_sha256=hashlib.sha256(r.tobytes()).hexdigest())
