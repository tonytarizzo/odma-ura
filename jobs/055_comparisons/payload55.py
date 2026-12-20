"""Variable payload version of the 100-bit pilot receiver. Keep the completed 054 source immutable."""
from collections import Counter
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from common import Frame, draws, pack, s, suffix
import paper


@lru_cache
def code(bits):
    # TS 38.212 Table 5.3.1.2-1. Extend or trim the same 101 channels used by 054.
    info = paper.INFO
    if bits==64:
        info = np.setdiff1d(info,[952,495,703,935,978,883,762,503,925,878,735,993,885,939,994,980,926,764,
                                 941,967,886,831,947,507,889,984,751,942,996,971,890,509,949,973,1000,892])
    if bits==128:
        info = np.union1d(info,[945,966,755,859,940,830,911,871,639,888,479,946,750,969,
                                508,861,757,970,919,875,862,758,948,977,923,972,761,877])
    if len(info)!=bits+1:
        raise ValueError("Unsupported payload")
    c = paper.PolarCode(bits-15,512,16,128)
    c.n,c.information,c.frozen = 1024,info,np.ones(1024,bool)
    c.frozen[info] = False
    return c


def data(b,labels,c):
    p = [w>>c.payload_bits for w in labels]
    x = 1.-2.*c.encode(suffix(labels,c.payload_bits))
    symbols = (x[:,::2]+1j*x[:,1::2])/np.sqrt(2.)*np.sqrt((1.-b.fraction)/512)
    return csr_matrix((symbols.ravel(),b.data[p].ravel(),np.arange(len(p)+1)*512),shape=(len(p),b.n-b.span))


def decode(llr,c):
    buf,cost = np.empty((128,1024),np.uint8),np.empty(128)
    count = s.f.fast_scl.wide(np.ascontiguousarray(llr,float),c.frozen.view(np.uint8),1024,128,1,buf,cost)
    paths = buf[:count,c.information]
    syndrome = s.f.fast_scl._syndromes(c.payload_bits,16)
    ok = np.flatnonzero(np.bitwise_xor.reduce(paths*syndrome,axis=1)==0)
    if len(ok):
        return pack(paths[ok[cost[ok].argmin()],:c.payload_bits])


def run(scenario,*,bits):
    b,y,k,n0 = scenario.bank,scenario.y,scenario.known_k,scenario.n0
    c = code(bits)
    p,h = paper.detect(b,y[:b.span],k,n0,int(np.ceil(k/10)))
    detected = p.tolist()
    residual,answers,rounds = y.copy(),[],[]
    factor = paper.soft_factor(b,n0,"single")
    for step in range(50):
        if not len(p):
            break
        a = paper.pilot_matrix(b,p)
        if step:
            h = paper.ridge(a,residual[:b.span],n0)
        added = []
        for j,prefix in enumerate(p):
            z = (residual[b.span+b.data[prefix]]@h[j].conj())*factor
            decoded = decode(z.view(float),c)
            if decoded is not None:
                answers.append((int(prefix)<<c.payload_bits)|decoded)
                added.append(j)
        rounds.append((len(p),len(added)))
        if not added:
            break
        x = np.vstack((a[:,added],data(b,answers[-len(added):],c).toarray().T))
        residual -= x@paper.ridge(x,residual,n0)
        p = np.delete(p,added)
    return Counter(answers),dict(detected=detected,rounds=rounds)


def decision(b,seed,k,db,bits,m):
    words,h,z = draws(seed,k,bits,b.n,m)
    n0 = 10**(-db/10)/bits
    p = np.array([w>>(bits-15) for w in words])
    y = np.sqrt(n0/2)*z
    y[:b.span] += paper.pilot_matrix(b,p)@h
    y[b.span:] += data(b,words,code(bits)).T@h
    t = perf_counter()
    out,meta = run(Frame(b,y,n0,k),bits=bits)
    first = list(out)[:meta["rounds"][0][1]]
    return sorted(out),dict(seconds=perf_counter()-t,detected=len(set(p)&set(meta["detected"])),
                            first=len(set(first)&set(words)),passes=len(meta["rounds"]))
