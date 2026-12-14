"""Physical-chip equalities as causal constraints in the original polar/CRC code."""

import itertools
import math
import time
import numpy as np

from hull_search import equations,eliminate,feasible,physical_query,raw,descriptors
from baselines.polar import PolarCode,append_crc
from framework.polar_tractable import integer
from legal_repair import syndrome

LOG_MAJORITY=math.log(2.)


class ChipRows:
    def __init__(self,code):
        self.code=code
        self.inner=PolarCode(code.k,code.n,0,128)
        if not np.array_equal(self.inner.information,code.information):
            raise ValueError('Inner and original polar layouts disagree')
        self.generator=self.inner.encode(np.eye(code.k,dtype=np.uint8)).T.copy()
        self.legal=code.encode(np.eye(code.payload_bits,dtype=np.uint8)).T.copy()
        self.keys=[integer(g) for g in self.legal]
        parity=append_crc(np.eye(code.payload_bits,dtype=np.uint8),code.crc_bits)[:,code.payload_bits:]
        self.crc=np.pad(np.c_[parity.T,np.eye(code.crc_bits,dtype=np.uint8)],[(0,0),(0,1)])

    def rules(self,selected,values,crc=True):
        a=np.column_stack((self.generator[selected],values)).astype(np.uint8)
        if crc:
            a=np.vstack((a,self.crc))
        rows,piv=eliminate(a,range(self.code.k-1,-1,-1))
        if rows[len(piv):,-1].any():
            return None
        return {j:(np.flatnonzero(rows[i,:j]),int(rows[i,-1])) for i,j in enumerate(piv)}


def independent_rows(keys,order,cost=None,count=None):
    pivots={};selected=[];total=0.
    for i in order:
        if count is not None and len(selected)==count:
            break
        x=keys[i]
        while x and x.bit_length() in pivots:
            x^=pivots[x.bit_length()]
        if not x:
            continue
        if cost is not None and total+cost[i]>LOG_MAJORITY:
            break
        pivots[x.bit_length()]=x
        selected.append(int(i))
        if cost is not None:
            total+=cost[i]
    return np.asarray(selected,dtype=int),total


def local(s,p,llr,mats,targets=()):
    model=s.model;code=model.code;times={};support={};pools={};details={}
    def paid(name,fn,*args):
        t=time.perf_counter()
        v=fn(*args)
        times[name]=time.perf_counter()-t
        return v
    def native(n):
        c=PolarCode(model.b,code.n,code.crc_bits,n)
        return [model.word(p,x) for x in c.decode_list(llr)[0]]
    ordinary={f'o{n}':paid(f'o{n}',native,n) for n in (128,256,512,4096)}
    now=paid('raw128',raw,model,llr,128)
    assert ordinary['o128']==[model.word(p,v[:model.b]) for v in now[syndrome(now,model.b,code.crc_bits)==0]]
    def chips():
        out=mats.inner.encode(now)
        selected=np.flatnonzero(np.all(out==out[0],axis=0))
        values=out[0,selected]
        return mats.rules(selected,values),selected,values
    def majority():
        cost=np.logaddexp(0.,-np.abs(llr))
        chosen,neglog=independent_rows(mats.keys,np.argsort(-np.abs(llr),kind='stable'),cost)
        hard=(llr[chosen]<0).astype(np.uint8)
        return mats.rules(chosen,hard),chosen,hard,neglog
    def coordinate(n):
        chosen,_=independent_rows(mats.keys,range(len(llr)),count=n)
        hard=(llr[chosen]<0).astype(np.uint8)
        return mats.rules(chosen,hard),chosen,hard
    full=paid('rule_full',equations,code,now)
    crc=paid('rule_crc',equations,code)
    ch,selected,values=paid('rule_chips',chips)
    maj,j,hard,mass=paid('rule_majority',majority)
    co,k,khard=paid('rule_coordinate',coordinate,len(j))
    assert maj is not None and co is not None and code.k-len(maj)==code.k-len(co)==model.b-len(j)
    for name,rules in [('crc',crc),('full',full),('chips',ch),('majority',maj),('coordinate',co)]:
        support[name]=descriptors(code,rules,targets)
        pools[name]=paid('beam_'+name,physical_query,model,p,llr,s.noise_var,rules)
    raw_rules=mats.rules(selected,values,crc=False)
    assert raw_rules is not None
    details.update(unanimous_chips=len(selected),unanimous_raw_rank=len(raw_rules),selected_majority=j.tolist(),hard=hard.tolist(),
                   selected_majority_mass=math.exp(-mass),selected_control=k.tolist(),unanimous_positions=selected.tolist(),
                   unanimous_values=values.tolist())
    assert set(support['full']['contains'])<=set(support['chips']['contains'])
    if full is not None:
        assert ch is not None and len(full)>=len(ch)
    arms=dict(ordinary)
    charges={k:times[k] for k in ordinary}
    for name,pool in pools.items():
        guided=times['rule_'+name]+times['beam_'+name]
        if name in ('full','chips'):
            guided+=times['raw128']
        if name=='coordinate':
            guided+=times['rule_majority'] # target rank is observation-dependent
        add=pool['selected']
        arms[name]=add;charges[name]=guided
        arms['narrow_'+name]=list(dict.fromkeys(ordinary['o128']+add))
        charges['narrow_'+name]=guided+(0 if name in ('chips','full') else times['o128'])
        arms['wide_'+name]=list(dict.fromkeys(ordinary['o4096']+add))
        charges['wide_'+name]=guided+times['o4096']
    return dict(ordinary=ordinary,pools=pools,supports=support,details=details,times=times,charged=charges),arms


def finite():
    rng=np.random.default_rng(959013);oracle=0
    code=PolarCode(4,16,8,16);m=ChipRows(code)
    words=np.asarray(list(itertools.product((0,1),repeat=4)),np.uint8)
    encoded=code.encode(words);data=append_crc(words,8)
    # Small magnitude-only observations under an arbitrary, correlated source on three signs.
    signs=np.asarray(list(itertools.product((-1.,1.),repeat=3)))
    for _ in range(32):
        amp=rng.uniform(.1,1.,3);mag=rng.uniform(.01,1.2,3);v=rng.uniform(.2,1.5)
        priors=rng.random(8);priors[[1,3,4]]=0.;priors/=priors.sum()
        mass=np.zeros(8)
        for s,prior in zip(signs,priors):
            likelihood=np.exp(-(((signs*mag-s*amp)**2).sum(axis=1))/(2*v))
            for z,like in zip(signs,likelihood):
                mass[integer(z!=s)]+=prior*like
        q=1/(1+np.exp(2*mag*amp/v))
        analytic=np.array([np.prod(np.where(e,q,1-q)) for e in itertools.product((False,True),repeat=3)])
        np.testing.assert_allclose(mass/mass.sum(),analytic,atol=1e-14)
        indices=rng.choice(16,8,replace=False)
        l=rng.normal(0,2.8,8);cost=np.logaddexp(0.,-abs(l))
        keys=[m.keys[i] for i in indices];ch,loss=independent_rows(keys,np.argsort(-abs(l),kind='stable'),cost)
        choices=[]
        for mask in itertools.product((False,True),repeat=8):
            j=np.flatnonzero(mask);out,_=independent_rows(keys,j)
            if len(out)==len(j) and cost[j].sum()<=LOG_MAJORITY:
                choices.append(len(j))
        assert len(ch)==max(choices)
        eq=m.rules(indices[ch],(l[ch]<0).astype(np.uint8))
        inside=np.all(encoded[:,indices[ch]]==(l[ch]<0),axis=1)
        assert eq is not None and np.array_equal(inside,np.array([feasible(x,eq) for x in data]))
        leaves=rng.integers(2,size=(8,12),dtype=np.uint8);leaves[0]=data[0]
        inner=m.inner.encode(leaves);idx=np.flatnonzero(np.all(inner==inner[0],axis=0))
        chip=m.rules(idx,inner[0,idx]);full=equations(code,leaves)
        assert all(not feasible(w,full) or feasible(w,chip) for w in data)
        oracle+=int(np.any(~inside))
    assert oracle>0
    return dict(sign_law=32,exhaustive_matroid=32,legal_cells=32)
