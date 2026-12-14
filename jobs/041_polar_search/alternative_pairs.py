"""Signed observations of every multiply represented parity using disjoint within-parity pairs."""
from collections import Counter
from itertools import product
import time
import numpy as np
from alternative_join import equations,parameterize,projected,joined,selected_image


def virtual(keys,fields):
    left,right=np.triu_indices(len(keys),1)
    a,b=fields[left],fields[right]
    # Exact binary check-node LLR on two independent observed signs.
    soft=np.logaddexp(0.,a+b)-np.logaddexp(a,b)
    table={}
    for i,j,val in zip(left,right,soft,strict=True):
        d=keys[i]^keys[j]
        if d in table:
            table[d][0]+=val; table[d][1]+=1
        else: table[d]=[val,1]
    all_fields={q:float(v) for q,v in zip(keys,fields,strict=True)}
    repeated=0
    for d,(total,count) in table.items():
        if count>=2: repeated+=1
        if count>=2 or d in all_fields: all_fields[d]=all_fields.get(d,0.)+total
    nums=sorted(all_fields)
    return nums,np.array([all_fields[k] for k in nums]),dict(disjoint_pairs=len(soft),distinct_pair_characters=len(table),
        pair_characters_repeated=repeated,max_pair_representations=max((v[1] for v in table.values()),default=0))


def prepare(code,llr,paths):
    rules=equations(code,paths)
    if rules is None: return None
    a,b=parameterize(code,rules)
    physical=projected(code,a,b,llr,24)
    keys,fields,stats=virtual(physical['keys'],physical['fields'])
    if not len(b):
        enhanced=physical.copy()
    else:
        sel,cols,inv=selected_image(keys,abs(fields),len(b),min(24,len(keys)-len(b)))
        order=sorted(range(len(sel)),key=lambda j:(-abs(fields[sel[j]]),keys[sel[j]]))
        enhanced=dict(keys=keys,fields=fields,sel=sel,columns=cols,inv=inv,sides=(np.array(order[::2],int),np.array(order[1::2],int)))
    original=set(physical['keys'])
    stats.update(dimension=len(b),virtual_count=len(keys)-len(original),basis_virtual=sum(
        enhanced['keys'][j] not in original for j in enhanced['sel'][:len(b)]))
    return a,b,physical,enhanced,stats,rules


def candidates(code,llr,plan):
    a,b,_,enhanced,stats,_=plan
    z,meta=joined(enhanced,3,131072)
    payload=((z@b)&1)^a
    scores=np.empty(len(payload))
    for i in range(0,len(payload),512):
        x=code.encode(payload[i:i+512])
        scores[i:i+512]=.5*np.einsum('ij,j->i',1.-2.*x,llr,optimize=False)
    return payload,scores,dict(**stats,**meta)


def observed_errors(code,plan,targets):
    a,b,direct,enhanced,_,rules=plan
    free=[j for j in range(code.k) if j not in rules]
    from baselines.polar import append_crc
    out=[]
    for payload in targets:
        stream=append_crc(payload,code.crc_bits)
        z=stream[free]
        if not np.array_equal(((z@b)&1)^a,payload): continue
        mask=sum(int(v)<<j for j,v in enumerate(z))
        row={}
        for key,pr in (('direct',direct),('pair',enhanced)):
            values=[(mask&pr['keys'][i]).bit_count()&1 for i in pr['sel']]
            errors=np.array(values)!=np.array(pr['fields'][pr['sel']]<0)
            row[key]=[int(errors[s].sum()) for s in pr['sides']]
        out.append(row)
    return out


def finite():
    # Observe the unordered orientation within each pair, together with the pair magnitudes.
    # Sum the exact conditional density over all orientation flips. Products here use only fixed sufficient LLRs.
    rng=np.random.default_rng(416053); n=3; keys=list(range(1,8))
    cases=0
    for _ in range(8):
        fields=rng.uniform(-2,2,7)
        expanded,soft,_=virtual(keys,fields)
        single=dict(zip(keys,fields,strict=True))
        for d in expanded:
            pairs=[(i,i^d) for i in keys if i<(i^d) and (i^d) in single]
            assert len({k for pair in pairs for k in pair})==2*len(pairs)
            weights=[0.,0.]
            for word in range(1<<n):
                bit=(word&d).bit_count()%2
                coeff=lambda i:(-1)**((i&word).bit_count()%2)
                weight=np.exp(.5*coeff(d)*single[d])
                for x,y in pairs:
                    t=(coeff(x)*single[x]+coeff(y)*single[y])/2
                    weight*=np.exp(t)+np.exp(-t)
                weights[bit]+=weight
            np.testing.assert_allclose(np.log(weights[0]/weights[1]),soft[expanded.index(d)],atol=1e-11);cases+=1
    return cases


if __name__=='__main__':
    print(finite())
