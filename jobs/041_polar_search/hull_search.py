"""Compute CRC-legal proposals from two actual signed inner SCL lists."""

from collections import Counter
import itertools
import time
import numpy as np

from hull_history import ROOT
from baselines.polar import PolarCode,append_crc
from framework.polar_tractable import integer
from legal_hull_scl import eliminate,equations,constrained
from legal_repair import syndrome


def combine_conditions(a,b,k):
    if a is None or b is None:
        return None
    conditions=[]
    for rules in (a,b):
        for j,(ix,rhs) in rules.items():
            row=np.zeros(k+1,np.uint8);row[ix]=1;row[j]=1;row[-1]=rhs
            conditions.append(row)
    matrix,piv=eliminate(np.array(conditions,np.uint8).reshape(-1,k+1),range(k-1,-1,-1))
    if matrix[len(piv):,-1].any():
        return None
    return {j:(np.flatnonzero(matrix[i,:j]),int(matrix[i,-1])) for i,j in enumerate(piv)}


def feasible(data,rules):
    if rules is None:
        return False
    return all(data[j]==np.bitwise_xor.reduce(data[ix],initial=np.uint8(rhs)) for j,(ix,rhs) in rules.items())


def descriptors(code,rules,truth):
    if rules is None:
        return dict(dim=None,all_equations=None,noncoordinate=None,contains=[])
    b=code.payload_bits
    contains=[]
    for word in truth:
        payload=np.array([int(i) for i in format(word%(1<<b),f'0{b}b')],np.uint8)[None]
        if feasible(append_crc(payload,code.crc_bits)[0],rules):
            contains.append(word)
    return dict(dim=code.k-len(rules),all_equations=len(rules),noncoordinate=sum(len(ix)>0 for ix,r in rules.values()),contains=contains)


def laws(code,now,old,kind):
    if kind=='join':
        return equations(code,np.vstack((now,old)))
    if kind=='meet':
        return combine_conditions(equations(code,now),equations(code,old),code.k)
    return equations(code,now)


def physical_query(model,p,llr,variance,rules):
    code=model.code
    payload,metrics,stats=constrained(code,llr,rules,128)
    if not len(payload):
        return dict(ids=[],best=None,selected=[],branches=0)
    signs=1.-2.*code.encode(payload)
    field=.5*np.einsum('ij,j->i',signs,llr)
    norm=np.logaddexp(.5*llr,-.5*llr).sum()
    if not np.allclose(norm-field,metrics,rtol=0,atol=5e-10):
        raise RuntimeError('Constrained and complete physical metrics disagree')
    loss=model.amplitudes[p]@model.amplitudes[p]/(2*variance)+model.B*np.log(2.)
    ids=[model.word(p,x) for x in payload]
    j=int(np.argmax(field))
    return dict(ids=ids,best=float(field[j]-loss),selected=[ids[j]] if field[j]>loss else [],branches=stats['branches'])


def raw(model,llr,width):
    c=PolarCode(model.code.k,model.code.n,0,width)
    assert np.array_equal(c.information,model.code.information)
    return c.decode_list(llr)[0]


def decode_local(s,p,llr,prev,vold,targets=()):
    model=s.model;code=model.code
    times={}
    def paid(name,fn,*args):
        tic=time.perf_counter()
        out=fn(*args)
        times[name]=time.perf_counter()-tic
        return out
    def run_width(n):
        c=PolarCode(model.b,code.n,code.crc_bits,n)
        return [model.word(p,x) for x in c.decode_list(llr)[0]]
    ordinary={f'o{n}':paid(f'o{n}',run_width,n) for n in (128,384,512,4096)}
    now=paid('raw128',raw,model,llr,128)
    assert ordinary['o128']==[model.word(p,v[:model.b]) for v in now[syndrome(now,model.b,code.crc_bits)==0]]
    deep=paid('raw256',raw,model,llr,256)
    tic=time.perf_counter()
    deep_valid=[model.word(p,v[:model.b]) for v in deep[syndrome(deep,model.b,code.crc_bits)==0]]
    times['raw256']+=time.perf_counter()-tic
    pools={};supports={};cost={}
    def solve(name,a,b=None,kind=None):
        ruletime=time.perf_counter()
        rules=laws(code,a,b,kind)
        rules_secs=time.perf_counter()-ruletime
        pools[name]=paid(name,physical_query,model,p,llr,s.noise_var,rules)
        cost[name]=dict(rules_seconds=rules_secs,beam_seconds=times[name])
        times[name]+=rules_secs
        supports[name]=descriptors(code,rules,targets)
    solve('now',now)
    solve('current256',deep)
    if prev is not None:
        history=paid('old_raw128',raw,model,prev,128)
        scale=paid('scale_raw128',raw,model,llr*(s.noise_var/vold),128)
        solve('old',history)
        for name,pts in [('physical',history),('scale',scale)]:
            solve('join_'+name,now,pts,'join')
            solve('meet_'+name,now,pts,'meet')
        best=max(('now','old'),key=lambda k:float('-inf') if pools[k]['best'] is None else pools[k]['best'])
        pools['two_single']=dict(ids=sorted(set(pools['now']['ids'])|set(pools['old']['ids'])),
                                 selected=pools[best]['selected'],best=pools[best]['best'])
        rawcode=PolarCode(code.k,code.n,0,128)
        nc,pc,join=(equations(rawcode,x) for x in (now,history,np.vstack((now,history))))
        inter=combine_conditions(nc,pc,code.k)
        support_raw={k:descriptors(rawcode,r,()) for k,r in [('now',nc),('old',pc),('join',join),('meet',inter)]}
        dn,do,dj=(code.k-len(x) for x in (nc,pc,join))
        if inter is not None:
            assert code.k-len(inter)==dn+do-dj
        ranks=dict(raw=support_raw,distinct_old_rows=len({x.tobytes() for x in history}-{x.tobytes() for x in now}),
                   rms_numerator=float(np.sqrt(np.mean((llr*s.noise_var-prev*vold)**2))),
                   rms_scalar_control=float(np.sqrt(np.mean((llr-llr*s.noise_var/vold)**2))))
    else:
        for name in ('old','join_physical','join_scale','meet_physical','meet_scale','two_single'):
            pools[name]=pools['now'];supports[name]=supports['now']
        ranks=None
    wide=ordinary['o4096']
    actions={**ordinary}
    for name,query in pools.items():
        n=deep_valid if name=='current256' else ordinary['o128']
        actions[name]=list(dict.fromkeys(n+query['selected']))
        actions['wide_'+name]=list(dict.fromkeys(wide+query['selected']))
    credits={k:times[k] for k in ordinary}
    credits.update(now=times['raw128']+times['now'],current256=times['raw256']+times['current256'])
    for key in ('join_physical','meet_physical','join_scale','meet_scale','old','two_single'):
        if prev is None:
            credits[key]=credits['now']
            continue
        extra=times['scale_raw128'] if key.endswith('scale') else times['old_raw128']
        guided=times['now']+times['old'] if key=='two_single' else times[key]
        credits[key]=times['raw128']+extra+guided
    for key in pools:
        credits['wide_'+key]=times['o4096']+credits[key]
    return dict(ordinary=ordinary,pools=pools,supports=supports,inputs=ranks,times=times,work_components=cost,charged=credits),actions


def finite():
    rng=np.random.default_rng(79242)
    code=PolarCode(4,16,8,16);rawcode=PolarCode(12,16,0,16)
    payload=np.array(list(itertools.product((0,1),repeat=4)),np.uint8)
    legal=append_crc(payload,8)
    for rep in range(80):
        a,b=(rng.integers(2,size=(rng.integers(1,13),12),dtype=np.uint8) for _ in range(2))
        if rep%2:
            a[0]=b[0]=legal[rep%16]
        def span(paths):
            seed=integer(paths[0]);d={seed}
            for word in paths:
                v=integer(word)^seed
                d.update(x^v for x in list(d))
            return d
        aa,bb=span(a),span(b)
        for kind,expected in [('join',span(np.vstack((a,b)))),('meet',aa&bb)]:
            r=laws(code,a,b,kind)
            target={i for i,x in enumerate(legal) if integer(x) in expected}
            assert target=={i for i,x in enumerate(legal) if feasible(x,r)}
            assert len(target)==(0 if r is None else 1<<(code.k-len(r)))
            rawrules=laws(rawcode,a,b,kind)
            assert len(expected)==(0 if rawrules is None else 1<<(code.k-len(rawrules)))
            llr=rng.normal(size=16)
            words,scores,_=constrained(code,llr,r,16)
            cost=np.logaddexp(0.,-(1.-2.*code.encode(payload))*llr).sum(axis=1)
            ordered=sorted(target,key=cost.__getitem__)
            assert [integer(w) for w in words]==ordered
            np.testing.assert_allclose(scores,cost[ordered],atol=1e-10)
    return 160
