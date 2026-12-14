"""Joint donor and recipient search for a sparse one-copy transfer across ODMA placements."""
from collections import Counter
import hashlib
import math
import numpy as np

from innovation_dual import CountBank, PolarCode, added, cavity_query, logcosh, support_completion, two_raw


def column_sums(fields,fixed):
    terms=logcosh(fields)
    terms[:,fixed]=fields[:,fixed]
    return terms.sum(axis=1)


def all_pairs(m,r,atoms,fitted,v):
    """Return the scores of all directed (old ID,new placement) transfers under the independent-sign guide."""
    fixed=np.asarray(m.keys,dtype=object)==0
    linear=m.positions.ravel()
    starts=np.empty(m.n+1,dtype=np.int64);starts[0]=0;starts[1:]=np.cumsum(np.bincount(linear,minlength=m.n))
    order=np.argsort(linear,kind='stable').astype(np.int32)
    field=m.amplitudes*r[m.positions]/v
    base=column_sums(field,fixed)-(m.amplitudes*m.amplitudes).sum(1)/(2*v)
    tab=np.empty((len(fitted),m.p));ids=sorted(fitted)
    for j,w in enumerate(ids):
        ix,phi=atoms[w];d=fitted[w];old=m.split(w)[0]
        counts=starts[ix+1]-starts[ix];which=np.repeat(np.arange(len(ix)),counts)
        offsets=starts[ix]-np.cumsum(counts)+counts
        flat=order[np.arange(int(counts.sum()))+offsets[which]]
        q,ch=np.divmod(flat,field.shape[1])
        oldfield=field[q,ch]
        change=m.amplitudes[q,ch]*phi[which]/v
        corr=logcosh(oldfield+change)-logcosh(oldfield)
        corr[fixed[ch]]=change[fixed[ch]]
        tab[j]=math.log(d)-(r[ix]@phi+.5*(phi@phi))/v+base+np.bincount(q,weights=corr,minlength=m.p)
        tab[j,old]=-np.inf
    return ids,tab


def queries(s,bank,fitted,previous):
    m=s.model;r=s.y-bank.matrix@bank.vector(fitted);h=s.k-fitted.total();v=s.noise_var+h/m.n
    ids,table=all_pairs(m,r,bank.atoms,fitted,v)
    j,q=np.unravel_index(np.argmax(table),table.shape);w=ids[j];q=int(q)
    ix,phi=bank.atoms[w];z=r.copy();z[ix]+=phi
    a=m.amplitudes[q];idx=m.positions[q]
    restored=(q,2*a*z[idx]/v)
    unchanged=(q,2*a*r[idx]/v)
    magnitude=np.abs(r[m.positions]).sum(axis=1)
    for prev in previous:
        p=prev['pattern'];llr,_=cavity_query(s,fitted,r,p)
        if hashlib.sha256(llr.tobytes()).hexdigest()==prev['llr_sha256']:magnitude[p]=-np.inf
    p=int(np.argmax(magnitude));llr,_=cavity_query(s,fitted,r,p)
    return dict(exchange=restored,no_restore=unchanged,ordinary=(p,llr)),dict(donor=w,recipient=q,old=m.split(w)[0],
        overlaps=int(np.intersect1d(ix,idx).size),score=float(table[j,q]),next_gap=float(table[j,q]-np.partition(table.ravel(),-2)[-2]))


def issue(s,bank,fitted,query,code):
    p,llr=query
    payloads,_=code.decode_list(llr)
    ids=[s.model.word(p,x) for x in payloads]
    ctx=CountBank(s,bank.words);fit=added(ctx,fitted,ids)
    out,_=support_completion(s,fit,ctx.words)
    return out,ctx.words,ids


def run(scenario):
    base,meta=two_raw(scenario)
    s=scenario;m=s.model
    fitted=Counter(dict(meta['cancellation_action']))
    if not fitted:return base,dict(base=meta,offered=None)
    bank=CountBank(s,meta['bank']);qs,info=queries(s,bank,fitted,meta['terminal_queries'])
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096)
    assert np.array_equal(code.information,m.code.information)
    out,words,ids=issue(s,bank,fitted,qs['exchange'],code)
    return dict(out),dict(base=meta,transfer=info,ids=ids,bank=words)
