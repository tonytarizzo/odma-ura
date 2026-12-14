"""Relative mass of unbanked one-for-one swap families on remaining distinct physical cavities."""
from collections import defaultdict
import hashlib
import math
import numpy as np
from scipy.special import logsumexp
from innovation_join import joined_geometry,nonzero_sum


def remainder(values,excluded):
    """Exact product of local sums with every specified full local configuration removed."""
    suffix=np.r_[0.,np.cumsum([logsumexp(x) for x in values[::-1]])][::-1]
    def visit(j,masks):
        if j==len(values):return -np.inf
        denied=defaultdict(list)
        for x in masks:denied[x[j]].append(x)
        free=[v for v in range(len(values[j])) if v not in denied]
        total=logsumexp(values[j][free])+suffix[j+1] if free else -np.inf
        for v,children in denied.items():total=np.logaddexp(total,values[j][v]+visit(j+1,children))
        return total
    return visit(0,excluded)


def select(s,bank,fit,r,previous):
    ids=sorted(fit);m=s.model;v=s.noise_var+(s.k-fit.total())/m.n;words,classes=joined_geometry()
    n=len(ids);ell=np.empty((n,8,64));eligible=np.ones(n,dtype=bool)
    for i,w in enumerate(ids):
        p=m.split(w)[0];ix,phi=bank.atoms[w];z=r[ix]+phi;ell[i]=(2*z*phi/v).reshape(8,64)
        if p in previous:
            hash_llr=hashlib.sha256((2*m.amplitudes[p]*z/v).tobytes()).hexdigest()
            eligible[i]=hash_llr not in previous[p]
    if not eligible.any():return None
    tables=np.empty((n,64,4));zero=np.empty((n,64));local=[];mapping=[]
    for j,cl in enumerate(classes):
        val=(-ell[:,:,j]@cl.reshape(-1,8).T).reshape(n,4,cl.shape[1]);local.append(val)
        tables[:,j]=logsumexp(val,axis=2);zero[:,j]=logsumexp(val[:,0,cl[0].any(axis=1)],axis=1)
        mapping.append([{int(q):x for x,q in enumerate(np.packbits(g.astype(np.uint8),axis=1)[:,0])} for g in cl])
    sectors=np.empty((n,2,2048))
    for h in (0,1):
        a=tables[:,:,2*h];sectors[:,h]=a.sum(axis=1)[:,None]+(tables[:,:,2*h+1]-a)@words.T
    sectors[:,0,0]=nonzero_sum(zero)
    byp=defaultdict(list)
    for w in bank.words:byp[m.split(w)[0]].append(w)
    count=0;G=np.full(n,-np.inf)
    for i,w in enumerate(ids):
        if not eligible[i]:continue
        p,payload=m.split(w);phi=bank.atoms[w][1];known=byp[p];ex=defaultdict(list)
        for other in known:
            if other==w:continue
            a=(payload^m.split(other)[1])>>(m.b-12);h=a&1;t=a>>1
            loc=np.packbits((np.sign(phi)!=np.sign(bank.atoms[other][1])).reshape(8,64),axis=0)[0]
            mask=[mapping[j][2*h+int(words[t,j])][int(field)] for j,field in enumerate(loc)]
            ex[h,t].append(mask)
        for (h,t),masks in ex.items():
            cs=[2*h+int(bit) for bit in words[t]];fields=[local[j][i,group] for j,group in enumerate(cs)]
            if not h and not t:masks.append([mapping[j][0][0] for j in range(64)])
            sectors[i,h,t]=remainder(fields,masks);count+=len(masks)
        G[i]=logsumexp(sectors[i])+math.log(fit[w])+math.log((1<<m.b)-len(known))-math.log((1<<203)-len(known))
    k=int(np.argmax(G))
    return dict(word=ids[k],pattern=m.split(ids[k])[0],maximum=float(G[k]),aggregate=float(logsumexp(G)),existing_corrections=count,
                excluded_cavities=int((~eligible).sum()))


def finite():
    from itertools import product
    rng=np.random.default_rng(426002);n=0
    for _ in range(40):
        vals=[rng.normal(size=x) for x in (3,2,4)]
        possible=list(product(range(3),range(2),range(4)))
        ex=[possible[i] for i in rng.choice(len(possible),rng.integers(0,len(possible)),replace=False)]
        want=logsumexp([sum(a[x] for a,x in zip(vals,u)) for u in possible if u not in ex])
        np.testing.assert_allclose(remainder(vals,ex),want,atol=5e-14);n+=1
    return dict(excluded_product_fixtures=n)
