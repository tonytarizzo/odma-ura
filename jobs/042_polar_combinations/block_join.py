"""Walsh synthesis across global sectors, exact two-check XOR contraction within a four-column block."""
from functools import lru_cache
from itertools import product
import math
import numpy as np
from scipy.special import logsumexp

from framework.polar_sector_challenge import walsh
from baselines.polar import PolarCode

XOR=np.arange(4)[:,None]^np.arange(4)[None,:]


def character_plan(forms):
    """Express local linear labels in independent original global characters."""
    pivot={};basis=[];coords=[]
    for form in forms:
        key=form;idx=0
        while key:
            j=key.bit_length()-1
            if j not in pivot:
                extra=1<<len(basis);pivot[j]=(key,idx^extra);basis.append(form);idx=extra
                break
            key0,val=pivot[j];key^=key0;idx^=val
        coords.append(idx)
    characters=[0]
    for key in basis:characters+=[x^key for x in characters]
    tags=np.array([[(v&key).bit_count()%2 for key in coords] for v in range(1<<len(basis))],int)
    return np.array(characters),tags


class BlockProjection:
    def __init__(self,G,e,lanes=8):
        b,n=G.shape;self.b=b;self.early=e;self.lanes=lanes
        width=n//lanes
        if width%4:raise ValueError("Require four equal groups of columns")
        raw=G.reshape(b,lanes,width)
        packed=np.packbits(raw,axis=1)[:,0,:]
        self.blocks=[];future_rank=0;all_global=[]
        for g in range(width//4):
            js=[g+i*(width//4) for i in range(4)];local=[];available=[];rhs=[];coset_masks=[]
            for j in js:
                future={0}
                for x0 in packed[e:,j]:
                    x=int(x0)
                    if x not in future:future.update([y^x for y in future])
                future_rank+=len(future).bit_length()-1
                phase=[0];label={x:0 for x in future}
                for x0 in packed[:e,j]:
                    x=int(x0)
                    if x not in label:
                        size=len(phase);label.update({z^x:k+size for z,k in list(label.items())});phase+=[z^x for z in phase]
                forms=[sum(((label[int(z)]>>t)&1)<<k for k,z in enumerate(packed[:e,j])) for t in range(len(phase).bit_length()-1)]
                coset_masks.append(forms);all_global+=forms
                groups=np.array([sorted(z^p for z in future) for p in phase],dtype=np.uint8)
                chips=np.unpackbits(groups[:,:,None],axis=2)[:,:,:lanes].astype(float)
                local.append((groups,chips))
                check_map={};early_map={}
                for selector in range(1<<lanes):
                    selector=selector<<(8-lanes)
                    f=sum(((int(x)&selector).bit_count()%2)<<i for i,x in enumerate(packed[e:,j]))
                    if f not in check_map:
                        check_map[f]=selector
                        early_map[f]=sum(((int(x)&selector).bit_count()%2)<<i for i,x in enumerate(packed[:e,j]))
                available.append(check_map);rhs.append(early_map)
            relations=[]
            for f0,f1,f2 in product(*(set(q)-{0} for q in available[:3])):
                f3=f0^f1^f2
                if f3 and f3 in available[3]:relations.append((f0,f1,f2,f3))
            if len(relations)!=3:raise ValueError("Require exactly two independent full-block syndrome relations")
            rel=sorted(relations)[:2]
            if tuple(v^w for v,w in zip(*rel,strict=True)) not in relations:raise ValueError("Invalid block check span")
            rhs_masks=[int(np.bitwise_xor.reduce([rhs[j][f] for j,f in enumerate(rr)],dtype=np.int64)) for rr in rel]
            forms=sum(coset_masks,[])+rhs_masks;characters,tags=character_plan(forms);at=0
            col_specs=[]
            for col,(words,chips) in enumerate(local):
                dim=len(coset_masks[col]);take=tags[:,at:at+dim]@(1<<np.arange(dim));at+=dim
                checks=[available[col][rr[col]] for rr in rel]
                syndrome=np.array([[sum((((int(x)&c).bit_count()%2)<<k) for k,c in enumerate(checks)) for x in group] for group in words])
                col_specs.append((js[col],take,chips,syndrome))
            target=tags[:,at]+2*tags[:,at+1]
            self.blocks.append((characters,target,col_specs))
        rank=len(character_plan(all_global)[0]).bit_length()-1
        if rank!=e:raise ValueError("Require identifiable global bits")
        self.dimension=e+future_rank-2*len(self.blocks)

    def relative(self,field,*,direct=False,observe=None):
        n=len(field);size=1<<self.early
        coef=np.zeros((n,size));nonzero=np.full(n,-np.inf)
        for chars,target,cols in self.blocks:
            total=None;nozero=np.full((n,4),-np.inf)
            for j,take,chips,syndrome in cols:
                t=(-field[:,:,j]@chips.reshape(-1,self.lanes).T).reshape(n,*chips.shape[:2]);nm=len(chips)
                part=np.empty((n,nm,4));rest=np.empty((n,4))
                for q in range(4):
                    selected=(syndrome==q)
                    with np.errstate(invalid='ignore'):
                        part[:,:,q]=logsumexp(np.where(selected[None],t,-np.inf),axis=2)
                        rest[:,q]=logsumexp(t[:,0,1:][:,selected[0,1:]],axis=1) if selected[0,1:].any() else -np.inf
                nozero=np.logaddexp(rest,np.logaddexp.reduce(nozero[:,XOR]+part[:,0,None,:],axis=-1))
                picked=part[:,take,:]
                total=picked if total is None else np.logaddexp.reduce(total[:,:,XOR]+picked[:,:,None,:],axis=-1)
            nz=nozero[:,0];nonzero=np.logaddexp(nz,nonzero+np.logaddexp(0.,nz))
            f=total[:,np.arange(len(target)),target]
            if observe is not None:observe.append((chars,f,nz))
            if direct:
                masks=[int(chars[1<<j]) for j in range(len(chars).bit_length()-1)]
                loc=np.fromiter((sum(((z&k).bit_count()%2)<<j for j,k in enumerate(masks)) for z in range(size)),int,size)
                coef+=f[:,loc]
            else:coef[:,chars]+=walsh(f)/len(chars)
        sectors=coef if direct else walsh(coef);sectors[:,0]=nonzero
        return logsumexp(sectors,axis=1)


@lru_cache(maxsize=2)
def plan(b):
    code=PolarCode(b,512,16,128);e=int((code.information[:b]<320).sum())
    return BlockProjection(code.encode(np.eye(b,dtype=np.uint8)),e)


def select(s,bank,fit,r):
    m=s.model;words=sorted(fit);projection=plan(m.b);v=s.noise_var+(s.k-fit.total())/m.n
    field=np.stack([2*(r[at]+x)*x/v for at,x in (bank.atoms[w] for w in words)]).reshape(len(words),8,64)
    odds=projection.relative(field)+math.log((1<<m.b)-1)-math.log((1<<projection.dimension)-1)+np.log([fit[w] for w in words])
    k=int(odds.argmax());return words[k],float(odds[k])
