"""Continuum SIC approximation and a bounded linear optimization over packet energies. See design.md."""
import numpy as np
from scipy.optimize import linprog
from scipy.special import gammainc, gammainccinv, gammaln, ndtri

import predict as g


def strengths(p):
    h,d = p.length,2*p.service.m
    theta = g.quantiles(g.load(p.payload,p.r,h,p.service.m,p.width),p.cutoff)
    if p.score=="energy":
        bar = 2*gammainccinv(d*h/2.,p.limit/(2**p.j))/h-d
        z = ndtri((np.arange(32)+.5)/32)
        hurdle = bar-z*np.sqrt(2*(d+2*theta[:,None])/h)
        theta = np.quantile(np.maximum(theta[:,None],hurdle),(np.arange(64)+.5)/64)
    return d/(h*theta)


def moments(m,x,powers,u):
    """CDF of normalized tolerance and partial first moment of the received energy."""
    f,h = [],[]
    for power in powers:
        z = m*x[:,None]/(power*u)
        f.append(gammainc(m,z).mean(axis=1))
        h.append(power*gammainc(m+1,z).mean(axis=1))
    return np.stack(f,axis=1),np.stack(h,axis=1)


def model(p,step=.01,loads=g.LOADS):
    m = p.service.m
    u = strengths(p)
    scale = 1/np.mean(1/u)
    load = (np.array(loads)-1)/((p.service.n-p.quiet)*scale)
    eps = p.service.target-g.collisions(p.j,g.CAP)
    qmax = np.mean(u/scale)/(1-eps)
    end = int(np.ceil(qmax/step))+1
    x = np.arange(end+int(np.ceil(load.max()/step))+2)*step
    # Above qmax + load, x - load * H(x) is at least qmax.
    shape = np.exp(m*np.log(m)-m-gammaln(m))
    safe = 1+(p.service.n-p.quiet)*scale/shape
    return x,u/scale,load,eps,end,scale,safe


def noise(x,f,h,load,eps):
    """Lower and upper brackets from monotonicity of H on each mesh interval."""
    j = np.searchsorted(f,eps)
    if not 1<=j<len(x):
        raise ValueError("Quantile outside the design grid")
    upper = (x[j:,None]-load*h[j:,None]).min(axis=0)
    return upper-x[1],upper


def score(p,step=.002,loads=g.LOADS):
    x,u,load,eps,_,scale,safe = model(p,step,loads)
    w,e = p.allocation()
    f,h = moments(p.service.m,x,e,u)
    lo,hi = noise(x,f@w,h@w,load,eps)
    return scale*lo,scale*hi,safe


def solve(p,step=.01,loads=g.LOADS,*,projection_eta=None):
    """Maximize the worst retained fraction of the best shelf noise at each load on a fixed energy alphabet."""
    x,u,load,eps,end,scale,safe = model(p,step,loads)
    m = p.service.m
    beta = np.zeros_like(load)
    if projection_eta is not None:
        beta = (np.asarray(loads)-1)/(p.service.n-p.quiet)
        if projection_eta<=0 or beta.max()>=1.:
            raise ValueError("Invalid projected SIC model")
        load *= projection_eta
        limit = (x[end]+load.max())/(1.-beta.max())
        x = step*np.arange(int(np.ceil(limit/step))+2)

    def interval(a,b):
        if projection_eta is None:
            return noise(x,a,b,load,eps)
        j = np.searchsorted(a,eps)
        if not 1<=j<len(x)-1:
            raise ValueError("Quantile outside projected grid")
        gain = x[:,None]*(1.-(1.-a[:,None])*beta)
        low = (gain[j-1:-1]-load*b[j:,None]).min(axis=0)
        high = (gain[j:]-load*b[j:,None]).min(axis=0)
        return low,high

    powers = np.arange(4,min(20,int(30*p.length/256))+1)/10
    f,h = moments(m,x,powers,u)
    shelf = []
    for j in range(9):
        w,e = g.levels(p.j,j/4)
        if e.max()*256/p.length>3:
            continue
        a,b = moments(m,x,e,u)
        shelf.append(interval(a@w,b@w)[1])
    ref = np.max(shelf,axis=0)
    if np.any(ref<=0):
        raise ValueError("The shelf menu has no positive reference at a requested load")
    equality = np.array([np.r_[np.ones(len(powers)),0.],np.r_[powers,0.]])
    cost = np.r_[np.zeros(len(powers)),-1.]
    # Relax at the unknown first retained quantile. Only enforce constraints to the right of each left endpoint.
    best,ceiling,weights = -np.inf,-np.inf,None
    for j in range(end-1,-1,-1):
        if f[j].min()>eps:
            continue
        if x[j+1]/ref.max()<=best:
            break
        # Constraint generation. Each omitted row is checked against the candidate after every solve.
        active = {(j+1,i) for i in range(len(load))}
        while True:
            rows = sorted(active)
            a = [np.r_[f[j],0.]]+[np.r_[h[k]*load[i]-x[k]*beta[i]*f[k],ref[i]] for k,i in rows]
            b = [eps]+[x[k]*(1-beta[i]) for k,i in rows]
            r = linprog(cost,a,b,equality,[1.,1.],bounds=[(0,None)]*len(powers)+[(None,None)],method="highs")
            if r.status==2:
                break
            if not r.success:
                raise ArithmeticError(r.message)
            w,ratio = r.x[:-1],r.x[-1]
            gain = x[:,None]*(1.-(1.-(f@w)[:,None])*beta)
            check = gain-(h@w)[:,None]*load-ratio*ref
            k = np.argmin(check[j+1:],axis=0)+j+1
            add = {(a,i) for i,a in enumerate(k) if check[a,i]<-2.e-7}
            if not add:
                ceiling = max(ceiling,ratio+2.e-7/ref.min())
                lo,_ = interval(f@w,h@w)
                if (lo/ref).min()>best:
                    best,weights = (lo/ref).min(),w
                break
            if add<=active:
                raise ArithmeticError("Solver residual above tolerance")
            active.update(add)
    if weights is None:
        raise ValueError("No feasible energy law")
    counts = np.diff(np.rint(np.r_[0.,weights.cumsum()]*(1<<p.j)).astype(int))
    table = tuple((int(c),float(e)) for c,e in zip(counts,powers) if c)
    return table,best,ceiling,ref*scale,safe


def db(p,v):
    return np.round(-10*np.log10(p.service.bits*np.where(v>0,v,np.nan)),2)


if __name__=="__main__":
    from argparse import ArgumentParser
    import bench54 as bench
    parser = ArgumentParser()
    parser.add_argument("services",nargs="+",choices=bench.SERVICES)
    parser.add_argument("--step",type=float,default=.01)
    args = parser.parse_args()
    bench.compare.build_worker()
    for name in args.services:
        p = bench.locked(name)
        table,ratio,upper,ref,safe = solve(p,args.step)
        print(name,"safe",round(float(safe),1),"model ratio",round(float(ratio),4),round(float(upper),4),
              "table",table,"ref",*db(p,ref),flush=True)
        print("rule",*db(p,score(p)[0]),flush=True)
