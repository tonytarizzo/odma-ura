"""Design-time calculations. Synthetic isolated masks only. No full-frame measurements are inputs."""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import ceil, comb, expm1, log1p, log2, sqrt

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.special import gammainccinv, ndtr, ndtri

import fading as f

OUT = f.OUT/"design"
CAP = f.MAX_K
WIDTH, PASSES = 32,20
LOADS = (10,100,200,250,300,320)


@dataclass(frozen=True)
class Service:
    bits: int
    n: int
    m: int
    target: float = .10
    false: float = .02

    def __post_init__(self):
        if any(type(x)!=int for x in (self.bits,self.n,self.m)) or not (48<=self.bits<=224 and 1024<=self.n<=60000 and 1<=self.m<=64):
            raise ValueError("Use 48–224 bits, 1024–60000 complex sites and 1–64 antennas")
        if not (.025<=self.target<=.20 and .005<=self.false<=.05):
            raise ValueError("Target and mean false tolerance outside supported range")


def collisions(j,k):
    """Minimum expected missed-copy fraction for one answer per placement."""
    if k==0:
        return 0.
    p = 2**j
    return 1+p*expm1(k*log1p(-1/p))/k


def prefix(limit,k=CAP):
    return next(j for j in range(1,25) if collisions(j,k)<=limit)


def exception(j,k=CAP):
    p = 2**j
    return comb(k,4)/p**3+comb(k,3)/p**2*(5/8)**16


def check_bits(j,false,work,width=WIDTH,passes=PASSES):
    if false<=exception(j) or work<=0:
        raise ValueError("No tag guarantee")
    return 1+ceil(log2(width*passes+work/(false-exception(j))))


def gate(m,length):
    d = 2*m
    edge = (1+sqrt(d/length))**2-1
    scale = (sqrt(length)+sqrt(d))*(1/sqrt(length)+1/sqrt(d))**(1/3)/length
    return edge+2.5*scale


@dataclass(frozen=True)
class Design:
    service: Service
    j: int
    r: int
    length: int
    quiet: int
    spread: float
    cutoff: float
    allowance: int
    score: str = "energy"
    limit: int = 4096
    width: int = WIDTH
    passes: int = PASSES
    mix: tuple = ()
    soft: str = "raw"

    @property
    def payload(self):
        return self.service.bits-self.j

    @property
    def margin(self):
        return self.payload*(55./85)

    def allocation(self):
        if not self.mix:
            return levels(self.j,self.spread)
        counts,power = np.asarray(self.mix).T
        weights = counts/(1<<self.j)
        return weights,power/(weights@power)

    def __post_init__(self):
        if not (13<=self.j<=16 and 32<=self.payload and self.payload+self.r<=self.length and self.length in (128,256,512)):
            raise ValueError("Unsupported polar or placement dimensions")
        if not (self.width in (8,16,32,64) and 1<=self.passes<=32 and 1<=self.limit<2**self.j):
            raise ValueError("Unsupported search dimensions")
        if self.score not in ("energy","scatter") or (self.score=="scatter" and self.j!=15):
            raise ValueError("Unsupported score")
        edge = (1+sqrt(2*self.service.m/self.length))**2-1
        if self.soft not in ("raw","scale","innovation") or (self.soft!="raw" and (self.service.m==1 or self.cutoff<=edge)):
            raise ValueError("Unsupported antenna combiner")
        if not (int(self.service.m==1)<=self.quiet<=self.service.n-self.length and 0<=self.spread<=2 and 0<=self.cutoff<np.inf):
            raise ValueError("Invalid geometry")
        if self.mix and (self.spread or sum(a for a,_ in self.mix)!=1<<self.j or
                         any(type(a)!=int or a<=0 or not 0<v<np.inf for a,v in self.mix)):
            raise ValueError("Invalid placement counts or energy table")
        required = check_bits(self.j,self.service.false,self.allowance,self.width,self.passes)
        if not required<=self.r<=24:
            raise ValueError("Tag length cannot certify the requested search allowance")


def levels(j,spread):
    """Interpolate between unit energy and 052, with exactly the same allocation at j=15."""
    counts = np.array([10924,5461,5461,10922]) if j==15 else np.diff(np.rint(2**j*np.array([0,1/3,1/2,2/3,1])).astype(int))
    energy = np.array([.695,0.,.955,1.44])
    energy[1] = (2**j-counts@energy)/counts[1]
    return counts/2**j,1.+spread*(energy-1.)


@lru_cache(maxsize=64)
def code(payload,r,length):
    return f.fast_scl.RepetitionPolarCode(payload+r,length,0,WIDTH)


def paths(soft,polar,width):
    n = polar.n
    if n not in (128,256,512) or soft.shape!=(n,) or not np.isfinite(soft).all() or width not in (8,16,32,64,128,256):
        raise ValueError("Invalid SCL input")
    u,metric = np.empty((width,n),np.uint8),np.empty(width)
    size = f.fast_scl._kernel()(np.ascontiguousarray(soft,float),polar.frozen.view(np.uint8),n,width,1,u,metric)
    return u[:size,polar.information],metric[:size]


def isolate(payload,r,length,m,width=WIDTH,samples=4096):
    """Single-mask quantiles including estimation of the line and sign, independent of n and active load."""
    polar = code(payload,r,length)
    if polar.information[-1]!=length-1 or samples%128:
        raise ValueError("Orientation bit or simulation dimensions")
    rng = np.random.default_rng([54100,payload,r,length,m,width])
    lower = max(.02,(2**(2*(payload+r-1)/length)-1)/4)
    upper = 4*(lower*4+2*m/length+sqrt(2*m/length))
    x = np.geomspace(lower,upper,33)
    powers = np.sqrt(x[1:]*x[:-1])
    theta = np.repeat(powers,samples//32)
    accept,peak = np.zeros(samples,bool),np.zeros(samples)
    for i in range(0,samples,128):
        part = slice(i,i+128)
        z = rng.normal(size=(128,length,2*m))
        z[:,:,0] += np.sqrt(theta[part,None])
        e,u = np.linalg.eigh(z.transpose(0,2,1)@z/length)
        peak[part] = e[:,-1]-1.
        soft = 2*np.sqrt(peak[part].clip(0))[:,None]*np.einsum("ijk,ik->ij",z,u[:,:,-1])
        for t,v in enumerate(soft,i):
            info,metric = paths(v,polar,width)
            accept[t] = np.any((~info[:,:-1].any(axis=1)) & (metric<=length*f.LN2-payload*(55./85)))
    return powers,peak.reshape(32,-1),accept.reshape(32,-1)


def quantiles(calibration,cutoff,count=128):
    powers,peak,accept = calibration
    rate = np.mean((peak>=cutoff)&accept,axis=1)
    if rate[0]>.05 or rate[-1]<.95:
        raise ValueError(f"Extend calibration grid: {rate[0]}, {rate[-1]}")
    cdf = isotonic_regression(rate).x
    return np.exp(np.interp((np.arange(count)+.5)/count,cdf,np.log(powers)))


def cache(payload,r,length,m,width=WIDTH,samples=4096):
    return OUT/"calibration"/f"{payload}-{r}-{length}-{m}-{width}-{samples}.npz"


@lru_cache(maxsize=96)
def load(payload,r,length,m,width=WIDTH,samples=4096):
    path = cache(payload,r,length,m,width,samples)
    if not path.exists():
        out = isolate(payload,r,length,m,width,samples)
        path.parent.mkdir(parents=True,exist_ok=True)
        import os
        tmp = path.with_suffix(f".{os.getpid()}.npz")
        np.savez(tmp,*out)
        tmp.replace(path)
    with np.load(path) as d:
        return tuple(d[k] for k in d.files)


@lru_cache(maxsize=24)
def population(m,frames):
    rng = np.random.default_rng([54850,m])
    shape = frames,CAP
    return (rng.gamma(m,1/m,shape),rng.random(shape),rng.integers(128,size=shape),rng.normal(size=shape))


def ordered(strength,power,sites):
    t = strength+power/sites
    idx = np.argsort(t,axis=1)
    v = np.take_along_axis(t,idx,axis=1)
    a = np.take_along_axis(power,idx,axis=1)
    return v,a.cumsum(axis=1)/sites


def margins(strength,power,sites):
    """Strength excludes self. Return rank-specific bottlenecks and their running minima."""
    v,total = ordered(strength,power,sites)
    score = v-total
    return score,np.minimum.accumulate(score[:,::-1],axis=1)[:,::-1]


def remaining(v,total,n0,passes):
    """Parallel removals share one residual throughout a round."""
    frames,k = v.shape
    left = np.full(frames,k)
    for _ in range(passes):
        hurdle = total[np.arange(frames),np.maximum(left-1,0)]+n0
        after = np.count_nonzero(v<hurdle[:,None],axis=1)
        if np.array_equal(after,left):
            break
        left = after
    return left


def finite_noise(strength,power,sites,allowed,passes):
    v,total = ordered(strength,power,sites)
    lo,hi = 0.,np.quantile(v,allowed+.01)
    for _ in range(22):
        mid = (lo+hi)/2
        if np.mean(remaining(v,total,mid,passes))/v.shape[1]>allowed:
            hi = mid
        else:
            lo = mid
    return lo


def thresholds(plan,loads=LOADS,frames=512,screen=True,*,detail=False,parallel=False,law="rayleigh"):
    """Invert the hard-threshold SIC proxy. See design.md for the ordering argument."""
    s,h = plan.service,plan.length
    quantile = quantiles(load(plan.payload,plan.r,h,s.m,plan.width),plan.cutoff)
    gains,bin_u,code_u,energy_z = population(s.m,frames)
    if law=="fixed_norm":
        gains = np.ones_like(gains)
    elif law=="shadow":
        v = np.log1p(.25**2)
        z = np.random.default_rng([64301,s.m]).normal(size=gains.shape)
        gains = gains*np.exp(2*np.sqrt(v)*z-2*v)
    elif law!="rayleigh":
        raise ValueError("This scalar approximation requires isotropic directions")
    fractions,powers = plan.allocation()
    power = powers[np.searchsorted(fractions.cumsum(),bin_u)]*gains
    theta = quantile[code_u]
    if screen and plan.score=="energy":
        # Approximate the energy rank under a noncentral chi square by a Gaussian fluctuation.
        d = 2*s.m
        bar = 2*gammainccinv(d*h/2.,plan.limit/(2**plan.j))/h-d
        theta = np.maximum(theta,bar-energy_z*np.sqrt(2*(d+2*theta)/h))
    strength = (2*s.m/h)*power/theta
    out = []
    for k in loads:
        if not 1<=k<=CAP:
            raise ValueError("Positive design load required")
        score,noise = margins(strength[:,:k],power[:,:k],s.n-plan.quiet)
        # First budget the expected collision floor. This is an approximation to missed reports.
        allowed = s.target-collisions(plan.j,k)
        if allowed<=0:
            raise ValueError("Collision floor exceeds target")
        n0 = (finite_noise(strength[:,:k],power[:,:k],s.n-plan.quiet,allowed,plan.passes)
              if parallel else np.quantile(noise,allowed))
        db = -10*np.log10(s.bits*n0) if n0>0 else np.inf
        if detail:
            worst = np.argmin(score[:,int(k*allowed):],axis=1)+int(k*allowed)
            if parallel:
                left = remaining(*ordered(strength[:,:k],power[:,:k],s.n-plan.quiet),n0,plan.passes)
                severe = np.mean(left*2>=k)
            else:
                severe = np.mean(noise[:,(k-1)//2]<max(0.,n0))
            out.append((db,np.mean(worst>.5*k),severe))
        else:
            out.append(db)
    return np.asarray(out)


def standard(service,name="half",**kwargs):
    """Earlier 054 settings, extended mechanically to other B. No fitted operating point."""
    s = service
    defaults = dict(j=15,r=18,length=256,quiet=round(s.n*1024/30000),spread={"half":.5,"equal":0.,"shelf":1.}[name],
                    cutoff=.46+.034*(s.m-1),allowance=2560,limit=4096 if s.m>=8 else 1024)
    return Design(s,**(defaults|kwargs))

def candidates(s):
    """Small fixed menu. Never condition the transmitter or the search on a frame's realization."""
    j = prefix(.005)
    r = check_bits(j,s.false,2560)
    q = round(s.n*1024/30000)
    for h in (128,256,512):
        if s.bits-j+r>h:
            continue
        scatter = s.m>=24
        a = Design(s,j,r,h,q,0.,gate(s.m,h),2560,"scatter" if scatter else "energy",
                   1024 if scatter or s.m<8 else 4096)
        for step in range(9):
            if 256*levels(j,step/4)[1].max()/h<=3.:
                yield replace(a,spread=step/4)


def select(choices,db):
    """Prefer broad coverage, then control regret relative to each load's best candidate."""
    best = db.min(axis=0)
    ok = np.isfinite(best)
    if not ok.any():
        raise ValueError("No design reached the proxy target")
    regret = db[:,ok]-best[ok]
    loss = regret.max(axis=1)+.25*regret.mean(axis=1)
    if not np.isfinite(loss).any():
        raise ValueError("No common design reaches the modelled envelope")
    ties = np.flatnonzero(loss<=loss.min()+.05)
    i = min(ties,key=lambda i:(choices[i].spread,abs(choices[i].length-256),loss[i]))
    return choices[i],db[i],loss


def recommend(service):
    options = list(candidates(service))
    db = np.array([thresholds(x) for x in options])
    choice,forecast,loss = select(options,db)
    return choice,forecast,list(zip(options,db,loss))


def reserve(plan,loads,db):
    """Predicted thermal allowance in units of mean full-load interference, for sensitivity only."""
    return (plan.service.n-plan.quiet)/(plan.service.bits*np.asarray(loads)*10**(np.array(db)/10))


def shortlist(plan):
    """Approximate null cutoffs and hit rates at the isolated median. See design.md for the two moments."""
    d,h,alpha = 2*plan.service.m,plan.length,.25
    t = np.median(quantiles(load(plan.payload,plan.r,h,plan.service.m,plan.width),plan.cutoff))
    def sd(a):
        one = (2+4*a)*(2*a+alpha)**2+2*(d-1)*alpha**2
        two = 2*((2+4*a)**2+(d-1)*(2+2*a)**2+2*d*(d-1))
        return sqrt(one/h+two/(h*(h-1)))
    limit = 1024 if d<16 else 4096
    bar = 2*gammainccinv(d*h/2.,limit/2**plan.j)/h-d
    trace = ndtr((t-bar)/sqrt(2*(d+2*t)/h))
    cov = ndtr((t**2+alpha*t-ndtri(1-1024/2**plan.j)*sd(0))/sd(t))
    return float(trace),float(cov)


def receiver(plan):
    """Keep the public transmitter. Upgrade discovery only in the array regime of the study."""
    if plan.service.m<4 or plan.score=="scatter":
        return plan
    trace,cov = shortlist(plan)
    if cov>trace:
        plan = replace(plan,score="scatter",limit=1024)
    if check_bits(plan.j,plan.service.false,plan.allowance,plan.width,32)<=plan.r:
        plan = replace(plan,passes=32)
    return plan


def design(service):
    """One design for all hidden loads. Research recommendation, not a guaranteed operating energy."""
    return receiver(recommend(service)[0])


if __name__=="__main__":
    from argparse import ArgumentParser
    import json
    from compare import build_worker
    parser = ArgumentParser(description="Offline design for Job 054. Predictions require complete receiver checks.")
    parser.add_argument("bits",type=int)
    parser.add_argument("sites",type=int,help="Total complex uses, including quiet samples")
    parser.add_argument("antennas",type=int)
    parser.add_argument("--target",type=float,default=.10)
    parser.add_argument("--false",type=float,default=.02,help="Ensemble mean false-fraction tolerance")
    parser.add_argument("--table",action="store_true")
    parser.add_argument("--optimize-power",action="store_true",help="Try the population LP after selecting the length")
    parser.add_argument("--initial",action="store_true",help="Use the first study receiver before the array follow-ups")
    parser.add_argument("--passes",choices=(20,32),type=int,help="Override the pass cap for diagnostics")
    args = parser.parse_args()
    service = Service(args.bits,args.sites,args.antennas,args.target,args.false)
    build_worker()
    plan,forecast,rows = recommend(service)
    if args.optimize_power:
        from allocation54 import solve
        plan = replace(plan,spread=0.,mix=solve(plan,step=.005)[0])
    if not args.initial:
        plan = receiver(plan)
    if args.passes:
        plan = replace(plan,passes=args.passes)
    prob,energy = plan.allocation()
    db = thresholds(plan,parallel=True)
    result = dict(design=asdict(plan),fractions=prob.tolist(),packet_energy=energy.tolist(),
                  trace_and_covariance_hit_at_median=np.round(shortlist(plan),3).tolist(),
                  initial_db={k:round(float(x),2) if np.isfinite(x) else None for k,x in zip(LOADS,forecast)},
                  finite_pass_db={k:round(float(x),2) if np.isfinite(x) else None for k,x in zip(LOADS,db)},
                  noise_to_initial_interference={k:round(float(x),4) for k,x in zip(LOADS,reserve(plan,LOADS,db))},
                  caution="Model only. Null means no predicted crossing. Small noise reserves make predictions fragile.")
    print(json.dumps(result,indent=2,allow_nan=False))
    if args.table:
        print("Selection model before finite-pass and optional power changes")
        print("C spread loss",*LOADS)
        for p,db,loss in rows:
            print(p.length,p.spread,round(float(loss),2),*db.round(2))
