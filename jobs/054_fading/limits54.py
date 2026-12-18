"""Necessary energy for list detection and for the actual tag-blind polar search. See design.md."""
from dataclasses import replace
from functools import lru_cache
from math import comb,exp,expm1,log1p

import numpy as np
from scipy.optimize import brentq
from scipy.special import betainc, betainccinv, gammainc, gammaincc, gammainccinv, gammaincinv, gammaln
from scipy.stats import nbinom

import predict as g


@lru_cache(maxsize=32)
def shared_overlap(payload,r,c):
    """Ensemble squared inner product of independent unit packets conditional on a common placement."""
    matrix = g.code(payload,r,c).encode(np.eye(payload+r,dtype=np.uint8))
    def pairs(a):
        n = np.unique(np.packbits(a,axis=0),axis=1,return_counts=True)[1]
        return int(n@n)
    same,common_tag = pairs(matrix),pairs(matrix[payload:])
    return (same+(c*c-common_tag)*2.**(-payload))/(c*c)


def count_error(p,k,db,q=None):
    """Raw count MSE averaged over messages, signs, placements, tags and Rayleigh channels."""
    s = p.service
    if q is None:
        q = p.quiet
    if not 1<=q<=s.n-p.length or not 0<=k<=g.CAP:
        raise ValueError("Invalid quiet reservation or activity")
    w,e = p.allocation()
    e2 = float(w@(e*e))
    n0 = 1/(s.bits*10.**(db/10))
    d = s.n-q
    same = e2/2**p.j
    overlap = (1-same)/d+same*shared_overlap(p.payload,p.r,p.length)
    return dict(power=k*(e2-1),fading=k*e2/s.m,overlap=k*(k-1)*overlap/s.m,
                cross=2*k*n0/s.m,thermal=d*s.n*n0*n0/(s.m*q))


def region_error(p,k,db,light=True):
    """RMS errors of the two-region raw count and relative thermal estimate, averaged over public banks."""
    s,q,h = p.service,p.quiet,p.length
    d,r = s.n-q,float(light)/h
    if not (r*s.n<q<=s.n-h and 0<=k<=g.CAP):
        raise ValueError("Invalid measurement design")
    w,e = p.allocation()
    e2 = float(w@(e*e))
    same = e2/2**p.j
    overlap = shared_overlap(p.payload,p.r,h)
    v = 1/(s.bits*10.**(db/10))

    def variance(a,b):
        mean = (1-r)*a+r*b
        square = (1-r)*a*a+r*b*b
        diff = r*(b-a)
        shared = (a*a+2*a*diff)*overlap+diff**2
        other = ((1-r)*a)**2/d+(r*b)**2/q
        pair = same*shared+(1-same)*other
        signal = k*e2*mean**2+k*(k-1)*pair
        return k*(e2-1)*mean**2+(signal+2*k*v*square+v*v*(d*a*a+q*b*b))/s.m

    scale = q-s.n*r
    return np.sqrt([variance(q/scale,-d/scale),variance(-r/scale,(1-r)/scale)/v**2])


def quiet_oracle(p,k,db):
    """Minimum raw count MSE only. The optimizer depends on unknown activity and noise."""
    w,e = p.allocation()
    s = p.service
    noise = s.n/(s.bits*10.**(db/10))
    users = np.sqrt(k*(k-1)*(1-(w@(e*e))/2**p.j))
    x = np.clip(s.n*noise/(users+noise),1,s.n-p.length)
    return min((int(np.floor(x)),int(np.ceil(x))),key=lambda q:sum(count_error(p,k,db,q).values()))


def check_count(p,k=250,db=-4.,frames=1024):
    """Independent frames on a fixed installation. Direct IQ check of count moments only."""
    import service54 as radio
    for q in (p.quiet,quiet_oracle(p,k,db)):
        b = radio.geometry(replace(p,quiet=q),5730000)
        for spread in (0.,.75,2.):
            a = replace(p,quiet=q,spread=spread)
            bank = replace(b,energy=radio.energy(a))
            m,d = a.service.m,a.service.n-q
            raw = []
            for seed in range(5730001,5730001+frames):
                obs,_,_ = radio.transmit(a,bank,seed,k,db)
                raw.append((np.sum(obs.y[:d]**2)-d/q*np.sum(obs.y[d:]**2))/m-k)
            expected = np.sqrt(sum(count_error(a,k,db).values()))
            print("fixed-bank",q,spread,"theory, observed rms, bias",*np.round(
                [expected,np.sqrt(np.mean(np.square(raw))),np.mean(raw)],3),flush=True)
            del bank,obs
        del b


def search_bits(p):
    return p.payload+p.r-1-np.log2(p.width*p.passes)


@lru_cache(maxsize=64)
def cap_area(length,bits):
    return betainccinv(.5,(length-1)/2,2.**(-bits))


def cap_miss(length,m,bits,rho):
    """Antipodal cap error averaged over ||h||². Positive omitted NB tail is below 1e-12."""
    if bits<=0 or rho<0:
        raise ValueError("Invalid cap parameters")
    a = cap_area(length,bits)
    prob = 1/(1+rho)
    k = np.arange(int(nbinom.isf(1.e-12,m,prob))+1)
    return nbinom.pmf(k,m,prob)@betainc(.5+k,(length-1)/2,a)


def polar_miss(p,k,rho,*,use_checks=True):
    """Bound singleton errors, then add the occupancy floor on the remaining placements."""
    w,e = p.allocation()
    b = search_bits(p) if use_checks else p.payload
    singleton = (1.-2.**(-p.j))**(k-1)
    pe = sum(a*cap_miss(p.length,p.service.m,b,v*rho) for a,v in zip(w,e))
    return max(0.,g.collisions(p.j,k)+singleton*pe-(k-1)*2.**(-p.service.bits-1))


def detection_miss(p,k,rho,*,false_count=None):
    """Average likelihood ratio test across power classes. The list cap alone gives a fixed-bank bound."""
    w,e = p.allocation()
    m = p.service.m
    alpha = (g.CAP if false_count is None else false_count)*2.**(-p.service.bits)
    x = rho*e
    def threshold(log_lr):
        return np.maximum(0.,(log_lr+m*np.log1p(x))/x)
    def residual(log_lr):
        return w@gammaincc(m,(1+x)*threshold(log_lr))/alpha-1
    cutoff = brentq(residual,-m*np.log1p(x.min()),gammainccinv(m,alpha)+1.)
    return max(0.,w@gammainc(m,threshold(cutoff))-(k-1)*2.**(-p.service.bits)) if false_count is not None else w@gammainc(m,threshold(cutoff))


def two_floor(j,k):
    """E[(Z-2)+] for one placement times the number of placements, per active user."""
    if k<=2:
        return 0.
    power = 2**j
    log_keep = log1p(-1/power)
    return max(0.,1+2*power*expm1(k*log_keep)/k+exp((k-1)*log_keep))


def path_limit(p):
    if (p.j,p.r,p.width,p.allowance)!=(15,18,32,2560):
        raise ValueError("The review and retry use the 15/18-bit receiver")
    return p.passes*p.width+256


def final_polar_miss(p,k,rho):
    """Singleton bound including possible rescue after a spurious first suffix at that placement."""
    paths = path_limit(p)
    b = p.payload+p.r-1-np.log2(paths)
    w,e = p.allocation()
    pe = sum(a*cap_miss(p.length,p.service.m,b,v*rho) for a,v in zip(w,e))
    singleton = (1-2.**(-p.j))**(k-1)
    chance = paths*2.**(1-p.r)
    return max(0.,two_floor(p.j,k)+singleton*pe*(1-chance)-(k-1)*2.**(-p.service.bits-1))


def false_limits(p,k):
    """Upper bounds on expected false fraction and expected false copies in a frame with k transmissions."""
    if not 0<=k<=g.CAP:
        raise ValueError("Activity outside the supported envelope")
    paths = path_limit(p)+p.width
    bad = g.exception(p.j,k)
    denominator = 2**(p.r-1)-paths
    rate = p.allowance/denominator
    repeat = comb(k,2)*paths/(denominator*2**p.j)
    fraction = bad+rate+repeat/65
    copies = (bad*g.CAP+rate*(k+1)+repeat)/(1.-rate)
    return fraction,min(copies,g.CAP*fraction)


def adjacent(p,k,rho):
    return detection_miss(p,k,rho,false_count=false_limits(p,k-1)[1])


def final_table():
    import bench54 as b
    print("service K allowed_excess_at_K-1 FDR_at_K load detection adjacent lifted")
    for name,k in [("anchor",j) for j in (1,50,100,150,200,250,300,320)]+[("four",320),("sixteen",320),("large",300)]:
        p = g.receiver(b.locked(name))
        print(name,k,*np.round([false_limits(p,k-1)[1],false_limits(p,k)[0],load_bound(p,k),
                               *[required(fun,p,k) for fun in (detection_miss,adjacent,final_polar_miss)]],6))


def equal_support(s):
    """Sufficient test for optimal equal power in the single-user detection converse."""
    alpha,m = g.CAP*2.**(-s.bits),s.m
    z,a = gammainccinv(m,alpha),gammaincinv(m,s.target)
    r = z/a-1
    log_lr = z-a-m*np.log1p(r)
    val = 1-s.target-alpha*np.exp(log_lr)
    slope = np.exp(m*np.log(a)-a-gammaln(m))/(1+r)
    return log_lr>0 and a<=m and val>=r*slope


def load_bound(p,k):
    """Necessary transmit dB from the random-bank log determinant and list entropy inequalities."""
    s = p.service
    d,t = s.n-p.quiet,s.target
    w,e = p.allocation()
    j = np.arange(k)
    effective = np.mean((1.-2.**(-p.j))**j*(1-j/d))
    need = (1-t)*(s.bits*np.log(2.)-np.log(g.CAP))+t*np.log(t)+(1-t)*np.log1p(-t)
    def excess(rho):
        return s.m*(d/k*np.log1p(k*rho/d)-effective*(w@np.log1p(e*rho)))-need
    hi = 1.
    while excess(hi)<0:
        hi *= 2
    return 10*np.log10(brentq(excess,0.,hi)/s.bits)


def required(fun,p,k):
    target,s = p.service.target,p.service
    if not 1<=k<=g.CAP or target<=g.collisions(p.j,k):
        raise ValueError("Invalid load or target")
    def test(rho):
        return fun(p,k,rho)-target
    hi = 1.
    while test(hi)>0:
        hi *= 2
    return 10*np.log10(brentq(test,1.e-6,hi)/s.bits)


def tradeoffs(p,k=g.CAP):
    """Compare necessary energy and allowable work, keeping the same reliability targets."""
    print("prefix tag max_work collision_percent list_bits polar_db detection_db")
    for j in range(13,17):
        r = g.check_bits(j,p.service.false,p.allowance,p.width,p.passes)
        for tag in (range(16,21) if j==p.j else [r]):
            work = int((p.service.false-g.exception(j))*(2**(tag-1)-p.width*p.passes))
            q = replace(p,j=j,r=tag,allowance=work,score="energy")
            print(j,tag,work,*np.round([100*g.collisions(j,k),search_bits(q),
                                        required(polar_miss,q,k),required(detection_miss,q,k)],4))


if __name__=="__main__":
    from argparse import ArgumentParser
    import bench54 as bench
    ap = ArgumentParser()
    ap.add_argument("--count",action="store_true",help="Also simulate the raw count independently of decoding")
    ap.add_argument("--tradeoffs",action="store_true",help="Show tag and placement trade-offs for the 32-pass design")
    ap.add_argument("--final",action="store_true",help="Check the two-answer, 32-pass receiver with a wide retry")
    args = ap.parse_args()
    if args.final:
        final_table()
        raise SystemExit
    print("service K equal-supported load detection cap plain-cap")
    for name in bench.SERVICES:
        p = bench.locked(name)
        k = max(bench.PANELS[name][2])
        print(name,k,equal_support(p.service),round(load_bound(p,k),3),*np.round([required(fun,p,k) for fun in
              (detection_miss,polar_miss,lambda p,k,r: polar_miss(p,k,r,use_checks=False))],3),flush=True)
    if args.count:
        check_count(bench.locked("anchor"))
    if args.tradeoffs:
        tradeoffs(bench.stage("release")[3]["rule"])
