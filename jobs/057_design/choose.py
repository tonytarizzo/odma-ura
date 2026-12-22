"""Choice made once per deployment. No measurements or activity count from the frame being decoded."""
from argparse import ArgumentParser
from dataclasses import replace

import numpy as np

from study57 import g, job
from risk import install, predict, db

ETAS = (.90,.94,.97)
TARGETS = (.10,.02)


def splits(plan):
    limit = min(2.5,3*plan.length/256)
    for i in range(17):
        p = replace(plan,spread=i/8,mix=())
        if max(p.allocation()[1])<=limit:
            yield p
    # Weak fraction a and relative energy u. The other level follows from the packet budget.
    for a in np.arange(2,16)/16:
        for u in np.arange(14,40)/40:
            v = (1-a*u)/(1-a)
            if v<=limit:
                yield install(plan,(a,1-a),(u,v))


def describe(p):
    w,e = p.allocation()
    return (p.length,p.spread) if not p.mix else (p.length,round(float(w[0]),4),round(float(e[0]),3),round(float(e[1]),3))


def scores(plans,loads,targets,etas,tail=1.):
    return db(plans[0],np.array([[predict(p,loads,eta,targets,tail) for eta in etas] for p in plans]))


def reference(key):
    if key[2]<4:
        raise ValueError("This power study covers independent arrays from four antennas")
    plan = g.recommend(g.Service(*key))[0]
    return replace(plan,score="scatter",limit=1024,passes=20 if key[2]==50 else 32)


def select(grid):
    # Keep the incumbent in row zero. Reject changes that regress at any modelled setting.
    if not np.isfinite(grid[0]).all():
        raise ValueError("Reference has an unresolved load. Inspect service feasibility separately.")
    delta = (grid-grid[0]).reshape(len(grid),-1)
    worst = delta.max(1)
    risk = worst+.25*delta.mean(1)
    i = int(np.argmin(np.where(worst<=1.e-10,risk,np.inf)))
    return (i if risk[i]<-.01 else 0),risk


def choose(base,capacity=320,targets=TARGETS,etas=ETAS,*,tail=1.):
    if base.service.m<4 or not etas or not all(0<v<np.inf for v in etas):
        raise ValueError("Use at least four antennas and positive interference multipliers")
    if not isinstance(capacity,(int,np.integer)) or not 1<=capacity<=320 or not targets or not all(.02<=v<=.20 for v in targets):
        raise ValueError("Choose a fixed maximum of 1–320 devices and targets from 2% to 20%")
    loads = tuple(k for k in g.LOADS if k<capacity)+(capacity,)
    plans = [base,*splits(base)]
    grid = scores(plans,loads,targets,etas,tail)
    i,risk = select(grid)
    return plans[i],dict(loads=loads,objectives=targets,eta=etas,loss=risk[i],gain=grid[0]-grid[i])


def recommend(base,capacity=320,targets=TARGETS,minimum=.1):
    """Require meaningful model savings at every integer load before proposing a change for validation."""
    if not 0<=minimum<np.inf:
        raise ValueError("Use a finite nonnegative margin")
    plan,detail = choose(base,capacity,targets)
    dense = scores([base,plan],tuple(range(1,capacity+1)),targets,ETAS)
    gain = dense[0]-dense[1]
    keep = np.isfinite(gain).all() and gain.min()>=minimum
    return (plan if keep else base),dict(detail,candidate=plan,worst=gain.min(),minimum=minimum)


def restricted_reference(service,capacity):
    """Isolate the effect of changing the load range while retaining 054's original objective."""
    plans = list(g.candidates(service))
    loads = tuple(k for k in g.LOADS if k<capacity)+(capacity,)
    return g.select(plans,np.array([g.thresholds(p,loads) for p in plans]))[0]


def verify():
    from study57 import prior, design, SERVICES, TRANSFER
    extras = {SERVICES[s]:s for s in TRANSFER}
    changes = {SERVICES["four"]:("four","wide"),SERVICES["long"]:("long","even")}
    if choose(design("four","rule"),tail=0.)[0]!=design("four","even"):
        raise ValueError("Different unstressed comparison")
    for key in [k for k in prior.RULE if k[2]>=4]+list(extras):
        base = reference(key)
        incumbent = design(extras[key],"rule") if key in extras else prior.design(key,"rule")
        if base!=incumbent:
            raise ValueError((key,base,incumbent))
        for capacity in ((320,200) if key in changes else (320,)):
            proposed,detail = recommend(base,capacity)
            plan = detail["candidate"]
            expected = base
            if key in extras:
                expected = design(extras[key],"change")
            elif key in changes:
                service,arm = changes[key]
                expected = design(service,arm if capacity==320 else "limited")
            if plan!=expected:
                raise ValueError((key,capacity,plan,expected))
            if capacity==200:
                control = restricted_reference(base.service,capacity)
                match = design(service,"fixed" if service=="four" else "limited")
                if (control.length,control.spread)!=(match.length,match.spread):
                    raise ValueError("Different 054 restricted-load choice")
            print("Verified",key,capacity,describe(plan),"proposed",describe(proposed),flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("service",nargs="*",type=int,metavar="B_N_M")
    parser.add_argument("--verify",action="store_true",help="Recompute all frozen choices and compare with study57.py")
    parser.add_argument("--target",type=float,nargs="+",default=TARGETS)
    parser.add_argument("--capacity",type=int,default=320,help="Maximum provisioned load, fixed before deployment")
    parser.add_argument("--minimum",type=float,default=.1,help="Minimum model saving in dB required to propose a change")
    args = parser.parse_args()
    job.compare.build_worker()
    if args.verify:
        verify()
        raise SystemExit
    if len(args.service)!=3:
        parser.error("Supply message bits, complex channel uses and receive antennas in that order")
    base = reference(tuple(args.service))
    plan,detail = recommend(base,args.capacity,tuple(args.target),args.minimum)
    w,e = plan.allocation()
    print(plan)
    print("Labels and relative energies",list(zip(np.rint(w*2**plan.j).astype(int).tolist(),e.tolist())))
    print("Modelled loads",detail["loads"],"and error targets",detail["objectives"])
    print("Screened candidate",describe(detail["candidate"]),"worst model saving (dB)",round(float(detail["worst"]),4))
    print("Candidate savings range across interference assumptions (dB)")
    for target,x in zip(detail["objectives"],detail["gain"].transpose(1,0,2)):
        print(target,np.stack((x.min(0),x.max(0))).round(3))
