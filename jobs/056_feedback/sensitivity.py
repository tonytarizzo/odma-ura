"""Where does power variation help? Continuous population calculations for the public power table."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammainc, gammaln

import power
import trials


def law(plan,split=0.):
    g = power.g
    m = plan.service.m
    q = g.quantiles(g.load(plan.payload,plan.r,plan.length,m,plan.width),plan.cutoff)
    weights,p = plan.allocation()
    if split:
        weights,p = np.tile(weights/2,2),np.r_[p*(1-split),p*(1+split)]
    w = weights[:,None]/len(q)
    p = p[:,None]
    slope = plan.length*q/(2*p)

    def evaluate(z,derivatives=False):
        x = z*slope
        c,u = (w*gammainc(m,x)).sum(),(w*p*gammainc(m+1,x)).sum()
        if not derivatives:
            return c,u
        # x times the Gamma density, then advance the shape by one.
        dc = w*np.exp(m*np.log(x)-x-gammaln(m))/z
        du = dc*p*x/m
        return c,u,dc.sum(),du.sum(),(dc*(m-1-x)).sum()/z,(du*(m-x)).sum()/z
    return evaluate


def minimum(f,lo,hi):
    """Resolve distinct wells numerically. This grid search is separate from the LP bounds."""
    grid = np.geomspace(lo,hi,161)
    v = np.array([f(z) for z in grid])
    candidates = [(v[0],lo),(v[-1],hi)]
    for i in 1+np.flatnonzero((v[1:-1]<v[:-2])&(v[1:-1]<=v[2:])):
        result = minimize_scalar(f,bounds=grid[[i-1,i+1]],method="bounded",options={"xatol":1.e-13})
        if not result.success:
            raise ArithmeticError(result.message)
        candidates.append((result.fun,result.x))
    return min(candidates)


def transition(evaluate,eps):
    s = brentq(lambda z:evaluate(z)[0]-eps,0.,10.)
    _,u,_,du,_,_ = evaluate(s,True)
    def slope(z):
        return (evaluate(z)[1]-u)/(z-s) if z>s else du
    # Beyond this endpoint the entire remaining energy cannot beat the derivative at s.
    peak,_ = minimum(lambda z:-slope(z),s,s+(1-u)/du)
    return s,-1/peak


def sensitivity(evaluate,s,beta):
    """Noise tolerance and its derivative w.r.t. variance of an independent mean-one multiplier."""
    n,z = minimum(lambda z:z-beta*evaluate(z)[1],s,s+beta)
    _,_,dc,du,ddc,ddu = evaluate(z,True)
    derivative = -beta*z*z*ddu/2
    if z==s:
        derivative -= (1-beta*du)*(s+s*s*ddc/(2*dc))
    return n,z,derivative


def forecast(plan,k,db,eta):
    f = law(plan)
    n = 10**(-db/10)/plan.service.bits
    beta = eta*(k-1)/(plan.service.n-plan.quiet)
    z = n+beta
    for _ in range(5000):
        y = n+beta*f(z)[1]
        if abs(y-z)<1.e-12:
            return f(y)[0]
        z = y
    raise ValueError("Slow convergence near a stall")


def compare():
    import measure
    table = []
    for k in (100,250,300,320):
        name = f"split{k}"
        rows = measure.archive(name)
        for db in sorted({r["db"] for r in rows}):
            part = [r for r in rows if r["db"]==db]
            misses = []
            for arm in ("flat18","split18"):
                plan = trials.design("anchor",arm)
                sub = sorted((r for r in part if r["arm"]==arm),key=lambda r:r["seed"])
                misses.append(np.array([r["miss"]/k for r in sub]))
                rates = [forecast(plan,k,db,.97),misses[-1].mean(),np.mean([r["combined"] for r in sub])]
                print(k,db,arm,"model miss, observed miss and combined %, severe",
                      *np.round(100*np.array(rates),2),np.sum(misses[-1]>=.5))
            delta = 100*(misses[0]-misses[1])
            boot = np.random.default_rng(5612).choice(delta,(4000,len(delta))).mean(1)
            print("paired miss reduction (percentage points)",np.round([delta.mean(),*np.quantile(boot,[.025,.975])],2))
            table.append((k,db,delta.mean(),*np.quantile(boot,[.025,.975])))
    return table


def plot(table):
    import allocation
    from results56 import axes,plt
    fig,(ax,bars) = axes("When does splitting packet power help?",
                         "8 antennas   /   Equal energy versus 0.85 and 1.15 in equal shares   /   Positive values favour the split",2)
    k = np.arange(100,321)
    for goal,color in ((.075,"#00796B"),(.01,"#7D519F")):
        limits = []
        for arm in ("flat18","split18"):
            plan = trials.design("anchor",arm)
            q,p = plan.allocation()
            s,beta = transition(law(plan),goal)
            z = np.linspace(s,s+.11,1201)
            _,u = allocation.curves(plan,p,z)
            load = .97*(k-1)/(plan.service.n-plan.quiet)
            limits.append((z-np.outer(load,u@q)).min(1))
        ax.plot(k,10*np.log10(limits[1]/limits[0]),label=f"{goal*100:g}% misses",lw=2,color=color)
    ax.set_title("Population model",loc="left",weight="bold",size=11)
    ax.set_ylabel("Energy saving (dB)",fontsize=10)
    ax.set_xlabel("Active devices",fontsize=10)
    ax.set_xticks([100,150,200,250,300,320])
    ax.legend(frameon=False,fontsize=9,loc="upper left")
    bars.set_title("Completed receiver",loc="left",weight="bold",size=11)
    means,lo,hi = np.asarray(table).T[-3:]
    err = np.stack((means-lo,hi-means))
    bars.bar(np.arange(len(table)),means,yerr=err,width=.6,color=np.where(means>0,"#00796B","#A25847"),
             error_kw={"ecolor":"#344E63","capsize":3,"elinewidth":1.25})
    bars.set_xticks(np.arange(len(table)),[f"{k}\n{db:g}" for k,db,*_ in table])
    bars.set_xlabel("Active devices and transmit energy (dB)",fontsize=10)
    bars.set_ylabel("Miss reduction (percentage points)",fontsize=10)
    for panel in (ax,bars):
        panel.axhline(0,c="#597185",lw=1)
    fig.subplots_adjust(wspace=.3,bottom=.20)
    fig.savefig(trials.OUT/"split.png",dpi=168)
    plt.close(fig)


if __name__=="__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("--compare",action="store_true")
    power.g.OUT = trials.OUT
    if parser.parse_args().compare:
        plot(compare())
        raise SystemExit
    print("service table miss budget, critical load at eta=.97, then noise slope at 100, 250, 320 (C cutoff, S stall)")
    for service in ("four","anchor","sixteen","large"):
        for arm in (("equal","narrow18","lp","new") if service=="anchor" else ("equal",)):
            plan = trials.design(service,arm)
            scale = (plan.service.n-plan.quiet)/.97
            evaluate = law(plan)
            for goal in (.075,.01):
                s,b = transition(evaluate,goal)
                slopes = []
                for k in (100,250,320):
                    n,z,change = sensitivity(evaluate,s,(k-1)/scale)
                    slopes.append(("C" if z==s else "S")+f"{change:+.4f}")
                print(service,arm,goal,round(1+scale*b,1),*slopes)
