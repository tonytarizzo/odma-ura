"""Truth-assisted additions and replacements at a failed fixed action. Never used by the receiver."""
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

from panels53 import Frame, joint53, radio, rows, stable


def additions(frame,action,missed,false=()):
    """Append all valid same-placement substitutions after the additions, then score distinct-placement pairs."""
    m = frame.model
    words = list(missed.elements())
    if len(words)<2 or set(words)&set(action) or action.total()+2>radio.MAX_K:
        raise ValueError("Expected room for two previously absent payloads")
    moves = [m.symbols(w) for w in words]
    for w in false:
        if action[w]!=1:
            raise ValueError("The replacement formula requires a single excess copy")
        place,old = m.symbols(w)
        moves.extend((q,x-old) for q,x in moves[:len(words)] if q==place)
    p,x = map(np.array,zip(*moves))
    change = (np.arange(len(p))<len(words)).astype(int)
    y = stable.subtract(frame,action)
    at = m.positions[p]
    A = csr_matrix((x.ravel(),(np.repeat(np.arange(len(p)),256),at.ravel())),shape=(len(p),m.n))
    gram = (A@A.T).toarray()
    dr = np.diag(gram)-2*(A@y)
    size = action.total()
    prior = np.r_[0.,np.cumsum(np.log(size+np.arange(1,3))-m.B*np.log(2.))]
    def gain(z,n):
        return -.5*m.n*np.log1p(z/(y@y))+prior[n]
    g = gain(dr,change)
    i,j = np.triu_indices(len(p),1)
    keep = p[i]!=p[j]
    i,j = i[keep],j[keep]
    both = gain(dr[i]+dr[j]+2*gram[i,j],change[i]+change[j])
    lose = (g[i]<=0.)&(g[j]<=0.)
    joint = lose&(both>0.)
    return g,i,j,both,lose,joint


def audit():
    totals = []
    for r in rows("dev"):
        out = Counter(dict(r["action"]))
        if 3*r["initial"]<=4*out.total():
            continue
        m = stable.geometry(r["bank_seed"],"shelf")
        obs,labels = radio.transmit(m,0,r["seed"],r["k"],r["db"]/100)
        frame = Frame(m,obs.y)
        if not joint53.shortage(frame,out):
            continue
        def placements(c):
            return Counter(w>>m.b for w in c.elements())
        missing,false = Counter(labels)-out,out-Counter(labels)
        wrong = placements(missing)&placements(false)
        g,i,j,both,lose,joint = additions(frame,out,missing,false)
        n = missing.total()
        stats = [false.total(),wrong.total(),n,sum(g[:n]>0),len(g)-n,sum(g[n:]>0)]
        for count in range(3):
            mask = ((i>=n).astype(int)+(j>=n))==count
            stats.extend([mask.sum(),lose[mask].sum(),joint[mask].sum()])
        add = j<n
        print(r["seed"],*stats,"max interaction for additions",round(max((both-g[i]-g[j])[add]),2))
        totals.append(stats)
        del m,obs,frame
    print("false, right placement, additions, wins, replacements, wins, then pairs / both fail / joint wins for 0–2 replacements",
          np.sum(totals,axis=0))


def deficit(u, scale, estimate, t, grouped):
    """Test M/K > t from an arbitrary returned histogram. No normal approximation for K."""
    from scipy.special import stdtrit
    n = len(u)
    subsets = ((np.arange(1,2**n)[:,None]>>np.arange(n))&1) if grouped else np.ones((1,n))
    # Half of the one-sided budget protects the ordinary total, half protects all proper subsets.
    alpha = np.full(len(subsets),.00025/max(1,len(subsets)-1))
    alpha[-1] = .00025 if grouped else .0005
    contrast = subsets-t
    radius = stdtrit(radio.N-n,1.-alpha)*np.linalg.norm(contrast*scale,axis=1)
    return bool(np.any(contrast@u-subsets@estimate>radius))


def alarms():
    """Recover sufficient statistics for the meter from saved, unclipped simulations."""
    from panels53 import truth
    from energy53 import cases
    m = stable.geometry(5312999,"shelf")
    slot = m.positions[:,0]
    n,d = len(m.count),m.n-len(m.count)
    def histogram(words):
        return np.bincount(slot[[w>>m.b for w in words]],minlength=n)
    for records in (rows("dev"),[a for _,a in cases()]):
        for t in (.05,.25):
            stats = np.zeros(7,int)
            for r in records:
                if r["clipped"]:
                    raise ValueError("Requires the unmodified variance statistic")
                # Regeneration only. The alarm gets the eight readings, data norm and output.
                labels,_ = truth(r["seed"],r["k"])
                v = 1/(200*10**(r["db"]/1000))
                z = np.random.default_rng([46102,r["seed"]]).standard_normal(n)
                u = histogram(labels)+np.sqrt(v)*m.count*z
                np.testing.assert_allclose(u.sum(),r["initial"],atol=1.e-10,rtol=0.)
                norm2 = d*r["relative"]*v+(u/m.count)@m.meter
                scale = m.count*np.sqrt(norm2/d)
                estimate = histogram(Counter(dict(r["action"])).elements())
                simple,grouped = [deficit(u,scale,estimate,t,g) for g in [False,True]]
                fail = r["final"]["miss"]>r["k"]*t
                stats += [fail,simple,grouped,simple and not grouped,grouped and not simple,
                          simple and not fail,grouped and not fail]
            print(len(records),t,"failed / total flag / group flag / total only / group only / errors",stats)


def compatibility():
    """Check the two shortage rules on sparse and bright frames, then test the strict pair pass after joint inference."""
    from itertools import groupby
    from panels53 import audited, possible, sweep
    bright = sweep.saved("pairs","strict",["shelf.certified.blind"])
    if any(possible(r,Counter(dict(r["entry"])),"target") for r in bright):
        raise ValueError("Need a full replay before using the high-SNR comparison")
    print("Bright frames excluding either shortage trigger",len(bright))
    sparse = sweep.saved("sparse","thin")
    triggers = Counter()
    for bank,group in groupby(sorted(sparse,key=lambda r:r["bank_seed"]),key=lambda r:r["bank_seed"]):
        m = stable.geometry(bank,"shelf")
        for r in group:
            obs,_ = radio.transmit(m,0,r["seed"],r["k"],r["db"]/100)
            frame = Frame(m,obs.y)
            out = Counter(dict(r["action"]))
            for mode in ["belief","target"]:
                triggers[mode] += int(joint53.shortage(frame,out,mode))
        del m,frame,obs
    print("Sparse frames",len(sparse),"possible first retries",triggers,flush=True)
    for name in ("low","high"):
        items = []
        for r in audited(name,"target"):
            m = stable.geometry(r["bank_seed"],"shelf")
            obs,labels = radio.transmit(m,0,r["seed"],r["k"],r["db"]/100)
            start = r.get("extension",r)
            initial = Counter(dict(start["action"]))
            end,info = stable.check_pairs(Frame(m,obs.y),initial,{},guard=True)
            score = radio.score(labels,end)
            items.append([end!=initial,score["miss"]-start["final"]["miss"],score["false"]-start["final"]["false"],
                          info["pair_tries"],info["extra_seconds"]])
            del m,obs
        a = np.array(items)
        print(name,len(a),"changes, delta miss/false, pair tries, mean seconds",a[:,:4].sum(0),a[:,4].mean(),flush=True)


if __name__=="__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--compatibility",action="store_true")
    if parser.parse_args().compatibility:
        compatibility()
    else:
        audit()
        alarms()
