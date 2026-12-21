"""Change only the placement shortlist in the local Li reconstruction. This is a sensitivity check."""
from argparse import ArgumentParser
from collections import Counter
import json
from time import perf_counter

import numpy as np

import trials as t
import li
import readout
from bench import PANELS
from common import pack

SETS = {"li16":(range(18),(-8.,-7.5,-7.,-6.)), "li8":(range(16),(-5.6,-4.,-3.5,-3.,-2.)),
        "li8long":(range(4),(-5.3,)), "li8high":(range(4),(-5.3,))}


def scores(frame,h):
    # In real IQ coordinates one common signed channel vector contributes on a fraction L/n of data sites.
    y = t.s.f.iq(frame.y[frame.bank.a.shape[1]:])
    x = t.s.f.iq(h)
    rho = li.L/len(y)
    cov = frame.n0/2*np.eye(x.shape[1])+rho*x.T@x
    w = np.linalg.solve(cov,x.T).T
    w /= 1-rho*(w*x).sum(1,keepdims=True)
    u = y@w.T
    return np.logaddexp(u,-u)-np.log(2.)


def run(scenario):
    m = scenario.y.shape[1]
    if scenario.real or m not in (8,16) or scenario.bank.code.payload_bits!=68:
        raise ValueError("Expected the 100-bit, 8 or 16 antenna pilot reconstruction")
    ids,h = li.amp(scenario,scalar=m==8,step=.7 if m==8 else 1.)
    if not len(ids):
        return Counter(),dict(ids=[],options=[])
    score = (scenario.bank.mask@np.ascontiguousarray(scores(scenario,h),np.float32)).T
    top = np.argpartition(-score,9,axis=1)[:,:10]
    coarse = np.take_along_axis(top,np.argsort(-np.take_along_axis(score,top,axis=1),axis=1),axis=1)
    mp = li.iterate(scenario,ids,h,coarse,"mp","shared")
    joint = li.iterate(scenario,ids,h,mp[:,:5],"joint","shared")
    ca = []
    li.iterate(scenario,ids,h,joint[:,:1],"data","shared",ca)
    words = [(int(p)<<84)|(int(j)<<68)|pack(row) for p,j,row in zip(ids,joint[:,0],ca) if row is not None]
    return Counter(words),dict(ids=ids.tolist(),options=coarse.tolist())


def associate(scenario,*,adaptive=False):
    """Real unit-gain diagnostic. Rerank common placements by pilot-specific polar evidence."""
    import moment

    if not scenario.real:
        raise ValueError("Expected real unit gains")
    ids,h = li.unit_amp(scenario)
    if not len(ids):
        return Counter(),dict(ids=[],options=[])
    b = scenario.bank
    y = scenario.y[b.a.shape[1]:,0]
    if adaptive and len(ids)>10:
        top = np.argsort(-(b.mask@abs(y)))[:len(ids)]
    else:
        top = li.coarse(scenario,h[:1],"magnitude")[0]
    llrs = 2*y[b.sites[top]]/(scenario.n0/2+max(0,len(ids)-1)*li.L/len(y))
    inverse = np.argsort(li.permute(b,ids),axis=1)
    options = np.empty((len(ids),1),int)
    for i,order in enumerate(inverse):
        _,_,mass = moment.paths(b.code,llrs[:,order])
        options[i] = top[mass.argmax()]
    ca = []
    li.iterate(scenario,ids,h,options,"data","real",ca)
    words = [(int(p)<<84)|(int(j)<<68)|pack(row) for p,j,row in zip(ids,options[:,0],ca) if row is not None]
    return Counter(words),dict(ids=ids.tolist(),options=options.tolist())


def real(read):
    import cluster55
    import study55 as st

    root = t.OUT/"shortlist"
    root.mkdir(parents=True,exist_ok=True)
    for panel in (p for p in st.panels() if p.real):
        stats = []
        for i in range(panel.frames):
            seed,public = panel.seeds(i)
            path = root/f"{panel.name}-{seed}.json"
            if not read and not path.exists():
                bank = st.bank(panel,"li",public)
                frame,words = li.transmit(bank,seed,panel.k,3.,1)
                out,meta = associate(frame)
                path.write_text(json.dumps(dict(action=list(out),**meta)))
            record = json.loads(path.read_text())
            base = cluster55.filename(st.OUT.parent/"local"/st.release(),panel,i)
            old, = [r for r in cluster55.read(base,panel,i,st.release()) if r["db"]==3.]
            words = t.s.words(seed,panel.k,100)
            pairs = {w>>68 for w in words}
            pick = {p<<16|j for p,(j,) in zip(record["ids"],record["options"],strict=True)}
            if len(pick)!=old["candidates"] or any(w>>68 not in pick for w in record["action"]):
                raise ValueError("Changed pilot discovery or invalid action")
            err = t.score(words,record["action"])
            stats.append([old["detected"],old["selected"],len(pairs&pick),panel.k-old["miss"],panel.k-err["miss"],err["false"]])
        print(panel.name,"detected, selected (original, polar), correct (original, polar), false",np.sum(stats,axis=0))


def holdout(read):
    """Independent draws on either side of the ten-placement shortlist capacity."""
    root = t.OUT/"shortlist"
    root.mkdir(parents=True,exist_ok=True)
    for k in (10,20):
        counts = []
        for i in range(16):
            seed = 56580000+100*k+i
            path = root/f"unit-{seed}.json"
            if not read and not path.exists():
                bank = li.bank(seed+5000,n=30000,real=True)
                frame,_ = li.transmit(bank,seed,k,3.,1)
                _,old = li.run(frame)
                words,meta = associate(frame)
                top = li.coarse(frame,np.ones((1,1)),"magnitude")[0].tolist()
                expanded = associate(frame,adaptive=True)[0] if len(meta["ids"])>10 else words
                path.write_text(json.dumps(dict(top=top,old=old["ca"],action=list(words),expanded=list(expanded),**meta)))
            r = json.loads(path.read_text())
            if not all(j in r["top"] for j, in r["options"]):
                raise ValueError("Placement outside the common shortlist")
            truth = t.s.words(seed,k,100)
            detected = len(set(r["ids"])&{w>>84 for w in truth})
            eligible = sum((w>>68)&65535 in r["top"] for w in truth if (w>>84) in r["ids"])
            before,after = [t.score(truth,r[key]) for key in ("old","action")]
            if k-min(before["miss"],after["miss"])>eligible:
                raise ValueError("Decoding beyond eligible pairs")
            expanded = t.score(truth,r["expanded"])
            counts.append((k,detected,eligible,k-before["miss"],k-after["miss"],k-expanded["miss"],
                           before["false"],after["false"],expanded["false"]))
        print(k,"sent, detected, eligible, correct and false (original, polar, expanded)",np.sum(counts,axis=0),flush=True)


def experiment(name,read,compare):
    indices,grid = SETS[name]
    offset,bank,k,m,_ = PANELS[name]
    old = readout.panel(name,indices,grid)
    data = []
    for i,controls in zip(indices,old):
        path = t.OUT/"shortlist"/f"{name}-{i}.json"
        seed,public = offset+i,bank+i
        truth = t.s.words(seed,k,100)
        if not read and not path.exists():
            b = li.bank(public,pilot=400 if name=="li8long" else 200)
            rows = []
            for db in grid:
                frame,words = li.transmit(b,seed,k,db,m)
                if truth!=words:
                    raise ValueError("Mismatched public source")
                start = perf_counter()
                out,meta = run(frame)
                rows.append(dict(seed=seed,public=public,db=db,seconds=perf_counter()-start,action=list(out),**meta))
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(json.dumps(rows,allow_nan=False))
            print(name,seed,flush=True)
        rows = json.loads(path.read_text())
        for r,reference,db in zip(rows,controls,grid,strict=True):
            if (r["seed"],r["public"],r["db"])!=(seed,public,db):
                raise ValueError("Unpaired frame")
            pairs = {p<<16|j for p,opts in zip(r["ids"],r["options"],strict=True) for j in opts}
            if len(pairs)!=10*len(r["ids"]) or any(x>>68 not in pairs for x in r["action"]):
                raise ValueError("Returned pair outside shortlist")
            retained = len(pairs&{x>>68 for x in truth})
            for a,action,kept in (("magnitude",reference["ca"],reference["retained"]),("covariance",r["action"],retained)):
                data.append(dict(seed=seed,public=public,db=db,arm=a,k=k,service=name,retained=kept,**t.score(truth,action)))
    for a in ("magnitude","covariance"):
        sub = [r for r in data if r["arm"]==a]
        print(name,a,"retained / combined %",np.round([np.mean([[r["retained"],100*r["combined"]] for r in sub if r["db"]==d],0)
                                                      for d in grid],3))
    if len(grid)>1:
        import measure
        if compare:
            if name=="li16":
                levels = (-9.5,-9.,-8.5,-8.,-7.,-6.,-4.)
                baseline = readout.paired(name,indices,levels)
                extra = measure.archive("pilot16")
                for i,cases in zip(indices,baseline,strict=True):
                    for x,r in zip(levels,cases,strict=True):
                        extra.append(dict(seed=offset+i,public=bank+i,db=x,arm="final",k=k,combined=r["combined"]))
            else:
                import replay
                extra = replay.matched(dict(replay.selections())["anchor100"],("new","lp"))
            data.extend(dict(r,service=name) for r in extra)
        measure.compare(data,.10,"magnitude")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("names",nargs="*")
    parser.add_argument("--read",action="store_true")
    parser.add_argument("--compare",action="store_true",help="Also load the paired 054 and 056 receiver decisions")
    args = parser.parse_args()
    for panel in args.names or SETS:
        if panel=="real":
            real(args.read)
        elif panel=="holdout":
            holdout(args.read)
        else:
            experiment(panel,args.read,args.compare)
