"""Propose LLRs using only public geometry and whitened observations. No tag checks inside the fit."""
import numpy as np

import array54 as arr
import refine54 as ref
import service54 as s


def subtract(bank,z,p,rows,pred,step=.5):
    total = ref.scatter(bank,z,p,pred)
    if np.sum(total**2)>np.sum(z**2):
        return None
    return rows-step*(arr.align(bank,total,p)-pred)


def rotate(clean,axis,votes,snr):
    # Direction update in the tangent plane. Exclude each chip from its own residual vote.
    x = ref.dot(clean,axis)
    mu = votes-x*(votes*x).sum(1,keepdims=True)/(x*x).sum(1,keepdims=True)
    delta = np.einsum("ijk,ij->ik",clean,mu)
    offset = ref.dot(clean,delta)-x*(axis*delta).sum(1,keepdims=True)
    offset -= mu*((clean*clean).sum(2)-x*x)
    return x+offset/(x.shape[1]*snr[:,None])


def joint(plan,bank,z,p,mode):
    rows,snr,axis,g,scale = ref.components(bank,z,p)
    signs = bank.sign[p]
    base = ref.dot(rows,axis)
    if mode.startswith("leave_"):
        from moment import symbols,fit
        polar = s.code(plan.payload,plan.r,plan.length)
        clean = rows
        for _ in range({"leave_once":1,"leave_raw":1,"leave_axis":1,"leave_twice":2,"leave_thrice":3}[mode]):
            votes,_ = symbols(clean,signs,polar,axis,g,scale)
            clean = fit(bank,p,votes,z,scale,cavity=True)
        if mode=="leave_axis":
            _,axis = arr.project(clean)
        x = ref.dot(clean,axis) if mode=="leave_raw" else rotate(clean,axis,votes,snr)
        return 2*np.sqrt(snr)[:,None]*signs*x
    if mode.startswith("mix_") or mode.startswith("fit_"):
        from moment import waveform,coupled
        polar = s.code(plan.payload,plan.r,plan.length)
        if mode.startswith("fit_"):
            pred,votes,step = coupled(bank,z,p,rows,signs,polar,axis,g,scale,mode[4:])
        else:
            pred,votes,step = waveform(rows,signs,polar,axis,g,scale,mode[4:])
        clean = subtract(bank,z,p,rows,pred,step)
        if clean is None:
            return None
        return 2*np.sqrt(snr)[:,None]*signs*rotate(clean,axis,votes,snr)
    gain = g[:,None]
    x = gain*base
    if mode in ("cal","li","li_axis","bp","bp_axis","axis"):
        x /= scale[:,None]
    votes = np.tanh(x)
    if mode in ("li","li_axis","bp","bp_axis"):
        polar = s.code(plan.payload,plan.r,plan.length)
        if mode.startswith("li"):
            import soft
            votes = signs*soft.posterior(polar,2*x*signs)
        else:
            votes = np.tanh(x+.5*signs*ref.extrinsic(2*x*signs,polar.frozen))
    elif mode not in ("cal","plain","axis","second","second_axis"):
        raise ValueError(mode)
    pred = (gain*votes)[:,:,None]*axis[:,None,:]
    clean = subtract(bank,z,p,rows,pred)
    if clean is None:
        return None
    if mode.startswith("second"):
        import soft
        polar = s.code(plan.payload,plan.r,plan.length)
        votes = signs*soft.posterior(polar,2*gain*ref.dot(clean,axis)*signs)
        pred = (gain*votes)[:,:,None]*axis[:,None,:]
        clean = subtract(bank,z,p,rows,pred)
        if clean is None:
            return None
    value = rotate(clean,axis,votes,snr) if mode.endswith("axis") else ref.dot(clean,axis)
    return 2*np.sqrt(snr)[:,None]*signs*value


def cancel(x,y,active,noise=None):
    gram = (x.conj()@x.T).toarray()
    rhs = x.conj()@s.f.complex_view(y)
    residual = y-s.f.iq(x.T@np.linalg.solve(gram,rhs))
    if noise is not None:
        # Estimate the remaining complex variance per site on the complement of the accepted span.
        var = max(2*noise,np.sum(residual[:active]**2)/((active-x.shape[0])*(y.shape[1]//2)))
        gram[np.diag_indices(len(gram))] += var
        residual = y-s.f.iq(x.T@np.linalg.solve(gram,rhs))
    return residual


def run(scenario,*,mode="second_axis",budget=2560,ordered=False,refit=True,head=32,direct=False,
        cache=False,profile=False,ridge=False,group=0):
    """Blind array receiver with the 054 verification, retry and frame veto."""
    from collections import Counter
    from scipy.special import betainccinv

    plan,bank,y = scenario.design,scenario.bank,scenario.y
    a,b = plan.service,plan.payload
    if (plan.j,plan.width,plan.score)!=(15,32,"scatter") or not 18<=plan.r<=24 or a.m<2 or not 0<budget<=plan.allowance:
        raise ValueError("Expected 15 placement bits, 18–24 check bits and a bounded search")
    if (bank.n,bank.quiet,bank.r,bank.sites.shape,bank.checks.shape)!=(a.n,plan.quiet,plan.r,(1<<plan.j,plan.length),(1<<plan.j,b+17)):
        raise ValueError("Mismatched public geometry or checks")
    if bank.turn.shape!=bank.sites.shape or bank.sign.shape!=bank.sites.shape or not np.array_equal(bank.energy,s.energy(plan)):
        raise ValueError("Mismatched public waveform")
    if group and (group not in (1,2,3) or not direct or mode!="fit_joint1"):
        raise ValueError("Grouped search requires the direct array receiver")
    if not 1<=head<=plan.width or not bank.quiet or y.shape!=(a.n,2*a.m) or np.iscomplexobj(y) or not np.isfinite(y).all():
        raise ValueError("Expected real IQ observations with quiet samples")
    v = float(np.mean(y[-bank.quiet:]**2))
    if not 0<v<np.inf:
        raise ValueError("Invalid noise measurement")
    active = a.n-bank.quiet
    raw = (np.sum(y[:active]**2)-2*active*a.m*v)/a.m
    enabled = bool(raw*plan.length>=active)
    labels,rounds,seen = [],[],set()
    spent,tested,exhausted = 0.,0,False
    residual = y
    skipped,wide,added = 0,0,0
    resumed = False
    failed = {}

    def check(p,data):
        nonlocal spent,tested,exhausted
        if cache and len(data):
            old = failed.setdefault(p,set())
            # The antipodal bit is never checked. Only already-observed failures are free.
            keys = [row.tobytes() for row in np.packbits(data[:,:-1],axis=1)]
            keep = [i for i,key in enumerate(keys) if key not in old]
            data = data[keep]
            if not len(data):
                return
        room = int((budget-spent)*(1+len(labels)))
        if room<=0:
            exhausted = True
            return
        word,hits = s.verify(plan,bank.checks[p],data[:room])
        if cache and hits:
            old.update(keys[i] for i in keep[:hits-int(word is not None)])
        spent += hits/(1+len(labels))
        tested += hits
        if word is not None:
            label = (int(p)<<b)|word
            if label not in labels:
                labels.append(label)
                seen.add(p)

    polar = s.code(b,plan.r,plan.length)
    for step in range(plan.passes):
        if group:
            import scramble
            p,soft,bypass = scramble.search(plan,bank,residual,group,seen,enabled)
            skipped += bypass
        else:
            if direct:
                import screen
                p,score,soft = screen.screen(plan,bank,residual,plan.cutoff)
            else:
                p,score,soft = s.f.screen(bank,residual,plan.limit,weighted=True,noise=v,scatter=True)
            use = (score>=plan.cutoff)&~np.isin(p,list(seen))
            p,soft = p[use],soft[use]
            if enabled and len(p)>1:
                adjusted = joint(plan,bank,arr.whiten(bank,residual)[0],p,mode)
                if adjusted is None:
                    skipped += 1
                else:
                    soft = adjusted
        old = len(labels)
        batches = []
        if profile:
            aligned = arr.align(bank,arr.whiten(bank,residual)[0],p)*bank.sign[p,:,None]
        for i,(q,x) in enumerate(zip(p,soft)):
            data,cost = s.paths(x,polar,plan.width)
            good = cost<=plan.length*s.f.LN2-plan.margin
            if profile:
                match = (1.-2.*polar.encode(data))@aligned[i]
                ratio = np.maximum(1.,np.sum(match**2,axis=1)/(plan.length*2*a.m))
                score = a.m*(ratio-1.-np.log(ratio))
                good &= score>=a.bits*s.f.LN2-np.log(s.CAP)
            batches.append((q,data[good],float(cost[0])))
        if ordered:
            batches.sort(key=lambda item:item[2])
        count = len(batches)
        for q,data,_ in batches:
            if len(labels)>=s.CAP or exhausted:
                break
            check(q,data[:head])
        # An informative pass changes the residual. Spend checks on the old tails only when progress slows.
        if head<plan.width and len(labels)-old<4:
            for q,data,_ in batches:
                if len(labels)>=s.CAP or exhausted:
                    break
                if q not in seen and len(data)>head:
                    check(q,data[head:])
        if not resumed and not exhausted and enabled and old==len(labels) and 16<=old<s.CAP:
            resumed = True
            for q,data in ref.proposals(plan,bank,residual,p[:128],width_only=not refit):
                wide += 1+int(refit)
                count += 1+int(refit)
                check(q,data)
                if exhausted or len(labels)==s.CAP:
                    break
            added = len(labels)-old
        rounds.append((count,len(labels)-old))
        if len(labels)==old or exhausted or len(labels)==s.CAP:
            break
        x = s.waveform(plan,bank,labels)
        residual = cancel(x,y,active,v if ridge else None)
    veto = False
    if labels:
        x = s.waveform(plan,bank,labels)
        peaks = np.sum(abs(x.conj()@s.f.complex_view(y))**2,axis=1)/bank.energy[[w>>b for w in labels]]
        bound = betainccinv(a.m,a.m*(bank.n-1),.001*2.**(-a.bits))
        veto = bool(peaks.max()<bound*np.sum(y*y))
    primary = len(labels)
    if not veto and not exhausted and 64<=primary<s.CAP:
        count = 0
        for q,x in arr.revisit(bank,residual,labels,b,plan.cutoff):
            data,cost = s.paths(x,polar,plan.width)
            check(q,data[cost<=plan.length*s.f.LN2-plan.margin])
            count += 1
            if exhausted or len(labels)==s.CAP:
                break
        rounds.append((count,len(labels)-primary))
    meta = dict(rounds=rounds,calls=sum(n for n,_ in rounds),tested=tested,spent=spent,exhausted=exhausted,veto=veto,
                raw=float(raw),estimate=int(np.clip(np.rint(raw),0,s.CAP)),vhat=v,extra=labels[primary:],wide=wide,
                added=added,skipped=skipped,enabled=enabled)
    return Counter() if veto else Counter(labels),meta


def proposed(scenario,*,ridge=False,profile=False,group=0,all_masks=False):
    """Fixed by installed array size. Final verification is append-only and shares the same check budget."""
    from terminal import append

    p = scenario.design
    direct = p.service.m>=12
    if not 18<=p.r<=20 or p.allowance>2560:
        raise ValueError("Unsupported tag account")
    mode = "fit_joint1" if direct else "leave_thrice"
    out,meta = run(scenario,mode=mode,direct=direct or all_masks,ordered=p.r==20 or profile,ridge=ridge,
                   profile=profile,cache=profile,budget=p.allowance,group=group)
    added,calls,hits,total = [],0,0,meta["spent"]
    if not (meta["veto"] or meta["exhausted"]):
        added,calls,hits,total = append(scenario,list(out),meta["spent"],"posterior")
        out.update(added)
    meta["terminal"] = added
    meta["final_calls"] = calls
    meta["calls"] += calls
    meta["spent"] = total
    meta["tested"] += hits
    meta["rounds"].append((calls,len(added)))
    return out,meta
