"""Blind recovery study. The public model and one real observation are the only inputs."""
from collections import Counter
from copy import copy
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

import blind
import basis
import physical_score
from blind import Frame, Projected, N, feedback, radio
from code_design import Tree
from challenge import correct
from residual import subtract
from trim import count_limits, trim


def signed_mixture(a, *, axis, b):
    """At high SNR an exponentially unlikely rival can give the largest unweighted log density."""
    try:
        with np.errstate(over="raise"):
            return logsumexp(a,axis=axis,b=b)
    except FloatingPointError:
        # The weighted sum can be finite when dividing by the weight at the maximum overflows.
        if np.any(b<0.) or not np.all(np.isfinite(b)):
            raise
        logb = np.log(b,where=b>0.,out=np.full_like(b,-np.inf))
        value = np.logaddexp.reduce(a+logb,axis=axis)
        if not np.all(np.isfinite(value)):
            raise
        return value


class Split:
    """A prefix-free extension. Split some 15-bit leaves, leaving every other waveform untouched."""
    def __init__(self, base, stop, seed):
        self.B,self.n,self.code = base.B,base.n,base.code
        self.short = radio.PolarCode(84,256,16,128)
        self.count,self.meter,self.mean = base.count,base.meter,base.mean
        self.p,self.stop = base.p+stop,stop
        self.child = np.arange(self.p)%base.p < stop
        self.mass = np.where(self.child,.5,1.)/base.p
        rng = np.random.default_rng([53015,seed])
        rows = base.positions[:stop].copy()
        for row in rows:
            row[1:] = len(self.count)+np.sort(rng.choice(N-len(self.count),255,replace=False))
        self.positions = np.vstack((base.positions,rows))
        self.amplitudes = np.vstack((base.amplitudes,base.amplitudes[:stop]))
        self.pattern_energy = np.r_[base.pattern_energy,base.pattern_energy[:stop]]
        if self.mass.sum()!=1. or abs(self.mass@self.pattern_energy-1.)>1.e-12:
            raise ValueError("Invalid prefix tree")

    def word(self,p,payload):
        p = int(p)
        if self.child[p]:
            return ((p%32768)<<85) | ((p//32768)<<84) | radio.integer(payload)
        return (p<<85) | radio.integer(payload)

    def symbols(self,word):
        from framework.polar_tractable import bits
        p = word>>85
        if p<self.stop:
            p += 32768*((word>>84)&1)
        code = self.short if self.child[p] else self.code
        return p,self.amplitudes[p]*(1.-2.*code.encode(bits(word,code.payload_bits)))


def geometry(seed, profile):
    if profile=="range8":
        from precision import allocate_sites
        return allocate_sites(geometry(seed,"shelf"),[2,1,2,3])
    if profile in ("third","twothirds"):
        return Split(geometry(seed,"shelf"),10924 if profile=="third" else 21846,seed)
    if profile in ("base", "slope", "capped", "original"):
        return blind.geometry(seed, profile, "balanced")
    prefix = 16 if profile.endswith("16") else 15
    profile = profile.removesuffix("16")
    if profile in ("steps","graded","rake","shelf"):
        counts = [10924,5461,5461,10922]
        level = [.677,0.,.96,1.45]
        if profile=="graded":
            counts,level = [12288,4096,5462,10922],[.686,0.,.99,1.45]
        if profile=="rake":
            counts,level = [10924,5461,5461,7281,3641],[.68,0.,.995,1.39,1.56]
        if profile=="shelf":
            level = [.695,0.,.955,1.44]
    elif profile in ("mid","rail","edge"):
        counts = [11520,11008,10240]
        level = [.675,0.,1.46]
        if profile == "rail":
            counts,level = [12000,9832,10936],[.675,0.,1.46]
        if profile == "edge":
            counts,level = [10924,10922,10922],[.67,0.,1.46]
    elif profile == "lift":
        # Raise the top third, while protecting the weakest third.
        counts = [10924,10922,10922]
        level = [.66,0.,1.49]
    elif profile in ("split","front"):
        counts = [10924,10922,7281,3641]
        level = [.665,0.,1.36,1.64] if profile=="split" else [.682,0.,1.315,1.59]
    else:
        raise ValueError(profile)
    level[1] = (sum(counts)-np.dot(counts,level))/counts[1]
    e = np.repeat(level,np.array(counts)*(1<<(prefix-15)))
    m = blind.power.coded(seed,prefix,16,e)
    if len(m.groups)!=256 or m.keys[0]!=0 or abs(m.pattern_energy.mean()-1.)>1.e-12:
        raise ArithmeticError("Invalid fixed transmitter")
    return blind.measured(m,seed,"balanced",True)


def project(frame, supplied=None):
    if type(frame) is not Frame or frame.y.shape != (N,) or not np.isfinite(frame.y).all():
        raise ValueError("Expected one real frame")
    model,y,v,c,raw = blind.meter(frame)
    floor = np.sqrt(2/N)*float(y@y)*c/N
    if not floor > 0.:
        raise ArithmeticError("Degenerate observation")
    noise = max(v,floor) if supplied is None else supplied
    return radio.Observation(model,y,noise/c,0),raw,c,dict(initial=raw,vhat=float(noise),clipped=bool(supplied is None and v<floor))


class Quick(Projected):
    """Reuse the bounded refinement after removing the energy measurement."""
    def __init__(self, s, y, h, refine, *, method):
        self.refinement = h if refine else 0
        super().__init__(s,y,h,False,method=method)

    def fit(self, power, groups):
        if isinstance(self.data,Split):
            self.prior()
        super().fit(power,groups)
        if self.refinement:
            from refine import scores
            scores(self,groups,self.refinement,.002,projected=True)
            if isinstance(self.data,Split):
                self.prior()
            super().fit(power,groups)

    def prior(self):
        offset = np.log(self.data.mass*32768)
        self.rank += offset
        self.pi += offset[:,None]

    def update_messages(self,messages,method):
        if isinstance(self.data,Split):
            from occupancy_model import Occupancy
            law = Tree(self.data.short)
            for p in messages:
                if self.data.child[p]:
                    messages[p] = law.message(Occupancy.llr(self,p,True),evidence=True)
        super().update_messages(messages,method)


def exchange(code):
    order = np.arange(256)
    order ^= (((order>>6)^(order>>7))&1)*192
    other = copy(code)
    other.frozen = code.frozen[order]
    other.information = order[code.information]
    return other,order


def peel(obs, raw, method, debug, initial=None):
    m = obs.model
    out = Counter(initial)
    y = subtract(obs,out) if out else obs.y.copy()
    estimate = int(np.clip(np.rint(raw),0,radio.MAX_K))
    limit = radio.MAX_K
    law = Tree(m.code)
    scenario = radio.PolarScenario(m,obs.y,limit,obs.noise_var)
    code = copy(m.code)
    if method not in ("peel","turn","wide","burst","deep","probe","retry","quick","late","list","list_retry"):
        raise ValueError(method)
    if method=="late":
        code.list_size = 512
    polar = method in ("turn","wide","list","list_retry")
    other,order = exchange(code) if method=="turn" else (copy(code),slice(None))
    if method!="turn":
        other.list_size = 512
    rescue = method in ("probe","retry","quick","list","list_retry")
    extra = method not in ("peel","late")
    bank_type = Quick if method in ("quick","list") else Projected
    g = basis.generator(code) if extra and not polar else None
    mixed = isinstance(m,Split)
    if mixed:
        bank_type = Quick
        short = copy(m.short)
        short.list_size = code.list_size
        variants = [(code,g,law),(short,basis.generator(short),Tree(short))]
    probes = 0
    calls,steps = Counter(),[]
    logwords = m.B*np.log(2.)
    for _ in range(36):
        left = max(0,estimate-out.total())
        width = min(left+6,limit-out.total())
        if not width:
            break
        with patch.object(feedback,"Derivative",lambda maximum:variants[0][2] if mixed else law):
            bank = bank_type(scenario,y,width,refine=width>=82,method="joint")
        queue = np.argsort(-bank.rank,kind="stable")[:width+5]
        accepted = []

        def accept(p, payload, llr, margin):
            llr[0] = 0.
            gain = bank.positive-llr[code.encode(payload)==1].sum()
            if gain < logwords-np.log(max(1,left-len(accepted))):
                return
            if margin is not None:
                alternative = bank.positive+feedback.log_average(llr)+law.message(llr,evidence=True)[2]
                if gain-alternative < code.payload_bits*np.log(2.)+margin:
                    return
            word = m.word(p,payload)
            out[word] += 1
            accepted.append(word)
            y[m.positions[p]] -= m.symbols(word)[1]
            bank.identify(int(p))

        for p in queue:
            if mixed:
                code,g,law = variants[int(m.child[p])]
            llr = bank.llr(p,True)
            llr[0] = 1024.
            data,_ = code.decode_list(llr)
            calls[code.list_size] += 1
            if len(data):
                accept(p,data[0],llr,-1. if rescue or method in ("deep","late") else None)
            if len(accepted)==width:
                break
        if extra and len(accepted)<=left/(24 if method in ("turn","wide") else 10):
            if rescue:
                n,margin = min(100,width+5,640-probes),.5
            elif polar:
                n,margin = min(96,width),0.
            else:
                n,margin = min(72,width,384-probes),1.5
            for p in queue[:n]:
                if bank.cleared[p] or len(accepted)==width:
                    continue
                probes += 1
                if mixed:
                    code,g,law = variants[int(m.child[p])]
                llr = bank.llr(p,True)
                if polar:
                    if mixed:
                        other = copy(code)
                        other.list_size = 512
                    llr[0] = 1024.
                    data,_ = other.decode_list(llr[order])
                    calls[other.list_size] += 1
                    if not len(data):
                        continue
                    payload = data[0]
                else:
                    payload,_ = basis.search(g,llr,100000)
                accept(p,payload,llr,margin)
        steps.append(accepted)
        if not accepted:
            break
    return out,dict(estimate=estimate,calls=dict(calls),rounds=list(map(len,steps)),basis={"probes":probes},trace=steps if debug else None)


def augmented(obs, raw, method, debug):
    """Conditional support test and search on a most reliable basis of the complete payload code."""
    m,y = obs.model,obs.y.copy()
    estimate = int(np.clip(np.rint(raw),0,radio.MAX_K))
    law = Tree(m.code)
    scenario = radio.PolarScenario(m,obs.y,radio.MAX_K,obs.noise_var)
    g = basis.generator(m.code)
    out,calls,steps = Counter(),Counter(),[]
    tests = Counter()
    for _ in range(36):
        left = max(0,estimate-out.total())
        width = min(left+6,radio.MAX_K-out.total())
        if not width:
            break
        with patch.object(feedback,"Derivative",lambda maximum:law):
            bank = Projected(scenario,y,width,refine=width>=82,method="joint")
        queue = np.argsort(-bank.rank,kind="stable")[:width+5]
        accepted = []

        def attempt(p,depth,polar):
            if bank.cleared[p] or len(accepted)==width:
                return
            llr = bank.llr(p,True)
            best,cost = basis.search(g,llr,depth)
            tests[depth] += 1
            common = bank.positive-llr[llr<0.].sum()
            valid = False
            if polar:
                llr[0] = 1024.
                data,_ = m.code.decode_list(llr)
                calls[128] += 1
                llr[0] = 0.
                if len(data):
                    distance = abs(llr[(llr<0.)!=m.code.encode(data[0])]).sum()
                    if distance <= cost+1.e-10:
                        best,cost,valid = data[0],distance,True
            gain = common-cost
            if gain < m.B*np.log(2.)-np.log(max(1,left-len(accepted))):
                return
            alt = bank.positive+feedback.log_average(llr)+law.message(llr,evidence=True)[2]
            if gain-alt-m.b*np.log(2.) < (-1. if valid else 1.):
                return
            word = m.word(p,best)
            out[word] += 1
            accepted.append(word)
            y[m.positions[p]] -= m.symbols(word)[1]
            bank.identify(int(p))

        for j,p in enumerate(queue):
            attempt(p,3 if method=="osd" or (method=="both" and j<64) else 2,method=="both")
        if method=="fast" and len(accepted)<=left/16:
            for p in queue[:min(96,width)]:
                attempt(p,3,True)
        steps.append(accepted)
        if not accepted:
            break
    return out,dict(estimate=estimate,calls=dict(calls),rounds=list(map(len,steps)),basis=dict(tests),trace=steps if debug else None)


def pick(m):
    return (lambda p:m.short if m.child[p] else m.code) if isinstance(m,Split) else None


def thin(obs):
    from scipy.stats import chi2
    m,y = obs.model,obs.y.copy()
    select = pick(m)
    limit = chi2.isf(blind.receiver.paired.sparse.ALPHA/m.p,255)
    out,calls = Counter(),Counter()
    for _ in range(16):
        energy = (y*y)[m.positions].sum(1)/obs.noise_var
        p = int(np.argmax(energy))
        if energy[p]<=limit:
            break
        llr = 2*m.amplitudes[p]*y[m.positions[p]]/obs.noise_var
        llr[0] = 1024.
        code = select(p)
        data,_ = code.decode_list(llr)
        calls[code.list_size] += 1
        if not len(data):
            break
        word = m.word(p,data[0])
        y[m.positions[p]] -= m.symbols(word)[1]
        out[word] += 1
    return out,dict(estimate=out.total(),calls=dict(calls))


@patch.object(feedback,"logsumexp",signed_mixture)
def recover(frame, method, supplied=None, debug=False):
    obs,raw,c,info = project(frame,supplied)
    if isinstance(obs.model,Split) and method not in ("finish","list","quick"):
        raise ValueError("Expected the mixed-prefix receiver")
    d = N-len(frame.model.count)
    if blind.receiver.paired.sparse.route(obs):
        search = augmented if method in ("osd","both","fast") else peel
        out,meta = search(obs,raw,"quick" if method in ("finish","complete") else method,debug)
        y = subtract(obs,out)
        review = radio.Observation(obs.model,obs.y,max(obs.noise_var,(y@y)/(d-1)),0)
        out,stats = correct(review,out,code_at=pick(obs.model))
        meta["calls"][128] = meta["calls"].get(128,0)+stats["calls"]
        if method in ("probe","retry","finish","complete","quick","list"):
            out = refine(frame,obs,raw,method,out,meta)
            if method in ("finish","complete","list"):
                meta["before"] = sorted(out.items())
                out,more = polish(frame,obs,raw,out)
                meta.update(swapped=more["swapped"],last=more["last"])
                meta["calls"] = dict(Counter(meta["calls"])+Counter(more["calls"]))
                if method=="complete" and (raw-out.total())*255>=d:
                    out = restart(frame,obs,raw,out,meta)
        else:
            out = trim(frame,out)
    elif isinstance(obs.model,Split):
        out,meta = thin(obs)
    else:
        out,meta = blind.projected(obs,"single")
    ok = blind.certificate(frame.model,frame.y,out)
    y = subtract(obs,out)
    return (out if ok else Counter()),dict(meta,**info,veto=not ok,updated=float(c*(y@y)/d))


def refine(frame,obs,raw,method,out,meta):
    meta["first"] = sorted(out.items())
    lower,_ = count_limits(frame)
    retry = method!="probe" and out.total()<lower
    meta["retry"] = retry
    if retry:
        start,_ = physical_score.review(frame,out,mode="prune")
        alt,extra = peel(obs,raw,"list_retry" if method=="list" else "probe",False,start)
        meta["calls"] = dict(Counter(meta["calls"])+Counter(extra["calls"]))
        meta["basis"]["probes"] += extra["basis"]["probes"]
        meta["rounds"].extend(extra["rounds"])
        tail = subtract(obs,alt)
        review = radio.Observation(obs.model,obs.y,max(obs.noise_var,(tail@tail)/len(tail)),0)
        alt,stats = correct(review,alt,code_at=pick(obs.model))
        meta["calls"][128] = meta["calls"].get(128,0)+stats["calls"]
        a,b = subtract(frame,alt),subtract(frame,out)
        if a@a < b@b:
            out = alt
    mode = "full" if out.total()>=lower else "descent"
    action,steps = physical_score.review(frame,out,mode=mode)
    meta["moves"] = steps
    return action


def polish(frame,obs,raw,out):
    """Recondition every returned payload on all other cancellations, then revisit a short residual."""
    m = obs.model
    y = subtract(obs,out)
    current = out.copy()
    uncertainty = (y@y)/(len(y)-len(m.count))
    calls = Counter()
    for w in sorted(out.elements()):
        p,x = m.symbols(w)
        at = m.positions[p]
        u = y[at]+x
        llr = 2.*m.amplitudes[p]*u/uncertainty
        llr[0] = 1024.
        code = m.short if isinstance(m,Split) and m.child[p] else m.code
        data,_ = code.decode_list(llr)
        calls[code.list_size] += 1
        if len(data):
            proposal = m.word(p,data[0])
            r = u-m.symbols(proposal)[1]
            if proposal!=w and r@r<y[at]@y[at]:
                current[w] -= 1
                current[proposal] += 1
                y[at] = r
    current = +current
    swapped = sorted(current.items())
    if 2. < raw-current.total() < 140.:
        current,info = peel(obs,raw,"late",False,current)
        calls.update(info["calls"])
    lower,_ = count_limits(frame)
    current,steps = physical_score.review(frame,current,mode="full" if current.total()>=lower else "descent")
    return current,dict(swapped=swapped,calls=dict(calls),last=steps)


def restart(frame,obs,raw,out,meta):
    """One extra wide pass when the estimated deficit could occupy every data site once on average."""
    meta["stalled"] = sorted(out.items())
    start,_ = physical_score.review(frame,out,mode="prune")
    alt,wide = peel(obs,raw,"late",False,start)
    alt,extra = polish(frame,obs,raw,alt)
    meta["calls"] = dict(Counter(meta["calls"])+Counter(wide["calls"])+Counter(extra["calls"]))
    if alt.total()<=out.total():
        return out
    a,b = subtract(frame,alt),subtract(frame,out)
    return alt if physical_score.score(a@a,N,alt)>physical_score.score(b@b,N,out) else out


def diversify(frame, out, meta):
    """One extra path only on a certified shortage. Its working scale is derived from the frame."""
    from precision import raw_risk
    start = perf_counter()
    meta["entry"] = sorted(out.items())
    lower,_ = count_limits(frame)
    if 3*lower>4*out.total():
        v = meta["vhat"]
        k = int(np.clip(np.rint(meta["initial"]),0,radio.MAX_K))
        rel,_,_ = raw_risk(frame.model,k,v)
        alt,info = recover(frame,"complete",v*(1+rel))
        meta["entry_stats"] = {key:meta[key] for key in ("calls","updated","veto","basis") if key in meta}
        meta.update(shift=float(rel),alternative=sorted(alt.items()))
        meta["calls"] = dict(Counter(meta["calls"])+Counter(info["calls"]))
        meta["basis"] = dict(Counter(meta.get("basis",{}))+Counter(info.get("basis",{})))
        if alt.total()>out.total():
            a,b = subtract(frame,alt),subtract(frame,out)
            if physical_score.score(a@a,N,alt)>physical_score.score(b@b,N,out):
                out = alt
                meta.update(veto=info["veto"],updated=info["updated"])
    meta["extra_seconds"] = perf_counter()-start
    return out,meta


def check_pairs(scenario,out,meta,guard=True):
    start = perf_counter()
    new,tries = physical_score.collisions(scenario,out,guard=guard)
    if new!=out:
        tail = subtract(scenario,new)[len(scenario.model.count):]
        meta.update(veto=False,updated=float((tail@tail)/len(tail)))
    meta.update(entry=sorted(out.items()),pair_tries=tries,extra_seconds=perf_counter()-start)
    return new,meta


def run(scenario, *, method="complete", debug=False):
    if method not in ("pairs","certified","diverse","robust"):
        return recover(scenario,method,debug=debug)
    out,meta = recover(scenario,"complete",debug=debug)
    if method in ("diverse","robust"):
        out,meta = diversify(scenario,out,meta)
        if method=="diverse":
            return out,meta
        meta.update(primary=meta.pop("entry"),diversity_seconds=meta.pop("extra_seconds"))
    return check_pairs(scenario,out,meta,guard=method!="pairs")
