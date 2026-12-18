"""Configurable implementation of the Job 054 pilot-free receiver. Observations never contain simulation truth."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import betainccinv

import fading as f
from predict import CAP, Design, code, paths


@dataclass(frozen=True)
class Frame:
    design: Design
    bank: f.Bank
    y: np.ndarray


def geometry(plan,seed):
    h,p = plan.length,1<<plan.j
    block = f.ODMAPolarBaseline(plan.service.bits,plan.service.n-plan.quiet,seed,prefix_bits=plan.j,code_length=h)
    rng = np.random.default_rng([54003,seed])
    sign = 1-2*rng.integers(2,size=(p,h),dtype=np.int8)
    turn = rng.integers(2,size=(p,h),dtype=bool)
    checks = np.random.default_rng([54004,seed]).integers(1<<24,size=(p,plan.payload+17),dtype=np.uint32)
    return f.Bank(block.positions,energy(plan),plan.quiet,sign,turn,checks,plan.service.n,plan.r)


def energy(plan):
    fractions,values = plan.allocation()
    return np.repeat(values,np.rint(fractions*(1<<plan.j)).astype(int))


def words(seed,k,bits):
    matrix = np.random.default_rng([46101,seed]).integers(2,size=(k,bits),dtype=np.uint8)
    return [int.from_bytes(x,"big")>>(-bits%8) for x in np.packbits(matrix,axis=1)]


def tag(table,data):
    return table[...,0]^np.bitwise_xor.reduce(f.features(data)*table[...,1:],axis=1)


def waveform(plan,bank,labels):
    k,b,h = len(labels),plan.payload,plan.length
    if not k:
        return csr_matrix((0,bank.n),dtype=complex)
    if any(not 0<=w<1<<plan.service.bits for w in labels):
        raise ValueError("Word outside public alphabet")
    p = np.array([w>>b for w in labels],int)
    raw = b"".join((w & ((1<<b)-1)).to_bytes((b+7)//8,"big") for w in labels)
    data = np.unpackbits(np.frombuffer(raw,np.uint8).reshape(k,(b+7)//8),axis=1)[:,-b:]
    parity = ((tag(bank.checks[p],data)[:,None]>>np.arange(plan.r,dtype=np.uint32))&1).astype(np.uint8)
    x = 1.-2.*code(b,plan.r,h).encode(np.column_stack((data,parity)))
    chips = x*np.sqrt(bank.energy[p,None]/h)*bank.sign[p]*np.where(bank.turn[p],1j,1.)
    return csr_matrix((chips.ravel(),bank.sites[p].ravel(),np.arange(k+1)*h),shape=(k,bank.n))


def transmit(plan,bank,seed,k,db,law="rayleigh"):
    s = plan.service
    if not 0<=k<=CAP or not np.isfinite(db):
        raise ValueError("Unsupported frame")
    labels = words(seed,k,s.bits)
    h = f.channels(seed,k,s.m,law)
    v = 1/(2*s.bits*10**(db/10))
    noise = np.random.default_rng([46102,seed]).standard_normal((2*s.m,s.n)).T
    y = f.iq(waveform(plan,bank,labels).T@f.complex_view(h))+np.sqrt(v)*noise
    return Frame(plan,bank,y),labels,v


def query(plan,table,soft,room):
    b,h = plan.payload,plan.length
    data,metric = paths(soft,code(b,plan.r,h),plan.width)
    data = data[np.flatnonzero(metric<=h*f.LN2-plan.margin)[:room]]
    return verify(plan,table,data)


def verify(plan,table,data):
    b = plan.payload
    if not len(data):
        return None,0
    values = tag(table,data[:,:b])
    checks = data[:,b:-1]@(1<<np.arange(plan.r-1,dtype=np.uint32))
    ok = np.flatnonzero(checks==(values & ((1<<(plan.r-1))-1)))
    if not len(ok):
        return None,len(data)
    idx = int(ok[0])
    return int.from_bytes(np.packbits(data[idx,:b]),"big")>>(-b%8),idx+1


def projected(snr,projection,d):
    """Rectangular spike approximation. Same-data singular scores need their in-sample noise scale."""
    c = d/projection.shape[1]
    a = .5*(snr-c+np.sqrt(np.maximum((snr-c)**2-4*c,0.)))
    w = a*np.sqrt(np.maximum(a*a-c,0.))/(a+c)**1.5
    missing = a-(a*a-c)/(a+c)
    return w[:,None]*projection,missing/(d-1)


def innovation(rows,projection,half,tau):
    """Use directions perpendicular to the fitted line. Remove each chip's own vote in that update."""
    raw = np.tanh(half)
    dot = lambda x,y: np.sum(x*y,axis=1,keepdims=True)
    r = raw-projection*dot(projection,raw)/dot(projection,projection)
    v = np.einsum("ijk,ij->ik",rows,r)
    cross = np.einsum("ijk,ik->ij",rows,v)-projection*dot(projection,r)
    own = (np.einsum("ijk,ijk->ij",rows,rows)-projection**2)*r
    return half+(cross-own)/(1/tau[:,None]+dot(r,r)-r*r)


def adjust(plan,bank,residual,prefix,score,soft):
    use = score>=plan.cutoff
    if not use.any():
        return
    p,s = prefix[use],score[use]
    d = 2*plan.service.m
    proj = soft[use]*bank.sign[p]/(2*np.sqrt(s[:,None]))
    half,tau = projected(s,proj,d)
    if plan.soft=="innovation":
        r = residual[:bank.n-bank.quiet]
        rc = f.iq(1j*f.complex_view(r))
        values,basis = np.linalg.eigh((r.T@r+rc.T@rc)/(2*len(r)))
        z = f.complex_view(r@((basis/np.sqrt(values))@basis.T))
        for start in range(0,len(p),64):
            sl = slice(start,start+64)
            q = p[sl]
            y = f.iq(z[bank.sites[q]]*np.where(bank.turn[q,:,None],-1j,1.))
            half[sl] = innovation(y,proj[sl],half[sl],tau[sl])
    soft[use] = 2*half*bank.sign[p]


def run(scenario,*,combine=None,review=False,light=0,resume=False,**params):
    """Recover words using the public installation and IQ data alone."""
    if params:
        raise ValueError("All receiver settings must be fixed in the design")
    plan,bank,y = scenario.design,scenario.bank,scenario.y
    s,b = plan.service,plan.payload
    if (bank.n,bank.quiet,bank.r,bank.sites.shape)!=(s.n,plan.quiet,plan.r,(1<<plan.j,plan.length)):
        raise ValueError("Mismatched geometry")
    if (bank.checks.shape!=(1<<plan.j,b+17) or bank.turn.shape!=bank.sites.shape or bank.sign.shape!=bank.sites.shape
            or not np.array_equal(bank.energy,energy(plan))):
        raise ValueError("Mismatched public codebook")
    if y.shape!=(s.n,2*s.m) or np.iscomplexobj(y) or not np.isfinite(y).all():
        raise ValueError("Wrong real IQ observations")
    refine = combine in ("risk","bp","tilt","scale","feedback","rotate")
    if combine not in (None,"fixed","half","dual","guarded","adaptive") and not refine:
        raise ValueError("Unknown array correction")
    if combine or review or light:
        import array54 as array
        if s.m<2 or plan.soft!="raw":
            raise ValueError("Array experiments require unadjusted multi-antenna projections")
    dual = combine=="dual"
    if resume not in (True,False,"width") or (resume and combine not in ("adaptive","bp")):
        raise ValueError("One final refit requires an adaptive array search")
    if (review or dual or resume) and (plan.j,plan.r,plan.width,plan.allowance)!=(15,18,32,2560):
        raise ValueError("Extended bound requires the 15/18 array search")
    if (resume or refine) and plan.cutoff<=(1+np.sqrt(2*s.m/plan.length))**2-1:
        raise ValueError("Direction refinements need a gate above the spectral edge")
    allowance = 2520 if dual else plan.allowance
    v = float(np.mean(y[-bank.quiet:]**2)) if bank.quiet else None
    if v is not None and not 0<v<np.inf:
        raise ValueError("Invalid quiet measurement")
    residual,labels,seen,rounds = y,[],set(),[]
    active = s.n-bank.quiet
    adaptive = combine=="adaptive" or refine
    if bank.quiet:
        raw = (np.sum(y[:active]**2)-2*active*s.m*v)/s.m
    if adaptive:
        if not bank.quiet:
            raise ValueError("Adaptive subtraction needs an independent quiet measurement")
        # One expected transmission per site separates sparse from crowded frames.
        if not refine:
            combine = "guarded"
        if raw*plan.length<active:
            combine = None
    spent,tested,exhausted = 0.,0,False
    skipped = 0
    resumed,wide,added = False,0,0
    for _ in range(plan.passes):
        prefix,score,soft = f.screen(bank,residual,plan.limit,weighted=True,noise=v,scatter=plan.score=="scatter")
        if plan.soft!="raw":
            adjust(plan,bank,residual,prefix,score,soft)
        original = soft.copy() if dual else None
        if combine:
            use = (score>=plan.cutoff) & ~np.isin(prefix,list(seen))
            if use.sum()>1:
                z = array.whiten(bank,residual)[0]
                if refine:
                    import refine54
                    adjusted = refine54.update(plan,bank,z,prefix[use],combine)
                else:
                    adjusted = array.joint(bank,z,prefix[use],"fixed" if dual else combine)
                if adjusted is None:
                    skipped += 1
                else:
                    soft[use] = adjusted
        count,old = 0,len(labels)
        for i,(p,e,z) in enumerate(zip(prefix,score,soft)):
            if e<plan.cutoff or len(labels)>=CAP:
                break
            if p in seen:
                continue
            room = int((allowance-spent)*(1+len(labels)))
            if room<=0:
                exhausted = True
                break
            suffix,hits = query(plan,bank.checks[p],z,room)
            if dual and suffix is None and room>hits and not np.array_equal(original[i],z):
                suffix,more = query(plan,bank.checks[p],original[i],room-hits)
                hits += more
                count += 1
            count += 1
            spent += hits/(1+len(labels))
            tested += hits
            if suffix is not None:
                labels.append((int(p)<<b)|suffix)
                seen.add(p)
        if resume and not resumed and not exhausted and combine and old==len(labels) and 16<=old<CAP:
            import refine54
            resumed = True
            lists = 1 if resume=="width" else 2
            stream = refine54.proposals(plan,bank,residual,prefix[use][:128],width_only=resume=="width")
            for p,data in stream:
                wide += lists
                count += lists
                room = int((allowance-spent)*(1+len(labels)))
                if room<=0 or len(labels)==CAP:
                    exhausted |= room<=0
                    break
                suffix,hits = verify(plan,bank.checks[p],data[:room])
                spent += hits/(1+len(labels))
                tested += hits
                if suffix is not None:
                    labels.append((int(p)<<b)|suffix)
                    seen.add(p)
                    added += 1
        rounds.append((count,len(labels)-old))
        if len(labels)==old or exhausted or len(labels)==CAP:
            break
        x = waveform(plan,bank,labels)
        channel = np.linalg.solve((x.conj()@x.T).toarray(),x.conj()@f.complex_view(y))
        residual = y-f.iq(x.T@channel)
    veto = False
    if labels:
        x = waveform(plan,bank,labels)
        peaks = np.sum(abs(x.conj()@f.complex_view(y))**2,axis=1)/bank.energy[[w>>b for w in labels]]
        bound = betainccinv(s.m,s.m*(bank.n-1),.001*2.**(-s.bits))
        veto = bool(peaks.max()<bound*np.sum(y*y))
    if light:
        if bank.quiet or not np.all(np.count_nonzero(bank.sites>=active-light,axis=1)==1):
            raise ValueError("Expected one chip per mask in the light region")
        raw,v = array.meter(y,light,1/plan.length)
    elif v is None:
        v = float(np.sum(residual**2)/(2*s.m*(active-len(labels))))
        raw = (np.sum(y[:active]**2)-2*active*s.m*v)/s.m
    primary = len(labels)
    if review and not veto and not exhausted and 64<=primary<CAP:
        count = 0
        for p,z in array.revisit(bank,residual,labels,b,plan.cutoff):
            room = int((allowance-spent)*(1+len(labels)))
            if room<=0 or len(labels)==CAP:
                exhausted |= room<=0
                break
            suffix,hits = query(plan,bank.checks[p],z,room)
            spent += hits/(1+len(labels))
            tested += hits
            count += 1
            if suffix is not None:
                label = (int(p)<<b)|suffix
                if label not in labels:
                    labels.append(label)
        rounds.append((count,len(labels)-primary))
    meta = dict(rounds=rounds,calls=sum(a for a,_ in rounds),tested=tested,spent=spent,exhausted=exhausted,veto=veto,
                raw=float(raw),estimate=int(np.clip(np.rint(raw),0,CAP)),vhat=v)
    if review:
        meta["extra"] = labels[primary:]
    if resume:
        meta.update(wide=wide,added=added)
    if combine=="guarded" or adaptive:
        meta["skipped"] = skipped
    if adaptive:
        meta["enabled"] = combine is not None
    return Counter() if veto else Counter(labels),meta

