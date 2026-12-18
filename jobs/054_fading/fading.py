"""One cold ODMA frame. Rows of Y contain interleaved I,Q pairs, with variance N0/2 per coordinate."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import betainccinv

JOB = Path(__file__).resolve().parent
ROOT = JOB.parents[1]
OUT = ROOT/"results/dec54_fading"
sys.path[:0] = [str(ROOT), str(JOB.parent/"046_unknown_load")]
import fast_scl
from baselines.odma_polar import ODMAPolarBaseline
from baselines.polar import polar_transform

N, P, L, MAX_K = 30000, 32768, 256, 320
LN2 = np.log(2.)
CODE = fast_scl.RepetitionPolarCode(85, L, 16, 128)
GEN = CODE.encode(np.eye(85, dtype=np.uint8))
BITS, BUDGET = 24, 80000


@lru_cache
def tag_code(r,length=L):
    code = fast_scl.RepetitionPolarCode(85+r,length,0,32)
    return code,polar_transform(np.eye(length,dtype=np.uint8)[code.information])


@dataclass(frozen=True)
class Bank:
    sites: np.ndarray
    energy: np.ndarray
    quiet: int
    sign: np.ndarray | None = None
    turn: np.ndarray | None = None
    checks: np.ndarray | None = None
    n: int = N
    r: int = BITS


@dataclass(frozen=True)
class Frame:
    bank: Bank
    y: np.ndarray


def energies(profile):
    if profile == "equal":
        energy = np.ones(P)
    elif profile == "mild":
        energy = np.full(P,(8-1.44)/7)
        energy[7*P//8:] = 1.44
    elif profile in ("shelf","half"):
        counts, levels = [10924,5461,5461,10922], [.695,0.,.955,1.44]
        levels[1] = (P-np.dot(counts,levels))/counts[1]
        energy = np.repeat(levels, counts)
        if profile=="half":
            energy = (1.+energy)/2.
    else:
        raise ValueError(profile)
    return energy


def geometry(seed, profile="equal", quiet=1024, spread="plain", tagged=False, n=N, r=BITS, length=L):
    if r not in (16,17,18,24) or (not tagged and r!=BITS):
        raise ValueError("Unknown tag rule")
    if length!=L and not (length==512 and tagged and spread=="rotate"):
        raise ValueError("The length control uses 512 rotated, tagged BPSK positions")
    block = ODMAPolarBaseline(100, n-quiet, seed, prefix_bits=15, code_length=length)
    energy = energies(profile)
    if spread not in ("plain","signed","rotate"):
        raise ValueError(spread)
    rng = np.random.default_rng([54003,seed])
    sign = 1-2*rng.integers(2,size=block.positions.shape,dtype=np.int8) if spread != "plain" else None
    turn = rng.integers(2,size=block.positions.shape,dtype=bool) if spread == "rotate" else None
    checks = np.random.default_rng([54004,seed]).integers(1<<BITS,size=(P,102),dtype=np.uint32) if tagged else None
    return Bank(block.positions, energy, quiet, sign, turn, checks, n, r)


def words(seed, k):
    bits = np.random.default_rng([46101,seed]).integers(2, size=(k,100), dtype=np.uint8)
    return [int.from_bytes(row,"big") >> 4 for row in np.packbits(bits,axis=1)]


def features(data):
    return np.concatenate((data,data[:,0:32:2]*data[:,1:32:2]),axis=1)


def waveform(bank, labels):
    length = bank.sites.shape[1]
    prefix = np.array([w >> 85 for w in labels], dtype=int)
    suffix = np.frombuffer(b"".join((w & ((1<<85)-1)).to_bytes(11,"big") for w in labels), np.uint8)
    data = np.unpackbits(suffix.reshape(-1,11), axis=1)[:,3:]
    if bank.checks is not None:
        table = bank.checks[prefix]
        tag = table[:,0]^np.bitwise_xor.reduce(features(data)*table[:,1:],axis=1)
        bits = ((tag[:,None]>>np.arange(bank.r,dtype=np.uint32))&1).astype(np.uint8)
        signs = 1.-2.*((np.column_stack((data,bits))@tag_code(bank.r,length)[1]) % 2)
    else:
        signs = 1.-2.*((data @ GEN) % 2)
    chips = signs*np.sqrt(bank.energy[prefix,None]/length)
    if bank.sign is not None:
        chips *= bank.sign[prefix]
    if bank.turn is not None:
        chips = chips*np.where(bank.turn[prefix],1j,1.)
    return csr_matrix((chips.ravel(),bank.sites[prefix].ravel(),np.arange(len(labels)+1)*length),shape=(len(labels),bank.n))


def channels(seed, k, m, law):
    rng = np.random.default_rng([54002,seed])
    if law in ("rayleigh","shadow","common","corr70","fixed_norm","array_phase"):
        h = rng.normal(size=(2*m,k)).T.copy()/np.sqrt(2.)
        # Preserve the Rayleigh directions or just the component phases in paired controls.
        if law == "fixed_norm":
            h /= np.sqrt(np.sum(h*h,axis=1,keepdims=True)/m)
        if law == "array_phase":
            g = h.reshape(k,m,2)
            g /= np.linalg.norm(g,axis=2,keepdims=True)
        if law == "shadow":
            s = np.sqrt(np.log1p(.25**2))
            h *= np.exp(s*np.random.default_rng([54005,seed]).standard_normal((k,1))-s*s)
        if law == "common":
            h = np.tile(h[:,:2],(1,m))
        if law == "corr70":
            for j in range(2,2*m,2):
                h[:,j:j+2] = .7*h[:,j-2:j]+np.sqrt(.51)*h[:,j:j+2]
        return h
    if m != 1:
        raise ValueError("Use an array channel law for multiple antennas")
    if law == "phase":
        phase = rng.uniform(-np.pi,np.pi,k)
        return np.column_stack((np.cos(phase),np.sin(phase)))
    # Positive lognormal amplitude with coefficient of variation cv and E[h²]=1.
    cv = {"unit":0., "gain10":.10, "gain25":.25}[law]
    s = np.sqrt(np.log1p(cv*cv))
    return np.column_stack((np.exp(s*rng.standard_normal(k)-s*s),np.zeros(k)))


def transmit(bank, seed, k, db, m=1, law="rayleigh"):
    if not 0 <= k <= MAX_K or m < 1:
        raise ValueError("Invalid dimensions")
    labels = words(seed,k)
    h = channels(seed,k,m,law)
    v = 1/(200*10**(db/10))
    noise = np.random.default_rng([46102,seed]).standard_normal((2*m,bank.n)).T
    x = waveform(bank,labels)
    signal = iq(x.T@complex_view(h)) if bank.turn is not None else x.T@h
    return Frame(bank, signal + np.sqrt(v)*noise), labels, h, v


def complex_view(y):
    return np.ascontiguousarray(y,dtype=np.float64).view(np.complex128)


def iq(z):
    return np.ascontiguousarray(z,dtype=np.complex128).view(np.float64)


def paths(llr, width, code):
    """A global reversal toggles just the final CRC bit in the unconstrained polar list."""
    if not 1 <= width <= 4096 or code.n not in (L,512) or llr.shape != (code.n,) or not np.isfinite(llr).all():
        raise ValueError("Invalid list inputs")
    u, metric = np.empty((width,code.n), np.uint8), np.empty(width)
    size = fast_scl._kernel()(np.ascontiguousarray(llr,dtype=float), code.frozen.view(np.uint8), code.n, width, 1, u, metric)
    return u[:size,code.information], metric[:size]


def polar(llr, width):
    data, metric = paths(llr,width,CODE)
    syn = np.bitwise_xor.reduce(data*fast_scl._syndromes(85,16), axis=1)
    ok = np.flatnonzero((syn == 0) | (syn == 1<<15))
    if not len(ok):
        return None
    j = ok[metric[ok].argmin()]
    payload = int.from_bytes(np.packbits(data[j,:85]),"big") >> 3
    return payload, float(L*LN2-metric[j])


def tagged_path(llr, width, table, threshold, room, r):
    data, metric = paths(llr,width,tag_code(r,len(llr))[0])
    idx = np.flatnonzero(metric <= len(llr)*LN2-threshold)[:room]
    if not len(idx):
        return None, 0
    data = data[idx]
    tag = table[0]^np.bitwise_xor.reduce(features(data[:,:85])*table[1:],axis=1)
    # Orientation reverses only the final tag bit. Check the other bits before re-encoding.
    packed = data[:,85:-1] @ (1<<np.arange(r-1,dtype=np.uint32))
    ok = np.flatnonzero(packed == (tag & ((1<<(r-1))-1)))
    if not len(ok):
        return None, len(idx)
    j = int(ok[0])
    return int.from_bytes(np.packbits(data[j,:85]),"big") >> 3, j+1


@dataclass
class Budget:
    tested: int = 0
    spent: float = 0.
    exhausted: bool = False
    common: bool = False


def select(bank, labels, patterns, llr, width, margin, budget):
    # The pre-check order cannot depend on any tag except those of previously accepted packets.
    threshold = 86*LN2 + np.log(12*max(1,len(patterns))/.01) if margin is None else margin
    fraction = bank.r < BITS
    if fraction and width>32:
        raise ValueError("Fraction bound requires at most 32 paths per query")
    used_prefixes = {w>>85 for w in labels}
    added, count = [], 0
    for p, soft in zip(patterns,llr):
        size = len(labels)+len(added)
        if size >= MAX_K or budget.exhausted:
            break
        if fraction and p in used_prefixes:
            continue
        count += 1
        if bank.checks is None:
            result = polar(soft,width)
            if result is None or result[1] < threshold:
                continue
            suffix = result[0]
        else:
            if fraction:
                allowance = 640 if budget.common else 640*2**(bank.r-16)
                room = int((allowance-budget.spent)*(size+1))
            else:
                room = BUDGET-budget.tested
            if room<=0:
                budget.exhausted = True
                break
            suffix, used = tagged_path(soft,width,bank.checks[p],threshold,room,bank.r)
            budget.tested += used
            if fraction:
                budget.spent += used/(size+1)
            elif budget.tested == BUDGET:
                budget.exhausted = True
            if suffix is None:
                continue
        w = (int(p)<<85) | suffix
        if w not in labels and w not in added:
            added.append(w)
            used_prefixes.add(p)
    return added, count


def refit(bank, y, labels):
    x = waveform(bank,labels)
    if bank.turn is None:
        gains = np.linalg.solve((x@x.T).toarray(), x@y)
        return y-x.T@gains, gains
    gains = np.linalg.solve((x.conj()@x.T).toarray(), x.conj()@complex_view(y))
    return y-iq(x.T@gains), iq(gains)


def variance_weights(bank, masks, snr, axis, thermal):
    """Project each nearby packet's rank-one covariance onto the target axis, excluding self."""
    length = bank.sites.shape[1]
    valid = snr >= .35
    ix = masks[valid]
    # Convert the whitened axis back to the received chip orientation.
    edges = axis[valid,None,:]*np.ones((1,length,1))
    if bank.turn is not None:
        edges = iq(complex_view(edges)*np.where(bank.turn[ix,:,None],1j,1.))
    node = bank.sites[ix].ravel()
    energy = snr[valid]*np.clip((snr[valid]-.35)/.2,0.,1.)
    a, b = edges.reshape(-1,2).T
    var = np.zeros(len(a))
    for w in (a*a, b*b, np.sqrt(2.)*a*b):
        var += w*np.bincount(node,weights=w*np.repeat(energy,length),minlength=bank.n)[node]
    fitted = length*energy.sum()/(2*(bank.n-bank.quiet))
    background = max(.04,min(1.,thermal),1.-fitted)
    scale = (1.-background)/max(1.e-10,fitted)
    return valid, background+scale*np.maximum(0.,var.reshape(-1,length)-energy[:,None])


def scatter_score(bank,z):
    """Pairwise centered outer-product score plus a quarter of energy excess."""
    length = bank.sites.shape[1]
    if bank.turn is None:
        raise ValueError("The covariance experiment requires quarter-turns")
    n,d=z.shape
    y=np.vstack((z,iq(-1j*complex_view(z)))).astype(np.float32)
    result=np.empty(P)
    for start in range(0,P,128):
        sl=slice(start,start+128)
        rows=y[bank.sites[sl]+n*bank.turn[sl]]
        v=np.einsum('ijk,ijk->ij',rows,rows)
        total=np.sum(v,axis=1,dtype=float)
        a=rows.transpose(0,2,1)@rows
        pairs=np.einsum('ijk,ijk->i',a,a,dtype=float)-np.einsum('ij,ij->i',v,v,dtype=float)
        u=pairs/(length*(length-1))-2*total/length+d
        e=total/length-d
        result[sl] = u+.25*e
    return result


def screen(bank, residual, limit, *, weighted=False, oracle=None, noise=None, spatial=False, em=0, scatter=False):
    length = bank.sites.shape[1]
    n = bank.n-bank.quiet
    r = residual[:n]
    cov = r.T@r/n
    if bank.turn is not None:
        rc = iq(1j*complex_view(r))
        cov = .5*(cov+rc.T@rc/n)
    # Use a symmetric square root so whitening commutes with a common quarter-turn.
    ev, basis = np.linalg.eigh(cov)
    whitening = (basis/np.sqrt(ev))@basis.T
    z = r@whitening
    power = np.einsum("ij,ij->i",z,z)
    energy = scatter_score(bank,z) if scatter else np.take(power,bank.sites).sum(axis=1)
    shortlist = np.argpartition(-energy,limit)[:limit]
    snr, axis, llr = np.empty(limit), np.empty((limit,z.shape[1])), np.empty((limit,length))
    # Keep the gathered array and eigensystems bounded when the number of antennas grows.
    step = max(1,(1<<22)//(length*z.shape[1]))
    for start in range(0,limit,step):
        sl = slice(start,start+step)
        p = shortlist[sl]
        rows = z[bank.sites[p]]
        if bank.turn is not None:
            rows = iq(complex_view(rows)*np.where(bank.turn[p,:,None],-1j,1.))
        values, vectors = np.linalg.eigh(rows.transpose(0,2,1)@rows/length)
        snr[sl] = values[:,-1]-1.
        axis[sl] = vectors[:,:,-1]
        llr[sl] = 2.*np.sqrt(snr[sl].clip(0))[:,None]*np.einsum("ijk,ik->ij",rows,axis[sl])
        use = snr[sl]>.6
        if em and use.any():
            local = rows[use]
            soft = llr[sl][use]
            for _ in range(em):
                g = np.einsum("ijk,ij->ik",local,np.tanh(.5*soft))/length
                soft = 2.*np.einsum("ijk,ik->ij",local,g)
            llr[sl][use] = soft
    if spatial:
        from spatial import combine
        valid, scores = combine(bank,z,shortlist,snr,axis,noise/ev.mean())
        llr[valid] = scores
    if weighted and z.shape[1] == 2:
        thermal = noise/ev.mean()
        valid, var = variance_weights(bank,shortlist,snr,axis,thermal)
        llr[valid] /= var
    if oracle is not None:
        for j,p in enumerate(shortlist):
            if p in oracle:
                h = np.sqrt(bank.energy[p]/length)*(oracle[p]@whitening)
                part = z[bank.sites[p]]
                if bank.turn is not None:
                    part = iq(complex_view(part)*np.where(bank.turn[p,:,None],-1j,1.))
                llr[j] = 2.*(part@h)
                if weighted and z.shape[1] == 2 and valid[j]:
                    llr[j] /= var[valid[:j].sum()]
    if bank.sign is not None:
        llr *= bank.sign[shortlist]
    order = np.argsort(-snr)
    return shortlist[order], snr[order], llr[order]


def silence(y, correlations, energy):
    """One fixed-bank veto using full messages and the original observation, after all adaptive choices."""
    m = y.shape[1]//2
    threshold = betainccinv(m,m*(len(y)-1),.001*2.**-100)
    peaks = np.sum(np.abs(correlations)**2,axis=1)/energy
    return bool(np.max(peaks) < threshold*np.sum(y*y))


def run(scenario, *, width=32, margin=55., limit=None, floor=None, weighted=True, oracle=None, nominal=False, noise=None,
        pairs=False, spatial=False, em=0, passes=12, scatter=False, common_budget=False):
    bank,y = scenario.bank, scenario.y
    if y.ndim != 2:
        raise ValueError("Expected a matrix of interleaved I,Q samples")
    n, d = bank.n-bank.quiet, y.shape[1]
    if y.shape != (bank.n,d) or not d or d%2 or not np.isfinite(y).all() or np.iscomplexobj(y) or bank.quiet < 0:
        raise ValueError("One finite IQ observation required")
    v = float(np.mean(y[n:]**2)) if noise is None and bank.quiet else noise
    if v is None and (spatial or (weighted and d==2)):
        raise ValueError("Thermal weighting needs an opening noise estimate")
    if v is not None and not 0 < v < np.inf:
        raise ValueError("Positive noise power required")
    if limit is None:
        limit = 4096 if d >= 16 else 1024
    if floor is None:
        floor = .46+.034*(d//2-1)
    if pairs and bank.r < BITS:
        raise ValueError("The false-fraction arm allows only one query per mask per pass")
    budget = Budget(common=common_budget)
    pair_calls = pair_added = 0
    residual, labels, rounds, calls = y, [], [], 0
    gains = np.empty((0,d))
    if not 1 <= passes <= 20 or (margin is None and passes>12):
        raise ValueError("Invalid pass budget")
    for _ in range(passes):
        patterns, snr, llr = screen(bank,residual,limit,weighted=weighted,oracle=oracle,noise=v,
                                    spatial=spatial,em=em,scatter=scatter)
        q = int(np.sum(snr >= floor))
        added, count = select(bank,labels,patterns[:q],llr[:q],width,margin,budget)
        if pairs:
            from pairs import queries
            if bank.checks is None:
                raise ValueError("Pair review uses the shared tag budget")
            slots, logits = queries(bank,residual,patterns,snr,added)
            extra, tried = select(bank,labels+added,slots,logits,width,margin,budget)
            count += tried
            pair_calls += tried
            pair_added += len(extra)
            added.extend(extra)
        calls += count
        rounds.append((count,len(added)))
        if not added:
            break
        labels.extend(added)
        if nominal:
            if d != 2:
                raise ValueError("Nominal subtraction assumes a unit real link")
            gains = np.tile([1.,0.],(len(labels),1))
            residual = y-iq(waveform(bank,labels).T@complex_view(gains))
        else:
            residual, gains = refit(bank,y,labels)
        if budget.exhausted or len(labels) == MAX_K:
            break
    veto = False
    if labels:
        energy = bank.energy[[w>>85 for w in labels]]
        veto = silence(y,waveform(bank,labels).conj()@complex_view(y),energy)
    if v is None:
        # Post-decoding residual. Exact degrees of freedom for an externally fixed, correct full-rank support only.
        v = float(np.mean(y*y) if veto else np.sum(residual**2)/((n-len(labels))*d))
    raw = (np.sum(y[:n]**2)-n*d*v)/(d/2)
    estimate = int(np.clip(np.rint(raw),0,MAX_K))
    meta = dict(raw=float(raw),estimate=estimate,vhat=v,calls=calls,rounds=rounds,gains=gains,tested=budget.tested,veto=veto,
                spent=budget.spent,exhausted=budget.exhausted)
    if pairs:
        meta.update(pair_calls=pair_calls,pair_added=pair_added)
    return Counter() if veto else Counter(labels), meta
