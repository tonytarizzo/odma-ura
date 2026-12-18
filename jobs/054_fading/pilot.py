"""Paid partial-DFT control. Only the pilot ranks masks. Refit accepted pilots and data together."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.special import gammainccinv

import fading

NP = 4000


@dataclass(frozen=True)
class Bank:
    sites: np.ndarray
    energy: np.ndarray
    quiet: int
    fraction: float
    rows: np.ndarray
    kernel: np.ndarray
    sign: np.ndarray | None
    turn: np.ndarray | None
    checks: np.ndarray | None
    n: int = fading.N
    r: int = fading.BITS


def geometry(seed, fraction=.15, quiet=1024, spread="plain", tagged=False, r=fading.BITS):
    if not 0 < fraction < 1 or not 0 < quiet <= fading.N-NP-fading.L:
        raise ValueError("Invalid pilot energy or reservation")
    data = fading.geometry(seed, quiet=quiet+NP, spread=spread, tagged=tagged, r=r)
    rows = np.random.default_rng([54041, seed]).choice(fading.P, NP, replace=False)
    weights = np.bincount(rows, minlength=fading.P)*fraction/NP
    return Bank(data.sites, data.energy, quiet, fraction, rows, np.fft.fft(weights), data.sign, data.turn, data.checks, r=r)


def pilots(bank, prefix, gains):
    bins = np.zeros((fading.P,gains.shape[1]), dtype=complex)
    np.add.at(bins, prefix, gains)
    return np.sqrt(bank.fraction/NP)*np.fft.fft(bins, axis=0)[bank.rows]


def matched(bank, block):
    padded = np.zeros((fading.P,block.shape[1]), dtype=complex)
    padded[bank.rows] = block
    return np.fft.ifft(padded, axis=0)*(fading.P/np.sqrt(NP))


def data_rows(bank, labels):
    return fading.waveform(bank,labels)*np.sqrt(1.-bank.fraction)


def prefixes(labels):
    return np.array([w >> 85 for w in labels], dtype=int)


def transmit(bank, seed, k, db, m=1, law="rayleigh"):
    if not 0 <= k <= fading.MAX_K or m < 1:
        raise ValueError("Invalid dimensions")
    labels = fading.words(seed,k)
    h = fading.channels(seed,k,m,law)
    v = 1/(200*10**(db/10))
    noise = np.random.default_rng([46102,seed]).standard_normal((2*m,fading.N)).T
    hc = fading.complex_view(h)
    y = data_rows(bank,labels).T@hc + np.sqrt(v)*fading.complex_view(noise)
    start = fading.N-bank.quiet-NP
    y[start:start+NP] += pilots(bank,prefixes(labels),hc)
    return fading.Frame(bank,fading.iq(y)), labels, h, v


def refit(bank, y, labels, initial):
    start = fading.N-bank.quiet-NP
    x, p = data_rows(bank,labels), prefixes(labels)
    # The sampled Fourier Gram is circulant, even with repeated placement indices.
    gram = (x.conj()@x.T).toarray() + bank.kernel[(p[None,:]-p[:,None]) % fading.P]
    gains = np.linalg.solve(gram, x.conj()@y+np.sqrt(bank.fraction)*initial[p])
    residual = y-x.T@gains
    residual[start:start+NP] -= pilots(bank,p,gains)
    return residual, gains


def oracle_csi(labels, h):
    """Diagnostic only. Aggregate the true gains at each occupied prefix."""
    out = {}
    for p, g in zip(prefixes(labels), fading.complex_view(h)):
        out[p] = out.get(p,0.)+g
    return out


def run(scenario, *, width=32, margin=58., oracle=None, hybrid=False, passes=12):
    bank, obs = scenario.bank, scenario.y
    n, f = fading.N-bank.quiet, bank.fraction
    if obs.ndim != 2 or len(obs)!=fading.N or not obs.shape[1] or obs.shape[1]%2 or np.iscomplexobj(obs) or not np.isfinite(obs).all():
        raise ValueError("One finite IQ observation required")
    if oracle is not None and hybrid:
        raise ValueError("Use either supplied gains or fitted gains")
    y = fading.complex_view(obs)
    m, start = y.shape[1], n-NP
    v = float(np.mean(obs[n:]**2))
    raw = float((np.sum(obs[:n]**2)-2*n*m*v)/m)
    estimate = int(np.clip(np.rint(raw),0,fading.MAX_K))
    budget = fading.Budget()
    initial = matched(bank,y[start:n])
    cut = gammainccinv(m, 96/fading.P)
    residual, labels, rounds, calls = y, [], [], 0
    gains = np.empty((0,m),dtype=complex)
    if not 1 <= passes <= 20 or (margin is None and passes>12):
        raise ValueError("Invalid pass budget")
    for step in range(passes):
        block = residual[start:n]
        corr = matched(bank,block) if step else initial
        background = np.mean(np.abs(block)**2)
        variance = np.mean(np.abs(residual[:start])**2)
        if not min(variance,background) > 0.:
            raise ArithmeticError("Degenerate residual variance")
        power = np.sum(np.abs(corr)**2,axis=1)
        selected = np.flatnonzero(power > cut*background)
        patterns = selected[np.argsort(-power[selected])[:512]]
        # Estimate signal power by subtracting the unconditional matched-filter noise floor.
        g = corr[patterns]*(1.-m*background/power[patterns,None])/np.sqrt(f)
        if oracle is not None:
            for j,p in enumerate(patterns):
                if p in oracle:
                    g[j] = oracle[p]
        rows = residual[bank.sites[patterns]]
        if bank.turn is not None:
            rows *= np.where(bank.turn[patterns,:,None], -1j, 1.)
        a = np.sqrt((1.-f)/fading.L)
        if hybrid:
            # Three EM updates with independent BPSK signs. Scrambling signs cancel in the channel update.
            prior = np.sqrt(f)*corr[patterns]/background
            precision = 1.+f/background+(1.-f)/variance
            for _ in range(3):
                mean = np.tanh((2*a/variance)*np.einsum("ijk,ik->ij",rows,g.conj()).real)
                g = (prior+(a/variance)*np.einsum("ijk,ij->ik",rows,mean))/precision
        llr = (4*a/variance)*np.einsum("ijk,ik->ij", rows,g.conj()).real
        if bank.sign is not None:
            llr *= bank.sign[patterns]
        added, count = fading.select(bank,labels,patterns,llr,width,margin,budget)
        calls += count
        rounds.append((count,len(added)))
        if not added:
            break
        labels.extend(added)
        residual, gains = refit(bank,y,labels,initial)
        if budget.exhausted or len(labels) == fading.MAX_K:
            break
    veto = False
    if labels:
        corr = data_rows(bank,labels).conj()@y+np.sqrt(f)*initial[prefixes(labels)]
        veto = fading.silence(obs,corr,1.)
    meta = dict(veto=veto,raw=raw,estimate=estimate,vhat=v,calls=calls,rounds=rounds,gains=fading.iq(gains),tested=budget.tested,
                spent=budget.spent,exhausted=budget.exhausted)
    return Counter() if veto else Counter(labels),meta


def check():
    """Compare FFT synthesis and joint fitting to an explicit complex dictionary, including a shared pilot."""
    seed = 5404000
    bank = geometry(seed,spread="rotate")
    frame, labels, h, v = transmit(bank,seed,7,13.,4)
    proposed = labels+[labels[0]^1]
    n = fading.N-bank.quiet
    phase = np.outer(prefixes(proposed),bank.rows) % fading.P
    x = data_rows(bank,proposed).toarray()
    x[:,n-NP:n] = np.sqrt(bank.fraction/NP)*np.exp((-2j*np.pi/fading.P)*phase)
    np.testing.assert_allclose(np.sum(np.abs(x)**2,axis=1),1.,rtol=0.,atol=1.e-14)
    noise = np.random.default_rng([46102,seed]).standard_normal((8,fading.N)).T
    y = fading.complex_view(frame.y)
    expected = x[:-1].T@fading.complex_view(h)+np.sqrt(v)*fading.complex_view(noise)
    np.testing.assert_allclose(y,expected,rtol=0.,atol=1.e-13)
    residual, gains = refit(bank,y,proposed,matched(bank,y[n-NP:n]))
    exact = np.linalg.lstsq(x.T,y,rcond=None)[0]
    np.testing.assert_allclose(gains,exact,rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(residual,y-x.T@exact,rtol=0.,atol=1.e-12)
