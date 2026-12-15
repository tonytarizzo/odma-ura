"""Checks independent of the energy-crossing panels. Run from the repository root."""
from dataclasses import fields
from unittest.mock import patch

import numpy as np

from blind import Frame, M, N, Projected, feedback, geometry, meter, power, radio, run, scl
from code_design import Tree
from conditional import tilt
from precision import exhaustive, full_rank, periodic, risk


def observations():
    assert [f.name for f in fields(Frame)] == ["model", "y"]
    for design in ("meter", "classes", "equal", "spread", "hot"):
        m = geometry(5200421, "base", design)
        assert m.B == 100 and m.n == N and m.keys[0] == 0 and len(m.groups) == M
        assert len(m.meter) == {"classes":3,"equal":3,"spread":12}.get(design,1)
        assert np.all(m.positions[:,1:] >= len(m.meter))
        for part in np.array_split(m.positions, 32):
            assert np.all(np.diff(np.sort(part, axis=1)) > 0)
        np.testing.assert_allclose(m.pattern_energy, power.powers("original")[::2], atol=2.e-14, rtol=0.)
        assert abs(m.pattern_energy.mean()-1.) < 1.e-13
        if design != "hot":
            assert M*m.amplitudes.max()**2 <= radio.LEVELS[-1]+1.e-13
        v = risk(m,250,2.1)[0]
        assert 0.02 < v < .06
        for k in (0,1,4,25):
            obs, labels = radio.transmit(m,0,5200451,k,2.45)
            frame = Frame(m,obs.y)
            assert not hasattr(frame,"noise_var") and not hasattr(frame,"k")
            data, z, nv, scale, count = meter(frame)
            y = np.random.default_rng([46102,5200451]).standard_normal(N)*np.sqrt(obs.noise_var)
            raw = y.copy()
            expected = 0.
            for word in labels:
                raw += m.waveform(word)
                expected += m.pattern_energy[word >> m.b]-m.amplitudes[word >> m.b,0]**2
                y += data.waveform(word)*np.sqrt(scale)
            np.testing.assert_allclose(raw,obs.y,rtol=0.,atol=1.e-12)
            r = len(m.meter)
            np.testing.assert_allclose(z[r:]*np.sqrt(scale), y[r:], rtol=0., atol=1.e-12)
            np.testing.assert_allclose(raw[:r]@m.meter, expected+y[:r]@m.meter, atol=1.e-12)
            if r>1:
                np.testing.assert_allclose(count, k+y[:r]@m.count, atol=1.e-12)
            assert not z[:r].any() and nv > 0.
            if k == 0:
                assert not run(frame,method="table")[0]
                try:
                    run(obs)
                except TypeError:
                    pass
                else:
                    raise AssertionError("Calibrated observation reached the blind path")
        del m


def lookup():
    # Compare both score calculations before and after serial deletions, including the first omitted sign.
    m = geometry(5200410,"base","classes")
    obs,_ = radio.transmit(m,0,5200410,250,2.1)
    frame = Frame(m,obs.y)
    d,y,v,c,_ = meter(frame)
    s = radio.PolarScenario(d,y,250,v/c)
    with patch.object(feedback, "Derivative", lambda maximum: Tree(m.code)):
        for refine in (False,True):
            b = feedback.Feedback(s,y,250,refine,method="joint")
            a = Projected(s,y,250,refine,method="joint")
            for key in ("rank","pi","mean","var","cavity"):
                np.testing.assert_allclose(getattr(a,key),getattr(b,key),atol=1.e-10,rtol=1.e-10)
            for p in np.argsort(-a.rank)[:30]:
                np.testing.assert_allclose(b.llr(p,True),a.llr(p,True),atol=1.e-10)
                a.identify(int(p))
                b.identify(int(p))
            del a,b
    old, first = run(frame,method="one")
    new, second = run(frame,method="table")
    assert old == new and first["calls"] == second["calls"]


def packed():
    """Cross-check block elimination against separate single-pivot elimination."""
    rng = np.random.default_rng(52234)
    for n in range(2,81):
        for count in (n-2,n,n+6):
            a = rng.integers(0,2,(count,n),dtype=np.uint8)
            for dependent in (False,True):
                if dependent:
                    a[:,1] = a[:,0]
                x = a.copy()
                rank = 0
                for column in x.T:
                    hits = np.flatnonzero(column[rank:])
                    if len(hits):
                        pivot = hits[0]+rank
                        x[[rank, pivot]] = x[[pivot, rank]]
                        x[rank+1:][column[rank+1:] != 0] ^= x[rank]
                        rank += 1
                rows = [int.from_bytes(z,"little") for z in np.packbits(a,axis=1,bitorder="little")]
                assert full_rank(rows,n) == (rank == n)


def joint():
    from collections import Counter
    from scipy.stats import t
    from blind import safe
    from peaks import levels
    prior = power.powers("new")
    values, size = np.unique(levels("slope",prior),return_counts=True)
    ratios = values/(.28+np.cumsum(size*values)/len(prior))
    np.testing.assert_allclose(ratios[1:],ratios[1],atol=1.e-12,rtol=0.)
    assert ratios[0] > ratios[1] and len(size) == 7
    assert levels("capped",prior).max() == radio.LEVELS[-1]
    m = geometry(5200432,"slope","balanced")
    obs, truth = radio.transmit(m,0,5200432,1,2.1)
    frame = Frame(m,obs.y)
    data, y, v, c, raw = meter(frame)
    s = radio.Observation(data,y,v/c,0)
    d = N-len(m.count)
    assert d == 29991 and len(truth) == 1 and np.all(m.positions[:,1:] >= 9)
    actual = Counter(truth)
    import trim as cleanup
    from trim import trim
    assert trim(frame,actual) == actual
    extra = actual+Counter([truth[0],1<<99])
    assert trim(frame,extra) == actual and extra.total() == 3
    with patch.object(cleanup,"decode",return_value=(extra,dict(calls={128:1}))):
        action,info = cleanup.run(frame)
        assert action == actual and info["removed"] == 2 and info["calls"] == {128:1}
        np.testing.assert_allclose(info["residual_variance"],np.mean((obs.y-m.waveform(truth[0]))**2))
    radius = t.ppf(.9995,d)*np.linalg.norm(m.count)*np.sqrt(np.mean(frame.y[9:]**2))
    np.testing.assert_allclose(info["count_limits"],np.clip([raw-radius,raw+radius],0.,320.))
    synthetic = frame.y.copy()
    synthetic[:9] += (160.-raw)*m.count/(m.count@m.count)
    low,high = cleanup.count_limits(Frame(m,synthetic))
    np.testing.assert_allclose([low,high],[160.-radius,160.+radius])
    synthetic[9:] *= 2.
    np.testing.assert_allclose(cleanup.count_limits(Frame(m,synthetic)),[160.-2.*radius,160.+2.*radius])
    std = np.linalg.norm(m.count)*np.linalg.norm(obs.y[9:])/np.sqrt(d)
    # With an empty first action the known one-packet alternative improves the full residual.
    def first(_,method):
        return (actual if method == "table" else Counter()), dict(estimate=1,calls={128:1})
    with patch("blind.projected",side_effect=first):
        for prob in (.9989,.9991):
            z = t.ppf(prob,d)
            action, meta = safe(s,frame,c,std*z)
            np.testing.assert_allclose(meta["statistic"],z,rtol=1.e-12)
            assert meta["retry"] == meta["changed"] == (prob > .999)
            assert meta["calls"][128] == 1+(prob > .999)
            assert action == (actual if prob > .999 else Counter())


def projection():
    from scipy.special import expit, xlogy
    rng = np.random.default_rng(5299)
    for measured in (-1.,0.,1.5,3.,5.):
        x = rng.normal(size=3)
        for var in (.03,1.,12.):
            p = expit(x)
            q = expit(x+tilt(x, measured, var))
            def loss(z):
                reg = np.sum(xlogy(z,z/p)+xlogy(1-z,(1-z)/(1-p)), axis=-1)
                return reg + (z.sum(-1)-measured)**2/(2*var)
            grid = np.linspace(0,1,41)
            other = np.stack(np.meshgrid(grid,grid,grid), axis=-1)
            assert loss(q) <= loss(other).min()+1.e-12


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks need assertions")
    scl.install()
    exhaustive()
    periodic()
    packed()
    joint()
    projection()
    observations()
    lookup()
    print("Verified rank, physical profiles, cold input, projected likelihoods, count review and a full matched action.")
