"""Finite trace-one PSD max–min certificate, B100 at 2.70 dB. No finite ODMA dictionary is assumed realizable."""

from fractions import Fraction as F
from math import isqrt

N, T = 29997, F("2.085")
P = F(5461, 16384)
P1 = 1 - 2*P
E = 144/(64*P1 + (92+144)*P)
L, U = F(".32474933110512076"), F(".32474933110512077")
SCALE = 10**22
FACTOR = F(N*256, 249*200*255)

# A second construction for matching the uniform reference, with slack for rounding.
SHORT = 487
COUNTS = (67994, 115047, 0)
WEAK = F(".59664722")
LEVELS = (WEAK, (1-P1*WEAK-P*E)/P, E)


def down(x):
    return F(isqrt(SCALE**2*x.numerator//x.denominator), SCALE)


def up(x):
    return down(x) + F(1, SCALE)


def certify_energy():
    """Upper bound for arbitrary splits and lower bound for balanced finite incidence counts."""
    low, high = F(".34510262697234"), F(".34510262697235")
    assert (FACTOR/low)**2500 > 10**609 > (FACTOR/high)**2500  # 2.436 dB
    x, s = F(".84606056"), 1/F(".5798015")
    v = (1+1/s+1/s**2)/3
    z = v*(v*s**3-1)/(s**3-1)
    assert 0 < z < v*v < v < 1 and v*s > 1 and 2*(v-z) > z/v
    A = 4*v-3*z
    assert A == 1+3*s*s*(v*v-z)
    t = E/(1+U)
    for p in (0, 1):  # After AM-GM the bound is affine in the first mass to be removed.
        gap = 1-p*t+(v*v-z)*(1+high)/x+z*p*E/x+2*up(x/low)*(v-z)*(1-t*(1-p)/2)-A
        assert gap < F("-.0000046")
    lam = F(".3450231733037")
    assert (FACTOR/lam)**10000 < 10**2437  # upper bound at 2.437 dB
    sizes = (5462, 5461, 5461)
    assert 0 < LEVELS[0] < LEVELS[1] < LEVELS[2] == E
    assert sum(n*e for n, e in zip(sizes, LEVELS)) == 16384
    assert all(0 <= c <= 255*n for n, c in zip(sizes, COUNTS))
    lower = [F(0)]*3
    scale = [N*e/(16384*255) for e in LEVELS]
    for size, counts in [(SHORT, COUNTS), (N-SHORT, [255*n-c for n, c in zip(sizes, COUNTS)])]:
        mean = [F(c, size)*a for c, a in zip(counts, scale)]
        r = [F(c, size) % 1 for c in counts]
        for i in range(3):
            if mean[i]:
                cov = sum(scale[j]*(min(r[i], r[j])-r[i]*r[j]) for j in range(i+1))
                den = mean[i]*(lam+sum(mean[:i+1]))+scale[i]*cov
                lower[i] += F(size*16384, N*sizes[i])*mean[i]**2/den
    assert min(lower) > F("1.0870249") > E/(1+L)
    print("Any class masses: target unreachable at 2.436 dB. Balanced at 2.437 dB:", [float(a) for a in lower])


def gap(t, w):
    # G = w+(1-w)/s-rH. x=r², y=s²r² are the two eigenvalues of C2.
    x = E*(1-P*t/w)/t
    yl, yh = (1+L-w*E/t)/(1-w), (1+U-w*E/t)/(1-w)
    q = x*(1-P1*t)*(1-P*t)
    return w+(1-w)*down(x/yh)-up(q/L), w+(1-w)*up(x/yl)-down(q/U)


def certify(k, lo, hi, negative_slope):
    w, a, b = F(k, N), F(lo), F(hi)
    assert 0 < w < 1 and 0 < a < b < 1/P1
    assert gap(a, w)[1] < 0 < gap(b, w)[0]
    vl, vh = 1-P*b/w, 1-P*a/w
    xl, xh = E*vl/b, E*vh/a
    yl, yh = (1+L-w*E/a)/(1-w), (1+U-w*E/b)/(1-w)
    assert 0 < xl < xh < T < yl < yh and 0 < vl < vh < 1
    sl, sh = down(yl/xh), up(yh/xl)
    assert sl*vl > 1
    zl = vl*(vl*sl**3-1)/(sh**3-1)
    zh = vh*(vh*sh**3-1)/(sl**3-1)
    assert 0 < zl < zh < vl**2

    # D = A_low − A_high. Negative D bounds all spectra with at most k low
    # eigenvalues; positive D bounds all spectra with at least k low ones.
    dl = 4*vl-3*zh-(1+3*sh**2*(vh**2-zl))
    dh = 4*vh-3*zl-(1+3*sl**2*(vl**2-zh))
    margin = F(".0001")
    if negative_slope:
        assert -margin < dl < dh < 0
    else:
        assert 0 < dl < dh < margin

    # On T < eigenvalue < 1/u² the scalar low-branch gap is
    # (q−1)²[2(v−z)−zq]/q for q=√eigenvalue/r. It exceeds |D|.
    assert F("1.6") < down(T/xh) and T < xl/vh**2 and 1/vl < F("1.62")
    assert 2*(vl-zh)-zh/vl > F(".024")
    assert F(".6")**2*F(".024")/F("1.62") > margin

    # Swapping the larger class into the first cancellation can only tighten this bound.
    beta_hi, B_hi = zh/xl, 2*up(xh)*(vh-zl)
    switch = beta_hi*E-a + B_hi*up((1-P*a)/L)*b/(down(1-P1*b)+down(1-P*b))
    assert switch < F("-.011")

    # C1 = c√C2. Check ordered PSD increments and ordered trace powers.
    cl, ch = down(L*(1-P*b)/(1-P1*a)), up(U*(1-P*a)/(1-P1*b))
    assert U < cl*down(xl) and ch < down(xl) and xh < E/b
    c1l = cl*(w*down(xl)+(1-w)*down(yl))
    c1h = ch*(w*up(xh)+(1-w)*up(yh))
    c2l, c2h = w*xl+(1-w)*yl, w*xh+(1-w)*yh
    e1l, e1h = (c1l-U)/P1, (c1h-L)/P1
    e2l, e2h = (c2l-c1h)/P, (c2h-c1l)/P
    assert 0 < e1l < e1h < e2l < e2h < E
    print(f"k={k}  t in ({lo}, {hi})  G signs −,+  D sign {'−' if negative_slope else '+'}  PSD and powers OK")
    return a, b


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The certificate requires Python assertions")
    assert (FACTOR/L)**100 > 10**27 > (FACTOR/U)**100
    k = 29314
    lower = certify(k, "1.11219472116", "1.11219472117", True)
    upper = certify(k+1, "1.11219472351", "1.11219472353", False)
    assert lower[1] < upper[0]
    print(f"Finite PSD optimum uses {k+1} low and {N-k-1} high eigenvalues.")
    certify_energy()
