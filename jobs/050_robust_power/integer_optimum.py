"""Exact optimum of the three-stage energy-offset proxy with integer class sizes and flat chips.

From the repo root run uv run python jobs/050_robust_power/integer_optimum.py.
All decisions use rational arithmetic, including the enclosure of the irrational noise endpoint.
Only the final display approximates the factor, powers and dB. No full decoding claim.

Order the three nonempty classes by decreasing energy. x_j=f e_j, p_j=count_j/P,
f=sum p_j x_j, h=P m/N, sum p_j e_j=1, e_j<=max(OLD). The noise range is
l >= 150/(319 * 10^(7/20)). The two reference profiles are the original and Job 049.
Each placement uses m distinct sites of N, with energy constant over its chips. A bank has class
degrees d_j on each site, w_j=d_j/(h p_j), G_ji=E[w_j w_i] over uniform sites. At noise l require

    x_j >= t_j(l) (l + sum_{i>=j} G_ji p_i x_i)

for the best of two reference stage ratios t_j(l). Comparing with either reference is affine
after cross multiplication. Hence test only the smallest l and infinity, the latter requiring
x_j>=s_j. For b_j in (0,t_j], blend these two inequalities with weight b_j/t_j. Multiplying
by c_j/b_j and summing, choose c by forward substitution on any comparison Gram matrix H.
This gives f >= F_H + sum_{j<=i} c_j p_i x_i (G_ji-H_ji), where
F_H = sum c_j [l + (1/b_j-1/t_j) s_j]. The last step instead uses just the first two
finite inequalities and retains p3 x3 (1+c1 H13+c2 H23) in place of the third term.
"""
from fractions import Fraction as F
from itertools import product
from math import ceil, floor, log10, prod

N, P, M = 30000, 32768, 256
h = F(P*M, N)
LOW, HIGH = F(".21003930"), F(".21003931")
LIMIT = F("1.045293")
COUNTS = (11346, 10499, 10923)
DEGREES = ((96, 89, 95), (97, 89, 94), (96, 90, 93), (97, 90, 92), (97, 90, 93), (96, 90, 94))
SITES = (1738, 10518, 3685, 7707, 6351, 1)
REF = tuple(F(k, P) for k in (10922, 10922, 10924))
OLD = tuple(a/sum(i*j for i, j in zip(REF, (144, 92, 64))) for a in (144, 92, 64))
NEW = F("1.38"), (1-REF[0]*F("1.38")-REF[2]*F(".69"))/REF[1], F(".69")
S = OLD[0], NEW[1], NEW[2]


def targets(noise):
    rows = [[e[j]/(noise+sum(REF[i]*e[i] for i in range(j, 3))) for j in range(3)] for e in (OLD, NEW)]
    t = tuple(map(max, zip(*rows)))
    assert t == (rows[0][0], rows[0][1], rows[1][2])
    return t


def dual(p, gram, b):
    c = []
    for j, rate in enumerate(b):
        den = 1-p[j]*rate*gram[j][j]
        assert den > 0
        c.append(p[j]*rate*(1+sum(c[i]*gram[i][j] for i in range(j)))/den)
    return c


def count_window(t):
    """Prune at rational HIGH, a required operating point. Start from H_ji=1.

    The residual after dual() is nonnegative for both signs of each perturbation below.
    Indeed put a_j=p_j x_j, T_j=sum_{i>=j} a_i(w_i-1), u_j=1-p_j b_j, and
    D_j=c_j/a_j=b_j/(x_j prod_{i<=j}u_i). Feasibility gives p_j t_j<1 by the self term.
    Twice the residual is sum (D_j-D_{j-1}) E T_j^2 + D_j E[(a_j(w_j-1))^2], with D_0=0.
    Since D1/D2<=b1/b2 and D3/D2>=b3/b2, a negative T2 coefficient is absorbed using
    T2^2 <= 2(a2(w2-1))^2 + 2(a3(w3-1))^2. The T3 square combines with the last diagonal.

    At the relaxed solution q,x all finite inequalities bind and x2=s2, x3=s3. The blend
    b* has 1-q_j b*_j=x_j/x_{j-1}=:v_j for j=2,3. For any p write delta=p-q.
    In the blended recursion put A_j=sum_{i>=j} p_i x_i and u_j A_j=A_{j+1}+p_j[b_j l+(1-b_j/t_j)s_j].
    Then A1=F_H and subtracting the recursion at q gives u_j(A_j-A*_j)=A_{j+1}-A*_{j+1}+delta_j x*_j.
    Thus (F_H-q.x) prod(u)/x1 is exactly
      -b2 delta1 delta2 u3 + b3 v2 delta3^2
      -q2 delta1 (b2-b2*) u3 + q3 delta3 (b3-b3*) v2.
    The first line is nonnegative by 4 delta1 delta2 <= delta3^2. Perturb one b at a time,
    choosing its sign for a positive second line. Cancel u3 when present, then use u_j<=1.
    """
    q3 = 1/t[2]-HIGH/S[2]
    q2 = 1/t[1]-(HIGH+q3*S[2])/S[1]
    q1 = 1-q2-q3
    x1 = t[0]*(HIGH+q2*S[1]+q3*S[2])/(1-q1*t[0])
    v2, v3 = S[1]/x1, S[2]/S[1]
    b2, b3 = (1-v2)/q2, (1-v3)/q3
    a, b = F(".08"), F(".14")
    assert min(q1, q2, q3) > 0 and x1 > S[0] and q3 == REF[2]
    for da, db in [(a, 0), (-a, 0), (0, b), (0, -b)]:
        y, z = b2+da, b3+db
        assert 0 < y <= t[1] and 0 < z <= t[2] and 4*z*v2 > y
        assert 2*max(0, t[0]/y-1) < min(1, 2*z/y-1)
    slack = LIMIT-(q1*x1+q2*S[1]+q3*S[2])

    def window(q, slope):
        return range(ceil(P*(q-slack/slope)), floor(P*(q+slack/slope))+1)

    return window(q1, x1*q2*a), window(q3, x1*q3*v2*b)


def balanced(counts):
    """The Gram of degrees for which all contiguous sums attain minimum integer variance."""
    total = [k*M for k in counts]

    def var(i, j):
        rem = sum(total[i:j+1]) % N
        return rem*(N-rem)  # N^2 times minimum variance of integer sum with this mean.

    gram = [[1+F(var(i, i), total[i]**2) if i == j else None for j in range(3)] for i in range(3)]
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        cross = var(i, j)-var(i+1, j)-var(i, j-1)+var(i+1, j-1)
        gram[i][j] = gram[j][i] = 1+F(cross, 2*total[i]*total[j])
    return gram


def exclude_counts():
    """For C_j=c_j/p_j the bank term times h^2 is sum_{j<=i} C_j x_i E[d_j d_i].
    Its coefficients on squared contiguous sums 12,23,123 are C1(x2-x3)/2, (C2-C1)x3/2,
    C1 x3/2. Subtract these from the corresponding diagonal coefficients C_j x_j.
    All six coefficients are nonnegative if C2>=C1 and 2 C3>=C2. Thus H=balanced is valid.
    """
    t = targets(HIGH)
    blends = [(t[0], y, z) for y, z in [(t[1], t[2]), (F(".88"), t[2]), (t[1], F(".54")), (F(".88"), F(".40"))]]
    windows = count_window(t)
    survivors = []
    for strong, weak in product(*windows):
        k = strong, P-strong-weak, weak
        p = tuple(F(a, P) for a in k)
        gram = balanced(k)
        for blend in blends:
            assert all(0 < b <= t[j] for j, b in enumerate(blend))
            c = dual(p, gram, blend)
            lower = sum(c[j]*(HIGH+(1/blend[j]-1/t[j])*S[j]) for j in range(3))
            d1, d2, d3 = (ci/pi for ci, pi in zip(c, p))
            assert d2 >= d1 and 2*d3 >= d2
            if lower > LIMIT:
                break
        else:
            survivors.append(k)
    assert survivors == [COUNTS]
    print("Count pairs in window", prod(map(len, windows)), "sole survivor", survivors[0])


def candidate_gram():
    """Deal each class's row IDs cyclically to the prescribed site degrees. The checks imply
    exactly M sites per row and no repeated site in a row. Globally distinct masks are possible.
    If a row repeats, another row of its class overlaps it at most twice by averaging. Swap one
    private site from each. Among >=254^2 swaps, at most 2*280 create a duplicate since each
    existing near-copy shares >=255 sites and forbids one swap. Repeat until no copies remain.
    """
    assert min(SITES) > 0 and sum(SITES) == N and sum(COUNTS) == P
    assert max(map(sum, DEGREES)) <= 280 and max(map(max, DEGREES)) <= 97
    assert M*96 < 3*(min(COUNTS)-1) and M*279 < 281*255
    assert [sum(n*d[j] for n, d in zip(SITES, DEGREES)) for j in range(3)] == [k*M for k in COUNTS]
    return [[F(N*sum(n*d[i]*d[j] for n, d in zip(SITES, DEGREES)), M*M*k*l)
             for j, l in enumerate(COUNTS)] for i, k in enumerate(COUNTS)]


def lattice_check():
    """Only active terms 1,2 are needed. Let C=c/p and A=97-d1, D=90-d2, Z=d3-92.
    Add g d3^2 to their quadratic and subtract an affine function of degrees. The residual
    R below vanishes on the first five degree triples. The sixth contributes r=2g-C1 x3.
    At all integer triples R>=0, strengthened to R>=r when Z(Z-1)/2-D is odd.

    R, r and g are multi-affine in x1,x2,x3,C1,C2. Check all 32 box corners. The quadratic
    matrix exceeds .29 I by Sylvester's criterion. The linear vector has norm below 1.85.
    Hence outside [-7,7]^3 the bound is automatic. Inside use scaled integer coefficients.
    """
    box = [("1.44", "1.495"), (".93", ".99"), (".69", ".747"), ("2.0241", "2.0243"), ("3.5950", "3.5952")]
    scale = 40000000
    equality = {(97-i, 90-j, k-92) for i, j, k in DEGREES}
    for point in product(*box):
        x, y, z, c, d = map(F, point)
        g = ((2*c+d)*z-c*y)/4
        r = 2*g-c*z
        assert F(".817") < g < F(".957") and F(".238") < r < F(".402")
        a, b = c*x-F(".29"), d*y-F(".29")
        e, j, k = c*y, -c*z, -d*z
        v = g-F(".29")
        assert a > 0 and 4*a*b > e*e and 4*a*b*v+e*j*k > a*k*k+b*j*j+v*e*e
        assert (c*(z-x))**2+(d*(2*z-y)-2*g)**2+g*g < F("1.85")**2
        raw = [scale*u for u in (c*x, d*y, g, e, j, k, r)]
        assert all(q.denominator == 1 for q in raw)
        aa, bb, gg, ee, jj, kk, rr = map(int, raw)

        def residual(A, D, Z):
            diag = aa*A*(A-1)+bb*D*(D-1)+gg*(Z*(Z-1)-2*D)
            return diag+ee*A*D+jj*A*(Z-1)+kk*D*(Z-2)

        assert [residual(97-i, 90-j, k-92) for i, j, k in DEGREES] == [0]*5+[rr]
        for A, D, Z in product(range(-7, 8), repeat=3):
            slack = residual(A, D, Z)-rr*((Z*(Z-1)//2-D) % 2)
            assert slack >= 0 and (slack == 0) == ((A, D, Z) in equality)


def complete(p, gram, t, noise):
    x = [0, 0, S[2]]
    for j in (1, 0):
        den = 1-t[j]*p[j]*gram[j][j]
        assert den > 0
        x[j] = t[j]*(noise+sum(gram[j][i]*p[i]*x[i] for i in range(j+1, 3)))/den
    return x, sum(i*j for i, j in zip(x, p))


def certify():
    """For the surviving counts H is the six-triple bank. Use dual() with c3=0.
    Write B=p3(1+c1 H13+c2 H23), n=sum_sites Z(Z-1)/2, star for the candidate.
    The cost lower bound minus the candidate identity gives, by affine cancellation,

      N h^2 (f-f*) >= N h^2 B(x3-.69) + sum_sites R - r - 2g(n-15733).

    Here r and g use the competing powers, since the bank difference uses those same powers.
    If n=15733, sum D is even, so one parity term pays r. Below it, 2g>r suffices.
    Above it, G33 rises by 2/(N h^2 p3^2) per unit n. The third hard inequality forces
    x3 >= .69 l / (l - 2*.69*(n-cross)/(N h^2 p3)), equality to .69 at n=cross.
    Using 1/(1-u)>=1+u gives a charge exceeding 2.44 per unit above 15733, more than 2g+r.

    Equality requires x3=.69, tight first two stages and precisely one odd site. The lattice
    check leaves only the six displayed triples. Their populations are unique. Fix the sixth
    to one, then sum D and n fix the first two, sum A fixes the third, sum Z fixes the fifth
    and the site total fixes the fourth. This determines the powers but leaves freedom to
    assign masks with the same degree triples.
    """
    assert (319*LOW)**20*10**7 < 150**20 < (319*HIGH)**20*10**7
    assert tuple(map(max, zip(OLD, NEW))) == S
    exclude_counts()
    p = [F(k, P) for k in COUNTS]
    gram = candidate_gram()
    # Each rate decreases with noise. Both substitutions increase in every rate and completion
    # increases with explicit noise, so independent endpoint bounds enclose the irrational case.
    lo, hi = targets(HIGH), targets(LOW)
    xmin, fmin = complete(p, gram, lo, LOW)
    xmax, fmax = complete(p, gram, hi, HIGH)
    assert fmax < LIMIT and xmax[0] <= S[0]*fmin and all(a >= b for a, b in zip(xmin, S))
    assert xmin[0] > xmax[1] and xmin[1] > xmax[2]
    # All competitive x lie in the lattice box by x>=s and p.x<=LIMIT.
    slack = LIMIT-sum(pi*si for pi, si in zip(p, S))
    for pi, si, a, b in zip(p, S, ["1.44", ".93", ".69"], ["1.495", ".99", ".747"]):
        assert F(a) <= si <= si+slack/pi <= F(b)
    for rates in (lo, hi):
        c = dual(p, gram, rates[:2])
        assert F("2.0241") < c[0]/p[0] < F("2.0243") and F("3.5950") < c[1]/p[1] < F("3.5952")
        assert p[2]*(1+c[0]*gram[0][2]+c[1]*gram[1][2]) > F(".9508")
    lattice_check()
    assert sum(n*(d[2]-92)*(d[2]-93)//2 for n, d in zip(SITES, DEGREES)) == 15733
    assert sum(n*(90-d[1]) for n, d in zip(SITES, DEGREES)) % 2 == 0
    cross = 15733+(REF[2]-p[2]*gram[2][2])*N*h*h*p[2]/2
    assert cross == F("15733.8112")  # Third hard condition slack, sparse endpoint tight.
    assert 2*S[2]**2*F(".9508")*(15734-cross)/(p[2]*HIGH) > F("2.44") > 2*F(".957")+F(".402")
    # Display at the actual endpoint after the exact proof.
    l = F(150/(319*10**.35))
    x, value = complete(p, gram, targets(l), l)
    print("Certified flat-bank optimum. Counts", COUNTS, "approximate factor", float(value), "dB", 10*log10(value))
    print("Powers strong to weak", [float(v/value) for v in x])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    certify()
