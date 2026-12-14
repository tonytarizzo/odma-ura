"""Minimax quadratic count estimation on a fixed ODMA dictionary. All design inputs are public."""
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg


def check_signs(model):
    g = model.code.encode(np.eye(model.code.payload_bits, dtype=np.uint8)).T
    chars = [int.from_bytes(np.packbits(row).tobytes(), "little") for row in g]
    n = len(chars)
    if chars[0] != 0 or len(set(chars)) != n or len({i ^ j for i, j in combinations(chars, 2)}) != n*(n-1)//2:
        raise ValueError("Need one fixed first sign and four-wise independent variable signs")


class Moments:
    def __init__(self, model, noise):
        """Keep the sparse incidence matrix and joint moments on the fixed-sign sites only."""
        if noise <= 0:
            raise ValueError("Positive Gaussian variance required")
        self.n, self.p, self.s = model.n, model.p, noise
        pos, amp = model.positions, model.amplitudes
        self.sites, idx = np.unique(pos[:, 0], return_inverse=True)
        self.f = len(self.sites)
        self.i, self.j = np.triu_indices(self.f, 1)
        self.size = self.n+self.f+len(self.i)
        self.E = csr_matrix((np.square(amp.ravel()), pos.ravel(), np.arange(self.p+1)*amp.shape[1]), (self.p, self.n))
        self.B = csr_matrix((amp[:, 0], (np.arange(self.p), idx)), (self.p, self.f))
        self.mu = np.asarray(self.B.sum(axis=0)).ravel()/self.p
        self.d = np.asarray(self.E.sum(axis=0)).ravel()/self.p
        self.df = self.d[self.sites]
        self.v = self.df-np.asarray(self.B.power(2).sum(axis=0)).ravel()/self.p
        fixed = self.E[:, self.sites]
        self.xy = (fixed.T @ fixed).toarray()[self.i, self.j]/self.p
        mix = (self.B.T @ fixed).toarray()/self.p
        self.ij, self.ji = mix[self.i, self.j], mix[self.j, self.i]
        mean = np.zeros(self.n)
        mean[self.sites] = self.mu
        self.constraints = np.column_stack([np.r_[self.d, self.mu, np.zeros(len(self.i))],
                                            np.r_[mean**2, np.zeros(self.f), 2*self.mu[self.i]*self.mu[self.j]]])

    def split(self, t):
        return t[:self.n], t[self.n:self.n+self.f], t[self.n+self.f:]

    def evaluate(self, t, y):
        diag, b, edge = self.split(t)
        x = y[self.sites]
        return diag @ (y*y-self.s) + b @ x + 2*edge @ (x[self.i]*x[self.j])

    @staticmethod
    def rates(k):
        return (k, k*(k-1), k*(k-1)**2) if np.isscalar(k) else k

    def diagonal(self, k):
        m, pairs, _ = self.rates(k)
        l, r = self.df[self.i], self.df[self.j]
        cross = 4*(self.s**2+m*self.s*(l+r)+pairs*l*r+m*self.xy)
        diag = 2*(self.s**2+2*m*self.s*self.d+pairs*self.d**2)
        return np.r_[diag, m*self.df+self.s, cross]

    def multiply(self, t, k):
        """H_k t where t' H_k t is exact variance, including the random composition of activity classes."""
        s, mu, i, j = self.s, self.mu, self.i, self.j
        a, b, u = self.split(t)
        r = a[self.sites]*mu+np.bincount(i, u*mu[j], self.f)+np.bincount(j, u*mu[i], self.f)
        out = self.diagonal(k)*t
        k, pairs, trip = self.rates(k)
        center = pairs/k if k else 0.
        c = b+2*center*r
        z = b+2*k*r
        w = self.E @ a+self.B @ c
        w = (w-w.mean())*(k/self.p)
        da, db, du = self.split(out)
        da += self.E.T @ w
        dc = self.B.T @ w+k*self.v*c
        dc += 2*k*(np.bincount(i, u*self.ji, self.f)+np.bincount(j, u*self.ij, self.f))
        du += 2*k*(self.ij*c[j]+self.ji*c[i])
        db[:] = dc+s*z
        dr = 2*center*dc+2*k*s*z-4*k*s*r+2*pairs*(mu*(mu@r)-2*self.df*r)
        # Dispersion of load about the two weighted means in the squared linear terms.
        dr += 4*(trip-center*pairs)*(self.df*r-mu*(mu@r))+4*s*(pairs+k-k*k)*r
        da[self.sites] += mu*dr
        du += mu[j]*dr[i]+mu[i]*dr[j]
        return out

    def profile(self, t, max_k):
        # Evaluate the variance cubic at well-separated nodes and cross-check at an off-grid load.
        x = np.linspace(0., 1., 4)
        values = [t @ self.multiply(t, j*max_k) for j in x]
        poly = np.polynomial.Polynomial.fit(x, values, 3)
        result = poly(np.arange(max_k+1)/max_k)
        j = max_k//2
        np.testing.assert_allclose(result[j], t @ self.multiply(t, j), rtol=1e-11, atol=1e-12)
        return result

    def directions(self, k):
        """Solve for both load-response directions with one set of weighted moments."""
        scale = self.diagonal(k)**-.5

        def matvec(v):
            return scale*self.multiply(scale*v, k)
        normal = LinearOperator((self.size, self.size), matvec=matvec, dtype=float)
        rhs = self.constraints
        cols = []
        for x in rhs.T:
            sol, status = cg(normal, scale*x, rtol=1e-10, maxiter=160)
            if status:
                raise ArithmeticError(f"Normal solve failed at {status}")
            cols.append(scale*sol)
        return np.column_stack(cols)

    def solve(self, k):
        """Endpoint lower bound and feasible solution. Check the entire variance curve separately."""
        y, rhs = self.directions(k), self.constraints
        multiplier = np.linalg.solve(rhs.T @ y, [1., 0.])
        t = y @ multiplier
        # The coherent pilot makes the two response directions nearly collinear. Refine the feasible point.
        correction = np.linalg.solve(rhs.T @ y, [1., 0.]-rhs.T @ t)
        t += y @ correction
        multiplier += correction
        np.testing.assert_allclose(rhs.T @ t, [1., 0.], atol=1e-12, rtol=0.)
        residual = self.multiply(t, k)-rhs @ multiplier
        # A lower spectral bound follows from the two pure-noise terms alone.
        lower = min(2*self.s**2/(1+8*k*k*(self.mu@self.mu)), self.s/2)
        return t, residual @ residual/lower


def adjacent(prior):
    """Preserve the first three load moments and maximize the fourth on the integer grid."""
    h = len(prior)-1
    k = np.arange(h+1)
    interior = prior*k*(h-k)
    mass = interior.sum()
    if not mass:
        return prior.copy()
    mean = interior @ k/mass
    j = min(max(1, int(mean)), h-2)
    out = np.zeros_like(prior)
    for i, p in [(j, j+1-mean), (j+1, mean-j)]:
        out[i] = mass*p/(i*(h-i))
    out[h] = (prior-out) @ k/h
    out[0] = 1.-out.sum()
    if out.min() < -1e-10:
        raise ArithmeticError("Negative quadrature weight")
    out = np.maximum(out, 0.)
    return out/out.sum()


def mixture(k, prior):
    return prior@k, prior@(k*(k-1)), prior@(k*(k-1)**2)


def center(features, k, prior):
    return features-prior@features, k-prior@k


def restricted(k, features, H):
    """Find a hard load distribution in a small trial space. The full-space certificate is separate."""
    from scipy.optimize import minimize
    h = len(k)-1

    def fit(q):
        pi = np.zeros_like(k)
        pi[support] = q
        centered, y = center(features, k, pi)
        mat = np.einsum("i,ijk->jk", pi, H)+centered.T @ (pi[:, None]*centered)
        v = np.linalg.solve(mat, centered.T @ (pi*y))
        return np.einsum("i,kij,j->k", v, H, v)+(centered @ v-y)**2

    def objective(q):
        values = fit(q)[support]
        return -q@values, -values

    support = [0, h//2, h]
    weights = np.array([.05, .10, .85])
    for _ in range(40):
        n = len(support)
        sol = minimize(objective, weights, jac=True, method="SLSQP", bounds=[(0., 1.)]*n,
                       constraints=dict(type="eq", fun=lambda x: x.sum()-1., jac=lambda x: np.ones_like(x)),
                       options=dict(ftol=1e-12, maxiter=200))
        weights = sol.x/sol.x.sum()
        values = fit(weights)
        worst = int(np.argmax(values))
        if worst in support or values[worst]-weights@values[support] < 1e-7:
            if values[worst]-weights@values[support] > 1e-4:
                raise ArithmeticError(f"Poor reduced dual fit: {sol.message}")
            prior = np.zeros_like(k)
            prior[support] = weights
            return adjacent(prior)
        support.append(worst)
        weights = np.r_[weights, 0.]
    raise ArithmeticError("Restricted design did not settle")


def minimax(m, h, tolerance=2e-5):
    """Upper risk from explicit quadratics. Lower risk from a load prior and normal-equation residual."""
    k = np.arange(h+1, dtype=float)
    features = np.column_stack((k, k*(k-1)/h))
    cols = m.constraints*[1., h]
    basis, forms = [], []
    prior = np.zeros_like(k)
    prior[-1] = 1.
    nodes = np.linspace(0, h, 4)
    interpolation = np.vander(k/h, 4) @ np.linalg.inv(np.vander(nodes/h, 4))
    for turn in range(10):
        rates = mixture(k, prior)
        y = m.directions(rates)*[1., h]
        if turn:
            x, target = center(features, k, prior)
            gram = cols.T @ y
            lam = np.linalg.solve(np.eye(2)+(x.T @ (prior[:, None]*x)) @ gram, x.T @ (prior*target))
            t = y @ lam
            shift = prior @ (k-features @ (cols.T @ t))
            risks = m.profile(t, h)+(shift+features @ (cols.T @ t)-k)**2
            residual = m.multiply(t, rates)+cols @ (x.T @ (prior*(x @ (cols.T @ t)-target)))
            floor = min(2*m.s**2/(1+8*h*h*(m.mu@m.mu)), m.s/2)
            lower = prior @ risks-(residual @ residual)/floor
            if risks.max()-lower <= tolerance:
                return t, shift, risks, prior, lower, turn

        # Expand by the exact inverse images of both load moments, with reorthogonalization.
        for col in y.T:
            v = col.copy()
            for _ in range(2):
                for q in basis:
                    v -= (q@v)*q
            if np.linalg.norm(v) < 1e-10*np.linalg.norm(col):
                continue
            v /= np.linalg.norm(v)
            basis.append(v)
            forms.append(np.array([[q@w for q in basis] for w in (m.multiply(v, node) for node in nodes)]))
        H = np.empty((h+1, len(basis), len(basis)))
        for j, cross in enumerate(forms):
            H[:, j, :j+1] = H[:, :j+1, j] = interpolation @ cross
        prior = restricted(k, features @ np.stack([cols.T @ v for v in basis], axis=1), H)
    raise ArithmeticError(f"Need a tighter certificate, remaining gap {risks.max()-lower}")


def check_risks(model, m, t, shift, risks):
    """Independent risk evaluation at every integer load. Form dense blocks only for fixed-sign sites."""
    s, f = m.s, m.sites
    diag, b, off = m.split(t)
    A = np.diag(diag[f])
    A[m.i, m.j] = A[m.j, m.i] = off
    pos, amp = model.positions, model.amplitudes
    point = np.searchsorted(f, pos[:, 0])
    mu = np.bincount(point, amp[:, 0])/model.p
    d = np.bincount(pos.ravel(), amp.ravel()**2, model.n)/model.p
    C = np.diag(d[f])-np.outer(mu, mu)
    tail = np.ones(model.n, bool)
    tail[f] = False
    norm = (A*A).sum()+diag[tail]@diag[tail]
    ac = A@C
    thermal = np.sum(A*ac)+diag[tail]**2 @ d[tail]
    interaction = np.sum(ac*ac.T)+np.sum((diag[tail]*d[tail])**2)
    u = A@mu
    # V[p,i] is the energy on a variable sign in row p at fixed-sign site f[i].
    V = csr_matrix((amp[:, 1:].ravel()**2, pos[:, 1:].ravel(), np.arange(model.p+1)*(amp.shape[1]-1)),
                   shape=(model.p, model.n))[:, f]
    joint = (V.T@V).toarray()
    np.fill_diagonal(joint, 0.)
    pair = 2*np.sum(A*A*joint)/model.p
    rows, cols = V.nonzero()
    delta = 2*amp[rows, 0]*A[cols, point[rows]]
    energy = np.sum(diag[pos]*amp**2, axis=1)
    values = np.empty(len(risks))
    for k in range(len(risks)):
        h = b+2*(k-1)*u
        one = np.var(energy+h[point]*amp[:, 0]) + np.sum(V.data*(h[cols]+delta)**2)/model.p+pair
        noise = 2*s*s*norm+s*np.sum((b+2*k*u)**2)+4*s*k*thermal
        bias = shift+k*(diag@d+b@mu-1)+k*(k-1)*(mu@u)
        values[k] = noise+k*one+2*k*(k-1)*interaction+bias*bias
    np.testing.assert_allclose(values, risks, rtol=0., atol=1e-9)
    print("Largest direct risk discrepancy", np.max(np.abs(values-risks)), flush=True)


def biased_demo():
    from waveforms import geometry
    from panels import WINNER
    for seed in (4909001, 4909002):
        for name in ("base", WINNER):
            model = geometry(seed, name)
            start = perf_counter()
            check_signs(model)
            m = Moments(model, 1/(200*10**.22))
            t, shift, risks, prior, lower, turn = minimax(m, 320)
            k = np.array([0, 10, 100, 225, 250, 320])
            d, g = m.constraints.T @ t
            print(seed, name, "time with moments", perf_counter()-start, "enrichments", turn, flush=True)
            print("Prior", np.flatnonzero(prior), prior[prior>0])
            print("Bias", shift+(d-1)*k+g*k*(k-1), "RMSE", np.sqrt(risks[k]))
            print("Bounds", lower, risks.max(), "worst", np.argmax(risks), flush=True)
            check_risks(model, m, t, shift, risks)


def controls():
    from waveforms import geometry, make, radio
    from panels import WINNER
    seed = 4909001
    s = 1/(200*10**.22)
    for slots in (0, 1, 3):
        if slots:
            model = radio.geometry(seed, slots)
            amps = [model.amplitudes[np.flatnonzero(model.positions[:, 0] == j)[0], 0] for j in range(slots)]
            print("Pilot linear RMSE", np.sqrt(s*np.sum(np.reciprocal(np.square(amps)))))
        else:
            base = geometry(seed, WINNER)
            model = make(base.code, base.positions, np.ones(base.p))
            del base
        check_signs(model)
        m = Moments(model, s)
        t, gap = m.solve(320)
        v = m.profile(t, 320)
        print("Pilot slots", slots, "unbiased RMSE at 250 and max", np.sqrt([v[250], v.max()]), "gap", v.max()-v[-1]+gap)
        del model, m


def demo():
    from waveforms import geometry
    from panels import WINNER
    for seed in (4909001, 4909002):
        for name in ("base", WINNER):
            model = geometry(seed, name)
            start = perf_counter()
            check_signs(model)
            m = Moments(model, 1/(200*10**.22))
            t, gap = m.solve(320)
            elapsed = perf_counter()-start
            var = m.profile(t, 320)
            anchors = np.array([0, 10, 100, 225, 250, 320])
            bare = np.zeros(m.size)
            bare[:m.n] = 1.
            delta = np.sqrt(m.profile(bare, 320)[anchors])/(1+(2*anchors-1)*(m.mu@m.mu))
            print(seed, name, "fixed sites and variables", m.f, m.size, "time", elapsed, flush=True)
            print("Energy delta RMSE", delta, "quadratic exact", np.sqrt(var[anchors]))
            print("Worst load", np.argmax(var), "variance", var.max(), "gap bound", var.max()-var[-1]+gap, flush=True)


if __name__ == "__main__":
    import sys
    if "--controls" in sys.argv:
        controls()
    elif "--biased" in sys.argv:
        biased_demo()
    else:
        demo()
