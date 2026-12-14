// Refine all 256-chip placements in one power class. q holds first-pass extrinsic occupancies.
#include <cmath>
#include <vector>

namespace {
struct Expansion { double reciprocal, value, slope, curve; };

double logcosh(double t) {
    return t+std::log1p(std::exp(-2*t))-std::log(2.);
}
}

extern "C" int refine(int n, int count, const long *site, const double *q, const double *y, const double *v,
                      double a, double threshold, double *terms, double *rank) {
    const double a2 = a*a;
    std::vector<Expansion> tab(n);
    for (int i=0; i<n; ++i) {
        const double z = a2/v[i], x = std::abs(a*y[i])/v[i], t = std::tanh(x);
        tab[i] = {z, logcosh(x)-.5*z, x*t-.5*z, .5*x*x*(1.-t*t)};
    }
    int short_count = 0;
    for (int p=0; p<count; ++p) {
        int i = site[0];
        double var = v[i]-a2*q[0]*(1.-q[0]);
        if (!(var > 0.)) return -1;
        double sum = terms[0] = a*(y[i]+a*(q[0]-.5))/var;
        for (int j=1; j<256; ++j) {
            i = site[j];
            const auto &u = tab[i];
            const double z = q[j]*u.reciprocal;
            if (!(z >= 0. && z < 1.)) return -1;
            if (z <= threshold) {
                double r = z/(1.-z);
                terms[j] = u.value+r*(u.slope+r*u.curve);
                ++short_count;
            } else {
                var = v[i]-q[j]*a2;
                terms[j] = logcosh(std::abs(a*y[i])/var)-.5*a2/var;
            }
            sum += terms[j];
        }
        rank[p] = sum;
        q += 256;
        site += 256;
        terms += 256;
    }
    return short_count;
}
