// Conditional on the extrinsic messages, combine signed occupancies with equal amplitudes by integer count.
#include <algorithm>
#include <cmath>
#include <vector>

using Vec = std::vector<double>;

static void extend(Vec& mass, Vec& temp, double q, double sign) {
    temp.assign(mass.size()+2, 0.);
    for (size_t i=0; i<mass.size(); ++i) {
        temp[i] += mass[i]*(.5*q*(1.-sign));
        temp[i+1] += mass[i]*(1.-q);
        temp[i+2] += mass[i]*(.5*q*(1.+sign));
    }
    temp.swap(mass);
}

extern "C" int marginal(int m, int target, const int *sites, const int *ptr, const int *rows,
                        const int *group, const double *levels, const double *q, const double *sign,
                        const unsigned char *cleared, const double *y, const double *var, double *out) {
    Vec mass[3], temp;
    const double a = levels[group[target]];
    for (int j=0; j<m; ++j) {
        for (auto& v: mass) v.assign(1, 1.);
        int site = sites[j];
        for (int t=ptr[site]; t<ptr[site+1]; ++t) {
            int i = rows[t], other = i/m;
            if (other != target && !cleared[other]) extend(mass[group[other]], temp, q[i], sign[i]);
        }
        double scale = -.5/var[j], z[3] = {};
        for (int h=0; h<3; ++h) {
            double left = y[j]+(h-1)*a;
            for (int k=0; k<int(mass[0].size()); ++k) {
                double u = left - (k-int(mass[0].size()/2))*levels[0];
                for (int b=0; b<int(mass[1].size()); ++b) {
                    double v = u - (b-int(mass[1].size()/2))*levels[1];
                    double w = mass[0][k]*mass[1][b];
                    for (int c=0; c<int(mass[2].size()); ++c) {
                        double r = v - (c-int(mass[2].size()/2))*levels[2];
                        z[h] += w*mass[2][c]*std::exp(scale*r*r);
                    }
                }
            }
            if (!(z[h] > 1.e-290 && std::isfinite(z[h]))) return j+1;
            out[h*m+j] = std::log(z[h]);
        }
    }
    return 0;
}
