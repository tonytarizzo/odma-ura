// Job 046 only. Same bit order, path pruning, and optional subtree shortcuts as the Python receivers.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

using bit = uint8_t;

static inline double correction(double x) {
    return std::log1p(std::exp(-std::abs(x)));
}

// NumPy's contiguous pairwise sum accumulates eight lanes on blocks of 8..128 doubles.
static double total(const double *x, int n) {
    if (n < 8) return std::accumulate(x, x+n, 0.);
    if (n > 128) return total(x, n/2) + total(x+n/2, n/2);
    double s[8] = {};
    for (int i = 0; i < n; i += 8)
        for (int j = 0; j < 8; ++j) s[j] += x[i+j];
    return ((s[0]+s[1])+(s[2]+s[3])) + ((s[4]+s[5])+(s[6]+s[7]));
}

struct Decoder {
    const int limit;
    const bit *mode;
    double *metric;
    std::vector<double> branch;
    std::vector<int> index;

    int visit(int node, int n, int paths, const double *a, bit *beta, bit *u, int *origin,
              double *scratch, bit *bits, int *links) {
        if (mode[node]) {
            const bool frozen = mode[node] == 1;
            for (int p = 0; p < paths; ++p) {
                double zero[512], one[512];
                for (int j = 0; j < n; ++j) {
                    const double x = a[p*n+j], c = correction(x);
                    zero[j] = std::max(0., -x) + c;
                    one[j] = std::max(0., x) + c;
                }
                if (frozen) {
                    metric[p] += total(zero, n);
                    origin[p] = p;
                } else {
                    branch[2*p] = metric[p] + total(zero, n);
                    branch[2*p+1] = metric[p] + total(one, n);
                }
            }
            if (frozen) {
                std::fill_n(beta, n*paths, 0);
                std::fill_n(u, n*paths, 0);
                return paths;
            }
            const int keep = std::min(limit, 2*paths);
            std::iota(index.begin(), index.begin()+2*paths, 0);
            auto before = [&](int i, int j) {
                return branch[i] == branch[j] ? i < j : branch[i] < branch[j];
            };
            if (keep < 2*paths)
                std::nth_element(index.begin(), index.begin()+keep, index.begin()+2*paths, before);
            std::sort(index.begin(), index.begin()+keep, before);
            std::fill_n(u, n*keep, 0);
            for (int p = 0; p < keep; ++p) {
                const int i = index[p];
                metric[p] = branch[i];
                origin[p] = i / 2;
                u[p*n+n-1] = i & 1;
                std::fill_n(beta+p*n, n, i & 1);
            }
            return keep;
        }

        // Reuse the same child LLR storage after completing the left traversal.
        const int m = n/2, size = m*limit;
        bit *lb = bits, *lu = lb+size, *rb = lu+size, *ru = rb+size;
        int *lo = links, *ro = links+limit;
        for (int p = 0; p < paths; ++p) {
            for (int j = 0; j < m; ++j) {
                const double x = a[p*n+j], y = a[p*n+m+j];
                scratch[p*m+j] = (std::max(0., x+y) + correction(x+y)) - (std::max(x,y) + correction(x-y));
            }
        }
        const int left = visit(node*2, m, paths, scratch, lb, lu, lo, scratch+size, bits+4*size, links+2*limit);
        for (int p = 0; p < left; ++p) {
            const double *row = a + lo[p]*n;
            for (int j = 0; j < m; ++j) scratch[p*m+j] = row[m+j] + (lb[p*m+j] ? -row[j] : row[j]);
        }
        const int right = visit(node*2+1, m, left, scratch, rb, ru, ro, scratch+size, bits+4*size, links+2*limit);
        for (int p = 0; p < right; ++p) {
            const int l = ro[p];
            origin[p] = lo[l];
            for (int j = 0; j < m; ++j) {
                beta[p*n+j] = lb[l*m+j] ^ rb[p*m+j];
                beta[p*n+m+j] = rb[p*m+j];
                u[p*n+j] = lu[l*m+j];
                u[p*n+m+j] = ru[p*m+j];
            }
        }
        return right;
    }
};

extern "C" int decode(const double *llr, const bit *frozen, int n, int limit, int collapse,
                      bit *u, double *metric) {
    // 0 = recurse, 1 = all frozen, 2 = only the last bit is free.
    bit mode[1024] = {};
    for (int i = 0; i < n; ++i) mode[n+i] = frozen[i] ? 1 : 2;
    if (collapse) {
        for (int i = n-1; i > 0; --i)
            if (mode[2*i] == 1) mode[i] = mode[2*i+1];
    }
    Decoder decoder{limit, mode, metric, std::vector<double>(2*limit), std::vector<int>(2*limit)};
    std::unique_ptr<double[]> scratch(new double[n*limit]);
    std::unique_ptr<bit[]> bits(new bit[5*n*limit]);
    std::unique_ptr<int[]> links(new int[19*limit]);
    metric[0] = 0.;
    return decoder.visit(1, n, 1, llr, bits.get(), u, links.get(), scratch.get(), bits.get()+n*limit, links.get()+limit);
}
