// One forward polynomial per amplitude. Its reverse pass gives all leave-one-edge messages.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using Vec = std::vector<double>;
constexpr double zero = -std::numeric_limits<double>::infinity();

static void add(double& x, double y) {
    if (x==zero) x=y;
    else if (y!=zero) x=std::max(x,y)+std::log1p(std::exp(-std::abs(x-y)));
}

struct Group {
    std::vector<int> edge;
    std::vector<Vec> forward;
    Vec adj;
    void product(const double *p) {
        forward.resize(edge.size()+1);
        forward[0].assign(1,0.);
        for (int i=0; i<int(edge.size()); ++i) {
            Vec& f = forward[i+1];
            f.assign(2*i+3,zero);
            for (int j=0; j<2*i+1; ++j) for (int s=0; s<3; ++s)
                add(f[j+s],forward[i][j]+p[3*edge[i]+s]);
        }
        adj.assign(forward.back().size(),zero);
    }
    void reverse(const double *p, double *out) {
        Vec prev;
        for (int i=int(edge.size())-1; i>=0; --i) {
            prev.assign(2*i+1,zero);
            for (int s=0; s<3; ++s) {
                int k = 3*edge[i]+s;
                out[k] = zero;
                for (int j=0; j<2*i+1; ++j) {
                    add(out[k],forward[i][j]+adj[j+s]);
                    add(prev[j],p[k]+adj[j+s]);
                }
            }
            adj.swap(prev);
        }
    }
};

extern "C" void sites(int n, const int *ptr, const int *index, const int *cls, const double *levels,
                      const double *p, const double *y, const double *var, double *out) {
    Group g[4];
    for (int t=0; t<n; ++t) {
        if (ptr[t]==ptr[t+1]) continue;
        for (Group& h:g) h.edge.clear();
        for (int j=ptr[t]; j<ptr[t+1]; ++j) g[cls[index[j]]].edge.push_back(index[j]);
        for (Group& h:g) h.product(p);
        int z[4];
        const auto visit=[&](const auto& self,int i,double r)->void {
            if (i<4) {
                for (z[i]=0; z[i]<int(g[i].adj.size()); ++z[i])
                    self(self,i+1,r-(z[i]-int(g[i].edge.size()))*levels[i]);
                return;
            }
            const double channel=-.5*r*r/var[t];
            for (int j=0; j<4; ++j) if (!g[j].edge.empty()) {
                double u=channel;
                for (int k=0; k<4; ++k) if (j!=k) u+=g[k].forward.back()[z[k]];
                add(g[j].adj[z[j]],u);
            }
        };
        visit(visit,0,y[t]);
        for (Group& h:g) h.reverse(p,out);
    }
}
