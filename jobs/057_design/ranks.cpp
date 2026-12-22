// Sorted weakest first. With l packets left, j can pass whenever N <= t[j]-cost[l-1].
// prev[l] is the largest noise allowing at most l residual packets after one fewer pass.
extern "C" void rank_limits(int frames, int k, int passes, const double *t, const double *cost, double *out) {
    double a[321], b[321];
    for (int f=0; f<frames; ++f, t+=k, cost+=k, out+=k) {
        double *prev=a, *next=b;
        for (int i=0; i<k; ++i) prev[i]=t[i]-cost[k-1];
        for (int p=1; p<passes; ++p) {
            bool changed=false;
            int l=1;
            for (int j=0; j<k; ++j) {
                if (l<j+1) l=j+1;
                while (l<k && prev[l]<t[j]-cost[l-1]) ++l;
                // The optimum is at the crossing or its predecessor.
                double best=t[j]-cost[l-1];
                if (l>j+1 && prev[l-1]>best) best=prev[l-1];
                next[j]=best;
                changed |= best!=prev[j];
            }
            double *tmp=next;
            next=prev;
            prev=tmp;
            if (!changed) break;
        }
        for (int i=0; i<k; ++i) out[i]=prev[i];
    }
}
