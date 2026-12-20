// Sum-product on 42 GF(64) variables, each in two degree-three checks. XOR convolution via Walsh transforms.
#include <algorithm>
#include <cmath>
#include <cstdint>

using byte = uint8_t;
static void walsh(double *p) {
    for (int d=1;d<64;d*=2)
        for (int i=0;i<64;i+=2*d)
            for (int j=i;j<i+d;++j) {
                double a=p[j], b=p[j+d];
                p[j]=a+b; p[j+d]=a-b;
            }
}

extern "C" void bp(int batch, int steps, const byte map[][64], const int edges[][2],
                   const double input[][252], double out[][252], byte hard[][42], byte *ok, double feedback[][84][64]) {
    for (int r=0;r<batch;++r) {
        double channel[42][64], msg[84][64], check[84][64];
        for (int v=0;v<42;++v) {
            auto p=channel[v];
            p[0]=1.;
            for (int j=0;j<6;++j) {
                double a=std::exp(-std::clamp(input[r][6*v+5-j],-36.,36.));
                for (int z=0;z<(1<<j);++z) p[z+(1<<j)]=p[z]*a;
            }
            double total=0.;
            for (int z=0;z<64;++z) total+=p[z];
            for (int z=0;z<64;++z) {
                p[z]/=total;
                for (int j=0;j<2;++j) {
                    int e=edges[v][j], other=edges[v][1-j];
                    msg[e][map[e][z]]=p[z]*feedback[r][other][map[other][z]];
                }
            }
        }
        for (int i=0;i<steps;++i) {
            for (auto &m:msg) walsh(m);
            for (int e=0;e<84;++e) {
                int a=3*(e/3)+(e+1)%3, b=3*(e/3)+(e+2)%3;
                for (int z=0;z<64;++z) check[e][z]=msg[a][z]*msg[b][z];
                walsh(check[e]);
            }
            byte syndrome[28]={};
            for (int v=0;v<42;++v) {
                int a=edges[v][0], b=edges[v][1];
                double ta=0.,tb=0.,tp=0.,best=-1.,post[64];
                for (int z=0;z<64;++z) {
                    int j=map[a][z], k=map[b][z];
                    // Each inverse Walsh result is 64 times a probability. Floor at round-off.
                    double ca=std::max(1e-13,check[a][j]), cb=std::max(1e-13,check[b][k]);
                    feedback[r][a][j]=ca/64.;
                    feedback[r][b][k]=cb/64.;
                    ta += (msg[a][j]=channel[v][z]*cb);
                    tb += (msg[b][k]=channel[v][z]*ca);
                    tp += (post[z]=msg[a][j]*ca);
                    if (post[z]>best) {best=post[z];hard[r][v]=z;}
                }
                for (int e:edges[v]) syndrome[e/3]^=map[e][hard[r][v]];
                for (int z=0;z<64;++z) {msg[a][z]/=ta;msg[b][z]/=tb;}
                if (i+1==steps) {
                    for (int j=0;j<6;++j) {
                        double one=0.;
                        for (int z=0;z<64;++z) if ((z>>j)&1) one+=post[z];
                        out[r][6*v+5-j]=1.-2.*one/tp;
                    }
                }
            }
            ok[r]=std::all_of(syndrome,syndrome+28,[](byte x){return !x;});
            if (ok[r]) {
                for (int j=0;j<252;++j) out[r][j]=1.-2.*((hard[r][j/6]>>(5-j%6))&1);
                break;
            }
        }
    }
}
