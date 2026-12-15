// Ordered statistics on the complete CRC-polar generator. Packed least significant bit first.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>

using U = std::uint64_t;
struct Word {
    U v[4];
    bool bit(int i) const { return (v[i/64] >> (i%64)) & 1; }
    Word operator^(const Word &b) const {
        return {v[0]^b.v[0], v[1]^b.v[1], v[2]^b.v[2], v[3]^b.v[3]};
    }
};

extern "C" double basis(const U* generator, int b, const double* llr, int depth, std::uint8_t* payload) {
    if (b<1 || b>100 || depth<0 || (depth>3 && (depth<100 || depth>1000000))) return -1.;
    int indices[256], pivot[100];
    std::iota(indices, indices+256, 0);
    std::sort(indices, indices+256, [&](int i, int j) {
        const double a=std::abs(llr[i]), z=std::abs(llr[j]);
        return a==z ? i<j : a>z;
    });
    Word rows[100], tags[100]={};
    for (int i=0;i<b;++i) {
        std::copy_n(generator+4*i,4,rows[i].v);
        tags[i].v[i/64] = U(1)<<(i%64);
    }
    int rank=0;
    for (int j:indices) {
        int i=rank;
        while (i<b && !rows[i].bit(j)) ++i;
        if (i==b) continue;
        std::swap(rows[i],rows[rank]);
        std::swap(tags[i],tags[rank]);
        for (int k=0;k<b;++k) if (k!=rank && rows[k].bit(j)) {
            rows[k]=rows[k]^rows[rank];
            tags[k]=tags[k]^tags[rank];
        }
        pivot[rank++]=j;
        if (rank==b) break;
    }
    if (rank!=b) return -1.;
    double cost[32][256];
    Word diff={}, base={};
    for (int i=0;i<32;++i) {
        cost[i][0]=0.;
        for (int j=0;j<8;++j) {
            const double l=llr[8*i+j];
            if (l<0.) diff.v[i/8]|=U(1)<<(8*(i%8)+j);
            for (int k=0;k<(1<<j);++k) cost[i][k+(1<<j)]=cost[i][k]+std::abs(l);
        }
    }
    for (int i=0;i<b;++i) if (llr[pivot[i]]<0.) {
        diff=diff^rows[i];
        base=base^tags[i];
    }
    const auto score=[&](const Word &x) {
        double a=0.,b=0.,c=0.,d=0.;
        for (int i=0;i<8;++i) {
            a+=cost[i][(x.v[0]>>(8*i))&255];
            b+=cost[8+i][(x.v[1]>>(8*i))&255];
            c+=cost[16+i][(x.v[2]>>(8*i))&255];
            d+=cost[24+i][(x.v[3]>>(8*i))&255];
        }
        return (a+b)+(c+d);
    };
    double best=score(diff);
    Word answer=base;
    if (depth>3) {
        // Find a threshold by counting affordable subsets, without materialising the list.
        // At either extreme respect the hard work bound even with tied or zero LLRs.
        double wt[100];
        for (int i=0;i<b;++i) wt[i]=std::abs(llr[pivot[i]]);
        const auto count=[&](const auto &self,int end,double left,int &n) -> void {
            for (int i=end-1;i>=0 && left>=wt[i] && n<=depth;--i) {
                ++n;
                self(self,i,left-wt[i],n);
            }
        };
        double low=0.,high=best;
        for (int it=0;it<9;++it) {
            double t=(low+high)*.5;
            int n=1;
            count(count,b,t,n);
            if (n<=depth) low=t; else high=t;
        }
        int tested=1;
        const auto visit=[&](const auto &self,int end,double left,const Word &x,const Word &u) -> void {
            for (int i=end-1;i>=0 && left>=wt[i] && tested<depth;--i) {
                Word y=x^rows[i], v=u^tags[i];
                ++tested;
                const double value=score(y);
                if (value<best) {best=value; answer=v;}
                self(self,i,left-wt[i],y,v);
            }
        };
        visit(visit,b,low,diff,base);
    } else if (depth>=1) for (int i=0;i<b;++i) {
        Word x=diff^rows[i];
        double value=score(x);
        if (value<best) {best=value; answer=base^tags[i];}
        if (depth>=2) for (int j=0;j<i;++j) {
            Word y=x^rows[j];
            value=score(y);
            if (value<best) {best=value; answer=base^tags[i]^tags[j];}
            if (depth>=3) for (int k=0;k<j;++k) {
                value=score(y^rows[k]);
                if (value<best) {best=value; answer=base^tags[i]^tags[j]^tags[k];}
            }
        }
    }
    for (int i=0;i<b;++i) payload[i]=answer.bit(i);
    return best;
}
