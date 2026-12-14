// Exact k-best pair products. Only the right child uses ordinary successive list pruning.
#include "../046_unknown_load/fast_scl.cpp"
#include <array>
#include <queue>

namespace {
struct Item {
    double score;
    int value;
    bool operator<(const Item& b) const {
        return score == b.score ? value < b.value : score > b.score;
    }
};

struct State {
    double score;
    int root;
    std::array<int, 6> choice;
    bool operator<(const State& b) const {
        if (score != b.score) return score < b.score;
        if (root != b.root) return root > b.root;
        return choice > b.choice;
    }
};
}

extern "C" void top_left(const double* field, const int* key, const bit* signs, int count, bit* output, double* score) {
    Item leaf[4][128][4], halves[2][64][16];
    for (int j=0; j<4; ++j)
        for (int s=0; s<128; ++s) {
            Item *a = leaf[j][s];
            for (int b=0; b<4; ++b) a[b] = {field[(128*j+s)*4+b], 4*s+b};
            std::sort(a, a+4);
        }
    std::priority_queue<State> queue;
    for (int r=0; r<64; ++r) {
        for (int h=0; h<2; ++h) {
            Item *v = halves[h][r];
            for (int a=0; a<16; ++a) {
                int k = 16*r+a;
                v[a] = {leaf[2*h][key[k]][0].score + leaf[2*h+1][key[k+1024]][0].score, k};
            }
            std::sort(v, v+16);
        }
        queue.push({halves[0][r][0].score+halves[1][r][0].score, r, {}});
    }
    for (int i=0; i<count; ++i) {
        State top = queue.top();
        queue.pop();
        score[i] = top.score;
        Item* order[6] = {halves[0][top.root], halves[1][top.root]};
        for (int j=0; j<4; ++j) {
            int h = j/2;
            int k = order[h][top.choice[h]].value;
            order[j+2] = leaf[j][key[k+1024*(j%2)]];
            const bit* col = signs+32*order[j+2][top.choice[j+2]].value;
            for (int b=0; b<32; ++b) output[128*i+4*b+h+2*(j%2)] = col[b];
        }
        // A node's only parent decrements the rightmost nonzero rank.
        for (int j=5; j>=0; --j) {
            int c = top.choice[j];
            if (c+1 < (j < 2 ? 16 : 4)) {
                State child = top;
                ++child.choice[j];
                child.score += order[j][c+1].score - order[j][c].score;
                queue.push(child);
            }
            if (c) break;
        }
    }
}

extern "C" int right_list(const double* alpha, const bit* frozen, int limit, int collapse,
                          double* metric, int* origin, bit* u) {
    constexpr int n=128;
    bit mode[2*n] = {};
    for (int i=0; i<n; ++i) mode[n+i] = frozen[i] ? 1 : 2;
    if (collapse)
        for (int i=n-1; i>0; --i)
            if (mode[2*i] == 1) mode[i] = mode[2*i+1];
    Decoder decoder{limit, mode, metric, std::vector<double>(2*limit), std::vector<int>(2*limit)};
    std::unique_ptr<double[]> scratch(new double[n*limit]);
    std::unique_ptr<bit[]> bits(new bit[5*n*limit]);
    std::unique_ptr<int[]> links(new int[18*limit]);
    return decoder.visit(1, n, limit, alpha, bits.get(), u, origin, scratch.get(), bits.get()+n*limit, links.get());
}
