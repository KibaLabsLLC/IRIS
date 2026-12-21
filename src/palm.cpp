// palm.cpp — a small PaLM-style decoder for I.R.I.S.
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// One block, exactly in the PaLM shape (Chowdhery et al. 2022):
//   z = LN(x);   y = x + Attention(z) + MLP(z)        parallel branches
//   MLP = (Swish(z W1) * (z W3)) W2                    SwiGLU
//   RoPE on Q and K, causal mask, no biases, tied input/output embeddings,
//   logits scaled by 1/sqrt(d_model).
//
// The code is plain C++23 with OpenMP. The forward pass, the backward pass and
// AdamW are written out by hand. Training is time-budgeted; the weights live
// in model/palm.bin and are loaded on the next boot.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3")
#endif

#include "palm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace iris {
namespace palm {
namespace {

constexpr int MAXT = 256;   // hard clamp on the sequence length
constexpr int MAXD = 512;
constexpr int MAXHD = 128;
constexpr int MAXF = 1024;

constexpr float LN_EPS = 1e-5f;
constexpr float ADAM_B1 = 0.9f;
constexpr float ADAM_B2 = 0.999f;
constexpr float ADAM_EPS = 1e-8f;
constexpr float WEIGHT_DECAY = 0.01f;

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

std::string lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return s;
}

inline bool isWordByte(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '\'' || c >= 0x80;
}

// Function words that may repeat naturally; the unlikelihood term leaves them
// alone and penalises only content words.
bool glueToken(const std::string& w) {
    static const std::unordered_set<std::string> stop = {
        "the", "a", "an", "of", "to", "in", "on", "at", "for", "and", "or", "but",
        "is", "are", "was", "were", "be", "been", "being", "am", "that", "this",
        "these", "those", "it", "its", "he", "she", "they", "them", "we", "us",
        "you", "i", "his", "her", "their", "our", "my", "your", "me", "as",
        "with", "by", "from", "not", "no", "so", "if", "then", "than", "there",
        "here", "which", "who", "whom", "whose", "what", "when", "where", "why",
        "how", "can", "could", "will", "would", "may", "might", "must", "shall",
        "should", "do", "does", "did", "done", "have", "has", "had", "into", "about",
        "over", "after", "before", ".", ",", "!", "?", ";", ":", "'", "\""
    };
    return stop.count(w) != 0;
}

// Tokenize one string into lower-case words and single punctuation marks.
void splitWords(const std::string& text, std::vector<std::string>& out) {
    std::string cur;
    for (unsigned char c : text) {
        if (isWordByte(c)) {
            cur += char(c);
        } else {
            if (!cur.empty()) {
                out.push_back(lower(cur));
                cur.clear();
            }
            if (c >= '!' && c <= '~') out.push_back(std::string(1, char(c)));
        }
    }
    if (!cur.empty()) out.push_back(lower(cur));
}

// y = x W, x: [in], W: [in, out], y: [out]
inline void matvec(const float* x, const float* W, float* y, int in, int out) {
    for (int j = 0; j < out; ++j) y[j] = 0.0f;
    for (int i = 0; i < in; ++i) {
        const float xi = x[i];
        if (xi == 0.0f) continue;
        const float* row = W + (std::size_t)i * out;
        for (int j = 0; j < out; ++j) y[j] += xi * row[j];
    }
}

// dW += x^T dy, x: [in], dy: [out]
inline void outerAdd(const float* x, const float* dy, float* dW, int in, int out) {
    for (int i = 0; i < in; ++i) {
        const float xi = x[i];
        if (xi == 0.0f) continue;
        float* row = dW + (std::size_t)i * out;
        for (int j = 0; j < out; ++j) row[j] += xi * dy[j];
    }
}

// dx += W dy, W: [in, out], dy: [out], dx: [in]
inline void matvecTAdd(const float* dy, const float* W, float* dx, int in, int out) {
    for (int i = 0; i < in; ++i) {
        const float* row = W + (std::size_t)i * out;
        float s = 0.0f;
        for (int j = 0; j < out; ++j) s += dy[j] * row[j];
        dx[i] += s;
    }
}

inline float dot(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

// LayerNorm without a bias: z = gamma * (x - mean) / sqrt(var + eps).
void lnForward(const float* x, const float* gamma, int D, float* mu, float* invstd,
               float* xhat, float* z) {
    float m = 0.0f;
    for (int i = 0; i < D; ++i) m += x[i];
    m /= (float)D;
    float v = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float d = x[i] - m;
        v += d * d;
    }
    v /= (float)D;
    const float inv = 1.0f / std::sqrt(v + LN_EPS);
    for (int i = 0; i < D; ++i) {
        const float h = (x[i] - m) * inv;
        xhat[i] = h;
        z[i] = h * gamma[i];
    }
    *mu = m;
    *invstd = inv;
}

// dx from d(out), and dgamma += dout * xhat.
void lnBackward(const float* dout, const float* xhat, float invstd, const float* gamma,
                float* dx, float* dgamma, int D) {
    float m1 = 0.0f, m2 = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float g = dout[i] * gamma[i];
        m1 += g;
        m2 += g * xhat[i];
        if (dgamma) dgamma[i] += dout[i] * xhat[i];
    }
    m1 /= (float)D;
    m2 /= (float)D;
    for (int i = 0; i < D; ++i) {
        dx[i] = invstd * (dout[i] * gamma[i] - m1 - xhat[i] * m2);
    }
}

// One RoPE table shared by every model instance (positions x half-head).
struct RopeTable {
    float cosT[MAXT][MAXHD / 2];
    float sinT[MAXT][MAXHD / 2];
    RopeTable() {
        for (int t = 0; t < MAXT; ++t) {
            for (int i = 0; i < MAXHD / 2; ++i) {
                const double theta = (double)t * std::pow(10000.0, -2.0 * (double)i / (double)MAXHD);
                cosT[t][i] = (float)std::cos(theta);
                sinT[t][i] = (float)std::sin(theta);
            }
        }
    }
};
const RopeTable& ropeTable() {
    static const RopeTable table;
    return table;
}

// Apply RoPE in place to one position of q or k: layout [heads][head_dim].
void ropeForward(float* vec, int pos, int heads, int hd) {
    const RopeTable& rt = ropeTable();
    const int half = hd / 2;
    for (int h = 0; h < heads; ++h) {
        float* v = vec + h * hd;
        for (int i = 0; i < half; ++i) {
            const float c = rt.cosT[pos][i];
            const float s = rt.sinT[pos][i];
            const float a = v[2 * i];
            const float b = v[2 * i + 1];
            v[2 * i] = a * c - b * s;
            v[2 * i + 1] = a * s + b * c;
        }
    }
}

// Backward of RoPE: gradient in the rotated space -> gradient in the raw space.
void ropeBackward(float* vec, int pos, int heads, int hd) {
    const RopeTable& rt = ropeTable();
    const int half = hd / 2;
    for (int h = 0; h < heads; ++h) {
        float* v = vec + h * hd;
        for (int i = 0; i < half; ++i) {
            const float c = rt.cosT[pos][i];
            const float s = rt.sinT[pos][i];
            const float a = v[2 * i];
            const float b = v[2 * i + 1];
            v[2 * i] = a * c + b * s;
            v[2 * i + 1] = -a * s + b * c;
        }
    }
}

}  // namespace

// ─────────────────────────────────────────────────────────────────────────
// Implementation
// ─────────────────────────────────────────────────────────────────────────
struct Model::Impl {
    struct LayerOff {
        std::size_t ln = 0, wq = 0, wk = 0, wv = 0, wo = 0, w1 = 0, w3 = 0, w2 = 0;
    };
    struct LayerCache {
        std::vector<float> x;       // T*D residual input
        std::vector<float> xhat;    // T*D
        std::vector<float> z;       // T*D
        std::vector<float> mu, inv; // T
        std::vector<float> q, k, v; // T*D (q,k after RoPE)
        std::vector<float> attn;    // T*H*T
        std::vector<float> ao;      // T*D heads concatenated
        std::vector<float> g1, g3, sw;  // T*F
        std::vector<float> h;       // T*D
    };

    Config cfg;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> index;
    std::vector<LayerOff> lo;
    std::size_t off_E = 0, off_lnf = 0, nparams = 0;

    // Parameters, gradients and AdamW moments, all one flat buffer each.
    std::vector<float> P, G, M, Vm;

    bool ready = false, trained = false, loaded = false;
    long long steps = 0, tokens = 0, t_adam = 0;
    double loss = 0.0, ptime = 0.0;
    double ul_alpha = 0.0;  // unlikelihood weight; 0 = plain cross-entropy
    double first_loss = 0.0;
    bool have_first_loss = false;

    mutable std::mutex mu;

    // Forward cache.
    std::vector<LayerCache> cache;
    std::vector<float> xf, xhatf, muf, invf;
    std::vector<float> probs;     // (T-1)*V softmax rows
    std::vector<float> dh, dxf, dBuf;
    std::vector<std::vector<int>> enc;  // encoded corpus sentences

    std::mt19937_64 rng{1337};

    void makeLayout(int V) {
        const int D = cfg.d_model, F = cfg.d_ff, L = cfg.layers;
        lo.assign((std::size_t)L, LayerOff{});
        std::size_t off = 0;
        off_E = off;
        off += (std::size_t)V * D;
        for (int l = 0; l < L; ++l) {
            LayerOff& o = lo[(std::size_t)l];
            o.ln = off; off += (std::size_t)D;
            o.wq = off; off += (std::size_t)D * D;
            o.wk = off; off += (std::size_t)D * D;
            o.wv = off; off += (std::size_t)D * D;
            o.wo = off; off += (std::size_t)D * D;
            o.w1 = off; off += (std::size_t)D * F;
            o.w3 = off; off += (std::size_t)D * F;
            o.w2 = off; off += (std::size_t)F * D;
        }
        off_lnf = off;
        off += (std::size_t)D;
        nparams = off;
    }

    void initParams() {
        P.assign(nparams, 0.0f);
        G.assign(nparams, 0.0f);
        M.assign(nparams, 0.0f);
        Vm.assign(nparams, 0.0f);
        std::mt19937_64 r(1337);
        std::normal_distribution<float> nd(0.0f, 0.02f);
        for (std::size_t i = 0; i < nparams; ++i) P[i] = nd(r);
        // LayerNorm scales start at one.
        for (const LayerOff& o : lo) {
            for (int i = 0; i < cfg.d_model; ++i) P[o.ln + (std::size_t)i] = 1.0f;
        }
        for (int i = 0; i < cfg.d_model; ++i) P[off_lnf + (std::size_t)i] = 1.0f;
        // Output projections are scaled down, as is usual for deep residual nets.
        const float s = 0.02f / std::sqrt(2.0f * (float)cfg.layers);
        for (const LayerOff& o : lo) {
            for (int i = 0; i < cfg.d_model * cfg.d_model; ++i) P[o.wo + (std::size_t)i] *= 0.05f;
            for (int i = 0; i < cfg.d_ff * cfg.d_model; ++i) P[o.w2 + (std::size_t)i] *= 0.05f;
        }
        (void)s;
        steps = 0;
        tokens = 0;
        t_adam = 0;
        loss = 0.0;
        ptime = 0.0;
        have_first_loss = false;
        first_loss = 0.0;
    }

    void buildVocabFrom(const std::vector<std::vector<std::string>>& sentences) {
        std::unordered_map<std::string, long long> count;
        for (const auto& s : sentences) {
            for (const auto& w : s) {
                const std::string lw = lower(w);
                if (!lw.empty()) count[lw]++;
            }
        }
        std::vector<std::pair<std::string, long long>> items(count.begin(), count.end());
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        vocab.clear();
        vocab.push_back("<pad>");
        vocab.push_back("<unk>");
        vocab.push_back("<eos>");
        vocab.push_back("<user>");
        vocab.push_back("<iris>");
        const int keep = std::max(0, cfg.max_vocab - (int)vocab.size());
        for (int i = 0; i < (int)items.size() && i < keep; ++i) vocab.push_back(items[(std::size_t)i].first);
        index.clear();
        for (int i = 0; i < (int)vocab.size(); ++i) index[vocab[(std::size_t)i]] = i;
    }

    void buildIndex() {
        index.clear();
        for (int i = 0; i < (int)vocab.size(); ++i) index[vocab[(std::size_t)i]] = i;
    }

    int lookup(const std::string& word) const {
        auto it = index.find(lower(word));
        return it == index.end() ? 1 : it->second;
    }

    std::vector<int> encodeSentence(const std::vector<std::string>& s) const {
        std::vector<int> ids;
        ids.reserve(s.size() + 1);
        for (const auto& w : s) {
            const int id = lookup(w);
            ids.push_back(id);
        }
        ids.push_back(2);  // <eos>
        return ids;
    }

    // ── forward ──────────────────────────────────────────────────────────
    // Fills `cache`, `xf`. ids must be 1..ctx long.
    void forwardAll(const std::vector<int>& ids) {
        const int T = (int)ids.size();
        const int D = cfg.d_model, F = cfg.d_ff, H = cfg.heads, L = cfg.layers;
        const int HD = D / H;
        const int V = (int)vocab.size();
        const float* E = P.data() + off_E;
        cache.resize((std::size_t)L);

        {
            LayerCache& c0 = cache[0];
            c0.x.resize((std::size_t)T * D);
            for (int t = 0; t < T; ++t) {
                const int id = std::max(0, std::min(V - 1, ids[(std::size_t)t]));
                std::memcpy(&c0.x[(std::size_t)t * D], E + (std::size_t)id * D,
                            (std::size_t)D * sizeof(float));
            }
        }

        const float attn_scale = 1.0f / std::sqrt((float)HD);

        for (int l = 0; l < L; ++l) {
            LayerCache& c = cache[(std::size_t)l];
            const LayerOff& o = lo[(std::size_t)l];
            const float* gln = P.data() + o.ln;
            const float* Wq = P.data() + o.wq;
            const float* Wk = P.data() + o.wk;
            const float* Wv = P.data() + o.wv;
            const float* Wo = P.data() + o.wo;
            const float* W1 = P.data() + o.w1;
            const float* W3 = P.data() + o.w3;
            const float* W2 = P.data() + o.w2;

            c.xhat.resize((std::size_t)T * D);
            c.z.resize((std::size_t)T * D);
            c.mu.resize((std::size_t)T);
            c.inv.resize((std::size_t)T);
            c.q.resize((std::size_t)T * D);
            c.k.resize((std::size_t)T * D);
            c.v.resize((std::size_t)T * D);
            c.attn.assign((std::size_t)T * H * T, 0.0f);
            c.ao.resize((std::size_t)T * D);
            c.g1.resize((std::size_t)T * F);
            c.g3.resize((std::size_t)T * F);
            c.sw.resize((std::size_t)T * F);
            c.h.resize((std::size_t)T * D);

            // LN, QKV, RoPE: one row per position.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (T >= 8)
#endif
            for (int t = 0; t < T; ++t) {
                const float* x = &c.x[(std::size_t)t * D];
                lnForward(x, gln, D, &c.mu[(std::size_t)t], &c.inv[(std::size_t)t],
                          &c.xhat[(std::size_t)t * D], &c.z[(std::size_t)t * D]);
                const float* z = &c.z[(std::size_t)t * D];
                matvec(z, Wq, &c.q[(std::size_t)t * D], D, D);
                matvec(z, Wk, &c.k[(std::size_t)t * D], D, D);
                matvec(z, Wv, &c.v[(std::size_t)t * D], D, D);
                ropeForward(&c.q[(std::size_t)t * D], t, H, HD);
                ropeForward(&c.k[(std::size_t)t * D], t, H, HD);
            }

            // Causal attention, Wo projection, SwiGLU MLP, residual sum.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (T >= 4)
#endif
            for (int t = 0; t < T; ++t) {
                const float* qt = &c.q[(std::size_t)t * D];
                float* ao = &c.ao[(std::size_t)t * D];
                for (int h = 0; h < H; ++h) {
                    const float* qh = qt + h * HD;
                    float sc[MAXT];
                    float mx = -1e30f;
                    for (int j = 0; j <= t; ++j) {
                        const float* kh = &c.k[(std::size_t)j * D + h * HD];
                        sc[j] = dot(qh, kh, HD) * attn_scale;
                        if (sc[j] > mx) mx = sc[j];
                    }
                    float sum = 0.0f;
                    for (int j = 0; j <= t; ++j) {
                        sc[j] = std::exp(sc[j] - mx);
                        sum += sc[j];
                    }
                    const float invsum = 1.0f / sum;
                    float* a = &c.attn[((std::size_t)t * H + h) * T];
                    for (int j = 0; j <= t; ++j) a[j] = sc[j] * invsum;
                    float* oh = ao + h * HD;
                    for (int d = 0; d < HD; ++d) oh[d] = 0.0f;
                    for (int j = 0; j <= t; ++j) {
                        const float aj = a[j];
                        const float* vh = &c.v[(std::size_t)j * D + h * HD];
                        for (int d = 0; d < HD; ++d) oh[d] += aj * vh[d];
                    }
                }
                float atmp[MAXD];
                matvec(ao, Wo, atmp, D, D);

                const float* z = &c.z[(std::size_t)t * D];
                float* g1 = &c.g1[(std::size_t)t * F];
                float* g3 = &c.g3[(std::size_t)t * F];
                float* sw = &c.sw[(std::size_t)t * F];
                matvec(z, W1, g1, D, F);
                matvec(z, W3, g3, D, F);
                for (int f = 0; f < F; ++f) {
                    const float s = sigmoidf(g1[f]);
                    sw[f] = g1[f] * s * g3[f];
                }
                float mlp[MAXD];
                matvec(sw, W2, mlp, F, D);

                float* hout = &c.h[(std::size_t)t * D];
                const float* xin = &c.x[(std::size_t)t * D];
                for (int d = 0; d < D; ++d) hout[d] = xin[d] + atmp[d] + mlp[d];
            }

            if (l + 1 < L) {
                cache[(std::size_t)l + 1].x = c.h;
            }
        }

        // Final layer norm.
        xf.resize((std::size_t)T * D);
        xhatf.resize((std::size_t)T * D);
        muf.resize((std::size_t)T);
        invf.resize((std::size_t)T);
        const float* glnf = P.data() + off_lnf;
        const LayerCache& last = cache[(std::size_t)(L - 1)];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (T >= 8)
#endif
        for (int t = 0; t < T; ++t) {
            lnForward(&last.h[(std::size_t)t * D], glnf, D, &muf[(std::size_t)t],
                      &invf[(std::size_t)t], &xhatf[(std::size_t)t * D],
                      &xf[(std::size_t)t * D]);
        }
    }

    // ── loss and gradients ───────────────────────────────────────────────
    double computeGrads(const std::vector<int>& ids, double* mean_ll_out) {
        const int T = (int)ids.size();
        const int D = cfg.d_model, F = cfg.d_ff, H = cfg.heads, L = cfg.layers;
        const int HD = D / H;
        const int V = (int)vocab.size();
        const float* E = P.data() + off_E;
        float* dE = G.data() + off_E;
        const float scale = 1.0f / std::sqrt((float)D);
        const int Pn = T - 1;
        if (Pn <= 0) return 0.0;

        probs.assign((std::size_t)Pn * V, 0.0f);
        std::vector<float> row_loss((std::size_t)Pn, 0.0f);
        std::vector<unsigned char> valid((std::size_t)Pn, 0);
        float* xfdata = xf.data();

        double sum_loss = 0.0;
        int nloss = 0;
        for (int p = 0; p < Pn; ++p) {
            if (ids[(std::size_t)p + 1] == 0 || ids[(std::size_t)p + 1] == 1) continue;
            valid[(std::size_t)p] = 1;
            nloss++;
        }
        if (nloss == 0) return 0.0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : sum_loss) if (Pn * V >= 65536)
#endif
        for (int p = 0; p < Pn; ++p) {
            if (!valid[(std::size_t)p]) continue;
            const int target = ids[(std::size_t)p + 1];
            const float* xr = xfdata + (std::size_t)p * D;
            float* pr = &probs[(std::size_t)p * V];
            float mx = -1e30f;
            for (int v = 0; v < V; ++v) {
                const float l = dot(xr, E + (std::size_t)v * D, D) * scale;
                pr[v] = l;
                if (l > mx) mx = l;
            }
            float sum = 0.0f;
            for (int v = 0; v < V; ++v) {
                pr[v] = std::exp(pr[v] - mx);
                sum += pr[v];
            }
            const float inv = 1.0f / sum;
            for (int v = 0; v < V; ++v) pr[v] *= inv;
            const float ptarget = std::max(1e-9f, pr[target]);
            row_loss[(std::size_t)p] = -std::log(ptarget);
            sum_loss += row_loss[(std::size_t)p];
        }
        const double mean_loss = sum_loss / (double)nloss;
        if (mean_ll_out) *mean_ll_out = mean_loss;

        // Zero all grads.
        std::fill(G.begin(), G.end(), 0.0f);

        dxf.assign((std::size_t)T * D, 0.0f);
        const float gl = 1.0f / (float)nloss;
        // dE accumulates over positions: run positions in order, vectorise over D.
        for (int p = 0; p < Pn; ++p) {
            if (!valid[(std::size_t)p]) continue;
            const int target = ids[(std::size_t)p + 1];
            const float* xr = xfdata + (std::size_t)p * D;
            const float* pr = &probs[(std::size_t)p * V];
            float* dxrow = &dxf[(std::size_t)p * D];
            // Unlikelihood (Welleck et al. 2020): prior content tokens in the
            // context are negative candidates. The gradient of
            // -alpha * log(1 - p_c) w.r.t. logits is alpha * k_c * (e_c - p),
            // with k_c = p_c / (1 - p_c). At most 8 candidates, newest first.
            int cand[8];
            float kk[8];
            int nc = 0;
            float sumK = 0.0f;
            if (ul_alpha > 0.0) {
                for (int q = p; q >= 0 && nc < 8; --q) {
                    const int c = ids[(std::size_t)q];
                    if (c <= 4 || c == target) continue;
                    bool dup = false;
                    for (int z = 0; z < nc; ++z) if (cand[z] == c) { dup = true; break; }
                    if (dup) continue;
                    if (glueToken(vocab[(std::size_t)c])) continue;
                    const float pc = pr[c];
                    if (pc >= 0.999f) continue;
                    cand[nc] = c;
                    kk[nc] = pc / (1.0f - pc);
                    sumK += kk[nc];
                    ++nc;
                }
            }
            for (int v = 0; v < V; ++v) {
                float dv = pr[v];
                if (v == target) dv -= 1.0f;
                if (nc > 0) {
                    float bonus = 0.0f;
                    for (int z = 0; z < nc; ++z) {
                        if (cand[z] == v) { bonus = kk[z]; break; }
                    }
                    dv += (float)ul_alpha * (bonus - pr[v] * sumK);
                }
                dv *= gl * scale;
                if (dv == 0.0f) continue;
                const float* erow = E + (std::size_t)v * D;
                float* derow = dE + (std::size_t)v * D;
                for (int d = 0; d < D; ++d) {
                    dxrow[d] += dv * erow[d];
                    derow[d] += dv * xr[d];
                }
            }
        }

        // Final layer norm backward -> dh (gradient of the last layer output).
        dh.assign((std::size_t)T * D, 0.0f);
        {
            const float* glnf = P.data() + off_lnf;
            float* dgnf = G.data() + off_lnf;
            for (int t = 0; t < T; ++t) {
                lnBackward(&dxf[(std::size_t)t * D], &xhatf[(std::size_t)t * D],
                           invf[(std::size_t)t], glnf, &dh[(std::size_t)t * D], dgnf, D);
            }
        }

        const float attn_scale = 1.0f / std::sqrt((float)HD);
        std::vector<float> dOut((std::size_t)T * D), dQ((std::size_t)T * D),
            dK((std::size_t)T * D), dV((std::size_t)T * D), dG1((std::size_t)T * F),
            dG3((std::size_t)T * F), dZ((std::size_t)T * D), dtmp((std::size_t)D);

        for (int l = L - 1; l >= 0; --l) {
            LayerCache& c = cache[(std::size_t)l];
            const LayerOff& o = lo[(std::size_t)l];
            const float* gln = P.data() + o.ln;
            float* dgln = G.data() + o.ln;
            const float* Wq = P.data() + o.wq;
            const float* Wk = P.data() + o.wk;
            const float* Wv = P.data() + o.wv;
            const float* Wo = P.data() + o.wo;
            const float* W1 = P.data() + o.w1;
            const float* W3 = P.data() + o.w3;
            const float* W2 = P.data() + o.w2;
            float* dWq = G.data() + o.wq;
            float* dWk = G.data() + o.wk;
            float* dWv = G.data() + o.wv;
            float* dWo = G.data() + o.wo;
            float* dW1 = G.data() + o.w1;
            float* dW3 = G.data() + o.w3;
            float* dW2 = G.data() + o.w2;

            std::fill(dOut.begin(), dOut.end(), 0.0f);
            std::fill(dQ.begin(), dQ.end(), 0.0f);
            std::fill(dK.begin(), dK.end(), 0.0f);
            std::fill(dV.begin(), dV.end(), 0.0f);
            std::fill(dG1.begin(), dG1.end(), 0.0f);
            std::fill(dG3.begin(), dG3.end(), 0.0f);
            std::fill(dZ.begin(), dZ.end(), 0.0f);

#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                std::vector<float> ldk((std::size_t)T * D, 0.0f);
                std::vector<float> ldv((std::size_t)T * D, 0.0f);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int t = 0; t < T; ++t) {
                    const float* dht = &dh[(std::size_t)t * D];
                    const float* z = &c.z[(std::size_t)t * D];
                    const float* g1 = &c.g1[(std::size_t)t * F];
                    const float* g3 = &c.g3[(std::size_t)t * F];
                    const float* sw = &c.sw[(std::size_t)t * F];

                    // MLP: dW2 is accumulated later; dsw, dg1, dg3 here.
                    float dsw[MAXF];
                    for (int f = 0; f < F; ++f) {
                        float s = 0.0f;
                        const float* w2row = W2 + (std::size_t)f * D;
                        for (int d = 0; d < D; ++d) s += dht[d] * w2row[d];
                        dsw[f] = s;
                    }
                    float* dg1 = &dG1[(std::size_t)t * F];
                    float* dg3 = &dG3[(std::size_t)t * F];
                    for (int f = 0; f < F; ++f) {
                        const float a = g1[f];
                        const float sg = sigmoidf(a);
                        const float swish = a * sg;
                        const float dswish = sg * (1.0f + a * (1.0f - sg));
                        dg1[f] = dsw[f] * g3[f] * dswish;
                        dg3[f] = dsw[f] * swish;
                    }
                    float* dzt = &dZ[(std::size_t)t * D];
                    for (int i = 0; i < D; ++i) {
                        float s = 0.0f;
                        const float* r1 = W1 + (std::size_t)i * F;
                        const float* r3 = W3 + (std::size_t)i * F;
                        for (int f = 0; f < F; ++f) s += dg1[f] * r1[f] + dg3[f] * r3[f];
                        dzt[i] = s;
                    }

                    // Attention output gradient: dout = Wo^T dht.
                    float dout_local[MAXD];
                    for (int i = 0; i < D; ++i) {
                        float s = 0.0f;
                        const float* wrow = Wo + (std::size_t)i * D;
                        for (int d = 0; d < D; ++d) s += dht[d] * wrow[d];
                        dout_local[i] = s;
                        dOut[(std::size_t)t * D + i] = s;
                    }
                    // Per head: softmax backward, dq and (local) dk, dv.
                    for (int h = 0; h < H; ++h) {
                        const float* douth = dout_local + h * HD;
                        const float* a = &c.attn[((std::size_t)t * H + h) * T];
                        const float* qh = &c.q[(std::size_t)t * D + h * HD];
                        float da[MAXT];
                        float s = 0.0f;
                        for (int j = 0; j <= t; ++j) {
                            da[j] = dot(douth, &c.v[(std::size_t)j * D + h * HD], HD);
                            s += a[j] * da[j];
                        }
                        float dqh[MAXHD];
                        for (int d = 0; d < HD; ++d) dqh[d] = 0.0f;
                        for (int j = 0; j <= t; ++j) {
                            const float aj = a[j];
                            const float ds = aj * (da[j] - s);
                            const float* kj = &c.k[(std::size_t)j * D + h * HD];
                            for (int d = 0; d < HD; ++d) {
                                dqh[d] += ds * kj[d] * attn_scale;
                                ldk[(std::size_t)j * D + h * HD + d] += ds * qh[d] * attn_scale;
                                ldv[(std::size_t)j * D + h * HD + d] += aj * douth[d];
                            }
                        }
                        ropeBackward(dqh, t, 1, HD);
                        for (int d = 0; d < HD; ++d) dQ[(std::size_t)t * D + h * HD + d] = dqh[d];
                    }
                }
#ifdef _OPENMP
#pragma omp critical
#endif
                {
                    for (std::size_t i = 0; i < dK.size(); ++i) {
                        dK[i] += ldk[i];
                        dV[i] += ldv[i];
                    }
                }
            }

            // RoPE backward for keys (the gradient arrived in the rotated space).
            for (int t = 0; t < T; ++t) ropeBackward(&dK[(std::size_t)t * D], t, H, HD);

            // dZ += Wq^T dQ + Wk^T dK + Wv^T dV, and the weight gradients.
            for (int t = 0; t < T; ++t) {
                float* dzt = &dZ[(std::size_t)t * D];
                matvecTAdd(&dQ[(std::size_t)t * D], Wq, dzt, D, D);
                matvecTAdd(&dK[(std::size_t)t * D], Wk, dzt, D, D);
                matvecTAdd(&dV[(std::size_t)t * D], Wv, dzt, D, D);
            }
            for (int t = 0; t < T; ++t) {
                const float* z = &c.z[(std::size_t)t * D];
                const float* dht = &dh[(std::size_t)t * D];
                if (l == L - 1) {
                    // nothing special; kept for clarity
                }
                outerAdd(&c.ao[(std::size_t)t * D], dht, dWo, D, D);
                outerAdd(z, &dQ[(std::size_t)t * D], dWq, D, D);
                outerAdd(z, &dK[(std::size_t)t * D], dWk, D, D);
                outerAdd(z, &dV[(std::size_t)t * D], dWv, D, D);
                outerAdd(z, &dG1[(std::size_t)t * F], dW1, D, F);
                outerAdd(z, &dG3[(std::size_t)t * F], dW3, D, F);
                outerAdd(&c.sw[(std::size_t)t * F], dht, dW2, F, D);
            }

            // LayerNorm backward: dz -> dx, add to the residual gradient.
            for (int t = 0; t < T; ++t) {
                lnBackward(&dZ[(std::size_t)t * D], &c.xhat[(std::size_t)t * D],
                           c.inv[(std::size_t)t], gln, dtmp.data(), dgln, D);
                float* dht = &dh[(std::size_t)t * D];
                for (int d = 0; d < D; ++d) dht[d] += dtmp[d];
            }
        }

        // Embedding gradient from the residual input of the first layer.
        const LayerCache& c0 = cache[0];
        for (int t = 0; t < T; ++t) {
            const int id = std::max(0, std::min(V - 1, ids[(std::size_t)t]));
            float* erow = dE + (std::size_t)id * D;
            const float* dhrow = &dh[(std::size_t)t * D];
            for (int d = 0; d < D; ++d) erow[d] += dhrow[d];
        }
        return mean_loss;
    }

    void adamUpdate(double lr) {
        double norm2 = 0.0;
        for (float g : G) norm2 += (double)g * g;
        const double norm = std::sqrt(norm2);
        const float clip = norm > 1.0 ? (float)(1.0 / norm) : 1.0f;
        t_adam++;
        const float bc1 = 1.0f - std::pow(ADAM_B1, (float)t_adam);
        const float bc2 = 1.0f - std::pow(ADAM_B2, (float)t_adam);
        const float lrf = (float)lr;
        const std::size_t n = P.size();
        for (std::size_t i = 0; i < n; ++i) {
            const float g = G[i] * clip;
            const float m = ADAM_B1 * M[i] + (1.0f - ADAM_B1) * g;
            const float v = ADAM_B2 * Vm[i] + (1.0f - ADAM_B2) * g * g;
            M[i] = m;
            Vm[i] = v;
            const float mh = m / bc1;
            const float vh = v / bc2;
            P[i] -= lrf * (mh / (std::sqrt(vh) + ADAM_EPS) + WEIGHT_DECAY * P[i]);
        }
    }

    // One full step on an id sequence (caller holds the mutex).
    double stepLocked(const std::vector<int>& idsIn, double lr) {
        const int T = (int)idsIn.size();
        if (T < 2 || !ready) return 0.0;
        const int Tc = std::min(T, std::min(cfg.ctx, MAXT));
        std::vector<int> ids(idsIn.end() - Tc, idsIn.end());
        const auto t0 = std::chrono::steady_clock::now();
        forwardAll(ids);
        const double loss_now = computeGrads(ids, nullptr);
        adamUpdate(lr);
        const auto t1 = std::chrono::steady_clock::now();
        ptime += std::chrono::duration<double>(t1 - t0).count();
        steps++;
        tokens += Tc;
        loss = loss_now;
        if (!have_first_loss) {
            first_loss = loss_now;
            have_first_loss = true;
        }
        trained = true;
        return loss_now;
    }

    bool encodeMore(const std::vector<std::vector<std::string>>& sentences) {
        enc.clear();
        enc.reserve(sentences.size());
        for (const auto& s : sentences) {
            auto ids = encodeSentence(s);
            if (ids.size() >= 3) enc.push_back(std::move(ids));
        }
        return !enc.empty();
    }
};

// ─────────────────────────────────────────────────────────────────────────
// Model
// ─────────────────────────────────────────────────────────────────────────
Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;

Model& Model::get() {
    static Model m;
    return m;
}

std::vector<std::string> Model::words(const std::string& text) {
    std::vector<std::string> out;
    splitWords(text, out);
    return out;
}

void Model::boot(const std::vector<std::vector<std::string>>& sentences, double seconds_budget,
                 const std::function<void(const std::string&)>& log) {
    auto& m = *impl_;
    const Config cfg = m.cfg;
    const int L = cfg.layers, D = cfg.d_model, H = cfg.heads, F = cfg.d_ff;
    if (H <= 0 || D % H != 0 || D > MAXD || (D / H) > MAXHD || F > MAXF || cfg.ctx > MAXT) {
        std::lock_guard<std::mutex> lock(m.mu);
        if (log) log("palm: config out of range, model disabled");
        m.ready = false;
        return;
    }

    // Vocabulary from the sentences, then try to resume from disk.
    {
        std::lock_guard<std::mutex> lock(m.mu);
        m.buildVocabFrom(sentences);
        m.makeLayout((int)m.vocab.size());
        m.initParams();
        m.ready = true;
        m.trained = false;
        m.loaded = false;
    }

    if (load("model/palm.bin")) {
        Stats st = stats();
        if (log)
            log("palm: loaded model/palm.bin — vocab " + std::to_string(st.vocab) + ", params " +
                std::to_string(st.params) + ", steps " + std::to_string(st.steps) + ", loss " +
                std::to_string(st.loss));
        return;
    }

    if (log)
        log("palm: vocab " + std::to_string(m.vocab.size()) + ", params " +
            std::to_string(m.nparams) + ", layers " + std::to_string(L) + ", d_model " +
            std::to_string(D) + ", training " + std::to_string((int)seconds_budget) + " s");

    bool has = false;
    {
        std::lock_guard<std::mutex> lock(m.mu);
        has = m.encodeMore(sentences);
    }
    if (!has) {
        std::lock_guard<std::mutex> lock(m.mu);
        if (log) log("palm: no sentences to train on");
        m.ready = false;
        return;
    }
    const double budget = seconds_budget > 0.0 ? seconds_budget : 0.0;
    const auto start = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    std::mt19937_64 rng(4242);
    while (true) {
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (elapsed >= budget) break;
        std::lock_guard<std::mutex> lock(m.mu);
        auto& s = m.enc[(std::size_t)(rng() % m.enc.size())];
        m.stepLocked(s, 0.002);
    }
    if (stats().steps > 0) save("model/palm.bin");
    Stats st = stats();
    if (log)
        log("palm: trained " + std::to_string(st.steps) + " steps, " + std::to_string(st.tokens) +
            " tokens, loss " + std::to_string(st.loss) + " in " + std::to_string(elapsed) + " s");
}

void Model::initFresh(const std::vector<std::vector<std::string>>& sentences) {
    auto& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    m.buildVocabFrom(sentences);
    m.makeLayout((int)m.vocab.size());
    m.initParams();
    m.ready = true;
    m.trained = false;
    m.loaded = false;
    m.enc.clear();
}

bool Model::ready() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->ready && !impl_->vocab.empty();
}

int Model::idOf(const std::string& word) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->lookup(word);
}

std::string Model::tokenOf(int id) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (id < 0 || id >= (int)impl_->vocab.size()) return "<unk>";
    return impl_->vocab[(std::size_t)id];
}

int Model::vocabSize() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return (int)impl_->vocab.size();
}

int Model::unkId() const { return 1; }
int Model::eosId() const { return 2; }
int Model::userTagId() const { return 3; }
int Model::irisTagId() const { return 4; }

std::vector<float> Model::logits(const std::vector<int>& ids) const {
    auto& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    const int V = (int)m.vocab.size();
    if (!m.ready || V == 0) return std::vector<float>((std::size_t)std::max(0, V), 0.0f);
    const int D = m.cfg.d_model;
    std::vector<int> use;
    if (ids.empty()) {
        use.push_back(1);
    } else {
        const int Tc = std::max(1, std::min((int)ids.size(), std::min(m.cfg.ctx, MAXT)));
        use.assign(ids.end() - Tc, ids.end());
    }
    m.forwardAll(use);
    const float* xr = &m.xf[(std::size_t)(use.size() - 1) * D];
    const float* E = m.P.data() + m.off_E;
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> out((std::size_t)V);
    for (int v = 0; v < V; ++v) out[(std::size_t)v] = dot(xr, E + (std::size_t)v * D, D) * scale;
    return out;
}

double Model::trainStep(const std::vector<int>& ids, double lr) {
    auto& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    return m.stepLocked(ids, lr);
}

void Model::setUnlikelihood(double alpha) {
    auto& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    m.ul_alpha = std::max(0.0, std::min(2.0, alpha));
}

double Model::unlikelihood() const {
    auto& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    return m.ul_alpha;
}

void Model::trainMore(const std::vector<std::vector<std::string>>& sentences, double seconds,
                      const std::function<void(const std::string&)>& log) {
    auto& m = *impl_;
    {
        std::lock_guard<std::mutex> lock(m.mu);
        if (!m.ready || sentences.empty()) return;
        if (m.enc.empty()) m.encodeMore(sentences);
        if (m.enc.empty()) return;
    }
    const auto start = std::chrono::steady_clock::now();
    std::mt19937_64 rng((std::uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());
    int local_steps = 0;
    auto last_save = start;
    bool saved_since_log = false;
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - start).count();
        if (elapsed >= seconds) break;
        const std::vector<int>* s = nullptr;
        {
            std::lock_guard<std::mutex> lock(m.mu);
            if (m.enc.empty()) break;
            s = &m.enc[(std::size_t)(rng() % m.enc.size())];
            // The learning rate decays with the total step count, so a long run
            // settles instead of bouncing around a minimum.
            const double lr = 0.003 / (1.0 + (double)m.steps / 50000.0);
            m.stepLocked(*s, std::max(0.0003, lr));
        }
        local_steps++;
        if ((local_steps % 16) == 0) std::this_thread::yield();
        // Checkpoint during a long run so progress is kept if it is cut short.
        if (std::chrono::duration<double>(now - last_save).count() >= 30.0) {
            save();
            last_save = now;
            saved_since_log = true;
            if (log) {
                Stats st = stats();
                log("palm: training — steps " + std::to_string(st.steps) + ", tokens " +
                    std::to_string(st.tokens) + ", loss " + std::to_string(st.loss) + " (ppl " +
                    std::to_string(st.ppl) + ")");
            }
        }
    }
    if (!saved_since_log) save();
    if (log) {
        Stats st = stats();
        log("palm: background training — steps " + std::to_string(st.steps) + ", tokens " +
            std::to_string(st.tokens) + ", loss " + std::to_string(st.loss) + " (ppl " +
            std::to_string(st.ppl) + ")");
    }
}

void Model::learn(const std::string& text, int steps, double lr) {
    auto& m = *impl_;
    auto ids = m.encodeSentence(words(text));
    if (ids.size() < 3) return;
    std::lock_guard<std::mutex> lock(m.mu);
    for (int i = 0; i < steps; ++i) m.stepLocked(ids, lr);
}

bool Model::save(const std::string& path) const {
    auto& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    if (m.vocab.empty() || m.P.empty()) return false;
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const char magic[8] = {'I', 'R', 'I', 'S', 'P', 'A', 'L', 'M'};
        f.write(magic, 8);
        int version = 1;
        f.write((const char*)&version, sizeof(int));
        int hdr[5] = {m.cfg.layers, m.cfg.d_model, m.cfg.heads, m.cfg.d_ff, m.cfg.ctx};
        f.write((const char*)hdr, sizeof(hdr));
        int V = (int)m.vocab.size();
        f.write((const char*)&V, sizeof(int));
        for (const auto& w : m.vocab) {
            int len = (int)w.size();
            f.write((const char*)&len, sizeof(int));
            f.write(w.data(), len);
        }
        long long np = (long long)m.P.size();
        f.write((const char*)&np, sizeof(long long));
        f.write((const char*)m.P.data(), (std::streamsize)(m.P.size() * sizeof(float)));
        long long meta[3] = {m.steps, m.tokens, m.t_adam};
        f.write((const char*)meta, sizeof(meta));
        double mloss = m.loss;
        f.write((const char*)&mloss, sizeof(double));
        return (bool)f;
    } catch (...) {
        return false;
    }
}

bool Model::load(const std::string& path) {
    auto& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    try {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8];
        f.read(magic, 8);
        if (!f || std::memcmp(magic, "IRISPALM", 8) != 0) return false;
        int version = 0;
        f.read((char*)&version, sizeof(int));
        if (version != 1) return false;
        int hdr[5] = {0, 0, 0, 0, 0};
        f.read((char*)hdr, sizeof(hdr));
        if (!f) return false;
        if (hdr[0] != m.cfg.layers || hdr[1] != m.cfg.d_model || hdr[2] != m.cfg.heads ||
            hdr[3] != m.cfg.d_ff || hdr[4] != m.cfg.ctx)
            return false;
        int V = 0;
        f.read((char*)&V, sizeof(int));
        if (!f || V <= 0 || V > 1000000) return false;
        std::vector<std::string> vocab;
        vocab.reserve((std::size_t)V);
        for (int i = 0; i < V; ++i) {
            int len = 0;
            f.read((char*)&len, sizeof(int));
            if (!f || len < 0 || len > 4096) return false;
            std::string w((std::size_t)len, '\0');
            if (len > 0) f.read(w.data(), len);
            if (!f) return false;
            vocab.push_back(std::move(w));
        }
        long long np = 0;
        f.read((char*)&np, sizeof(long long));
        if (!f || np <= 0) return false;

        // Only commit after everything validated.
        m.vocab = std::move(vocab);
        m.buildIndex();
        m.makeLayout(V);
        if ((long long)m.nparams != np) return false;
        std::vector<float> P((std::size_t)np);
        f.read((char*)P.data(), (std::streamsize)(P.size() * sizeof(float)));
        if (!f) return false;
        long long meta[3] = {0, 0, 0};
        f.read((char*)meta, sizeof(meta));
        double mloss = 0.0;
        f.read((char*)&mloss, sizeof(double));
        if (!f) return false;

        m.P = std::move(P);
        m.G.assign(m.nparams, 0.0f);
        m.M.assign(m.nparams, 0.0f);
        m.Vm.assign(m.nparams, 0.0f);
        m.steps = meta[0];
        m.tokens = meta[1];
        m.t_adam = meta[2];
        m.loss = mloss;
        m.ready = true;
        m.trained = true;
        m.loaded = true;
        m.enc.clear();
        return true;
    } catch (...) {
        return false;
    }
}

Stats Model::stats() const {
    auto& m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    Stats s;
    s.ready = m.ready;
    s.trained = m.trained;
    s.loaded = m.loaded;
    s.vocab = (int)m.vocab.size();
    s.layers = m.cfg.layers;
    s.d_model = m.cfg.d_model;
    s.ctx = m.cfg.ctx;
    s.params = (long long)m.nparams;
    s.loss = m.loss;
    s.ppl = m.loss > 0.0 ? std::exp(m.loss) : 0.0;
    s.steps = m.steps;
    s.tokens = m.tokens;
    s.seconds = m.ptime;
    s.unlikelihood = m.ul_alpha;
    return s;
}

Config Model::config() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->cfg;
}

}  // namespace palm
}  // namespace iris
