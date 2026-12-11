#include "transformer_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>

namespace iris {

namespace {

constexpr double ROPE_BASE = 10000.0;
constexpr double PI = 3.14159265358979323846;

double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

constexpr int MD = TRANSFORMER_DIM;
using ModelVec = std::array<double, MD>;

double dotSem(const SemVec& a, const SemVec& b) {
    double s = 0.0;
    for (int d = 0; d < SEM_DIM; ++d) s += a[d] * b[d];
    return s;
}

double dotModel(const ModelVec& a, const ModelVec& b) {
    double s = 0.0;
    for (int d = 0; d < MD; ++d) s += a[(std::size_t)d] * b[(std::size_t)d];
    return s;
}

SemVec unitize(const SemVec& a) {
    SemVec out = a;
    double n = 0.0;
    for (double v : out) n += v * v;
    n = std::sqrt(n);
    if (n < 1e-12) {
        out.fill(0.0);
        out[0] = 1.0;
        return out;
    }
    for (double& v : out) v /= n;
    return out;
}

ModelVec unitModel(const ModelVec& a) {
    ModelVec out = a;
    double n = 0.0;
    for (double v : out) n += v * v;
    n = std::sqrt(n);
    if (n < 1e-12) {
        out.fill(0.0);
        out[0] = 1.0;
        return out;
    }
    for (double& v : out) v /= n;
    return out;
}

double swish(double x) {
    return x / (1.0 + std::exp(-clampd(x, -20.0, 20.0)));
}

std::uint64_t mix(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

double rnd(std::uint64_t& state) {
    state = mix(state);
    return ((double)(state >> 11) / 9007199254740992.0) * 2.0 - 1.0;
}

int wordId(const std::string& word) {
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : word) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return (int)(mix(h) & 0x7fffffffull);
}

// A vector's shape: eight band energies and a roughness. This is the part
// of meaning that survives when two words are used the same way. It works on
// 2048-wide word vectors and on the 32-wide working state alike.
template <std::size_t N>
TransformerShape shapeFrom(const std::array<double, N>& v) {
    TransformerShape s;
    const std::size_t per = N / 8;
    double total = 0.0;
    for (int band = 0; band < 8; ++band) {
        double e = 0.0;
        const std::size_t begin = (std::size_t)band * per;
        const std::size_t end = begin + per;
        for (std::size_t d = begin; d < end && d < N; ++d)
            e += v[d] * v[d];
        s.bands[(std::size_t)band] = e;
        total += e;
    }
    if (total > 1e-12)
        for (double& b : s.bands) b /= total;

    s.radius = std::sqrt(v[0] * v[0] + v[1] * v[1]);
    s.angle = std::atan2(v[1], v[0]);

    double entropy = 0.0, steps = 0.0;
    for (std::size_t i = 0; i < s.bands.size(); ++i) {
        const double b = s.bands[i];
        if (b > 1e-12) entropy -= b * std::log(b);
        if (i) steps += std::fabs(b - s.bands[i - 1]);
    }
    entropy /= std::log(8.0);
    s.roughness = clampd(0.5 * entropy + 0.5 * std::min(1.0, steps), 0.0, 1.0);
    return s;
}

double shapeSim(const TransformerShape& a, const TransformerShape& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.bands.size(); ++i) {
        dot += a.bands[i] * b.bands[i];
        na += a.bands[i] * a.bands[i];
        nb += b.bands[i] * b.bands[i];
    }
    const double cosine = (na < 1e-12 || nb < 1e-12)
                              ? 0.0 : dot / std::sqrt(na * nb);
    const double angle = 0.5 + 0.5 * std::cos(a.angle - b.angle);
    const double radius = 1.0 - std::min(1.0, std::fabs(a.radius - b.radius));
    const double rough = 1.0 - std::min(1.0, std::fabs(a.roughness - b.roughness));
    return clampd(0.45 * cosine + 0.20 * angle + 0.15 * radius + 0.20 * rough,
                  0.0, 1.0);
}

void matVecModel(const std::array<double, MD * MD>& w, int rows,
                 const ModelVec& x, double* out) {
    for (int r = 0; r < rows; ++r) {
        double s = 0.0;
        const std::size_t base = (std::size_t)r * MD;
        for (int c = 0; c < MD; ++c) s += w[base + (std::size_t)c] * x[(std::size_t)c];
        out[r] = s;
    }
}

void matVecProj(const std::array<double, SEM_DIM * MD>& w,
                const ModelVec& x, double* out) {
    for (int r = 0; r < SEM_DIM; ++r) {
        double s = 0.0;
        const std::size_t base = (std::size_t)r * MD;
        for (int c = 0; c < MD; ++c) s += w[base + (std::size_t)c] * x[(std::size_t)c];
        out[r] = s;
    }
}

constexpr int FF = TransformerCore::SWIGLU_HIDDEN;
constexpr int RF = TransformerCore::RELU_HIDDEN;

void matVecFFtoModel(const std::array<double, FF * MD>& w,
                     const std::array<double, FF>& x, double* out) {
    for (int r = 0; r < MD; ++r) {
        double s = 0.0;
        const std::size_t base = (std::size_t)r * FF;
        for (int c = 0; c < FF; ++c) s += w[base + (std::size_t)c] * x[(std::size_t)c];
        out[r] = s;
    }
}

void matVecModelToFF(const std::array<double, FF * MD>& w,
                     const ModelVec& x, double* out) {
    for (int r = 0; r < FF; ++r) {
        double s = 0.0;
        const std::size_t base = (std::size_t)r * MD;
        for (int c = 0; c < MD; ++c) s += w[base + (std::size_t)c] * x[(std::size_t)c];
        out[r] = s;
    }
}

void matVecReluToModel(const std::array<double, RF * MD>& w,
                       const std::array<double, RF>& x, double* out) {
    for (int r = 0; r < MD; ++r) {
        double s = 0.0;
        const std::size_t base = (std::size_t)r * RF;
        for (int c = 0; c < RF; ++c) s += w[base + (std::size_t)c] * x[(std::size_t)c];
        out[r] = s;
    }
}

void matVecModelToRelu(const std::array<double, RF * MD>& w,
                       const ModelVec& x, double* out) {
    for (int r = 0; r < RF; ++r) {
        double s = 0.0;
        const std::size_t base = (std::size_t)r * MD;
        for (int c = 0; c < MD; ++c) s += w[base + (std::size_t)c] * x[(std::size_t)c];
        out[r] = s;
    }
}

// RoPE: rotate a pair of dimensions by the token's phase.
void applyRope(double* v, int dim, const RoPEToken& token, int pairBase) {
    for (int i = 0; i < dim / 2; ++i) {
        const std::size_t p = (std::size_t)(pairBase + i);
        if (p >= token.cos.size()) break;
        const double c = token.cos[p];
        const double s = token.sin[p];
        const double a = v[2 * i];
        const double b = v[2 * i + 1];
        v[2 * i]     = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
}

}  // namespace

TransformerCore& TransformerCore::get() {
    static TransformerCore instance;
    return instance;
}

TransformerCore::TransformerCore() {
    initWeights();
}

void TransformerCore::initWeights() {
    static constexpr int total_ffn = SWIGLU_LAYERS;
    int used = 0;
    int relu_used = 0;

    layers_.resize((std::size_t)HIDDEN_LAYERS);
    for (int l = 0; l < HIDDEN_LAYERS; ++l) {
        Layer& layer = layers_[(std::size_t)l];
        layer.ffn_start = used;
        const bool double_layer = l < 100;  // 100 * 2 + 45 * 1 = 245
        layer.ffn_count = double_layer ? 2 : 1;
        used += layer.ffn_count;
        // 128 ReLU layers, one on each of the first 128 hidden layers.
        layer.relu_start = relu_used;
        layer.relu_count = l < RELU_LAYERS ? 1 : 0;
        relu_used += layer.relu_count;

        std::uint64_t seed = 0xC0FFEEull + (std::uint64_t)l * 7919ull;
        for (int h = 0; h < HEADS; ++h) {
            Head& head = layer.heads[(std::size_t)h];
            const int slot = h * HEAD_DIM;
            for (int r = 0; r < HEAD_DIM; ++r) {
                for (int c = 0; c < MD; ++c) {
                    const double base = (c == slot + r) ? 0.62 : 0.0;
                    const std::size_t idx = (std::size_t)r * MD + (std::size_t)c;
                    head.q.w[idx] = base + 0.035 * rnd(seed);
                    head.k.w[idx] = base + 0.035 * rnd(seed);
                    head.v.w[idx] = base + 0.035 * rnd(seed);
                }
            }
        }
        for (int r = 0; r < MD; ++r)
            for (int c = 0; c < MD; ++c) {
                const std::size_t idx = (std::size_t)r * MD + (std::size_t)c;
                layer.o.w[idx] = (r == c ? 0.55 : 0.0) + 0.025 * rnd(seed);
            }
    }

    ffn_.resize((std::size_t)total_ffn);
    for (int i = 0; i < total_ffn; ++i) {
        FeedForward& f = ffn_[(std::size_t)i];
        std::uint64_t seed = 0xBEEF11ull + (std::uint64_t)i * 104729ull;
        for (double& w : f.w1.w) w = 0.055 * rnd(seed);
        for (double& w : f.w3.w) w = 0.055 * rnd(seed);
        for (double& w : f.w2.w) w = 0.055 * rnd(seed);
    }

    relu_.resize((std::size_t)RELU_LAYERS);
    for (int i = 0; i < RELU_LAYERS; ++i) {
        ReluLayer& r = relu_[(std::size_t)i];
        std::uint64_t seed = 0x3E1A5ull + (std::uint64_t)i * 15485863ull;
        for (double& w : r.w1.w) w = 0.055 * rnd(seed);
        for (double& w : r.w2.w) w = 0.055 * rnd(seed);
    }

    // Fixed projection from the 2048-wide word vector into the working state.
    {
        std::uint64_t seed = 0x9A7E21ull;
        for (double& w : proj_.w) w = 0.03 * rnd(seed);
    }

    // The output head maps the 32-wide state back to a 2048-wide vector.
    std::uint64_t seed = 0x515151ull;
    for (int r = 0; r < SEM_DIM; ++r)
        for (int c = 0; c < MD; ++c) {
            const std::size_t idx = (std::size_t)r * MD + (std::size_t)c;
            out_head_.w[idx] = (r == c ? 0.90 : 0.0) + 0.03 * rnd(seed);
        }
}

ModelVec TransformerCore::project(const SemVec& embedding) const {
    ModelVec out{};
    for (int c = 0; c < MD; ++c) {
        double s = 0.0;
        for (int r = 0; r < SEM_DIM; ++r)
            s += proj_.w[(std::size_t)r * MD + (std::size_t)c] *
                 embedding[(std::size_t)r];
        out[(std::size_t)c] = s;
    }
    return unitModel(out);
}

std::vector<RoPEToken> TransformerCore::tokenize(const std::vector<std::string>& words) const {
    std::vector<RoPEToken> tokens;
    const std::size_t start = words.size() > (std::size_t)CONTEXT_WINDOW
                                  ? words.size() - (std::size_t)CONTEXT_WINDOW : 0;
    tokens.reserve(words.size() - start);
    for (std::size_t i = start; i < words.size(); ++i) {
        RoPEToken t;
        t.word = words[i];
        t.id = wordId(words[i]);
        t.position = (int)tokens.size();
        t.embedding = Language::get().semanticOf(words[i]);
        t.model = project(t.embedding);
        t.shape = shapeFrom(t.embedding);

        // RoPE for this position. Every pair of dimensions turns by its own
        // frequency, so the attention reads the order of the tokens.
        for (int k = 0; k < MD / 2; ++k) {
            const double theta = (double)t.position /
                std::pow(ROPE_BASE, (2.0 * (double)k) / (double)MD);
            t.cos[(std::size_t)k] = std::cos(theta);
            t.sin[(std::size_t)k] = std::sin(theta);
        }
        tokens.push_back(std::move(t));
    }
    return tokens;
}

ModelVec TransformerCore::attention(const ModelVec& state,
                                    const std::vector<RoPEToken>& tokens,
                                    int layer_index) const {
    const Layer& layer = layers_[(std::size_t)layer_index];
    const TransformerShape state_shape = shapeFrom(state);
    const RoPEToken& last = tokens.back();

    std::array<double, MD> concat{};
    for (int h = 0; h < HEADS; ++h) {
        const Head& head = layer.heads[(std::size_t)h];
        std::array<double, HEAD_DIM> q{};
        matVecModel(head.q.w, HEAD_DIM, state, q.data());
        applyRope(q.data(), HEAD_DIM, last, h * (HEAD_DIM / 2));

        std::vector<double> scores(tokens.size(), 0.0);
        std::vector<double> values(tokens.size() * HEAD_DIM, 0.0);
        double best = -1e9;
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            std::array<double, HEAD_DIM> k{};
            std::array<double, HEAD_DIM> v{};
            matVecModel(head.k.w, HEAD_DIM, tokens[t].model, k.data());
            matVecModel(head.v.w, HEAD_DIM, tokens[t].model, v.data());
            applyRope(k.data(), HEAD_DIM, tokens[t], h * (HEAD_DIM / 2));

            double score = 0.0;
            for (int d = 0; d < HEAD_DIM; ++d) score += q[(std::size_t)d] * k[(std::size_t)d];
            score /= std::sqrt((double)HEAD_DIM);
            // Semantic geometry and semantic shape both join the attention,
            // with the gain the cognitive substrate set.
            score += (0.20 + 0.30 * cog_phi_) *
                     std::max(0.0, dotModel(tokens[t].model, state));
            score += (0.18 + 0.14 * cog_phi_) * shapeSim(tokens[t].shape, state_shape);
            scores[t] = score;
            best = std::max(best, score);
            for (int d = 0; d < HEAD_DIM; ++d)
                values[t * HEAD_DIM + (std::size_t)d] = v[(std::size_t)d];
        }

        double total = 0.0;
        for (double& sc : scores) {
            sc = std::exp(sc - best);
            total += sc;
        }
        if (total <= 1e-12) total = 1.0;

        for (int d = 0; d < HEAD_DIM; ++d) {
            double sum = 0.0;
            for (std::size_t t = 0; t < tokens.size(); ++t)
                sum += (scores[t] / total) * values[t * HEAD_DIM + (std::size_t)d];
            concat[(std::size_t)(h * HEAD_DIM + d)] = sum;
        }
    }

    ModelVec out{};
    matVecModel(layer.o.w, MD, concat, out.data());
    return unitModel(out);
}

ModelVec TransformerCore::feedforward(const ModelVec& state, int layer_index) const {
    const Layer& layer = layers_[(std::size_t)layer_index];
    ModelVec branch = state;

    for (int k = 0; k < layer.ffn_count; ++k) {
        const FeedForward& f = ffn_[(std::size_t)(layer.ffn_start + k)];
        std::array<double, FF> h1{};
        std::array<double, FF> h3{};
        matVecModelToFF(f.w1.w, branch, h1.data());
        matVecModelToFF(f.w3.w, branch, h3.data());

        std::array<double, FF> gate{};
        for (int i = 0; i < FF; ++i)
            gate[(std::size_t)i] = swish(h1[(std::size_t)i]) * h3[(std::size_t)i];

        ModelVec out{};
        matVecFFtoModel(f.w2.w, gate, out.data());

        for (int d = 0; d < MD; ++d)
            branch[(std::size_t)d] = 0.94 * branch[(std::size_t)d] + 0.35 * out[(std::size_t)d];
        branch = unitModel(branch);
    }

    for (int k = 0; k < layer.relu_count; ++k) {
        const ReluLayer& r = relu_[(std::size_t)(layer.relu_start + k)];
        std::array<double, RF> h{};
        matVecModelToRelu(r.w1.w, branch, h.data());
        for (double& v : h) v = std::max(0.0, v);

        ModelVec out{};
        matVecReluToModel(r.w2.w, h, out.data());

        for (int d = 0; d < MD; ++d)
            branch[(std::size_t)d] = 0.94 * branch[(std::size_t)d] + 0.35 * out[(std::size_t)d];
        branch = unitModel(branch);
    }
    return branch;
}

TransformerCore::Forward TransformerCore::forward(const std::vector<RoPEToken>& tokens) {
    Forward result;
    if (tokens.empty()) {
        result.state.fill(0.0);
        result.state[0] = 1.0;
        result.predicted.fill(0.0);
        result.predicted[0] = 1.0;
        result.shape = shapeFrom(result.predicted);
        return result;
    }

    // The opening state is the recent context, weighted toward the end.
    ModelVec state{};
    double weight = 0.0;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const double w = 1.0 / (1.0 + 0.18 * (double)(tokens.size() - 1 - i));
        for (int d = 0; d < MD; ++d)
            state[(std::size_t)d] += w * tokens[i].model[(std::size_t)d];
        weight += w;
    }
    if (weight > 1e-12)
        for (double& v : state) v /= weight;
    state = unitModel(state);

    const auto begin = std::chrono::steady_clock::now();

    for (int l = 0; l < HIDDEN_LAYERS; ++l) {
        ModelVec attn{}, ffn{};

        // Attention and feedforward read the same state at the same time.
#ifdef _OPENMP
        #pragma omp parallel sections num_threads(2)
        {
            #pragma omp section
            { attn = attention(state, tokens, l); }
            #pragma omp section
            { ffn = feedforward(state, l); }
        }
#else
        attn = attention(state, tokens, l);
        ffn = feedforward(state, l);
#endif

        for (int d = 0; d < MD; ++d)
            state[(std::size_t)d] = 0.70 * state[(std::size_t)d] +
                                    0.30 * attn[(std::size_t)d] +
                                    0.30 * ffn[(std::size_t)d];
        state = unitModel(state);
    }

    result.state = state;
    result.predicted = unitize([&]() {
        SemVec p{};
        matVecProj(out_head_.w, state, p.data());
        return p;
    }());
    result.shape = shapeFrom(result.predicted);

    const auto end = std::chrono::steady_clock::now();
    stats_.lastForwardMs = std::chrono::duration<double, std::milli>(end - begin).count();
    stats_.forwards++;
    stats_.attentionBranches += HIDDEN_LAYERS;
    stats_.feedforwardBranches += HIDDEN_LAYERS;
    stats_.denseActivations += DENSE_ACTIVATION_LAYERS;
    stats_.reluActivations += RELU_LAYERS;
    return result;
}

std::string TransformerCore::cacheKey(const std::deque<std::string>& context) const {
    std::string key;
    const std::size_t start = context.size() > (std::size_t)CONTEXT_WINDOW
                                  ? context.size() - (std::size_t)CONTEXT_WINDOW : 0;
    for (std::size_t i = start; i < context.size(); ++i) {
        if (!key.empty()) key.push_back('\x1f');
        key += context[i];
    }
    return key;
}

void TransformerCore::clearCache() {
    cache_.clear();
}

double TransformerCore::score(const std::deque<std::string>& context,
                              const std::string& word) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (context.empty() || word.empty()) return 0.5;

    const std::string key = cacheKey(context);
    auto it = cache_.find(key);
    if (it == cache_.end()) {
        std::vector<std::string> words(context.begin(), context.end());
        const Forward f = forward(tokenize(words));
        it = cache_.emplace(key, f).first;
        if (cache_.size() > 512) cache_.erase(cache_.begin());
    } else {
        stats_.cacheHits++;
    }

    const SemVec v = Language::get().semanticOf(word);
    const TransformerShape candidate_shape = shapeFrom(v);
    const double meaning = std::max(0.0, dotSem(unitize(v), it->second.predicted));
    const double shape = shapeSim(candidate_shape, it->second.shape);

    // How close the candidate is to the context it would answer.
    SemVec centre{};
    for (const std::string& w : context) {
        const SemVec e = Language::get().semanticOf(w);
        for (int d = 0; d < SEM_DIM; ++d) centre[(std::size_t)d] += e[(std::size_t)d];
    }
    const double align = std::max(0.0, dotSem(unitize(v), unitize(centre)));

    // A more integrated state reads meaning harder and lets shape count a
    // little less, so a coherent state holds its subject.
    const double meaning_w = 0.36 + 0.24 * cog_phi_;
    const double shape_w = 0.30 - 0.05 * std::fabs(cog_valence_);
    const double raw = meaning_w * meaning + shape_w * shape +
                       (1.0 - meaning_w - shape_w) * align;
    return clampd(0.5 + 0.5 * std::tanh(2.2 * (raw - 0.33)), 0.0, 1.0);
}

void TransformerCore::learn(const std::vector<std::string>& context,
                            const std::string& next) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (context.empty() || next.empty()) return;

    const std::string key = cacheKey(std::deque<std::string>(context.begin(), context.end()));
    auto it = cache_.find(key);
    Forward f;
    if (it == cache_.end()) {
        f = forward(tokenize(context));
        cache_.emplace(key, f);
    } else {
        f = it->second;
    }

    const SemVec target = unitize(Language::get().semanticOf(next));
    SemVec prediction{};
    matVecProj(out_head_.w, f.state, prediction.data());

    double denom = 0.0;
    for (double v : f.state) denom += v * v;
    denom += 1e-6;

    // A trusted, integrated self learns faster from what it said; a surprised
    // one corrects harder still.
    const double rate = 0.008 + 0.008 * cog_trust_ + 0.010 * cog_surprise_ + 0.004 * cog_phi_;
    for (int r = 0; r < SEM_DIM; ++r) {
        const double error = target[(std::size_t)r] - prediction[(std::size_t)r];
        for (int c = 0; c < MD; ++c) {
            double& w = out_head_.w[(std::size_t)r * MD + (std::size_t)c];
            w += rate * error * f.state[(std::size_t)c] / denom;
            w = clampd(w, -1.5, 1.5);
        }
    }
    stats_.learnSteps++;
    clearCache();
}

void TransformerCore::learn(const std::deque<std::string>& context,
                            const std::string& next) {
    learn(std::vector<std::string>(context.begin(), context.end()), next);
}

TransformerShape TransformerCore::shapeOf(const std::string& word) const {
    return shapeFrom(Language::get().semanticOf(word));
}

TransformerStats TransformerCore::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void TransformerCore::setCognition(double phi, double valence, double trust,
                                   double surprise) {
    std::lock_guard<std::mutex> lock(mutex_);
    cog_phi_ = clampd(phi, 0.0, 1.0);
    cog_valence_ = clampd(valence, -1.0, 1.0);
    cog_trust_ = clampd(trust, 0.0, 1.0);
    cog_surprise_ = clampd(surprise, 0.0, 1.0);
}

void TransformerCore::save(std::ostream& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    out << "TRFV2\n";
    out << stats_.learnSteps << '\n';
    out << std::setprecision(17);
    for (int r = 0; r < SEM_DIM; ++r) {
        for (int c = 0; c < MD; ++c) {
            if (c) out << ' ';
            out << out_head_.w[(std::size_t)r * MD + (std::size_t)c];
        }
        out << '\n';
    }
    out << "TRF_END\n";
}

bool TransformerCore::load(std::istream& in) {
    std::lock_guard<std::mutex> lock(mutex_);

    std::string line;
    if (!std::getline(in, line) || line.rfind("TRFV2", 0) != 0) {
        // Old or unknown block: drop it, then skip to its end.
        while (std::getline(in, line) && line != "TRF_END") {}
        return false;
    }

    std::uint64_t steps = 0;
    if (std::getline(in, line)) {
        std::istringstream is(line);
        is >> steps;
    }

    MatProj loaded{};
    int rows = 0;
    while (rows < SEM_DIM && std::getline(in, line)) {
        if (line == "TRF_END") break;
        std::istringstream is(line);
        int cols = 0;
        double value = 0.0;
        while (cols < MD && (is >> value))
            loaded.w[(std::size_t)rows * MD + (std::size_t)cols++] = value;
        if (cols != MD) break;
        ++rows;
    }

    if (rows != SEM_DIM) {
        while (std::getline(in, line) && line != "TRF_END") {}
        return false;
    }
    while (std::getline(in, line)) {
        if (line == "TRF_END") break;
    }

    out_head_ = loaded;
    stats_.learnSteps = steps;
    clearCache();
    return true;
}

}  // namespace iris
