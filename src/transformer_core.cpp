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

double dot32(const SemVec& a, const SemVec& b) {
    double s = 0.0;
    for (int d = 0; d < SEM_DIM; ++d) s += a[d] * b[d];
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
// of meaning that survives when two words are used the same way.
TransformerShape shapeFrom(const SemVec& v) {
    TransformerShape s;
    double total = 0.0;
    for (int band = 0; band < 8; ++band) {
        double e = 0.0;
        for (int d = band * 4; d < band * 4 + 4 && d < SEM_DIM; ++d)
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

void matVec32(const std::array<double, SEM_DIM * SEM_DIM>& w, int rows, int cols,
              const SemVec& x, double* out) {
    for (int r = 0; r < rows; ++r) {
        double s = 0.0;
        const std::size_t base = (std::size_t)r * (std::size_t)cols;
        for (int c = 0; c < cols; ++c) s += w[base + (std::size_t)c] * x[(std::size_t)c];
        out[r] = s;
    }
}

void matVec64to32(const std::array<double, 64 * SEM_DIM>& w,
                  const std::array<double, 64>& x, double* out) {
    for (int r = 0; r < SEM_DIM; ++r) {
        double s = 0.0;
        const std::size_t base = (std::size_t)r * 64;
        for (int c = 0; c < 64; ++c) s += w[base + (std::size_t)c] * x[(std::size_t)c];
        out[r] = s;
    }
}

void matVec32to64(const std::array<double, 64 * SEM_DIM>& w,
                  const SemVec& x, double* out) {
    for (int r = 0; r < 64; ++r) {
        double s = 0.0;
        const std::size_t base = (std::size_t)r * SEM_DIM;
        for (int c = 0; c < SEM_DIM; ++c) s += w[base + (std::size_t)c] * x[(std::size_t)c];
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
    static constexpr int total_ffn = DENSE_ACTIVATION_LAYERS;
    int used = 0;

    layers_.resize((std::size_t)HIDDEN_LAYERS);
    for (int l = 0; l < HIDDEN_LAYERS; ++l) {
        Layer& layer = layers_[(std::size_t)l];
        layer.ffn_start = used;
        const bool double_layer = l < 100;  // 100 * 2 + 45 * 1 = 245
        layer.ffn_count = double_layer ? 2 : 1;
        used += layer.ffn_count;

        std::uint64_t seed = 0xC0FFEEull + (std::uint64_t)l * 7919ull;
        for (int h = 0; h < HEADS; ++h) {
            Head& head = layer.heads[(std::size_t)h];
            const int slot = h * HEAD_DIM;
            for (int r = 0; r < HEAD_DIM; ++r) {
                for (int c = 0; c < SEM_DIM; ++c) {
                    const double base = (c == slot + r) ? 0.62 : 0.0;
                    const std::size_t idx = (std::size_t)r * SEM_DIM + (std::size_t)c;
                    head.q.w[idx] = base + 0.035 * rnd(seed);
                    head.k.w[idx] = base + 0.035 * rnd(seed);
                    head.v.w[idx] = base + 0.035 * rnd(seed);
                }
            }
        }
        for (int r = 0; r < SEM_DIM; ++r)
            for (int c = 0; c < SEM_DIM; ++c) {
                const std::size_t idx = (std::size_t)r * SEM_DIM + (std::size_t)c;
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

    std::uint64_t seed = 0x515151ull;
    for (int r = 0; r < SEM_DIM; ++r)
        for (int c = 0; c < SEM_DIM; ++c) {
            const std::size_t idx = (std::size_t)r * SEM_DIM + (std::size_t)c;
            out_head_.w[idx] = (r == c ? 0.90 : 0.0) + 0.03 * rnd(seed);
        }
}

std::vector<RoPEToken> TransformerCore::tokenize(const std::vector<std::string>& words) const {
    std::vector<RoPEToken> tokens;
    const std::size_t start = words.size() > (std::size_t)MAX_CONTEXT
                                  ? words.size() - (std::size_t)MAX_CONTEXT : 0;
    tokens.reserve(words.size() - start);
    for (std::size_t i = start; i < words.size(); ++i) {
        RoPEToken t;
        t.word = words[i];
        t.id = wordId(words[i]);
        t.position = (int)tokens.size();
        t.embedding = Language::get().semanticOf(words[i]);
        t.shape = shapeFrom(t.embedding);

        // RoPE for this position. Every pair of dimensions turns by its own
        // frequency, so the attention reads the order of the tokens.
        for (int k = 0; k < SEM_DIM / 2; ++k) {
            const double theta = (double)t.position /
                std::pow(ROPE_BASE, (2.0 * (double)k) / (double)SEM_DIM);
            t.cos[(std::size_t)k] = std::cos(theta);
            t.sin[(std::size_t)k] = std::sin(theta);
        }
        tokens.push_back(std::move(t));
    }
    return tokens;
}

SemVec TransformerCore::attention(const SemVec& state,
                                  const std::vector<RoPEToken>& tokens,
                                  int layer_index) const {
    const Layer& layer = layers_[(std::size_t)layer_index];
    const TransformerShape state_shape = shapeFrom(state);
    const RoPEToken& last = tokens.back();

    std::array<double, SEM_DIM> concat{};
    for (int h = 0; h < HEADS; ++h) {
        const Head& head = layer.heads[(std::size_t)h];
        std::array<double, HEAD_DIM> q{};
        matVec32(head.q.w, HEAD_DIM, SEM_DIM, state, q.data());
        applyRope(q.data(), HEAD_DIM, last, h * (HEAD_DIM / 2));

        std::vector<double> scores(tokens.size(), 0.0);
        std::vector<double> values(tokens.size() * HEAD_DIM, 0.0);
        double best = -1e9;
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            std::array<double, HEAD_DIM> k{};
            std::array<double, HEAD_DIM> v{};
            matVec32(head.k.w, HEAD_DIM, SEM_DIM, tokens[t].embedding, k.data());
            matVec32(head.v.w, HEAD_DIM, SEM_DIM, tokens[t].embedding, v.data());
            applyRope(k.data(), HEAD_DIM, tokens[t], h * (HEAD_DIM / 2));

            double score = 0.0;
            for (int d = 0; d < HEAD_DIM; ++d) score += q[(std::size_t)d] * k[(std::size_t)d];
            score /= std::sqrt((double)HEAD_DIM);
            // Semantic geometry and semantic shape both join the attention.
            score += 0.35 * std::max(0.0, dot32(tokens[t].embedding, state));
            score += 0.25 * shapeSim(tokens[t].shape, state_shape);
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

    SemVec out{};
    matVec32(layer.o.w, SEM_DIM, SEM_DIM, concat, out.data());
    return unitize(out);
}

SemVec TransformerCore::feedforward(const SemVec& state, int layer_index) const {
    const Layer& layer = layers_[(std::size_t)layer_index];
    SemVec branch = state;

    for (int k = 0; k < layer.ffn_count; ++k) {
        const FeedForward& f = ffn_[(std::size_t)(layer.ffn_start + k)];
        std::array<double, 64> h1{};
        std::array<double, 64> h3{};
        matVec32to64(f.w1.w, branch, h1.data());
        matVec32to64(f.w3.w, branch, h3.data());

        std::array<double, 64> gate{};
        for (int i = 0; i < 64; ++i)
            gate[(std::size_t)i] = swish(h1[(std::size_t)i]) * h3[(std::size_t)i];

        std::array<double, SEM_DIM> out{};
        matVec64to32(f.w2.w, gate, out.data());

        for (int d = 0; d < SEM_DIM; ++d)
            branch[(std::size_t)d] = 0.94 * branch[(std::size_t)d] + 0.35 * out[(std::size_t)d];
        branch = unitize(branch);
    }
    return branch;
}

TransformerCore::Forward TransformerCore::forward(const std::vector<RoPEToken>& tokens) {
    Forward result;
    if (tokens.empty()) {
        result.state.fill(0.0);
        result.state[0] = 1.0;
        result.predicted = result.state;
        result.shape = shapeFrom(result.predicted);
        return result;
    }

    // The opening state is the recent context, weighted toward the end.
    SemVec state{};
    double weight = 0.0;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const double w = 1.0 / (1.0 + 0.18 * (double)(tokens.size() - 1 - i));
        for (int d = 0; d < SEM_DIM; ++d)
            state[(std::size_t)d] += w * tokens[i].embedding[(std::size_t)d];
        weight += w;
    }
    if (weight > 1e-12)
        for (double& v : state) v /= weight;
    state = unitize(state);

    const auto begin = std::chrono::steady_clock::now();

    for (int l = 0; l < HIDDEN_LAYERS; ++l) {
        SemVec attn{}, ffn{};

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

        for (int d = 0; d < SEM_DIM; ++d)
            state[(std::size_t)d] = 0.70 * state[(std::size_t)d] +
                                    0.30 * attn[(std::size_t)d] +
                                    0.30 * ffn[(std::size_t)d];
        state = unitize(state);
    }

    result.state = state;
    result.predicted = unitize([&]() {
        SemVec p{};
        matVec32(out_head_.w, SEM_DIM, SEM_DIM, state, p.data());
        return p;
    }());
    result.shape = shapeFrom(result.predicted);

    const auto end = std::chrono::steady_clock::now();
    stats_.lastForwardMs = std::chrono::duration<double, std::milli>(end - begin).count();
    stats_.forwards++;
    stats_.attentionBranches += HIDDEN_LAYERS;
    stats_.feedforwardBranches += HIDDEN_LAYERS;
    stats_.denseActivations += DENSE_ACTIVATION_LAYERS;
    return result;
}

std::string TransformerCore::cacheKey(const std::deque<std::string>& context) const {
    std::string key;
    const std::size_t start = context.size() > (std::size_t)MAX_CONTEXT
                                  ? context.size() - (std::size_t)MAX_CONTEXT : 0;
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
    const double meaning = std::max(0.0, dot32(unitize(v), it->second.predicted));
    const double shape = shapeSim(candidate_shape, it->second.shape);

    // How close the candidate is to the context it would answer.
    SemVec centre{};
    for (const std::string& w : context) {
        const SemVec e = Language::get().semanticOf(w);
        for (int d = 0; d < SEM_DIM; ++d) centre[(std::size_t)d] += e[(std::size_t)d];
    }
    const double align = std::max(0.0, dot32(unitize(v), unitize(centre)));

    const double raw = 0.50 * meaning + 0.30 * shape + 0.20 * align;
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
    matVec32(out_head_.w, SEM_DIM, SEM_DIM, f.state, prediction.data());

    double denom = 0.0;
    for (double v : f.state) denom += v * v;
    denom += 1e-6;

    const double rate = 0.015;
    for (int r = 0; r < SEM_DIM; ++r) {
        const double error = target[(std::size_t)r] - prediction[(std::size_t)r];
        for (int c = 0; c < SEM_DIM; ++c) {
            double& w = out_head_.w[(std::size_t)r * SEM_DIM + (std::size_t)c];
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

void TransformerCore::save(std::ostream& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    out << "TRFV1\n";
    out << stats_.learnSteps << '\n';
    out << std::setprecision(17);
    for (int r = 0; r < SEM_DIM; ++r) {
        for (int c = 0; c < SEM_DIM; ++c) {
            if (c) out << ' ';
            out << out_head_.w[(std::size_t)r * SEM_DIM + (std::size_t)c];
        }
        out << '\n';
    }
    out << "TRF_END\n";
}

bool TransformerCore::load(std::istream& in) {
    std::lock_guard<std::mutex> lock(mutex_);

    std::string line;
    if (!std::getline(in, line) || line.rfind("TRFV1", 0) != 0) return false;

    std::uint64_t steps = 0;
    if (std::getline(in, line)) {
        std::istringstream is(line);
        is >> steps;
    }

    Mat32 loaded{};
    int count = 0;
    bool ended = false;
    while (std::getline(in, line)) {
        if (line == "TRF_END") { ended = true; break; }
        std::istringstream is(line);
        double value = 0.0;
        while (count < MAT32 && (is >> value)) loaded.w[(std::size_t)count++] = value;
    }

    if (count != MAT32) return false;
    out_head_ = loaded;
    stats_.learnSteps = steps;
    clearCache();
    (void)ended;
    return true;
}

}  // namespace iris
