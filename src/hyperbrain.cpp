// hyperbrain.cpp — the growing RNN brain of I.R.I.S.
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
#include "hyperbrain.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <random>
#include <sstream>

namespace iris {
namespace {

constexpr int DOMAIN_COUNT = 6;
constexpr int NEGATIVES = 24;   // sampled words per position, plus the target
const char* const DOMAIN_NAMES[DOMAIN_COUNT] = {
    "thing", "action", "quality", "manner", "link", "other"
};

// The domains the six general nodes start with. Each node owns a group of
// tokens, so a node is specific to the way those tokens are used.
int domainIndex(const std::string& cls) {
    if (cls == "thing") return 0;
    if (cls == "action") return 1;
    if (cls == "quality") return 2;
    if (cls == "manner") return 3;
    if (cls == "link") return 4;
    return 5;
}

double dot(const BrainState& a, const BrainState& b) {
    double s = 0.0;
    for (int k = 0; k < BRAIN_STATE; ++k) s += a[k] * b[k];
    return s;
}

double norm(const BrainState& a) { return std::sqrt(dot(a, a)); }

void normalize(BrainState& a) {
    const double n = norm(a);
    if (n > 1e-12) {
        for (int k = 0; k < BRAIN_STATE; ++k) a[k] /= n;
    }
}

double meanOf(const BrainState& a) {
    double s = 0.0;
    for (int k = 0; k < BRAIN_STATE; ++k) s += a[k];
    return s / (double)BRAIN_STATE;
}

double sigmoid(double z) {
    if (z >= 0.0) return 1.0 / (1.0 + std::exp(-z));
    const double e = std::exp(z);
    return e / (1.0 + e);
}

double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

std::uint64_t hashText(const std::string& s) {
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace

HyperBrain::HyperBrain() {
    // One fixed projection from the 2048-wide meaning to the 16-wide state.
    // It is shared by every node and preserves the angles between words.
    std::mt19937_64 rng(0x5EEDB0A12ull);
    std::normal_distribution<double> draw(0.0, 1.0 / std::sqrt((double)SEM_DIM));
    for (int r = 0; r < BRAIN_STATE; ++r)
        for (int d = 0; d < SEM_DIM; ++d) proj_w_[(std::size_t)r][(std::size_t)d] = draw(rng);
}

HyperBrain& HyperBrain::get() {
    static HyperBrain brain;
    return brain;
}

BrainState HyperBrain::projected(const std::string& word) {
    auto it = proj_.find(word);
    if (it != proj_.end()) return it->second;
    BrainState out{};
    const SemVec* v = Language::get().semanticPtr(word);
    if (v != nullptr) {
        for (int r = 0; r < BRAIN_STATE; ++r) {
            double s = 0.0;
            for (int d = 0; d < SEM_DIM; ++d) s += proj_w_[(std::size_t)r][(std::size_t)d] * (*v)[(std::size_t)d];
            out[(std::size_t)r] = s;
        }
        normalize(out);
    }
    proj_.emplace(word, out);
    return out;
}

BrainState HyperBrain::contextVector(Language& lang,
                                     const std::vector<std::string>& tokens,
                                     std::size_t at) {
    (void)lang;
    BrainState x{};
    // The word at the cursor carries most of the meaning; the words just
    // before it colour the state. That is what makes the input a sequence.
    static const double WEIGHT[4] = {0.58, 0.20, 0.13, 0.09};
    for (int back = 0; back < 4; ++back) {
        if ((std::size_t)back > at) break;
        const BrainState p = projected(tokens[at - (std::size_t)back]);
        for (int k = 0; k < BRAIN_STATE; ++k) x[(std::size_t)k] += WEIGHT[back] * p[(std::size_t)k];
    }
    normalize(x);
    return x;
}

void HyperBrain::rebuildOwners() {
    owner_.clear();
    for (std::size_t i = 0; i < nodes_.size(); ++i)
        for (const std::string& t : nodes_[i].tokens) owner_[t] = (int)i;
}

void HyperBrain::boot(Language& lang,
                      const std::vector<std::vector<std::string>>& sentences,
                      int epochs,
                      const std::function<void(const std::string&)>& log) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (booted_) return;
    const auto t0 = std::chrono::steady_clock::now();

    nodes_.assign(DOMAIN_COUNT, BrainNode{});
    for (int i = 0; i < DOMAIN_COUNT; ++i) {
        BrainNode& n = nodes_[(std::size_t)i];
        n.domain = DOMAIN_NAMES[i];
        std::mt19937_64 rng(hashText(n.domain));
        std::normal_distribution<double> draw(0.0, 0.15);
        for (double& w : n.w_in) w = draw(rng);
        for (double& w : n.w_rec) w = draw(rng) * 0.25;
        for (double& b : n.bias) b = 0.0;
    }

    // Every token of the lexicon belongs to the node of its class. The six
    // nodes together answer for every word the system knows.
    for (const std::string& w : lang.allWords()) {
        const int idx = domainIndex(lang.wordClass(w));
        BrainNode& n = nodes_[(std::size_t)idx];
        n.tokens.push_back(w);
        n.readout[w] = BrainState{};
        projected(w);
    }

    // The six nodes start fully wired. That is the base graph for general
    // reasoning; growth adds nodes and wires them in.
    for (int i = 0; i < DOMAIN_COUNT; ++i) {
        for (int j = 0; j < DOMAIN_COUNT; ++j) {
            if (i == j) continue;
            nodes_[(std::size_t)i].edges.emplace_back(j, 0.10);
        }
    }

    rebuildOwners();

    if (log) {
        std::ostringstream line;
        line << "hyperbrain: six nodes, " << owner_.size() << " tokens, "
             << sentences.size() << " sentences, " << epochs << " epochs";
        log(line.str());
    }

    std::mt19937_64 rng(0x1A2B3C4Dull);
    double rate = 0.030;
    std::vector<std::size_t> order(sentences.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;

    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        double loss = 0.0;
        std::uint64_t n = 0;
        for (std::size_t oi : order) {
            const std::vector<std::string>& s = sentences[oi];
            if (s.size() < 3) continue;
            for (BrainNode& node : nodes_) node.state = BrainState{};
            for (std::size_t at = 0; at + 1 < s.size(); ++at) {
                loss += trainAt(lang, s, at, rng, rate);
                ++n;
            }
            // One boot must end. The training keeps what it learned.
            if (n > 260000) break;
        }
        if (n > 0) stats_.loss = loss / (double)n;
        stats_.epochs = epoch + 1;
        rate *= 0.80;
        if (log) {
            std::ostringstream line;
            line << "hyperbrain: epoch " << (epoch + 1) << " of " << epochs
                 << ", loss " << std::fixed << std::setprecision(3) << stats_.loss
                 << ", " << stats_.positions << " positions";
            log(line.str());
        }
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - t0).count() > 95.0) break;
    }

    booted_ = true;
    const auto t1 = std::chrono::steady_clock::now();
    stats_.seconds = std::chrono::duration<double>(t1 - t0).count();
    stats_.nodes = nodes_.size();
    stats_.tokens = owner_.size();
    stats_.domains = nodes_.size();
    std::size_t syn = 0;
    for (const BrainNode& n : nodes_) syn += n.edges.size();
    stats_.synapses = syn;
}

void HyperBrain::step(const BrainState& px, double gain) {
    const std::size_t n = nodes_.size();
    if (n == 0) return;
    const double g = clampd(gain, 0.25, 3.0);
    std::vector<BrainState> prev(n);
    std::vector<double> prev_mean(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        prev[i] = nodes_[i].state;
        prev_mean[i] = meanOf(prev[i]);
    }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)n; ++i) {
        BrainNode& node = nodes_[(std::size_t)i];
        BrainState next{};
        for (int k = 0; k < BRAIN_STATE; ++k) {
            double pre = node.bias[(std::size_t)k] +
                         node.w_in[(std::size_t)k] * px[(std::size_t)k];
            for (int j = 0; j < BRAIN_STATE; ++j)
                pre += node.w_rec[(std::size_t)(k * BRAIN_STATE + j)] * prev[(std::size_t)i][(std::size_t)j];
            for (const auto& e : node.edges)
                pre += e.second * prev_mean[(std::size_t)e.first];
            next[(std::size_t)k] = std::tanh(g * pre);
        }
        node.state = next;
        node.h = meanOf(next);
    }
}

double HyperBrain::trainAt(Language& lang, const std::vector<std::string>& tokens,
                           std::size_t at, std::mt19937_64& rng, double rate) {
    if (at + 1 >= tokens.size()) return 0.0;
    auto oit = owner_.find(tokens[at + 1]);
    if (oit == owner_.end()) return 0.0;
    BrainNode& node = nodes_[(std::size_t)oit->second];
    const BrainState px = contextVector(lang, tokens, at);
    const BrainState prev = node.state;
    step(px, 1.0);

    const std::string& target = tokens[at + 1];
    std::vector<std::string> cand;
    cand.reserve(NEGATIVES + 1);
    cand.push_back(target);

    // Negatives come from the same domain. A word that is used often is a
    // harder and more useful negative than a rare one, so the draw is
    // weighted by how often the corpus used the word.
    if (node.tokens.size() > 2) {
        std::uniform_int_distribution<std::size_t> pick(0, node.tokens.size() - 1);
        std::uniform_real_distribution<double> coin(0.0, 1.0);
        int guard = 0;
        while ((int)cand.size() <= NEGATIVES && guard++ < 400) {
            const std::string& w = node.tokens[pick(rng)];
            if (w == target) continue;
            if (std::find(cand.begin(), cand.end(), w) != cand.end()) continue;
            const double freq = lang.frequencyOf(w);
            if (coin(rng) > 0.15 + 0.85 * clampd(freq / 400.0, 0.0, 1.0)) continue;
            cand.push_back(w);
        }
    }

    std::vector<double> z(cand.size(), 0.0);
    double top = -1e9;
    for (std::size_t c = 0; c < cand.size(); ++c) {
        auto r = node.readout.find(cand[c]);
        z[c] = (r == node.readout.end()) ? 0.0 : dot(r->second, node.state);
        top = std::max(top, z[c]);
    }
    double total = 0.0;
    for (double& v : z) { v = std::exp(v - top); total += v; }
    double p_target = 0.0;
    for (std::size_t c = 0; c < cand.size(); ++c) {
        z[c] /= total;
        if (c == 0) p_target = z[c];
    }
    const double loss = -std::log(std::max(p_target, 1e-9));

    // Cross-entropy gradient: the target should be 1, every other 0.
    BrainState dstate{};
    for (std::size_t c = 0; c < cand.size(); ++c) {
        const double g = z[c] - (c == 0 ? 1.0 : 0.0);
        BrainState& r = node.readout[cand[c]];
        for (int k = 0; k < BRAIN_STATE; ++k) {
            dstate[(std::size_t)k] += g * r[(std::size_t)k];
            r[(std::size_t)k] = clampd(r[(std::size_t)k] - rate * g * node.state[(std::size_t)k],
                                       -6.0, 6.0);
        }
    }

    // Through the activation of the cell.
    BrainState dpre{};
    for (int k = 0; k < BRAIN_STATE; ++k)
        dpre[(std::size_t)k] = dstate[(std::size_t)k] *
                               (1.0 - node.state[(std::size_t)k] * node.state[(std::size_t)k]);

    double dpre_sum = 0.0;
    for (int k = 0; k < BRAIN_STATE; ++k) {
        dpre_sum += dpre[(std::size_t)k];
        node.bias[(std::size_t)k] = clampd(node.bias[(std::size_t)k] - rate * dpre[(std::size_t)k], -4.0, 4.0);
        node.w_in[(std::size_t)k] = clampd(node.w_in[(std::size_t)k] -
                                          rate * dpre[(std::size_t)k] * px[(std::size_t)k], -6.0, 6.0);
        for (int j = 0; j < BRAIN_STATE; ++j)
            node.w_rec[(std::size_t)(k * BRAIN_STATE + j)] = clampd(
                node.w_rec[(std::size_t)(k * BRAIN_STATE + j)] -
                    rate * dpre[(std::size_t)k] * prev[(std::size_t)j], -6.0, 6.0);
    }
    for (auto& e : node.edges) {
        const double src = nodes_[(std::size_t)e.first].h;
        e.second = clampd(e.second - rate * dpre_sum * src, -3.0, 3.0);
    }

    node.error = 0.95 * node.error + 0.05 * loss;
    node.updates++;
    stats_.steps++;
    stats_.positions++;
    return loss;
}

double HyperBrain::score(const std::deque<std::string>& context,
                         const std::string& word) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!booted_ || nodes_.empty()) return 0.5;

    // One forward pass for the whole context, not one per candidate word.
    std::string key;
    for (std::size_t i = context.size() > 4 ? context.size() - 4 : 0;
         i < context.size(); ++i)
        key += context[i] + "|";
    key += std::to_string((int)(gain_ * 100.0)) + ":";
    key += std::to_string((int)(self_gain_ * 100.0));
    if (key != cache_key_ || cache_nodes_ != nodes_.size()) {
        Language& lang = Language::get();
        std::vector<std::string> toks(context.begin(), context.end());
        cache_x_ = BrainState{};
        if (!toks.empty()) cache_x_ = contextVector(lang, toks, toks.size() - 1);
        step(cache_x_, gain_ * self_gain_);
        cache_key_ = key;
        cache_nodes_ = nodes_.size();
    }

    // Geometry: how near the word sits to the running context, in the same
    // projected space the graph reads.
    const BrainState p = projected(word);
    double geom = 0.5;
    const double np = norm(p), nx = norm(cache_x_);
    if (np > 1e-9 && nx > 1e-9)
        geom = 0.5 + 0.5 * clampd(dot(p, cache_x_) / (np * nx), -1.0, 1.0);

    double brain = 0.5;
    auto it = owner_.find(word);
    if (it != owner_.end()) {
        const BrainNode& node = nodes_[(std::size_t)it->second];
        auto r = node.readout.find(word);
        if (r != node.readout.end())
            brain = sigmoid(2.0 * dot(r->second, node.state));
    }
    return clampd(0.62 * brain + 0.38 * geom, 0.0, 1.0);
}

void HyperBrain::setField(const CognitiveField& field) {
    std::lock_guard<std::mutex> lock(mutex_);
    field_ = field;
    // Attention, integration and certainty open the graph. A clear, attended
    // state lets the brain speak; a loose state leaves the choice to geometry.
    gain_ = 0.80 + 0.40 * clampd(field.attention, 0.0, 1.0) +
            0.30 * clampd(field.phi, 0.0, 1.0) +
            0.20 * clampd(field.certainty, 0.0, 1.0);
    cache_key_.clear();
}

void HyperBrain::setSelfGain(double gain) {
    std::lock_guard<std::mutex> lock(mutex_);
    const double g = gain < 0.6 ? 0.6 : (gain > 1.4 ? 1.4 : gain);
    if (std::fabs(g - self_gain_) < 0.01) return;
    self_gain_ = g;
    cache_key_.clear();
}

double HyperBrain::selfGain() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return self_gain_;
}

std::vector<std::pair<std::string, std::vector<std::string>>> HyperBrain::nodeDomains() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::pair<std::string, std::vector<std::string>>> out;
    out.reserve(nodes_.size());
    for (const BrainNode& n : nodes_) {
        std::vector<std::string> toks(n.tokens.begin(), n.tokens.end());
        // One node can own thousands of tokens. The web ties the ones the
        // node reads most, so the tie stays meaningful and small.
        if (toks.size() > 600) {
            std::sort(toks.begin(), toks.end());
            toks.resize(600);
        }
        out.emplace_back(n.domain, std::move(toks));
    }
    return out;
}

void HyperBrain::observe(const std::vector<std::string>& tokens) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!booted_ || tokens.size() < 3) return;
    recent_.push_back(tokens);
    while (recent_.size() > 2400) recent_.pop_front();
}

void HyperBrain::reinforce(const std::deque<std::string>& context,
                           const std::string& word, double strength) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!booted_ || word.empty()) return;
    auto it = owner_.find(word);
    if (it == owner_.end()) return;
    BrainNode& node = nodes_[(std::size_t)it->second];
    auto r = node.readout.find(word);
    if (r == node.readout.end()) return;
    for (int k = 0; k < BRAIN_STATE; ++k)
        r->second[(std::size_t)k] = clampd(r->second[(std::size_t)k] +
                                              0.01 * strength * node.state[(std::size_t)k],
                                          -6.0, 6.0);
    (void)context;
}

bool HyperBrain::grow(Language& lang) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!booted_ || nodes_.size() >= 256) return false;

    int worst = -1;
    double worst_error = 0.0;
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].tokens.size() < 8 || nodes_[i].updates < 10) continue;
        if (nodes_[i].error > worst_error) {
            worst_error = nodes_[i].error;
            worst = (int)i;
        }
    }
    if (worst < 0) return false;

    BrainNode& parent = nodes_[(std::size_t)worst];
    std::vector<std::string>& toks = parent.tokens;

    // Split the domain along the semantic plane: the tokens farthest from the
    // group's centre leave and become the new domain.
    Plane centre;
    for (const std::string& t : toks) {
        const Plane* p = lang.planePtr(t);
        if (p != nullptr) { centre.x += p->x; centre.y += p->y; }
    }
    centre.x /= (double)toks.size();
    centre.y /= (double)toks.size();
    std::vector<std::pair<double, std::size_t>> by_distance;
    by_distance.reserve(toks.size());
    for (std::size_t i = 0; i < toks.size(); ++i) {
        const Plane* p = lang.planePtr(toks[i]);
        const double dx = p ? p->x - centre.x : 0.0;
        const double dy = p ? p->y - centre.y : 0.0;
        by_distance.emplace_back(dx * dx + dy * dy, i);
    }
    std::sort(by_distance.begin(), by_distance.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    const std::size_t move = std::max<std::size_t>(3, toks.size() / 2);

    BrainNode child;
    child.domain = parent.domain + "." + std::to_string(nodes_.size());
    child.w_in = parent.w_in;
    child.w_rec = parent.w_rec;
    child.bias = parent.bias;
    {
        std::mt19937_64 rng(hashText(child.domain));
        std::normal_distribution<double> jitter(0.0, 0.004);
        for (double& w : child.w_in) w += jitter(rng);
        for (double& w : child.w_rec) w += jitter(rng);
    }
    std::vector<std::size_t> moved_idx;
    for (std::size_t k = 0; k < move && k < by_distance.size(); ++k)
        moved_idx.push_back(by_distance[k].second);
    std::sort(moved_idx.begin(), moved_idx.end());
    for (auto it = moved_idx.rbegin(); it != moved_idx.rend(); ++it) {
        const std::size_t idx = *it;
        child.tokens.push_back(toks[idx]);
        auto r = parent.readout.find(toks[idx]);
        child.readout[toks[idx]] = (r == parent.readout.end()) ? BrainState{} : r->second;
        parent.readout.erase(toks[idx]);
        toks.erase(toks.begin() + (std::ptrdiff_t)idx);
    }
    if (child.tokens.size() < 3) return false;

    for (const std::string& t : child.tokens) {
        const Plane* p = lang.planePtr(t);
        if (p == nullptr) continue;
        child.centre.x += p->x;
        child.centre.y += p->y;
    }
    child.centre.x /= (double)child.tokens.size();
    child.centre.y /= (double)child.tokens.size();

    const int child_index = (int)nodes_.size();
    nodes_.push_back(child);

    // Wire the new node to its parent and to the three nodes nearest it on
    // the plane. Every link runs both ways, so the graph stays connected.
    auto link = [&](int a, int b, double w) {
        if (a == b) return;
        nodes_[(std::size_t)a].edges.emplace_back(b, w);
        nodes_[(std::size_t)b].edges.emplace_back(a, w);
    };
    std::vector<std::pair<double, int>> near;
    for (std::size_t i = 0; i < nodes_.size() - 1; ++i) {
        const double dx = nodes_[i].centre.x - child.centre.x;
        const double dy = nodes_[i].centre.y - child.centre.y;
        near.emplace_back(dx * dx + dy * dy, (int)i);
    }
    std::sort(near.begin(), near.end());
    link(child_index, worst, 0.4);
    for (std::size_t k = 0; k < near.size() && k < 3; ++k)
        link(child_index, near[k].second, 0.25);

    rebuildOwners();
    cache_key_.clear();

    // The new node learns its own domain on the recent text before it is
    // used. A node that never trained would speak noise.
    std::mt19937_64 rng(hashText(child.domain));
    std::size_t trained = 0;
    for (const auto& s : recent_) {
        for (size_t i = 0; i < nodes_.size(); ++i) nodes_[i].state = BrainState{};
        for (std::size_t at = 0; at + 1 < s.size(); ++at) {
            trainAt(lang, s, at, rng, 0.04);
            ++trained;
        }
        if (trained > 2000) break;
    }

    stats_.nodes = nodes_.size();
    stats_.tokens = owner_.size();
    stats_.domains = nodes_.size();
    stats_.synapses = 0;
    for (const BrainNode& n : nodes_) stats_.synapses += n.edges.size();
    return true;
}

BrainStats HyperBrain::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    BrainStats s = stats_;
    s.nodes = nodes_.size();
    s.domains = nodes_.size();
    s.tokens = owner_.size();
    std::size_t syn = 0;
    for (const BrainNode& n : nodes_) syn += n.edges.size();
    s.synapses = syn;
    return s;
}

std::string HyperBrain::report() const {
    const BrainStats s = stats();
    std::ostringstream out;
    out << s.nodes << " nodes, " << s.synapses << " synapses, " << s.tokens
        << " tokens, " << s.epochs << " epochs, loss " << std::fixed
        << std::setprecision(3) << s.loss << ", " << s.positions << " positions, "
        << std::setprecision(1) << s.seconds << " s";
    return out.str();
}

}  // namespace iris
