// self_web.cpp — the self model wired to every token and every number
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// One web holds the tokens, the self model, the brain nodes, the field and
// the memory. Every tie is written from both ends and read from both ends.
#include "self_web.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <set>
#include <sstream>

namespace iris {

namespace {

std::string tokenId(const std::string& word) { return "t:" + word; }

std::string stripToken(const std::string& id) {
    return id.size() > 2 && id[0] == 't' && id[1] == ':' ? id.substr(2) : std::string();
}

double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

}  // namespace

SelfWeb::SelfWeb() = default;

SelfWeb& SelfWeb::get() {
    static SelfWeb web;
    return web;
}

void SelfWeb::put(const std::string& id, const std::string& kind, double value) {
    Node& n = nodes_[id];
    n.kind = kind;
    n.value = value;
}

void SelfWeb::linkLocked(const std::string& a, const std::string& b, double weight) {
    if (a.empty() || b.empty() || a == b || weight <= 0.0) return;
    // A tie makes both ends real nodes, so the web counts what it holds.
    auto kindOf = [](const std::string& id) {
        if (id.rfind("t:", 0) == 0) return "token";
        if (id.rfind("self:", 0) == 0) return "self";
        if (id.rfind("brain:", 0) == 0) return "brain";
        if (id.rfind("field:", 0) == 0) return "field";
        return "memory";
    };
    if (nodes_.find(a) == nodes_.end()) put(a, kindOf(a), 0.0);
    if (nodes_.find(b) == nodes_.end()) put(b, kindOf(b), 0.0);
    const std::pair<std::string, std::string> key =
        a < b ? std::make_pair(a, b) : std::make_pair(b, a);
    double& w = ties_[key];
    // A tie saturates: many small confirmations count, but one tie never
    // grows without limit.
    w = std::min(1.0, w + weight * (1.0 - w));
}

void SelfWeb::link(const std::string& a, const std::string& b, double weight) {
    std::lock_guard<std::mutex> lock(mutex_);
    linkLocked(a, b, weight);
    pull_cache_.clear();
    prune();
}

double SelfWeb::tieLocked(const std::string& a, const std::string& b) const {
    if (a.empty() || b.empty() || a == b) return 0.0;
    const std::pair<std::string, std::string> key =
        a < b ? std::make_pair(a, b) : std::make_pair(b, a);
    auto it = ties_.find(key);
    return it == ties_.end() ? 0.0 : it->second;
}

double SelfWeb::tie(const std::string& a, const std::string& b) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tieLocked(a, b);
}

void SelfWeb::tieWordsTo(const std::string& node, const std::vector<std::string>& words,
                         double w) {
    for (const std::string& word : words) {
        if (word.empty()) continue;
        const std::string id = tokenId(word);
        put(id, "token", 0.0);
        linkLocked(node, id, w);
    }
}

void SelfWeb::readSelf(const SelfView& view, const std::vector<std::string>& prompt,
                       const std::vector<std::string>& reply) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++turns_;
    trust_ = clamp01(view.trust);
    pull_cache_.clear();

    struct Number {
        const char* id;
        double value;
    };
    const Number numbers[] = {
        {"self:valence", view.valence},   {"self:arousal", view.arousal},
        {"self:phi", view.phi},           {"self:attention", view.attention},
        {"self:coherence", view.coherence}, {"self:uncertainty", view.uncertainty},
        {"self:drift", view.drift},       {"self:trust", view.trust},
        {"self:temperature", view.temperature},
    };
    for (const Number& n : numbers) {
        put(n.id, "self", n.value);
        if (std::find(self_nodes_.begin(), self_nodes_.end(), n.id) == self_nodes_.end())
            self_nodes_.push_back(n.id);
        const double w = 0.20 + 0.45 * clamp01(std::fabs(n.value));
        tieWordsTo(n.id, prompt, 0.5 * w);
        tieWordsTo(n.id, reply, w);
    }
    if (!view.mood.empty()) {
        const std::string mood = "self:mood:" + view.mood;
        put(mood, "self", 1.0);
        if (std::find(self_nodes_.begin(), self_nodes_.end(), mood) == self_nodes_.end())
            self_nodes_.push_back(mood);
        tieWordsTo(mood, reply, 0.7);
        tieWordsTo(mood, prompt, 0.4);
    }
    if (!view.note.empty()) {
        put("self:note", "self", 1.0);
        if (std::find(self_nodes_.begin(), self_nodes_.end(), "self:note") ==
            self_nodes_.end())
            self_nodes_.push_back("self:note");
        std::istringstream words(view.note);
        std::string w;
        while (words >> w) {
            while (!w.empty() && (w.back() == ',' || w.back() == '.' || w.back() == ';'))
                w.pop_back();
            if (!w.empty()) {
                put(tokenId(w), "token", 0.0);
                linkLocked("self:note", tokenId(w), 0.5);
            }
        }
    }

    // The numbers of the self model are tied to each other: trust follows
    // drift, temperature follows trust, phi follows coherence.
    static const char* const pairs[][2] = {
        {"self:trust", "self:calibration"}, {"self:trust", "self:drift"},
        {"self:temperature", "self:trust"}, {"self:phi", "self:coherence"},
        {"self:uncertainty", "self:drift"}, {"self:attention", "self:phi"},
        {"self:valence", "self:arousal"}};
    for (const auto& p : pairs) {
        put(p[1], "self", 0.0);
        linkLocked(p[0], p[1], 0.25);
    }

    // The words this turn sat closest to the self model. Glue words carry the
    // grammar and say nothing about the self, so they are not kept.
    static const std::set<std::string> glue = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "am", "of",
        "to", "and", "or", "but", "in", "on", "at", "for", "with", "as", "it",
        "i", "you", "we", "they", "he", "she", "me", "my", "your", "that",
        "this", "can", "will", "have", "has", "had", "do", "does", "did", "not",
        "so", "if", "by", "from", "up", "out", "all", "what", "how", "who"};
    for (const std::string& word : reply) {
        if (word.empty() || word.size() <= 2 || glue.count(word) != 0) continue;
        double best = 0.0;
        for (const std::string& id : self_nodes_)
            best = std::max(best, tieLocked(id, tokenId(word)));
        if (best > 0.0) self_words_[word] = best;
    }
    while (self_words_.size() > 400) {
        auto weakest = std::min_element(self_words_.begin(), self_words_.end(),
                                        [](const auto& a, const auto& b) {
                                            return a.second < b.second;
                                        });
        if (weakest == self_words_.end()) break;
        self_words_.erase(weakest);
    }
    prune();
}

double SelfWeb::selfTie(const std::string& token) const {
    std::lock_guard<std::mutex> lock(mutex_);
    double best = 0.0;
    const std::string id = tokenId(token);
    for (const std::string& node : self_nodes_)
        best = std::max(best, tieLocked(node, id));
    return best;
}

double SelfWeb::selfGain() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::max(0.6, std::min(1.4, 0.55 + 0.9 * trust_));
}

std::vector<std::pair<std::string, double>> SelfWeb::selfWords(int n) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::pair<std::string, double>> all(self_words_.begin(), self_words_.end());
    std::sort(all.begin(), all.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    if ((int)all.size() > n) all.resize((std::size_t)std::max(0, n));
    return all;
}

void SelfWeb::bindBrain(
    const std::vector<std::pair<std::string, std::vector<std::string>>>& domains) {
    std::lock_guard<std::mutex> lock(mutex_);
    pull_cache_.clear();
    brain_nodes_.clear();
    put("brain:loss", "brain", 0.0);
    brain_nodes_.push_back("brain:loss");
    linkLocked("brain:loss", "self:trust", 0.30);
    int i = 0;
    for (const auto& d : domains) {
        const std::string id = "brain:" + std::to_string(i) + ":" + d.first;
        put(id, "brain", (double)d.second.size());
        brain_nodes_.push_back(id);
        ++i;
        tieWordsTo(id, d.second, 0.55);
        // A domain is tied to the self model and to the loss of the graph:
        // a node that answers for bad predictions reads self:trust lower.
        linkLocked(id, "self:trust", 0.25);
        linkLocked(id, "brain:loss", 0.20);
        linkLocked(id, "field:phi", 0.15);
    }
    prune();
}

void SelfWeb::readBrain(const BrainStats& stats) {
    std::lock_guard<std::mutex> lock(mutex_);
    put("brain:loss", "brain", stats.loss);
    put("brain:positions", "brain", (double)stats.positions);
    pull_cache_.clear();
    if (std::find(brain_nodes_.begin(), brain_nodes_.end(), "brain:positions") ==
        brain_nodes_.end())
        brain_nodes_.push_back("brain:positions");
    // Loss and positions feed the self model, and the self model feeds them.
    linkLocked("brain:loss", "self:trust", 0.35);
    linkLocked("brain:positions", "self:coherence", 0.20);
    linkLocked("brain:positions", "field:memory", 0.15);
    linkLocked("brain:loss", "self:uncertainty", 0.30);
}

double SelfWeb::brainTie(const std::string& token) const {
    std::lock_guard<std::mutex> lock(mutex_);
    double best = 0.0;
    const std::string id = tokenId(token);
    for (const std::string& node : brain_nodes_)
        best = std::max(best, tieLocked(node, id));
    // A token that belongs to a node is tied to the node itself, not only to
    // the data nodes of the brain.
    for (const std::string& node : brain_nodes_)
        best = std::max(best, tieLocked(node, id));
    return best;
}

void SelfWeb::readField(const CognitiveField& field) {
    std::lock_guard<std::mutex> lock(mutex_);
    pull_cache_.clear();
    struct Number {
        const char* id;
        double value;
    };
    const Number numbers[] = {
        {"field:phi", field.phi},           {"field:attention", field.attention},
        {"field:workspace", field.workspace}, {"field:goal", field.goal},
        {"field:memory", field.memory},     {"field:curiosity", field.curiosity},
        {"field:certainty", field.certainty}, {"field:valence", field.valence},
        {"field:arousal", field.arousal},
    };
    for (const Number& n : numbers) {
        put(n.id, "field", n.value);
        if (std::find(field_nodes_.begin(), field_nodes_.end(), n.id) == field_nodes_.end())
            field_nodes_.push_back(n.id);
        tieWordsTo(n.id, field.anchors, 0.45);
    }
    // The field and the self model are one web: the state that is felt is
    // the state that is modelled.
    linkLocked("field:phi", "self:phi", 0.35);
    linkLocked("field:attention", "self:attention", 0.35);
    linkLocked("field:certainty", "self:uncertainty", 0.30);
    linkLocked("field:valence", "self:valence", 0.35);
    linkLocked("field:arousal", "self:arousal", 0.35);
    linkLocked("field:memory", "self:memory", 0.25);
    linkLocked("field:curiosity", "self:uncertainty", 0.20);
    linkLocked("field:goal", "self:coherence", 0.20);
    prune();
}

double SelfWeb::fieldTie(const std::string& token) const {
    std::lock_guard<std::mutex> lock(mutex_);
    double best = 0.0;
    const std::string id = tokenId(token);
    for (const std::string& node : field_nodes_)
        best = std::max(best, tieLocked(node, id));
    return best;
}

void SelfWeb::readMemory(const std::string& prompt, const std::string& reply) {
    std::lock_guard<std::mutex> lock(mutex_);
    pull_cache_.clear();
    const std::string id = "memory:" + std::to_string(turns_);
    put(id, "memory", 1.0);
    linkLocked(id, "self:trust", 0.20);
    std::istringstream words(prompt + " " + reply);
    std::string w;
    while (words >> w) {
        while (!w.empty() && (w.back() == ',' || w.back() == '.' || w.back() == '?' ||
                              w.back() == ';' || w.back() == '!'))
            w.pop_back();
        if (w.empty()) continue;
        put(tokenId(w), "token", 0.0);
        linkLocked(id, tokenId(w), 0.45);
    }
    prune();
}

double SelfWeb::pullLocked(const std::string& token) const {
    auto cached = pull_cache_.find(token);
    if (cached != pull_cache_.end()) return cached->second;
    const std::string id = tokenId(token);
    double self_best = 0.0;
    for (const std::string& node : self_nodes_)
        self_best = std::max(self_best, tieLocked(node, id));
    double brain_best = 0.0;
    for (const std::string& node : brain_nodes_)
        brain_best = std::max(brain_best, tieLocked(node, id));
    double field_best = 0.0;
    for (const std::string& node : field_nodes_)
        field_best = std::max(field_best, tieLocked(node, id));
    const double v = clamp01(0.45 * self_best + 0.35 * brain_best + 0.20 * field_best);
    if (pull_cache_.size() > 20000) pull_cache_.clear();
    pull_cache_[token] = v;
    return v;
}

double SelfWeb::pull(const std::string& token) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pullLocked(token);
}

double SelfWeb::payoff(const std::string& a, const std::string& b) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const double t = tieLocked(tokenId(a), tokenId(b));
    return clamp01(0.8 * t + 0.2 * pullLocked(b));
}

void SelfWeb::prune() {
    // The web is bounded, so a long run keeps its shape and its speed. The
    // oldest and weakest ties go first; the strongest are kept.
    if (ties_.size() > 300000) {
        std::vector<std::pair<double, std::pair<std::string, std::string>>> all;
        all.reserve(ties_.size());
        for (const auto& kv : ties_) all.emplace_back(kv.second, kv.first);
        std::nth_element(all.begin(), all.begin() + (std::ptrdiff_t)(all.size() / 5),
                         all.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        for (std::size_t i = 0; i < all.size() / 5; ++i) ties_.erase(all[i].second);
    }
    if (nodes_.size() > 80000) {
        // Drop token nodes that carry no tie at all.
        std::vector<std::string> dead;
        for (const auto& kv : nodes_) {
            if (kv.second.kind != "token") continue;
            const auto& id = kv.first;
            bool used = false;
            for (auto it = ties_.lower_bound({id, ""}); it != ties_.end() && it->first.first == id;
                 ++it) { used = true; break; }
            if (!used) {
                for (auto it = ties_.begin(); it != ties_.end(); ++it)
                    if (it->first.second == id) { used = true; break; }
            }
            if (!used) dead.push_back(id);
            if (dead.size() > 5000) break;
        }
        for (const std::string& id : dead) nodes_.erase(id);
    }
}

void SelfWeb::tick() {
    std::lock_guard<std::mutex> lock(mutex_);
    pull_cache_.clear();
    // Ties fade a little every tick, so the web follows the present and does
    // not fill with the past.
    for (auto& kv : ties_) kv.second *= 0.9995;
}

std::string SelfWeb::reportLocked() const {
    std::size_t self_n = 0, brain_n = 0, field_n = 0, mem_n = 0, tok_n = 0;
    for (const auto& kv : nodes_) {
        if (kv.second.kind == "self") ++self_n;
        else if (kv.second.kind == "brain") ++brain_n;
        else if (kv.second.kind == "field") ++field_n;
        else if (kv.second.kind == "memory") ++mem_n;
        else if (kv.second.kind == "token") ++tok_n;
    }
    std::size_t hubs_seen = 0;
    std::vector<std::pair<std::string, double>> best;
    for (const auto& kv : self_words_) {
        best.emplace_back(kv.first, kv.second);
        if (++hubs_seen > 4096) break;
    }
    std::sort(best.begin(), best.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    std::ostringstream out;
    out << nodes_.size() << " nodes (" << tok_n << " tokens, " << self_n << " self, "
        << brain_n << " brain, " << field_n << " field, " << mem_n << " memory), "
        << ties_.size() << " ties, self gain " << std::fixed << std::setprecision(2)
        << std::max(0.6, std::min(1.4, 0.55 + 0.9 * trust_));
    if (!best.empty()) {
        out << ", closest to the self: ";
        for (std::size_t i = 0; i < best.size() && i < 3; ++i) {
            if (i > 0) out << ", ";
            out << best[i].first;
        }
    }
    return out.str();
}

std::string SelfWeb::report() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return reportLocked();
}

std::size_t SelfWeb::nodeCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return nodes_.size();
}

std::size_t SelfWeb::linkCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ties_.size();
}

std::vector<std::pair<std::string, double>> SelfWeb::hubs(int n) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::pair<std::string, double>> best(self_words_.begin(), self_words_.end());
    std::sort(best.begin(), best.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    if ((int)best.size() > n) best.resize((std::size_t)std::max(0, n));
    return best;
}

}  // namespace iris
