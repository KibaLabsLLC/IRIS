#include "introspection.h"
#include "hyperbrain.h"
#include "palm_bridge.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <set>
#include <string>
#include <vector>

namespace iris {

namespace {

SemVec unitize(SemVec v) {
    double n = 0.0;
    for (double x : v) n += x * x;
    n = std::sqrt(n);
    if (n > 1e-12)
        for (double& x : v) x /= n;
    return v;
}

double dot(const SemVec& a, const SemVec& b) {
    double s = 0.0;
    for (int d = 0; d < SEM_DIM; ++d) s += a[d] * b[d];
    return s;
}

std::string cleanField(const std::string& text) {
    std::string out = text;
    for (char& c : out)
        if (c == '\t' || c == '\n' || c == '\r') c = ' ';
    return out;
}

std::string shortText(const std::string& text, std::size_t limit = 48) {
    std::string out = text;
    for (char& c : out)
        if (c == '\t' || c == '\n' || c == '\r') c = ' ';
    if (out.size() > limit) {
        out.resize(limit);
        while (!out.empty() && out.back() == ' ') out.pop_back();
        out += "...";
    }
    return out;
}

const std::set<std::string>& observerStopWords() {
    static const std::set<std::string> stop = {
        "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at",
        "is", "are", "was", "were", "be", "am", "i", "you", "it", "we", "they",
        "he", "she", "me", "my", "your", "this", "that", "with", "for", "as",
        "do", "does", "did", "not", "so", "if", "what", "how", "why", "who"
    };
    return stop;
}

}  // namespace

// ══════════════════════════════════════════════════════════════════════════════
// Observer — the loop that looks at the system and writes back to it
// ══════════════════════════════════════════════════════════════════════════════

Observer& Observer::get() {
    static Observer instance;
    return instance;
}

Observer::Observer() {}

void Observer::journal(const std::string& line) {
    notes_.push_back(line);
    while (notes_.size() > 64) notes_.pop_front();
    journal_text_.clear();
    for (std::size_t i = 0; i < notes_.size(); ++i) {
        if (i) journal_text_ += '\n';
        journal_text_ += notes_[i];
    }
}

SelfView Observer::observe(double valence, double arousal, double phi, double attention,
                           const std::string& last_prompt, const std::string& last_reply,
                           std::size_t lexicon, std::size_t learned) {
    valence   = std::max(-1.0, std::min(1.0, valence));
    arousal   = std::max(0.0, std::min(1.0, arousal));
    phi       = std::max(0.0, std::min(1.0, phi));
    attention = std::max(0.0, std::min(1.0, attention));

    // The state as a point. The first six dimensions are the state channels;
    // drift is measured against the observer's own running average.
    SemVec now{};
    now[0] = valence;
    now[1] = arousal * 2.0 - 1.0;
    now[2] = phi * 2.0 - 1.0;
    now[3] = attention * 2.0 - 1.0;
    now[4] = std::tanh(std::log1p((double)lexicon) / 7.0) * 2.0 - 1.0;
    now[5] = std::tanh(std::log1p((double)learned + 1.0) / 4.0) * 2.0 - 1.0;

    if (ema_n_ == 0) {
        ema_ = now;
    } else {
        for (int d = 0; d < SEM_DIM; ++d) ema_[d] = 0.97 * ema_[d] + 0.03 * now[d];
    }
    ema_n_++;

    double drift = 0.0;
    for (int d = 0; d < 6; ++d) drift += std::fabs(now[d] - ema_[d]);
    drift /= 6.0;

    const double coherence = std::max(0.0, std::min(1.0,
        0.30 + 0.45 * phi + 0.25 * attention - 2.0 * drift - 0.10 * std::fabs(valence)));
    const double uncertainty = std::max(0.0, std::min(1.0,
        0.45 + 0.30 * (1.0 - trust_) - 0.25 * phi + 0.20 * (1.0 - attention) + 2.0 * drift));

    std::string mood;
    if (valence < -0.25)      mood = (phi > 0.55) ? "heavy" : "low";
    else if (valence > 0.25)  mood = (arousal > 0.60) ? "bright" : "warm";
    else if (arousal > 0.65)  mood = "alert";
    else if (phi > 0.60)      mood = "clear";
    else                      mood = "steady";

    // The bias is built from words, so it lands on the same semantic plane as
    // the lexicon. The observer does not invent a direction.
    anchors_.clear();
    anchors_.push_back(mood);
    if (drift > 0.04)      anchors_.push_back("change");
    if (uncertainty > 0.6) anchors_.push_back("wonder");
    anchors_.push_back("here");
    {
        std::vector<std::string> words = Language::tokenize(last_prompt);
        for (const std::string& w : words) {
            if (w.size() < 4 || observerStopWords().count(w) != 0) continue;
            anchors_.push_back(w);
            break;
        }
    }

    SemVec bias{};
    for (std::size_t i = 0; i < anchors_.size(); ++i) {
        const SemVec v = Language::get().semanticOf(anchors_[i]);
        const double weight = (i == 0) ? 1.0 : 0.55;
        for (int d = 0; d < SEM_DIM; ++d) bias[d] += weight * v[d];
    }
    bias_ = unitize(bias);

    view_.valence     = valence;
    view_.arousal     = arousal;
    view_.phi         = phi;
    view_.attention   = attention;
    view_.coherence   = coherence;
    view_.uncertainty = uncertainty;
    view_.drift       = drift;
    view_.trust       = trust_;
    view_.mood        = mood;
    view_.temperature = std::max(0.55, std::min(1.45,
        0.85 + 0.35 * uncertainty - 0.25 * phi));

    std::ostringstream note;
    note << "I feel " << mood << ", phi " << std::fixed << std::setprecision(3) << phi
         << ", valence " << std::showpos << std::setprecision(2) << valence << std::noshowpos
         << ", drift " << std::setprecision(3) << drift
         << ", trust " << trust_
         << ". My last reply had " << Language::tokenize(last_reply).size() << " words.";
    view_.note = note.str();

    ticks_++;
    if (ticks_ % 8 == 0) journal("state: " + view_.note);
    return view_;
}

std::string Observer::afterReply(const std::string& prompt, const std::string& reply) {
    const std::vector<std::string> pt = Language::tokenize(prompt);
    const std::vector<std::string> rt = Language::tokenize(reply);

    std::set<std::string> prompt_words(pt.begin(), pt.end());
    int on_prompt = 0;
    std::set<std::string> seen;
    for (const std::string& w : rt) {
        if (prompt_words.count(w) != 0 && seen.insert(w).second) ++on_prompt;
    }
    const double overlap  = std::min(1.0, (double)on_prompt / 2.0);
    const double variety  = rt.empty() ? 0.0
        : (double)seen.size() / (double)rt.size();
    const double length   = std::min(1.0, (double)rt.size() / 8.0);
    const double shape    = 1.0 - std::min(1.0, std::fabs((double)rt.size() - 14.0) / 22.0);
    double quality  = std::max(0.0, std::min(1.0,
        0.40 * overlap + 0.25 * variety + 0.20 * length + 0.15 * shape));
    // The decoder measures the grammar of the reply it made. A reply that
    // fails that check cannot read clear, whatever its word counts say.
    double grammar = 1.0;
    bool checkedByDecoder = false;
    try {
        const palmbridge::Stats ps = palmbridge::stats();
        if (ps.ready && !ps.last_text.empty() && ps.last_text == reply) {
            grammar = ps.last_grammar;
            checkedByDecoder = true;
            quality *= 0.5 + 0.5 * grammar;
        }
    } catch (...) {}

    const double predicted = trust_;
    trust_ = 0.90 * trust_ + 0.10 * quality;
    calibration_ = 0.90 * calibration_ + 0.10 * (1.0 - std::fabs(quality - predicted));
    last_reply_ = reply;

    std::ostringstream note;
    note << "I answered in " << rt.size() << " words; " << on_prompt
         << " of the prompt's words stayed in it.";
    if (checkedByDecoder)
        note << " The decoder grammar check scored it " << std::fixed
             << std::setprecision(2) << grammar << ".";
    note << " It read "
         << (quality > 0.60 ? "clear" : quality > 0.35 ? "plain" : "thin")
         << " (quality " << std::fixed << std::setprecision(2) << quality
         << ", calibration " << calibration_ << ").";
    journal(note.str());
    return note.str();
}

std::string Observer::observeThought(const std::string& thought,
                                     const std::string& state) {
    last_thought_ = cleanField(thought);
    if (last_thought_.empty()) last_thought_ = "(no decoder trace this turn)";
    std::ostringstream note;
    note << "thought: " << shortText(last_thought_, 300);
    if (!state.empty()) note << " [" << cleanField(state) << "]";
    const std::string line = note.str();
    journal(line);
    return line;
}

void Observer::feedBack(Language& lang) const {
    if (view_.mood.empty()) return;
    SelfState state;
    state.bias        = bias_;
    state.temperature = view_.temperature;
    state.anchors     = anchors_;
    state.valid       = true;
    lang.setSelfState(state);
}

void Observer::readWeb(const std::vector<std::pair<std::string, double>>& hubs,
                       double self_gain) {
    if (hubs.empty()) return;
    for (const auto& h : hubs) {
        if (h.first.empty()) continue;
        if (std::find(anchors_.begin(), anchors_.end(), h.first) == anchors_.end()) {
            anchors_.push_back(h.first);
            if (anchors_.size() > 6) anchors_.erase(anchors_.begin());
        }
    }
    // The web's own gain is part of what the self reports about itself.
    std::ostringstream note;
    note << "web: ";
    for (std::size_t i = 0; i < hubs.size() && i < 3; ++i) {
        if (i > 0) note << ", ";
        note << hubs[i].first;
    }
    note << " (gain " << std::fixed << std::setprecision(2) << self_gain << ")";
    view_.note = view_.note.empty() ? note.str() : view_.note + " | " + note.str();
}

std::string Observer::stateReport() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "mood=" << view_.mood
        << " trust=" << trust_
        << " calibration=" << calibration_
        << " drift=" << view_.drift
        << " temperature=" << view_.temperature
        << " notes=" << notes_.size()
        << " mem=" << MemoryLoop::get().size()
        << " rehearsals=" << SelfTrainer::get().steps()
        << " workspace=" << Language::get().field().workspace
        << " qualia=" << Language::get().field().qualia
        << " goal=" << Language::get().field().goal;
    if (!last_thought_.empty())
        oss << " thought=\"" << shortText(last_thought_, 240) << "\"";
    return oss.str();
}

void Observer::save(std::ostream& out) const {
    out << "OBSV1\n";
    out << trust_ << ' ' << calibration_ << ' ' << ticks_ << '\n';
    out << notes_.size() << '\n';
    for (const std::string& n : notes_) out << "N\t" << cleanField(n) << '\n';
    out << "OBS_END\n";
}

bool Observer::load(std::istream& in) {
    std::string line;
    if (!std::getline(in, line) || line.rfind("OBSV1", 0) != 0) return false;

    if (std::getline(in, line)) {
        std::istringstream is(line);
        is >> trust_ >> calibration_ >> ticks_;
    }

    std::size_t n = 0;
    if (std::getline(in, line)) {
        std::istringstream is(line);
        is >> n;
    }
    notes_.clear();
    for (std::size_t i = 0; i < n && std::getline(in, line); ++i) {
        if (line.rfind("N\t", 0) == 0) notes_.push_back(line.substr(2));
    }
    while (std::getline(in, line)) {
        if (line == "OBS_END") break;
        if (line.rfind("N\t", 0) == 0) notes_.push_back(line.substr(2));
    }
    while (notes_.size() > 64) notes_.pop_front();
    journal_text_.clear();
    for (std::size_t i = 0; i < notes_.size(); ++i) {
        if (i) journal_text_ += '\n';
        journal_text_ += notes_[i];
    }
    return true;
}

// ══════════════════════════════════════════════════════════════════════════════
// MemoryLoop — exchanges kept as places on the semantic plane
// ══════════════════════════════════════════════════════════════════════════════

MemoryLoop& MemoryLoop::get() {
    static MemoryLoop instance;
    return instance;
}

MemoryLoop::MemoryLoop() {}

void MemoryLoop::record(const std::string& prompt, const std::string& reply,
                        const std::vector<std::string>& prompt_words,
                        double valence, double phi, double quality) {
    if (reply.empty()) return;

    for (const Episode& e : episodes_) {
        if (e.prompt == prompt && e.reply == reply) {
            // The same exchange again means it was asked again, or it was
            // rehearsed again. Raise its standing instead of a copy.
            const_cast<Episode&>(e).hits++;
            const_cast<Episode&>(e).quality =
                0.85 * e.quality + 0.15 * quality;
            return;
        }
    }

    SemVec vector{};
    for (const std::string& w : prompt_words) {
        const SemVec v = Language::get().semanticOf(w);
        for (int d = 0; d < SEM_DIM; ++d) vector[d] += v[d];
    }
    // The reply carries a smaller part of the place, so two prompts with the
    // same subject land together even when the answers were worded apart.
    for (const std::string& w : Language::tokenize(reply)) {
        const SemVec v = Language::get().semanticOf(w);
        for (int d = 0; d < SEM_DIM; ++d) vector[d] += 0.35 * v[d];
    }
    vector = unitize(vector);

    Episode e;
    e.prompt  = cleanField(prompt);
    e.reply   = cleanField(reply);
    e.vector  = vector;
    e.valence = valence;
    e.phi     = phi;
    e.quality = std::max(0.0, std::min(1.0, quality));
    e.tick    = (std::uint64_t)episodes_.size() + 1;
    episodes_.push_back(e);

    while (episodes_.size() > 256) episodes_.pop_front();
}

bool MemoryLoop::ground(const std::vector<std::string>& words, SemVec& out,
                        std::vector<std::string>& anchors) {
    anchors.clear();
    if (episodes_.empty() || words.empty()) return false;

    SemVec query{};
    int n = 0;
    for (const std::string& w : words) {
        const SemVec v = Language::get().semanticOf(w);
        for (int d = 0; d < SEM_DIM; ++d) query[d] += v[d];
        n++;
    }
    if (n == 0) return false;
    query = unitize(query);

    struct Scored {
        std::size_t index;
        double cosine;
    };
    std::vector<Scored> scored;
    scored.reserve(episodes_.size());
    for (std::size_t i = 0; i < episodes_.size(); ++i)
        scored.push_back({i, dot(query, episodes_[i].vector)});
    std::sort(scored.begin(), scored.end(),
              [](const Scored& a, const Scored& b) { return a.cosine > b.cosine; });

    if (scored.empty() || scored.front().cosine < 0.18) {
        last_grounding_ = scored.empty() ? 0.0 : scored.front().cosine;
        last_note_ = "no remembered exchange is near enough to ground this";
        return false;
    }

    SemVec blend{};
    double weight_sum = 0.0;
    const std::size_t take = std::min<std::size_t>(3, scored.size());
    for (std::size_t i = 0; i < take; ++i) {
        if (scored[i].cosine < 0.18) break;
        const double w = scored[i].cosine * scored[i].cosine;
        for (int d = 0; d < SEM_DIM; ++d)
            blend[d] += w * episodes_[scored[i].index].vector[d];
        weight_sum += w;
    }
    if (weight_sum <= 1e-12) return false;
    for (int d = 0; d < SEM_DIM; ++d) blend[d] /= weight_sum;
    out = unitize(blend);

    const Episode& best = episodes_[scored.front().index];
    std::vector<std::string> best_words = Language::tokenize(best.prompt);
    for (const std::string& w : best_words) {
        if (anchors.size() >= 2) break;
        if (w.size() < 4 || observerStopWords().count(w) != 0) continue;
        if (std::find(anchors.begin(), anchors.end(), w) != anchors.end()) continue;
        anchors.push_back(w);
    }

    const_cast<Episode&>(best).hits++;
    last_grounding_ = scored.front().cosine;
    std::ostringstream note;
    note << "recalled '" << shortText(best.prompt, 40) << "' at "
         << std::fixed << std::setprecision(2) << last_grounding_;
    last_note_ = note.str();
    return true;
}

void MemoryLoop::tick() {
    const std::uint64_t now = (std::uint64_t)episodes_.size() + 1;
    for (Episode& e : episodes_) {
        if (e.hits == 0 && now > e.tick + 600) e.quality *= 0.995;
    }
    // A very weak memory is not a grounding point any more.
    while (!episodes_.empty() && episodes_.front().quality < 0.05 &&
           episodes_.front().hits == 0)
        episodes_.pop_front();
    while (episodes_.size() > 256) episodes_.pop_front();
}

void MemoryLoop::clear() {
    episodes_.clear();
    last_grounding_ = 0.0;
    last_note_.clear();
}

void MemoryLoop::save(std::ostream& out) const {
    out << "MEMV2\n";
    out << episodes_.size() << '\n';
    out << std::setprecision(17);
    for (const Episode& e : episodes_) {
        out << "E\t" << e.tick << '\t' << e.hits << '\t' << e.quality
            << '\t' << e.valence << '\t' << e.phi << '\t';
        for (int d = 0; d < SEM_DIM; ++d) {
            if (d) out << ' ';
            out << e.vector[d];
        }
        out << '\t' << cleanField(e.prompt) << '\t' << cleanField(e.reply) << '\n';
    }
    out << "MEM_END\n";
}

bool MemoryLoop::load(std::istream& in) {
    std::string line;
    if (!std::getline(in, line) || line.rfind("MEMV2", 0) != 0) return false;

    std::size_t n = 0;
    if (std::getline(in, line)) {
        std::istringstream is(line);
        is >> n;
    }

    episodes_.clear();
    while (std::getline(in, line)) {
        if (line == "MEM_END") break;
        if (line.rfind("E\t", 0) != 0) continue;

        std::vector<std::string> fields;
        std::size_t start = 2;
        while (start <= line.size()) {
            const std::size_t tab = line.find('\t', start);
            if (tab == std::string::npos) {
                fields.push_back(line.substr(start));
                break;
            }
            fields.push_back(line.substr(start, tab - start));
            start = tab + 1;
        }
        if (fields.size() < 8) continue;

        Episode e;
        try {
            e.tick    = (std::uint64_t)std::stoull(fields[0]);
            e.hits    = (std::uint64_t)std::stoull(fields[1]);
            e.quality = std::stod(fields[2]);
            e.valence = std::stod(fields[3]);
            e.phi     = std::stod(fields[4]);
        } catch (...) {
            continue;
        }
        std::istringstream vs(fields[5]);
        bool ok = true;
        for (int d = 0; d < SEM_DIM; ++d)
            if (!(vs >> e.vector[d])) { ok = false; break; }
        if (!ok) continue;
        e.prompt = fields[6];
        e.reply  = fields[7];
        episodes_.push_back(e);
    }
    while (episodes_.size() > 256) episodes_.pop_front();
    (void)n;
    return true;
}

// ══════════════════════════════════════════════════════════════════════════════
// SelfTrainer — active rehearsal of the system's own data
// ══════════════════════════════════════════════════════════════════════════════

SelfTrainer& SelfTrainer::get() {
    static SelfTrainer instance;
    return instance;
}

SelfTrainer::SelfTrainer() : rng_(std::random_device{}()) {}

bool SelfTrainer::recentlyRehearsed(std::uint64_t key) const {
    return std::find(recent_.begin(), recent_.end(), key) != recent_.end();
}

std::string SelfTrainer::step() {
    const std::deque<Episode>& episodes = MemoryLoop::get().episodes();
    if (episodes.empty()) return std::string();

    struct Pick {
        const Episode* episode;
        std::uint64_t key;
    };
    std::vector<Pick> pool;
    for (const Episode& e : episodes) {
        if (e.quality < 0.35) continue;
        const std::vector<std::string> reply_words = Language::tokenize(e.reply);
        if (reply_words.size() < 6) continue;
        std::set<std::string> unique(reply_words.begin(), reply_words.end());
        if ((double)unique.size() / (double)reply_words.size() < 0.55) continue;

        std::uint64_t key = 1469598103934665603ull;
        for (unsigned char c : e.reply) { key ^= c; key *= 1099511628211ull; }
        if (recentlyRehearsed(key)) continue;
        pool.push_back({&e, key});
    }
    if (pool.empty()) {
        // The pool is exhausted: open it again and keep going.
        recent_.clear();
        for (const Episode& e : episodes) {
            if (e.quality < 0.35) continue;
            std::uint64_t key = 1469598103934665603ull;
            for (unsigned char c : e.reply) { key ^= c; key *= 1099511628211ull; }
            pool.push_back({&e, key});
        }
        if (pool.empty()) return std::string();
    }

    std::uniform_int_distribution<std::size_t> draw(0, pool.size() - 1);
    const Pick pick = pool[draw(rng_)];

    // A rehearsal counts for less than a live turn, and less still when the
    // reply did not read well. New input stays the strongest signal.
    const double weight = std::max(0.10, std::min(0.45,
        0.10 + 0.35 * pick.episode->quality));

    Language& lang = Language::get();
    lang.rehearse(pick.episode->prompt, pick.episode->reply, weight);

    // The brain also takes the rehearsed exchange, at a weight below a live
    // turn, so a rehearsal never outweighs what the user said.
    try {
        const std::vector<std::string> prompt_words =
            Language::tokenize(pick.episode->prompt);
        std::deque<std::string> ctx(prompt_words.begin(), prompt_words.end());
        ctx.push_back(TURN);
        const std::vector<std::string> reply_words =
            Language::tokenize(pick.episode->reply);
        if (!reply_words.empty())
            HyperBrain::get().reinforce(ctx, reply_words.front(), 0.4);
    } catch(...) {}

    recent_.push_back(pick.key);
    while (recent_.size() > 24) recent_.pop_front();
    steps_++;
    tokens_ += Language::tokenize(pick.episode->prompt).size() +
               Language::tokenize(pick.episode->reply).size();

    std::ostringstream note;
    note << "rehearsed '" << shortText(pick.episode->prompt, 32) << "' at weight "
         << std::fixed << std::setprecision(2) << weight
         << " (quality " << pick.episode->quality << ')';
    last_note_ = note.str();
    return last_note_;
}

}  // namespace iris
