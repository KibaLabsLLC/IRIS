// introspection.h — self-observation, memory grounding and active training
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// Three loops live here, all of them outside the language core so the core
// stays a pure predictor:
//
//   Observer   reads the state of the system (valence, arousal, phi,
//              attention, vocabulary) and gives it back to the language core
//              as a bias, a sampling temperature and a few anchor words.
//              It also reads every reply it produced and keeps a journal.
//
//   MemoryLoop keeps the exchanges as episodes with a place in the semantic
//              space. When a new prompt arrives, the loop finds the nearest
//              remembered exchanges and returns their vector, so memory acts
//              as a grounding point for the next reply.
//
//   SelfTrainer rehearses the system's own high-quality exchanges while it
//              runs. A rehearsal is weighted below a live user turn, so live
//              speech stays the strongest signal and the model does not
//              collapse into an echo of itself.
#ifndef IRIS_INTROSPECTION_H
#define IRIS_INTROSPECTION_H

#include <cstddef>
#include <cstdint>
#include <deque>
#include <iosfwd>
#include <random>
#include <string>
#include <vector>

#include "iris_language.h"

namespace iris {

// What the observer can see of the system at one moment, in its own words.
struct SelfView {
    double valence = 0.0;
    double arousal = 0.0;
    double phi = 0.0;
    double attention = 0.3;
    double coherence = 0.0;
    double uncertainty = 0.5;
    double drift = 0.0;       // how far the state moved from its own average
    double trust = 0.5;       // running estimate of how well replies read
    double temperature = 1.0;
    std::string mood;         // one word for the state
    std::string note;         // one line, written by the system
};

class Observer {
public:
    static Observer& get();

    // Read the host state and compare it with the observer's own average.
    // Call before a reply: feedBack() then passes the result to the core.
    SelfView observe(double valence, double arousal, double phi, double attention,
                     const std::string& last_prompt, const std::string& last_reply,
                     std::size_t lexicon, std::size_t learned);

    // Read the reply that was produced. Returns the line it wrote about it.
    std::string afterReply(const std::string& prompt, const std::string& reply);

    // Read the thought steps of the last reply and the state it ran in.
    // The line is journaled and reported with the other self facts.
    std::string observeThought(const std::string& thought, const std::string& state);

    // Hand the observer's read of the system back to the language core.
    void feedBack(Language& lang) const;

    // Read what the self web says: the words nearest the self model enter
    // the anchors, so the self model is pulled by its own web as much as it
    // pulls it.
    void readWeb(const std::vector<std::pair<std::string, double>>& hubs,
                 double self_gain);

    const SelfView& last() const { return view_; }
    const std::string& lastThought() const { return last_thought_; }
    const std::string& journal() const { return journal_text_; }
    std::string stateReport() const;

    void save(std::ostream& out) const;
    bool load(std::istream& in);

private:
    Observer();
    void journal(const std::string& line);

    SelfView view_;
    SemVec bias_{};
    std::vector<std::string> anchors_;
    std::deque<std::string> notes_;
    std::string journal_text_;
    SemVec ema_{};
    int ema_n_ = 0;
    double trust_ = 0.5;
    double calibration_ = 0.5;
    std::uint64_t ticks_ = 0;
    std::string last_reply_;
    std::string last_thought_;
};

// One remembered exchange, with the place it occupies in the semantic space.
struct Episode {
    std::string prompt;
    std::string reply;
    SemVec vector{};
    double valence = 0.0;
    double phi = 0.0;
    double quality = 0.5;
    std::uint64_t tick = 0;
    std::uint64_t hits = 0;
};

class MemoryLoop {
public:
    static MemoryLoop& get();

    // Keep one exchange. A repeated exchange is reinforced, not duplicated.
    void record(const std::string& prompt, const std::string& reply,
                const std::vector<std::string>& prompt_words,
                double valence, double phi, double quality);

    // Ground a new prompt on the nearest remembered exchanges.
    bool ground(const std::vector<std::string>& words, SemVec& out,
                std::vector<std::string>& anchors);

    // Age the loop: unused episodes fade, and the store stays bounded.
    void tick();

    void clear();

    std::size_t size() const { return episodes_.size(); }
    double lastGrounding() const { return last_grounding_; }
    const std::string& lastNote() const { return last_note_; }
    const std::deque<Episode>& episodes() const { return episodes_; }

    void save(std::ostream& out) const;
    bool load(std::istream& in);

private:
    MemoryLoop();

    std::deque<Episode> episodes_;
    double last_grounding_ = 0.0;
    std::string last_note_;
};

class SelfTrainer {
public:
    static SelfTrainer& get();

    // One rehearsal pass over a remembered high-quality exchange.
    // Returns a short note, or an empty string when there is nothing to do.
    std::string step();

    std::uint64_t steps() const { return steps_; }
    std::uint64_t rehearsedTokens() const { return tokens_; }
    const std::string& lastNote() const { return last_note_; }

private:
    SelfTrainer();
    bool recentlyRehearsed(std::uint64_t key) const;

    std::mt19937_64 rng_;
    std::deque<std::uint64_t> recent_;
    std::uint64_t steps_ = 0;
    std::uint64_t tokens_ = 0;
    std::string last_note_;
};

}  // namespace iris

#endif  // IRIS_INTROSPECTION_H
