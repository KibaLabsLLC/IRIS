// iris_language.h — I.R.I.S. language core
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// The language core of I.R.I.S. Words are grounded semantically:
//
//   1. SEMANTIC VECTORS — every word has a 32-dimensional vector built from
//      the words it appears beside (random indexing over its co-occurrence
//      distribution, weighted by pointwise mutual information). Two words
//      that keep the same company end up with vectors that point the same
//      way, so "warm" sits near "kind" without anyone writing that down.
//
//   2. A NEARBY VECTOR PLANE — the principal plane of those vectors becomes
//      the semantic plane. Every token is grounded to its nearest point on
//      that plane (with a small residual kept for depth), so words can be
//      compared by where they sit on the plane. A word that is new to the
//      system lands next to the words it arrived with.
//
//   3. A CONTEXT WINDOW — every word also carries which words come next to
//      it. The next word is chosen by the probability that it follows the
//      last words of the window, blended with how near its place on the
//      plane is to the place the sentence is heading for.
//
// Language is English, and new words are learned from user input.
//
// The engine is a singleton and is not thread-safe: the host drives it from
// a single conversation thread (the TUI loop or the HTTP request handler).
#ifndef IRIS_LANGUAGE_H
#define IRIS_LANGUAGE_H

#include <array>
#include <cstdint>
#include <deque>
#include <set>
#include <functional>
#include <istream>
#include <map>
#include <mutex>
#include <ostream>
#include <random>
#include <string>
#include <vector>

namespace iris {

// Semantic vector resolution.
constexpr int SEM_DIM = 2048;

// How many words of history the engine holds and conditions on.
constexpr int CONTEXT_WINDOW = 1024;

// How far either side of a word its neighbours are counted.
constexpr int COOC_WINDOW = 4;

// Separates a user turn from an I.R.I.S. turn in the transition statistics.
// It is never spoken.
extern const char* const TURN;

using SemVec = std::array<double, SEM_DIM>;

// A place on the semantic plane.
struct Plane {
    double x = 0.0;
    double y = 0.0;
};

// One word of the lexicon.
struct Word {
    std::string text;

    // The word in the semantic space, and its place on the plane.
    SemVec sem{};
    Plane  plane;

    // Which words this one appears beside, and how often.
    std::map<std::string, double> neighbours;
    double neighbour_total = 0.0;

    std::uint64_t count     = 0;  // times the word was observed
    std::uint64_t from_user = 0;  // times it arrived in user input
    bool          seed       = false;  // shipped with the system
};

// The state I.R.I.S. is in when it speaks. Pulls the aim of the sentence.
struct Percept {
    double valence   = 0.0;  // [-1, 1]
    double arousal   = 0.0;  // [0, 1]
    double phi       = 0.0;  // [0, 1] integrated information
    double attention = 0.3;  // [0, 1]
};

// The cognitive substrate, read into one set of numbers. Every language
// pathway reads this field before it acts, and every reply writes its effect
// back into the substrate it came from.
struct CognitiveField {
    double valence = 0.0;         // feeling, [-1, 1]
    double arousal = 0.0;         // energy, [0, 1]
    double phi = 0.0;             // integrated information, [0, 1]
    double attention = 0.3;       // [0, 1]
    double workspace = 0.0;       // how much the global workspace holds, [0, 1]
    double qualia = 0.0;          // strength of the current experience, [0, 1]
    double certainty = 0.5;       // [0, 1]
    double goal = 0.0;            // pressure of the strongest open goal, [0, 1]
    double trust = 0.5;           // self-trust and calibration, [0, 1]
    double memory = 0.0;          // how much memory is in play, [0, 1]
    double prediction_error = 0.0;
    double curiosity = 0.5;
    double dominance = 0.5;
    std::vector<std::string> anchors;  // tokens active in the workspace
    bool valid = false;
};

// What a reply did, so the host can write it back into the substrate.
struct ReplyEffect {
    std::string prompt;
    std::string reply;
    std::vector<std::string> words;
    std::vector<std::string> prompt_words;
    double quality = 0.0;
    double coverage = 0.0;
    double flow = 0.0;
    double temperature = 1.0;
    double valence = 0.0;
    int attempts = 0;
    bool valid = false;
};

// A memory hook: given the words of a prompt, give the place on the plane
// that similar remembered exchanges occupy, and the words that carry it.
// Returning false means "no memory applies".
using MemoryGrounder = std::function<bool(const std::vector<std::string>&,
                                          SemVec&, std::vector<std::string>&)>;

// A next-word scorer from the RNN brain: given the context, return how well
// a candidate fits what the growing graph predicts, in [0, 1].
using TokenScorer = std::function<double(const std::deque<std::string>&,
                                         const std::string&)>;

// The observer's read of the system, fed back into the next reply.
struct SelfState {
    SemVec bias{};                 // where the self pulls the sentence
    double temperature = 1.0;      // how far the sampler may wander
    std::vector<std::string> anchors;  // words the observer wants in play
    bool valid = false;
};

// One word that was considered for the next position.
struct Candidate {
    std::string word;
    double semantic = 0.0;  // proximity on the semantic plane
    double cosine   = 0.0;  // angle in the full semantic space
    double context  = 0.0;  // probability of following the context window
    double topic    = 0.0;  // association with the words of the prompt
    double prior    = 0.0;  // how much the word is used at all
    double score    = 0.0;
};

// How one word was chosen, in the system's own words.
struct ReasonStep {
    std::string word;
    std::string why;
    double score = 0.0;
};

// Where the prompts that opened with a word sit on the plane.
struct StartTrace {
    Plane         plane;
    std::uint64_t n = 0;
};

class Language {
public:
    // A hook into the rest of the system: given a word, fill its semantic
    // vector from the system's own embedding. Returning false means "no
    // grounding available", and the engine grounds the word from its
    // neighbours alone.
    using Grounder = std::function<bool(const std::string&, SemVec&)>;

    static Language& get();

    // Load the English seed lexicon, seed turns and seed text, then ground
    // every token. Safe to call more than once.
    void boot();

    // The host may ground word vectors in its own semantic space. Set once,
    // before boot, if at all.
    void setGrounder(Grounder g);

    // The host may give the engine a memory to ground a prompt on, and the
    // observer's read of the system to bias the next reply. Both are
    // optional; unset hooks leave the engine unchanged.
    void setMemoryGrounder(MemoryGrounder g);
    void setSelfState(const SelfState& state);
    void setTokenScorer(TokenScorer g);

    // The self web: what the web says about two tokens together, in [0, 1].
    using WebScorer = std::function<double(const std::string&, const std::string&)>;
    void setWebScorer(WebScorer g);
    // Every word tied to its strongest followers, so the host can build one
    // web over the whole lexicon.
    void forEachLink(
        const std::function<void(const std::string&, const std::string&, double)>& fn) const;
    // Every token tied to the token nearest it in meaning, so no word stands
    // outside the self web.
    void forEachNearestToken(
        int sample,
        const std::function<void(const std::string&, const std::string&, double)>& fn) const;

    // The substrate is read into the language before a reply, and the reply
    // reports its effect back to the host after one.
    void setCognitiveField(const CognitiveField& field);
    const CognitiveField& field() const { return field_; }
    const ReplyEffect& lastEffect() const { return effect_; }

    // The lexical signature of a spelling: a deterministic unit vector that
    // makes two different spellings different before either is grounded.
    static SemVec semanticFromSpelling(const std::string& word);

    // The semantic vector of a word, and its place on the plane.
    SemVec semanticOf(const std::string& word) const;
    Plane  planeOf(const std::string& word) const;

    // Fast reads for the brain: a pointer into the lexicon, and the class of
    // a word as a plain group name.
    const SemVec* semanticPtr(const std::string& word) const;
    const Plane*  planePtr(const std::string& word) const;
    double        frequencyOf(const std::string& word) const;
    std::string   wordClass(const std::string& word) const;
    std::vector<std::string> allWords() const;

    // The vector for a place on the plane.
    SemVec semanticPoint(const Plane& place) const;

    // Learn from a piece of text. User text is marked so new words can be
    // counted as learned from the user.
    void observe(const std::string& text, bool from_user);

    // Learn a completed exchange: the transition from the prompt into the
    // reply, and the reply itself.
    void observeTurn(const std::string& prompt, const std::string& reply);

    // Active training on the system's own data. A rehearsal adds the
    // transitions of a reply it produced, at a weight below one user turn,
    // so live speech stays the strongest signal.
    void rehearse(const std::string& prompt, const std::string& reply,
                  double weight = 0.35);

    // Produce an English reply to an input, given the current percept.
    std::string respond(const std::string& input, const Percept& percept);

    // Say one sentence built from the state alone, with no input. Used when
    // there is nothing to answer, never from a stored sentence.
    std::string speak(const Percept& percept);

    // Rank the plausible words for the position after `context`, given the
    // semantic target the sentence is heading for. Exposed for inspection.
    std::vector<Candidate> rank(const std::deque<std::string>& context,
                                const SemVec& target,
                                int limit = 10) const;

    // Persistence. save/load are line-oriented and match each other.
    void save(std::ostream& out) const;
    bool load(std::istream& in);

    // Introspection for the TUI and the API.
    std::size_t lexiconSize() const { return words_.size(); }
    std::size_t transitionCount() const;
    std::size_t learnedWordCount() const;
    double      planeSigma() const { return plane_sigma_; }
    const std::string& lastPlan() const { return last_plan_; }
    const std::string& lastReply() const { return last_reply_; }

    // The self-reasoning of the last reply: one step per token, one note per
    // sentence, and one line that says why the kept attempt was kept.
    const std::vector<ReasonStep>& lastTokenReasoning() const { return token_reasoning_; }
    const std::vector<std::string>& lastSentenceReasoning() const { return sentence_reasoning_; }
    const std::string& lastReasoningSummary() const { return reasoning_summary_; }

    static std::vector<std::string> tokenize(const std::string& text);

private:
    Language();

    void seedLexicon();
    void seedDialogue(const std::string& prompt, const std::string& reply);
    void seedText(const std::string& text);

    void   linkTurn(const std::string& prompt, const std::string& reply);
    void   learnDefinition(const std::string& text);
    Word&  touch(const std::string& word, bool from_user);

    // Grounding.
    void   ensureVectors();
    void   buildPlane();
    void   placeWord(Word& w);
    SemVec contextVector(const Word& w) const;
    static SemVec hashVector(const std::string& token);

    // Prediction.
    double contextProbability(const std::string& word,
                              const std::deque<std::string>& context) const;
    double endProbability(const std::string& word) const;
    double proximity(const Plane& a, const Plane& b) const;
    SemVec stateVector(const Percept& percept) const;

    std::string realize(const std::vector<std::vector<std::string>>& sentences) const;

    // One composition attempt: a reply in sentences, and how well it reads.
    struct Attempt {
        std::vector<std::vector<std::string>> sentences;
        std::vector<ReasonStep> token_steps;
        std::vector<std::string> sentence_steps;
        double quality = -1e9;
        double coverage = 0.0;
        double flow = 0.0;
        double temperature = 1.0;
        std::string plan;
    };
    // The generator: one word at a time, from geometry, the transitions and
    // the growing brain. No slot is filled and no sentence pattern is used.
    Attempt generate(const std::deque<std::string>& open_context,
                    const SemVec& aim, int target_len,
                    const Percept& percept);

    std::map<std::string, Word> words_;
    std::map<std::string, double> unigram_;
    double unigram_total_ = 0.0;   // kept in step with unigram_, read often

    // next1_["you"]["are"] — how often "are" directly followed "you"
    std::map<std::string, std::map<std::string, double>> next1_;
    // next2_["how are"]["you"] — how often "you" followed "how are"
    std::map<std::string, std::map<std::string, double>> next2_;

    std::map<std::string, StartTrace> starts_;
    std::map<std::string, std::string> definitions_;
    std::map<std::string, double> ends_;  // words that ended a sentence

    // Which reply words appeared with which input words. This is what keeps a
    // long answer on its subject.
    std::map<std::string, std::map<std::string, double>> reply_topic_;
    std::vector<std::string> focus_;  // the input words being answered
    // The words of this turn's input alone, without memory or observer
    // anchors. Every one of them must get an answer.
    std::vector<std::string> answer_words_;
    // The subject the question asks about. The reply has to speak about it.
    std::string topic_;

    // The semantic plane: two orthonormal directions and the spread of the
    // tokens around the centre of the plane.
    SemVec plane_e1_{};
    SemVec plane_e2_{};
    double plane_sigma_ = 0.5;

    double cooc_total_ = 0.0;

    Grounder      grounder_;
    MemoryGrounder memory_;
    SelfState     self_;
    TokenScorer   token_scorer_;
    WebScorer     web_scorer_;
    CognitiveField field_;
    ReplyEffect    effect_;
    std::mt19937_64 rng_;
    // The host drives the engine from the screen loop and the HTTP handler.
    // One lock keeps a reply whole while either of them speaks.
    mutable std::recursive_mutex mutex_;
    std::string   last_plan_;
    std::string   last_reply_;
    std::vector<ReasonStep> token_reasoning_;
    std::vector<std::string> sentence_reasoning_;
    std::string   reasoning_summary_;
    bool          booted_ = false;
    bool          vectors_dirty_ = true;
    // The first build grounds every word. After that only the words that just
    // arrived are grounded again, so a turn does not re-read the whole
    // dictionary.
    bool          full_vectors_ = false;
    bool          seeding_ = false;
    std::vector<std::string> fresh_words_;
    // Nouns the last few replies used as filler, so a new reply does not
    // repeat them turn after turn.
    std::deque<std::string> recent_subjects_;
    // Trigrams of the last replies. A phrase the model just used is not said
    // again, so the search leaves the most likely rut.
    std::set<std::string> recent_trigrams_;
};

// Convenience: the one language system.
inline Language& language() { return Language::get(); }

}  // namespace iris

#endif  // IRIS_LANGUAGE_H
