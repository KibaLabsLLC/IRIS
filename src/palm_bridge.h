// palm_bridge.h — the cognitive cycle that answers with the PaLM-style decoder
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// One turn:
//   1. parse      the prompt words become seeds in the semantic web
//   2. retrieve   spreading activation gives context words; the rule engine
//                 derives facts the prompt implies
//   3. propose    the transformer's logits over the next token, biased by the
//                 web (grounding), the prompt (answer bonus) and the substrate
//                 (workspace anchors, phi, qualia, curiosity, goals)
//   4. select     K attempts are drawn; the rule engine rejects contradictions
//                 and scores what each attempt grounds and answers
//   5. commit     the reply is returned; the caller returns the effect to
//                 the substrate through cognition::commit
#ifndef IRIS_PALM_BRIDGE_H
#define IRIS_PALM_BRIDGE_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "headspace.h"
#include "iris_language.h"

namespace iris {
namespace palmbridge {

// One step of the reply's thought process: what ran, and what it found.
struct ThoughtStep {
    std::string step;
    std::string note;
};

struct Stats {
    bool ready = false;
    bool web_built = false;
    int vocab = 0;
    int params = 0;
    double loss = 0.0;
    long long steps = 0;
    std::size_t web_nodes = 0;
    std::size_t web_edges = 0;
    std::size_t web_triples = 0;
    int last_attempts = 0;
    double last_quality = 0.0;
    int last_violations = 0;
    // Numbers for the kept attempt: usable for a fixed-prompt benchmark.
    bool last_valid = false;  // the kept attempt passed the gate and rules
    double last_lp = 0.0;     // mean decoder confidence over its tokens (0..1)
    double last_coverage = 0.0;  // share of prompt words the reply names
    double last_grounding = 0.0; // share of reply content words the web grounds
    double last_coherence = 0.0; // share of reply content words tied to the topic
    double last_grammar = 0.0;   // grammar score of the kept attempt (1 = clean)
    // The reply's tokens, each grounded at its home in the 3D Perlin world.
    std::vector<headspace::TokenGround> last_grounded;
    // Relation tokens written into the decoder context before the subject,
    // e.g. "is-a:animal"; empty when the prompt has no solid relations.
    std::vector<std::string> last_relation_tokens;
    // Claims from the depth-3 tree search (why/how/compare prompts only).
    bool last_tree_search = false;
    std::vector<std::string> last_tree;
    std::vector<std::string> last_derived;
    std::string last_trace;   // one line: why the kept attempt was kept
    std::string last_text;    // the reply text the numbers above belong to
    // The ordered steps of the last reply: parse, retrieve, scan, propose,
    // select, commit. Each note holds the numbers that step worked with.
    std::vector<ThoughtStep> last_thought;
    // The all-token scan: every decoder token is checked against the web and
    // the Perlin headspace before the reply is drawn.
    std::size_t preloaded_tokens = 0;       // tokens with a web node and a home
    std::size_t scan_tokens = 0;           // tokens scored in the last scan
    std::size_t scan_web_grounded = 0;     // tokens tied to the topic by the web
    std::size_t scan_headspace_grounded = 0;  // tokens grounded on the island
};

// Decoding knobs for the reply loop, so tools/reply_bench.cpp can measure
// fixes without a rebuild.
struct Tuning {
    double coherencePenalty = 6.0;    // logit penalty for an off-topic content word
    bool coherenceHard = false;       // never draw an off-topic content word
    double glueRepeatPenalty = 1.2;   // per-repeat cost for a glue word
    double fourgramPenalty = 4.0;     // cost for repeating a 4-gram of the reply
    double lookback = 0.0;            // drift penalty from the previous step (0 = off)
    double lookbackThreshold = 0.0;   // only penalise drift when step KL exceeds this
};
void setTuning(const Tuning& t);
Tuning tuning();

// Boot the semantic web and the decoder on the corpus sentences. Trains the
// decoder inside a time budget, then keeps training it in a background
// thread and saves it. Called once from main() after the corpus is loaded.
void boot(const std::vector<std::vector<std::string>>& sentences,
          const std::function<void(const std::string&)>& log = {});

bool ready();

// Produce a reply with the cycle above. Returns a plain English sentence.
// `seed` 0 picks a fresh seed from the clock. Any other value makes the reply
// reproducible for the same model, web and field (tools/reply_bench.cpp).
std::string reply(const std::string& input, const CognitiveField& field,
                  const Percept& percept, std::uint64_t seed = 0);

Stats stats();

// Stop the background trainer (shutdown).
void stop();
void save();

}  // namespace palmbridge
}  // namespace iris

#endif  // IRIS_PALM_BRIDGE_H
