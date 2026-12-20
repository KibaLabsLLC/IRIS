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
#include <functional>
#include <string>
#include <vector>

#include "iris_language.h"

namespace iris {
namespace palmbridge {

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
    std::vector<std::string> last_derived;
    std::string last_trace;   // one line: why the kept attempt was kept
};

// Boot the semantic web and the decoder on the corpus sentences. Trains the
// decoder inside a time budget, then keeps training it in a background
// thread and saves it. Called once from main() after the corpus is loaded.
void boot(const std::vector<std::vector<std::string>>& sentences,
          const std::function<void(const std::string&)>& log = {});

bool ready();

// Produce a reply with the cycle above. Returns a plain English sentence.
std::string reply(const std::string& input, const CognitiveField& field,
                  const Percept& percept);

Stats stats();

// Stop the background trainer (shutdown).
void stop();
void save();

}  // namespace palmbridge
}  // namespace iris

#endif  // IRIS_PALM_BRIDGE_H
