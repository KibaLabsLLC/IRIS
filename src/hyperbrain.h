// hyperbrain.h — the growing RNN brain of I.R.I.S.
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// The reply is not scored by a transformer. It is scored by this brain and by
// geometric proximity:
//
//   * every neuron is a compute node. It holds its own recurrent cell: a
//     16-wide state, a recurrent matrix, input and output weights, and a
//     bias. It also owns a group of tokens (its domain) and a learned vector
//     for each token of that domain,
//   * the nodes are wired into one graph. A node reads the last state of the
//     nodes it is connected to, so the graph is an RNN whose state runs over
//     the sequence of words,
//   * the brain starts with six general nodes: thing, action, quality,
//     manner, link and other. That is the base for general reasoning,
//   * a new node is added every 25 seconds while I.R.I.S. runs. It takes the
//     far half of the domain with the worst error, so every new node owns a
//     domain specific to a group of tokens, and it trains on recent text,
//   * the cognitive substrate sets the gain of the graph: attention,
//     integrated information and certainty open it, and the language core
//     mixes its next-token score with geometric proximity.
//
// No sentence is stored. The next token is chosen from what the graph
// predicts and where the token sits in the semantic space.
#ifndef IRIS_HYPERBRAIN_H
#define IRIS_HYPERBRAIN_H

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "iris_language.h"

namespace iris {

// The width of the recurrent state of one node. The 2048-wide meaning of a
// word is projected into this width, so a node stays cheap.
constexpr int BRAIN_STATE = 16;

using BrainState = std::array<double, BRAIN_STATE>;

// One compute node: a recurrent cell, a domain of tokens and its wiring.
struct BrainNode {
    std::string domain;                        // the name of the token group
    std::vector<std::string> tokens;           // the tokens it answers for
    Plane centre;                              // where the group sits on the plane

    BrainState w_in{};                         // input weights
    std::array<double, BRAIN_STATE * BRAIN_STATE> w_rec{};  // recurrent matrix
    BrainState bias{};
    BrainState state{};                        // last activation
    std::map<std::string, BrainState> readout; // token -> output weights
    std::vector<std::pair<int, double>> edges; // (node, weight)

    double h = 0.0;                            // mean activation
    double error = 0.0;                        // running prediction error
    std::uint64_t updates = 0;
};

struct BrainStats {
    std::size_t nodes = 0;
    std::size_t synapses = 0;
    std::size_t domains = 0;
    std::size_t tokens = 0;
    std::uint64_t steps = 0;
    std::uint64_t positions = 0;
    int epochs = 0;
    double loss = 0.0;
    double seconds = 0.0;
};

class HyperBrain {
public:
    static HyperBrain& get();

    // Six general nodes, then deep training on the sentences. Each sentence
    // runs word by word through the graph: the recurrent state carries, and
    // every position trains the node that owns the next word.
    void boot(Language& lang, const std::vector<std::vector<std::string>>& sentences,
              int epochs, const std::function<void(const std::string&)>& log = {});

    // Add one node. The domain with the worst error is split in two along the
    // semantic plane, and the new node trains on the recent text. Called from
    // the tick every 25 seconds.
    bool grow(Language& lang);

    // How well a word fits after this context, in [0, 1].
    double score(const std::deque<std::string>& context, const std::string& word);

    // The substrate sets the gain of the graph before a reply.
    void setField(const CognitiveField& field);

    // The self model sets how much of the graph is heard. This is the wire
    // from the self model into the brain.
    void setSelfGain(double gain);
    double selfGain() const;

    // Every node with the tokens it answers for, so the web can tie each
    // token to the node that speaks for it.
    std::vector<std::pair<std::string, std::vector<std::string>>> nodeDomains() const;

    // Text that arrives after boot feeds the nodes that grow later.
    void observe(const std::vector<std::string>& tokens);

    // A word that was spoken is a small confirmation of the path that led to
    // it, so its output weights move up a little.
    void reinforce(const std::deque<std::string>& context, const std::string& word,
                   double strength);

    BrainStats stats() const;
    std::string report() const;

private:
    HyperBrain();

    BrainState projected(const std::string& word);      // 2048 -> 16
    BrainState contextVector(Language& lang,
                             const std::vector<std::string>& tokens, std::size_t at);
    void step(const BrainState& px, double gain);       // forward pass
    double trainAt(Language& lang, const std::vector<std::string>& tokens,
                   std::size_t at, std::mt19937_64& rng, double rate);
    void rebuildOwners();

    mutable std::mutex mutex_;
    std::vector<BrainNode> nodes_;
    std::map<std::string, int> owner_;         // token -> node index
    std::map<std::string, BrainState> proj_;   // word -> projected meaning
    std::array<std::array<double, SEM_DIM>, BRAIN_STATE> proj_w_{};

    std::deque<std::vector<std::string>> recent_;  // text the new nodes learn from
    CognitiveField field_{};
    double gain_ = 1.0;
    double self_gain_ = 1.0;
    bool booted_ = false;

    // One forward pass per context, not one per candidate word.
    std::string cache_key_;
    std::size_t cache_nodes_ = 0;
    BrainState cache_x_{};

    BrainStats stats_{};
};

}  // namespace iris

#endif  // IRIS_HYPERBRAIN_H
