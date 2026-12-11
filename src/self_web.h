// self_web.h — the self model wired to every token and every number
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// The self model is not a report at the end of a reply. It is part of the web
// that every other part of the system reads and writes:
//
//   * a token node ("t:word") is tied to the tokens that follow and precede
//     it, so the whole lexicon is one web, not one list,
//   * a self node ("self:trust", "self:mood:clear") is tied to the tokens of
//     the turn that produced it, and the tokens are tied back to it,
//   * a brain node ("brain:0", "brain:loss") is tied to the tokens of its own
//     domain, so a word always knows which part of the brain answers for it,
//   * a field node ("field:phi") is tied to the tokens the workspace holds,
//   * a memory node is tied to the words of the exchange it remembers.
//
// Every call writes both directions. A tie is one number, read the same way
// from either end.
#ifndef IRIS_SELF_WEB_H
#define IRIS_SELF_WEB_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "hyperbrain.h"
#include "introspection.h"
#include "iris_language.h"

namespace iris {

class SelfWeb {
public:
    static SelfWeb& get();

    // Tie two nodes. The tie runs both ways; a second call adds to it.
    void link(const std::string& a, const std::string& b, double weight);
    double tie(const std::string& a, const std::string& b) const;

    // ── The self model ─────────────────────────────────────────────────────
    // Read the self view into the web and tie it to this turn's words.
    void readSelf(const SelfView& view, const std::vector<std::string>& prompt,
                  const std::vector<std::string>& reply);
    // How strongly a token is tied to the self model, in [0, 1].
    double selfTie(const std::string& token) const;
    // The gain the brain takes from the self model.
    double selfGain() const;
    // The words the self model is closest to, strongest first.
    std::vector<std::pair<std::string, double>> selfWords(int n) const;

    // ── The brain ──────────────────────────────────────────────────────────
    // Every node of the graph enters the web with the tokens it answers for.
    void bindBrain(const std::vector<std::pair<std::string, std::vector<std::string>>>& domains);
    void readBrain(const BrainStats& stats);
    double brainTie(const std::string& token) const;

    // ── The field and memory ───────────────────────────────────────────────
    void readField(const CognitiveField& field);
    double fieldTie(const std::string& token) const;
    void readMemory(const std::string& prompt, const std::string& reply);

    // Everything the web says about one token, in [0, 1].
    double pull(const std::string& token) const;
    // What the web says about two tokens together: their own tie, then what
    // each of them carries from the self, the brain and the field.
    double payoff(const std::string& a, const std::string& b) const;

    void tick();
    std::string report() const;
    std::size_t nodeCount() const;
    std::size_t linkCount() const;
    std::vector<std::pair<std::string, double>> hubs(int n) const;

private:
    SelfWeb();

    struct Node {
        std::string kind;    // token, self, brain, field, memory
        double value = 0.0;  // for a data node: the number it stands for
        std::uint64_t reads = 0;
    };

    void put(const std::string& id, const std::string& kind, double value);
    double tieLocked(const std::string& a, const std::string& b) const;
    double pullLocked(const std::string& token) const;
    void linkLocked(const std::string& a, const std::string& b, double weight);
    void tieWordsTo(const std::string& node, const std::vector<std::string>& words, double w);
    void prune();
    std::string reportLocked() const;

    mutable std::mutex mutex_;
    std::map<std::string, Node> nodes_;
    // One entry per pair: the key is ordered, so the tie is symmetric.
    std::map<std::pair<std::string, std::string>, double> ties_;
    // The self words of the moment, strongest first.
    std::map<std::string, double> self_words_;
    // The data nodes of each kind, so a lookup reads a few nodes, not all of
    // them.
    std::vector<std::string> self_nodes_;
    std::vector<std::string> brain_nodes_;
    std::vector<std::string> field_nodes_;
    // What the web said about a token, kept until the web changes.
    mutable std::map<std::string, double> pull_cache_;
    double trust_ = 0.5;
    std::uint64_t turns_ = 0;
};

}  // namespace iris

#endif  // IRIS_SELF_WEB_H
