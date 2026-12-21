// semantic_web.h — a typed web of meaning, and reasoning over it
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// Every token is a node. Edges are typed and directed:
//   next      how often b followed a in the corpus
//   near      words that keep the same company (distributional similarity)
//   is-a      a kind of (pattern-extracted from text)
//   part-of   a part of
//   cause     brings about
//   antonym   the opposite of
//   svo       subject-verb-object triples
//
// On top of the graph sit: personalised PageRank for grounding a context,
// a small rule engine (symmetry, transitivity, derived facts), and
// vector-symbolic binding (roles and fillers as vectors: SUBJ, REL, OBJ).
#ifndef IRIS_SEMANTIC_WEB_H
#define IRIS_SEMANTIC_WEB_H

#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace iris {
namespace semweb {

struct Triple {
    std::string subject;
    std::string relation;   // "is-a", "part-of", "antonym", "cause", "svo", "next", "near"
    std::string object;
    double confidence = 0.5;
    std::string source;     // "corpus", "pattern", "user", "derived"
};

// One claim reached by the tree search: a chain of rule steps that starts at
// a prompt word (the subject) and ends at `object` after `depth` steps.
struct Claim {
    std::string subject;    // prompt word the chain starts from
    std::string relation;   // relation of the last step
    std::string object;     // word the chain reaches
    int depth = 1;          // number of rule steps (1..3)
    double confidence = 0.0;  // weakest edge on the chain
    std::string path;       // readable chain, e.g. "man is-a money is-a matter"
};

struct Stats {
    bool built = false;
    std::size_t nodes = 0;
    std::size_t edges = 0;
    std::size_t triples = 0;
    std::size_t rules = 0;
};

class Web {
public:
    static Web& get();

    // Build the typed graph from corpus sentences: next/near edges from
    // counts, and pattern-extracted is-a, part-of, cause, antonym and svo
    // triples. Safe to call again (it adds). Log lines go to `log`.
    void build(const std::vector<std::vector<std::string>>& sentences,
               const std::function<void(const std::string&)>& log = {});

    // Learn from a user text: new nodes, new pattern triples.
    void learn(const std::string& text);

    // Preload every token of a vocabulary as a node, even when the corpus
    // never used it. Returns the number of new nodes.
    std::size_t preload(const std::vector<std::string>& tokens);

    // True when the word is a node of the web.
    bool contains(const std::string& word) const;

    // Personalised PageRank from the seed words over the typed graph.
    // Returns reached words with their mass, strongest first.
    std::vector<std::pair<std::string, double>>
    spread(const std::vector<std::string>& seeds, int steps = 3, int topK = 16) const;

    // Direct neighbours of a word, any relation, strongest first.
    std::vector<std::pair<std::string, double>> neighbours(const std::string& word,
                                                           int topK = 8) const;

    // Relations of a word as short context tokens, e.g. "is-a:animal",
    // "part-of:tail", "antonym:cold". At most maxTokens.
    std::vector<std::string> relationTokens(const std::string& word, int maxTokens = 6) const;

    // Triples that mention a word.
    std::vector<Triple> lookup(const std::string& word, int max = 12) const;

    // Rule engine: is (a relation b) supported? Symmetric for "near" and
    // "antonym"; transitive for "is-a" and "part-of"; a proof chain is written
    // to `chain` when given (e.g. {"cat", "is-a", "pet", "is-a", "animal"}).
    bool prove(const std::string& a, const std::string& relation, const std::string& b,
               std::vector<std::string>* chain = nullptr, int maxHops = 3) const;

    // Facts the prompt words imply by the rules, readable, e.g.
    // "cat is-a animal (2 hops)". Bounded by maxDerived.
    std::vector<std::string> derive(const std::vector<std::string>& promptWords,
                                    int maxDerived = 8) const;

    // Depth-bounded tree search over derived claims. Every node is a claim
    // (word, relation, next word) reached from a prompt word. A step is kept
    // only when the rule engine proves the edge (a solid fact) and the next
    // word is not already on the path; a rejected step is counted in `pruned`.
    // Depth is capped at 3 (maxDepth is clamped to 1..3). Strongest chains
    // first, at most maxClaims claims.
    std::vector<Claim> deriveTree(const std::vector<std::string>& promptWords,
                                  int maxDepth = 3, int maxClaims = 12,
                                  int* pruned = nullptr) const;

    // A grounded vector for a context: spread mass mixed with word identity
    // hashes. Unit length, `dim` floats. Deterministic.
    std::vector<float> ground(const std::vector<std::string>& seeds, int dim = 64) const;

    // Does the reply contradict the graph? True when a sentence places two
    // antonyms in the same subject-predicate position, e.g. "hot is cold" or
    // "a cat is not an animal". Counts the violations in `violations`.
    bool contradicts(const std::vector<std::string>& replyWords, int* violations = nullptr) const;

    // Vector-symbolic binding, dim is a power of two (64..1024).
    //   bind(role, word): circular convolution of their hashed vectors.
    //   bundle(items): sum, then unit length.
    //   unbind(role, vec, candidates): inverse bind, nearest candidate.
    //   encodeTriple: bundle(bind(SUBJ,s), bind(REL,rel), bind(OBJ,o)).
    static std::vector<float> bind(const std::string& role, const std::string& word,
                                   int dim = 256);
    static std::vector<float> bundle(const std::vector<std::vector<float>>& items);
    static std::string unbind(const std::string& role, const std::vector<float>& vec,
                              const std::vector<std::string>& candidates, int dim = 256);
    static std::vector<float> encodeTriple(const std::string& s, const std::string& rel,
                                           const std::string& o, int dim = 256);

    Stats stats() const;

    // One readable line about a word for the API, or "" when unknown.
    std::string snapshot(const std::string& word) const;
};

}  // namespace semweb
}  // namespace iris

#endif  // IRIS_SEMANTIC_WEB_H
