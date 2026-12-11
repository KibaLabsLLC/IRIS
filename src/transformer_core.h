// transformer_core.h — the I.R.I.S. arithmetic transformer
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// This is the arithmetic core the language uses to score what comes next:
//
//   * a word tokenizer that gives every token a RoPE phase, so the attention
//     reads order from rotations and not from a learned position table,
//   * 145 hidden layers, each with an attention branch and a feedforward
//     branch computed in parallel on the same input,
//   * 245 dense SwiGLU activation layers in total: 100 hidden layers carry
//     two, the other 45 carry one,
//   * semantic geometry: every token embedding is the word's 32-dimensional
//     semantic vector, and attention adds a semantic-plane term,
//   * semantic shape: the distribution of a vector across its bands and its
//     roughness are compared, and that shape score is part of the next-word
//     score.
//
// The deep stack is a fixed geometric map. The output head learns online from
// the transitions I.R.I.S. observes, so the prediction improves while it runs.
#ifndef IRIS_TRANSFORMER_CORE_H
#define IRIS_TRANSFORMER_CORE_H

#include <array>
#include <cstdint>
#include <deque>
#include <iosfwd>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "iris_language.h"

namespace iris {

// The shape of a vector: eight band energies, a radius, an angle, and a
// roughness. Two words with the same shape are used in the same way even
// when their exact vectors differ.
struct TransformerShape {
    std::array<double, 8> bands{};
    double radius = 0.0;
    double angle = 0.0;
    double roughness = 0.0;
};

struct TransformerStats {
    std::uint64_t forwards = 0;
    std::uint64_t attentionBranches = 0;
    std::uint64_t feedforwardBranches = 0;
    std::uint64_t denseActivations = 0;
    std::uint64_t learnSteps = 0;
    std::uint64_t cacheHits = 0;
    double lastForwardMs = 0.0;
};

// One token for the transformer. The cos/sin pairs are the RoPE rotations
// for this position.
struct RoPEToken {
    std::string word;
    int id = 0;
    int position = 0;
    SemVec embedding{};
    std::array<double, SEM_DIM / 2> cos{};
    std::array<double, SEM_DIM / 2> sin{};
    TransformerShape shape{};
};

class TransformerCore {
public:
    // The requested architecture.
    static constexpr int HIDDEN_LAYERS = 145;
    static constexpr int DENSE_ACTIVATION_LAYERS = 245;
    static constexpr int HEADS = 4;
    static constexpr int HEAD_DIM = SEM_DIM / HEADS;
    static constexpr int FFN_HIDDEN = 64;
    static constexpr int MAX_CONTEXT = 24;

    static TransformerCore& get();

    // Words to tokens, with a RoPE phase for every position.
    std::vector<RoPEToken> tokenize(const std::vector<std::string>& words) const;

    // The transformer reads the context once, then scores a candidate word
    // against the state it predicts. The score is in [0, 1].
    double score(const std::deque<std::string>& context, const std::string& word);

    // Online training of the output head from an observed transition.
    void learn(const std::vector<std::string>& context, const std::string& next);
    void learn(const std::deque<std::string>& context, const std::string& next);

    TransformerShape shapeOf(const std::string& word) const;
    TransformerStats stats() const;

    // The learned output head, kept in the state file so online learning
    // survives a restart.
    void save(std::ostream& out) const;
    bool load(std::istream& in);

private:
    static constexpr int MAT32 = SEM_DIM * SEM_DIM;
    static constexpr int MAT64 = FFN_HIDDEN * SEM_DIM;

    struct Mat32 { std::array<double, MAT32> w{}; };
    struct Mat64x32 { std::array<double, MAT64> w{}; };
    struct Mat32x64 { std::array<double, MAT64> w{}; };

    struct Head {
        Mat32 q, k, v;  // each used as HEAD_DIM x SEM_DIM
    };
    struct Layer {
        std::array<Head, HEADS> heads;
        Mat32 o;
        int ffn_start = 0;
        int ffn_count = 1;
    };
    struct FeedForward {
        Mat64x32 w1, w3;
        Mat32x64 w2;
    };
    struct Forward {
        SemVec state{};
        SemVec predicted{};
        TransformerShape shape{};
    };

    TransformerCore();
    void initWeights();

    SemVec attention(const SemVec& state, const std::vector<RoPEToken>& tokens,
                     int layer) const;
    SemVec feedforward(const SemVec& state, int layer) const;
    Forward forward(const std::vector<RoPEToken>& tokens);

    std::string cacheKey(const std::deque<std::string>& context) const;
    void clearCache();

    std::vector<Layer> layers_;
    std::vector<FeedForward> ffn_;
    Mat32 out_head_;

    mutable std::mutex mutex_;
    std::map<std::string, Forward> cache_;
    mutable TransformerStats stats_;
};

}  // namespace iris

#endif  // IRIS_TRANSFORMER_CORE_H
