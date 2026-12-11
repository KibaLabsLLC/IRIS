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
//   * 128 dense ReLU activation layers, one on each of the first 128 hidden
//     layers, so 373 dense layers run in total,
//   * every dense layer is about 128k weights wide (SwiGLU 1360, ReLU 2048),
//   * semantic geometry: every token embedding is the word's 2048-dimensional
//     semantic vector, projected into the 32-wide working state, and attention
//     adds a semantic-plane term,
//   * semantic shape: the distribution of a vector across its bands and its
//     roughness are compared, and that shape score is part of the next-word
//     score,
//   * a 1024-token context window (CONTEXT_WINDOW in iris_language.h).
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
    std::uint64_t reluActivations = 0;
    std::uint64_t learnSteps = 0;
    std::uint64_t cacheHits = 0;
    double lastForwardMs = 0.0;
};

// The transformer works in a 32-wide state. Word vectors are 2048 wide
// (SEM_DIM); a fixed projection connects the two, so the 145 layers stay
// affordable on one machine.
constexpr int TRANSFORMER_DIM = 32;

// One token for the transformer. The cos/sin pairs are the RoPE rotations
// for this position.
struct RoPEToken {
    std::string word;
    int id = 0;
    int position = 0;
    SemVec embedding{};
    std::array<double, TRANSFORMER_DIM> model{};
    std::array<double, TRANSFORMER_DIM / 2> cos{};
    std::array<double, TRANSFORMER_DIM / 2> sin{};
    TransformerShape shape{};
};

class TransformerCore {
public:
    // The requested architecture.
    static constexpr int HIDDEN_LAYERS = 145;
    static constexpr int SWIGLU_LAYERS = 245;
    static constexpr int RELU_LAYERS = 128;
    static constexpr int DENSE_ACTIVATION_LAYERS = SWIGLU_LAYERS + RELU_LAYERS;
    static constexpr int HEADS = 4;
    static constexpr int HEAD_DIM = TRANSFORMER_DIM / HEADS;
    // Each dense layer holds about 128k weights:
    //   SwiGLU: 3 x 32 x 1360 = 130,560
    //   ReLU:   2 x 32 x 2048 = 131,072
    static constexpr int SWIGLU_HIDDEN = 1360;
    static constexpr int RELU_HIDDEN = 2048;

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

    // The cognitive substrate sets how much meaning and shape count in a
    // score, and how fast the output head learns from what it said.
    void setCognition(double phi, double valence, double trust, double surprise);

    // The learned output head, kept in the state file so online learning
    // survives a restart.
    void save(std::ostream& out) const;
    bool load(std::istream& in);

private:
    static constexpr int MAT32 = TRANSFORMER_DIM * TRANSFORMER_DIM;
    static constexpr int MAT_SWIGLU = SWIGLU_HIDDEN * TRANSFORMER_DIM;
    static constexpr int MAT_RELU = RELU_HIDDEN * TRANSFORMER_DIM;
    static constexpr int MAT_PROJ = SEM_DIM * TRANSFORMER_DIM;

    struct Mat32 { std::array<double, MAT32> w{}; };
    struct MatSwiGLU { std::array<double, MAT_SWIGLU> w{}; };
    struct MatRelu { std::array<double, MAT_RELU> w{}; };
    struct MatProj { std::array<double, MAT_PROJ> w{}; };

    struct Head {
        Mat32 q, k, v;  // each used as HEAD_DIM x SEM_DIM
    };
    struct Layer {
        std::array<Head, HEADS> heads;
        Mat32 o;
        int ffn_start = 0;
        int ffn_count = 1;
        int relu_start = 0;
        int relu_count = 0;
    };
    struct FeedForward {
        MatSwiGLU w1, w3, w2;
    };
    struct ReluLayer {
        MatRelu w1, w2;
    };
    struct Forward {
        std::array<double, TRANSFORMER_DIM> state{};
        SemVec predicted{};
        TransformerShape shape{};
    };

    TransformerCore();
    void initWeights();

    std::array<double, TRANSFORMER_DIM> project(const SemVec& embedding) const;
    std::array<double, TRANSFORMER_DIM> attention(
        const std::array<double, TRANSFORMER_DIM>& state,
        const std::vector<RoPEToken>& tokens, int layer) const;
    std::array<double, TRANSFORMER_DIM> feedforward(
        const std::array<double, TRANSFORMER_DIM>& state, int layer) const;
    Forward forward(const std::vector<RoPEToken>& tokens);

    std::string cacheKey(const std::deque<std::string>& context) const;
    void clearCache();

    std::vector<Layer> layers_;
    std::vector<FeedForward> ffn_;
    std::vector<ReluLayer> relu_;
    MatProj proj_;
    MatProj out_head_;

    mutable std::mutex mutex_;
    // The last read of the substrate, held as gains for scoring and learning.
    double cog_phi_ = 0.5;
    double cog_valence_ = 0.0;
    double cog_trust_ = 0.5;
    double cog_surprise_ = 0.0;
    std::map<std::string, Forward> cache_;
    mutable TransformerStats stats_;
};

}  // namespace iris

#endif  // IRIS_TRANSFORMER_CORE_H
