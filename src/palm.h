// palm.h — a small PaLM-style decoder for I.R.I.S.
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// The block follows Chowdhery et al. 2022 (PaLM):
//   z = LN(x);  y = x + Attention(z) + MLP(z)      parallel branches
//   MLP = SwiGLU (Swish(uW1) * (uW3)) W2           d_ff = 4 * d_model
//   RoPE on queries and keys, causal mask, biases absent,
//   tied input/output embeddings, logits scaled by 1/sqrt(d_model).
//
// The model works on words (lower case, punctuation split), so every token
// is a word of the lexicon and of the semantic web. Training is time-budgeted
// and saved to model/palm.bin; a later boot resumes from it.
#ifndef IRIS_PALM_H
#define IRIS_PALM_H

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace iris {
namespace palm {

struct Config {
    int layers = 3;
    int d_model = 96;
    int heads = 4;
    int d_ff = 384;       // 4 * d_model
    int ctx = 64;         // context length
    int max_vocab = 4096; // words kept, top frequency
};

struct Stats {
    bool ready = false;       // a model can answer logits()
    bool trained = false;     // at least one training step happened or loaded
    bool loaded = false;      // came from model/palm.bin
    int vocab = 0;
    int layers = 0;
    int d_model = 0;
    int ctx = 0;
    long long params = 0;
    double loss = 0.0;        // last training loss (cross-entropy in nats)
    double ppl = 0.0;         // exp(loss)
    long long steps = 0;
    long long tokens = 0;
    double seconds = 0.0;     // training time spent so far
    double unlikelihood = 0.0;  // unlikelihood weight in use
};

class Model {
public:
    static Model& get();

    // Build the vocabulary from the sentences, load model/palm.bin when it
    // exists and matches, otherwise train for at most `seconds_budget`
    // seconds and save. After the call ready() is true when a model is usable.
    void boot(const std::vector<std::vector<std::string>>& sentences,
              double seconds_budget,
              const std::function<void(const std::string&)>& log = {});

    // Start from random weights on a fresh vocabulary built from the sentences.
    // No older checkpoint is read.
    void initFresh(const std::vector<std::vector<std::string>>& sentences);

    bool ready() const;

    // Tokenizer: lower case, words and punctuation as separate tokens.
    static std::vector<std::string> words(const std::string& text);

    // Vocabulary. idOf returns unkId() for a word that is not in the table.
    int idOf(const std::string& word) const;
    std::string tokenOf(int id) const;
    int vocabSize() const;
    int unkId() const;
    int eosId() const;
    int userTagId() const;   // "<user>"
    int irisTagId() const;   // "<iris>"

    // Next-token logits for the last position of `ids` (at most ctx tokens;
    // longer inputs are left-truncated). Size = vocabSize(). Thread-safe.
    std::vector<float> logits(const std::vector<int>& ids) const;

    // One training step over a token sequence (predicts ids[i+1] from ids[..i]).
    // Returns the mean cross-entropy loss over the predicted positions.
    double trainStep(const std::vector<int>& ids, double lr = 0.002);

    // Unlikelihood weight for training (Welleck et al. 2020): content tokens
    // already in the context get a loss term that pushes their probability
    // down. 0 turns it off; 0.2 to 1.0 is the useful range.
    void setUnlikelihood(double alpha);
    double unlikelihood() const;

    // Train on the sentences for at most `seconds` seconds, then save.
    void trainMore(const std::vector<std::vector<std::string>>& sentences,
                   double seconds,
                   const std::function<void(const std::string&)>& log = {});

    // Train a few steps on one short text (a user turn or a reply).
    void learn(const std::string& text, int steps = 2, double lr = 0.001);

    // Save/load weights + vocab + config. A file of another config is refused
    // (load returns false) and the model stays untrained.
    bool save(const std::string& path = "model/palm.bin") const;
    bool load(const std::string& path = "model/palm.bin");

    Stats stats() const;
    Config config() const;

private:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace palm
}  // namespace iris

#endif  // IRIS_PALM_H
