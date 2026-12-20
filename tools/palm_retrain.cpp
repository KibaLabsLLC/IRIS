// palm_retrain.cpp — continue training a decoder checkpoint on the corpus.
//
// Used after tools/vocab_remap.cpp rebuilds the word table: the shared rows
// and hidden layers keep their weights, the new word rows learn on the new
// text. Saves the checkpoint every few seconds so a long run can be split
// into short commands.
//
// Usage:
//   palm_retrain [--model model/palm.bin] [--seconds 240] [--lr 0.0015]
//                [--seed 7] [--save-every 20] [--out FILE]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "corpus_boot.h"
#include "palm.h"

using namespace iris;

namespace {

std::string argVal(int argc, char** argv, const char* flag, const std::string& def) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == flag) return argv[i + 1];
    return def;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string inPath = argVal(argc, argv, "--model", "model/palm.bin");
    const std::string outPath = argVal(argc, argv, "--out", inPath);
    const double seconds = std::atof(argVal(argc, argv, "--seconds", "240").c_str());
    const double lr = std::atof(argVal(argc, argv, "--lr", "0.0015").c_str());
    const std::uint64_t seed =
        std::strtoull(argVal(argc, argv, "--seed", "7").c_str(), nullptr, 10);
    const double saveEvery = std::atof(argVal(argc, argv, "--save-every", "20").c_str());

    palm::Model& model = palm::Model::get();
    if (!model.load(inPath)) {
        std::fprintf(stderr, "palm_retrain: cannot load %s\n", inPath.c_str());
        return 1;
    }
    const auto ms0 = model.stats();
    std::printf("palm_retrain: model %s steps=%lld loss=%.4f vocab=%d lr=%.4f seconds=%.0f\n",
                inPath.c_str(), ms0.steps, ms0.loss, ms0.vocab, lr, seconds);
    std::fflush(stdout);

    auto log = [](const std::string& s) { std::printf("[corpus] %s\n", s.c_str()); };
    auto sentences = corpus::trainingSentences(log);
    const int unk = model.unkId();
    const int eos = model.eosId();
    const int V = model.vocabSize();
    std::vector<int> vocabCount((std::size_t)std::max(0, V), 0);
    for (int id = 0; id < V; ++id) vocabCount[(std::size_t)id] = id;
    std::vector<std::vector<int>> enc;
    enc.reserve(sentences.size());
    long long tokens = 0;
    for (const auto& s : sentences) {
        std::vector<int> ids;
        ids.reserve(s.size() + 1);
        // Keep unknown words as the <unk> token, exactly as the encoder in
        // palm.cpp does. Dropping them would teach the model to write glue
        // words without content.
        (void)unk;
        for (const auto& w : s) ids.push_back(model.idOf(w));
        if (ids.size() < 3) continue;
        ids.push_back(eos);
        tokens += (long long)ids.size();
        enc.push_back(std::move(ids));
    }
    if (enc.empty()) {
        std::fprintf(stderr, "palm_retrain: no usable sentences\n");
        return 1;
    }
    std::printf("palm_retrain: %zu sentences, %lld in-vocab tokens\n", enc.size(), tokens);
    std::fflush(stdout);

    std::mt19937_64 rng(seed);
    const auto start = std::chrono::steady_clock::now();
    auto lastSave = start;
    auto lastReport = start;
    long long steps = 0;
    double lossSum = 0.0;
    int lossN = 0;
    bool ok = true;
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - start).count();
        if (elapsed >= seconds) break;
        const auto& ids = enc[(std::size_t)(rng() % enc.size())];
        lossSum += model.trainStep(ids, lr);
        lossN++;
        steps++;
        if (std::chrono::duration<double>(now - lastReport).count() >= 20.0) {
            const auto st = model.stats();
            std::printf("  %5.0fs steps +%lld (total %lld) mean loss %.4f last %.4f\n",
                        elapsed, steps, st.steps, lossSum / std::max(1, lossN), st.loss);
            std::fflush(stdout);
            lossSum = 0.0;
            lossN = 0;
            lastReport = now;
        }
        if (saveEvery > 0.0 &&
            std::chrono::duration<double>(now - lastSave).count() >= saveEvery) {
            ok = model.save(outPath) && ok;
            lastSave = now;
        }
    }
    ok = model.save(outPath) && ok;
    const auto st = model.stats();
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("palm_retrain: done %lld steps in %.0fs (%.1f steps/s), total steps=%lld loss=%.4f saved=%s\n",
                steps, total, (double)steps / std::max(0.001, total), st.steps, st.loss,
                ok ? outPath.c_str() : "(FAILED)");
    return ok ? 0 : 1;
}
