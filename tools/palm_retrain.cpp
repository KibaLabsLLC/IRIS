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
//                [--scratch] [--lr-min 0.0002] [--unlikelihood 0.5]
//
// --scratch ignores --model: the vocabulary is rebuilt from the corpus and the
// weights start at random. With --lr-min the learning rate falls on a cosine
// curve from --lr to --lr-min across --seconds.
#include <algorithm>
#include <chrono>
#include <cmath>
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
    bool scratch = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--scratch" || a == "--scratch=1" || a == "--scratch=true") scratch = true;
    }
    const double lrMin = std::atof(argVal(argc, argv, "--lr-min", "0").c_str());
    const double ul = std::atof(argVal(argc, argv, "--unlikelihood", "0").c_str());

    palm::Model& model = palm::Model::get();
    auto log = [](const std::string& s) { std::printf("[corpus] %s\n", s.c_str()); };
    auto sentences = corpus::trainingSentences(log);
    if (scratch) {
        model.initFresh(sentences);
    } else if (!model.load(inPath)) {
        std::fprintf(stderr, "palm_retrain: cannot load %s\n", inPath.c_str());
        return 1;
    }
    model.setUnlikelihood(ul);
    const auto ms0 = model.stats();
    std::printf("palm_retrain: %s %s steps=%lld loss=%.4f vocab=%d lr=%.4f lr_min=%.4f "
                "unlikelihood=%.2f seconds=%.0f\n",
                scratch ? "scratch" : "model", scratch ? "(random init)" : inPath.c_str(),
                ms0.steps, ms0.loss, ms0.vocab, lr, lrMin, ul, seconds);
    std::fflush(stdout);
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
        const double frac = seconds > 0.0 ? std::min(1.0, elapsed / seconds) : 1.0;
        const double lrNow = lrMin > 0.0
                                 ? lrMin + (lr - lrMin) * 0.5 * (1.0 + std::cos(3.14159265358979 * frac))
                                 : lr;
        const auto& ids = enc[(std::size_t)(rng() % enc.size())];
        lossSum += model.trainStep(ids, lrNow);
        lossN++;
        steps++;
        if (std::chrono::duration<double>(now - lastReport).count() >= 20.0) {
            const auto st = model.stats();
            std::printf("  %5.0fs steps +%lld (total %lld) lr %.5f mean loss %.4f last %.4f\n",
                        elapsed, steps, st.steps, lrNow, lossSum / std::max(1, lossN), st.loss);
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
