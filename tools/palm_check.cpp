// palm_check.cpp — self-test for the PaLM-style decoder (not part of the app).
//
// Build:
//   g++ -std=c++23 -O2 -pthread -fopenmp -I src tools/palm_check.cpp /tmp/palm.o -o /tmp/palm_check
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "palm.h"

using namespace iris::palm;

int main() {
    // A small corpus from a text file, or a synthetic one when the corpus is absent.
    std::vector<std::vector<std::string>> sentences;
    const char* files[] = {"corpus/alice.txt", "corpus/gatsby.txt"};
    for (const char* path : files) {
        std::ifstream f(path);
        if (!f) continue;
        std::string line;
        int lines = 0;
        while (std::getline(f, line) && lines < 600) {
            auto w = Model::words(line);
            if (w.size() >= 4 && w.size() <= 60) {
                sentences.push_back(w);
                lines++;
            }
        }
        break;
    }
    if (sentences.empty()) {
        const char* base[] = {"the cat sat on the mat", "the dog ran in the park",
                              "a cat is an animal", "the animal ran fast",
                              "the man read a book", "a book is on the table"};
        for (int i = 0; i < 200; ++i) sentences.push_back(Model::words(base[i % 6]));
    }
    std::printf("sentences: %zu\n", sentences.size());

    auto& m = Model::get();
    auto log = [](const std::string& s) { std::printf("[log] %s\n", s.c_str()); };
    const auto t0 = std::chrono::steady_clock::now();
    m.boot(sentences, 5.0, log);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Stats st = m.stats();
    std::printf("boot %.2fs ready=%d trained=%d vocab=%d params=%lld steps=%lld tokens=%lld loss=%.4f ppl=%.2f\n",
                secs, (int)st.ready, (int)st.trained, st.vocab, st.params, st.steps, st.tokens,
                st.loss, st.ppl);

    // Logits.
    std::vector<int> prompt;
    for (const std::string& w : Model::words("alice was beginning to get very tired")) prompt.push_back(m.idOf(w));
    auto lg = m.logits(prompt);
    std::printf("logits size=%zu (vocab %d) finite=%d\n", lg.size(), m.vocabSize(),
                (int)std::all_of(lg.begin(), lg.end(), [](float v) { return std::isfinite(v); }));
    std::vector<int> order(lg.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                      [&](int a, int b) { return lg[(size_t)a] > lg[(size_t)b]; });
    std::printf("top5:");
    for (int i = 0; i < 5; ++i) std::printf(" %s(%.2f)", m.tokenOf(order[(size_t)i]).c_str(), lg[(size_t)order[(size_t)i]]);
    std::printf("\n");

    // Greedy sample 10 tokens.
    std::vector<int> seq = prompt;
    std::string sample;
    for (int i = 0; i < 10; ++i) {
        auto l = m.logits(seq);
        int best = (int)(std::max_element(l.begin(), l.end()) - l.begin());
        seq.push_back(best);
        sample += m.tokenOf(best) + " ";
    }
    std::printf("greedy 10: %s\n", sample.c_str());

    // Loss must fall on a fixed sentence across a few steps.
    std::vector<int> fixed;
    for (const std::string& w : Model::words("the cat sat on the mat and the dog ran fast"))
        fixed.push_back(m.idOf(w));
    fixed.push_back(m.eosId());
    double l0 = m.trainStep(fixed, 0.002);
    double l1 = 0;
    for (int i = 0; i < 5; ++i) l1 = m.trainStep(fixed, 0.002);
    std::printf("fixed-sentence loss: first=%.4f after6=%.4f fell=%d\n", l0, l1, (int)(l1 < l0));

    // Save / load round-trip.
    auto before = m.logits(prompt);
    bool saved = m.save("/tmp/palm_check.bin");
    auto loaded = m.load("/tmp/palm_check.bin");
    auto after = m.logits(prompt);
    double maxdiff = 0.0;
    for (size_t i = 0; i < before.size() && i < after.size(); ++i)
        maxdiff = std::max(maxdiff, (double)std::fabs(before[i] - after[i]));
    std::printf("save=%d load=%d maxdiff=%.6f\n", (int)saved, (int)loaded, maxdiff);

    bool ok = st.ready && st.vocab > 10 && lg.size() == (size_t)m.vocabSize() && l1 < l0 && saved &&
              loaded && maxdiff < 1e-4;
    std::printf("PALM_CHECK %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
