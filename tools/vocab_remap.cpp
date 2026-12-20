// vocab_remap.cpp — rebuild the decoder vocabulary from the current corpus and
// carry a trained model over to it.
//
// The saved model file carries its own word table. When the corpus grows, new
// words enter the top-4096 table. This tool builds that table from the
// sentences the boot uses, copies the trained rows of shared words and all
// hidden layers, gives the new words fresh small weights, and writes a model
// file that continues training on the new text.
//
// Usage:
//   vocab_remap [--in model/palm.bin] [--out /tmp/palm_remap.bin]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "corpus_boot.h"
#include "palm.h"

using namespace iris;

namespace {

std::string lowerAscii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}

std::string argVal(int argc, char** argv, const char* flag, const std::string& def) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == flag) return argv[i + 1];
    return def;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string inPath = argVal(argc, argv, "--in", "model/palm.bin");
    const std::string outPath = argVal(argc, argv, "--out", "/tmp/palm_remap.bin");

    std::ifstream in(inPath, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "vocab_remap: cannot read %s\n", inPath.c_str());
        return 1;
    }
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "IRISPALM", 8) != 0) {
        std::fprintf(stderr, "vocab_remap: %s is not an IRIS decoder file\n", inPath.c_str());
        return 1;
    }
    int version = 0;
    in.read((char*)&version, sizeof(int));
    int hdr[5] = {0, 0, 0, 0, 0};
    in.read((char*)hdr, sizeof(hdr));
    int oldV = 0;
    in.read((char*)&oldV, sizeof(int));
    std::vector<std::string> oldVocab((std::size_t)oldV);
    for (int i = 0; i < oldV; ++i) {
        int len = 0;
        in.read((char*)&len, sizeof(int));
        std::string w((std::size_t)len, '\0');
        if (len > 0) in.read(w.data(), len);
        oldVocab[(std::size_t)i] = std::move(w);
    }
    long long npOld = 0;
    in.read((char*)&npOld, sizeof(long long));
    std::vector<float> oldP((std::size_t)npOld);
    in.read((char*)oldP.data(), (std::streamsize)(oldP.size() * sizeof(float)));
    long long meta[3] = {0, 0, 0};
    in.read((char*)meta, sizeof(meta));
    double oldLoss = 0.0;
    in.read((char*)&oldLoss, sizeof(double));
    if (!in) {
        std::fprintf(stderr, "vocab_remap: file is cut short\n");
        return 1;
    }

    const palm::Config cfg;
    if (version != 1 || hdr[0] != cfg.layers || hdr[1] != cfg.d_model ||
        hdr[2] != cfg.heads || hdr[3] != cfg.d_ff || hdr[4] != cfg.ctx) {
        std::fprintf(stderr, "vocab_remap: config mismatch\n");
        return 1;
    }
    const int D = cfg.d_model;
    const std::size_t embOld = (std::size_t)oldV * (std::size_t)D;
    if ((std::size_t)npOld <= embOld) {
        std::fprintf(stderr, "vocab_remap: bad parameter count\n");
        return 1;
    }

    // The corpus sentences the boot and the background trainer use.
    auto sentences = corpus::trainingSentences([](const std::string&) {});
    std::unordered_map<std::string, long long> count;
    count.reserve(1 << 15);
    long long tokensTotal = 0;
    for (const auto& s : sentences) {
        for (const auto& w : s) {
            const std::string lw = lowerAscii(w);
            if (!lw.empty()) {
                count[lw]++;
                tokensTotal++;
            }
        }
    }
    std::vector<std::pair<std::string, long long>> items(count.begin(), count.end());
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    std::vector<std::string> newVocab = {"<pad>", "<unk>", "<eos>", "<user>", "<iris>"};
    const int keep = std::max(0, cfg.max_vocab - (int)newVocab.size());
    for (int i = 0; i < (int)items.size() && i < keep; ++i)
        newVocab.push_back(items[(std::size_t)i].first);
    const int newV = (int)newVocab.size();
    if (newV != oldV) {
        std::fprintf(stderr, "vocab_remap: vocab size changed (%d -> %d)\n", oldV, newV);
        return 1;
    }

    std::unordered_map<std::string, int> oldId;
    oldId.reserve((std::size_t)oldV * 2);
    for (int i = 0; i < oldV; ++i) oldId[oldVocab[(std::size_t)i]] = i;

    std::vector<float> newP((std::size_t)npOld, 0.0f);
    const std::size_t embNew = (std::size_t)newV * (std::size_t)D;
    std::mt19937_64 rng(1337);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::unordered_set<std::string> newWords;
    std::unordered_map<std::string, int> newWordId;
    double sharedNorm2 = 0.0;
    int sharedRows = 0;
    for (int i = 0; i < newV; ++i) {
        float* row = &newP[(std::size_t)i * (std::size_t)D];
        auto it = oldId.find(newVocab[(std::size_t)i]);
        if (it != oldId.end()) {
            std::memcpy(row, &oldP[(std::size_t)it->second * (std::size_t)D],
                        (std::size_t)D * sizeof(float));
            double n2 = 0.0;
            for (int d = 0; d < D; ++d) n2 += (double)row[d] * (double)row[d];
            sharedNorm2 += n2;
            sharedRows++;
        } else {
            newWords.insert(newVocab[(std::size_t)i]);
            newWordId[newVocab[(std::size_t)i]] = i;
        }
    }
    // New words start from the trained rows of the words they keep company
    // with in the corpus, scaled to the typical trained row length. Random
    // rows sit outside the geometry the hidden layers learned and make every
    // sentence that holds a new word read badly.
    const double meanNorm = sharedRows > 0 ? std::sqrt(sharedNorm2 / (double)sharedRows) : 0.02 * std::sqrt((double)D);
    std::unordered_map<int, std::unordered_map<int, double>> ctx;
    for (const auto& s : sentences) {
        std::vector<std::string> toks;
        toks.reserve(s.size());
        for (const auto& w : s) toks.push_back(lowerAscii(w));
        for (std::size_t i = 0; i < toks.size(); ++i) {
            auto nit = newWordId.find(toks[i]);
            if (nit == newWordId.end()) continue;
            auto& acc = ctx[nit->second];
            for (std::size_t j = (i >= 3 ? i - 3 : 0); j < toks.size() && j <= i + 3; ++j) {
                if (j == i) continue;
                auto oit = oldId.find(toks[j]);
                if (oit == oldId.end()) continue;
                const auto fit = count.find(toks[j]);
                const double freq = fit != count.end() ? (double)fit->second : 1.0;
                const double dist = (double)(j > i ? j - i : i - j);
                acc[oit->second] += 1.0 / (dist * std::sqrt(1.0 + std::log1p(freq)));
            }
        }
    }
    int seeded = 0;
    for (const auto& [nid, acc] : ctx) {
        float* row = &newP[(std::size_t)nid * (std::size_t)D];
        double wsum = 0.0;
        for (const auto& [oid, w] : acc) {
            const float* orow = &oldP[(std::size_t)oid * (std::size_t)D];
            for (int d = 0; d < D; ++d) row[d] += (float)(w * (double)orow[d]);
            wsum += w;
        }
        if (wsum <= 0.0) continue;
        double n2 = 0.0;
        for (int d = 0; d < D; ++d) {
            row[d] = (float)((double)row[d] / wsum);
            n2 += (double)row[d] * (double)row[d];
        }
        if (n2 > 1e-12) {
            const double k = meanNorm / std::sqrt(n2);
            for (int d = 0; d < D; ++d) row[d] = (float)((double)row[d] * k);
        }
        seeded++;
    }
    // New words with no shared neighbour get a small random row.
    for (int i = 0; i < newV; ++i) {
        auto it = oldId.find(newVocab[(std::size_t)i]);
        if (it != oldId.end()) continue;
        if (ctx.count(i)) continue;
        float* row = &newP[(std::size_t)i * (std::size_t)D];
        for (int d = 0; d < D; ++d) row[d] = nd(rng);
    }
    // Every hidden layer is the same shape and keeps its trained weights.
    std::memcpy(&newP[embNew], &oldP[embOld], (std::size_t)(npOld - (long long)embOld) * sizeof(float));

    // Report coverage of the new corpus by both tables.
    std::unordered_set<std::string> newSet(newVocab.begin(), newVocab.end());
    long long unkOld = 0, unkNew = 0;
    for (const auto& s : sentences) {
        for (const auto& w : s) {
            const std::string lw = lowerAscii(w);
            if (lw.empty()) continue;
            if (!oldId.count(lw)) unkOld++;
            if (!newSet.count(lw)) unkNew++;
        }
    }

    std::ofstream out(outPath, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "vocab_remap: cannot write %s\n", outPath.c_str());
        return 1;
    }
    out.write("IRISPALM", 8);
    out.write((const char*)&version, sizeof(int));
    out.write((const char*)hdr, sizeof(hdr));
    out.write((const char*)&newV, sizeof(int));
    for (const auto& w : newVocab) {
        const int len = (int)w.size();
        out.write((const char*)&len, sizeof(int));
        out.write(w.data(), len);
    }
    const long long np = (long long)newP.size();
    out.write((const char*)&np, sizeof(long long));
    out.write((const char*)newP.data(), (std::streamsize)(newP.size() * sizeof(float)));
    out.write((const char*)meta, sizeof(meta));
    out.write((const char*)&oldLoss, sizeof(double));
    if (!out) {
        std::fprintf(stderr, "vocab_remap: write failed\n");
        return 1;
    }

    int shared = 0;
    for (const auto& w : newVocab)
        if (oldId.count(w)) shared++;
    std::printf("vocab: old %d -> new %d, shared %d, new %zu, dropped %d; seeded %d new rows, mean row norm %.3f\n",
                oldV, newV, shared, newWords.size(), oldV - shared, seeded, meanNorm);
    std::printf("corpus: %zu sentences, %lld tokens; unk rate old %.2f%%, new %.2f%%\n",
                sentences.size(), tokensTotal,
                100.0 * (double)unkOld / (double)std::max(1LL, tokensTotal),
                100.0 * (double)unkNew / (double)std::max(1LL, tokensTotal));
    int shown = 0;
    std::printf("new words:");
    for (int i = 0; i < newV && shown < 60; ++i) {
        if (newWords.count(newVocab[(std::size_t)i])) {
            std::printf(" %s", newVocab[(std::size_t)i].c_str());
            shown++;
        }
    }
    std::printf("%s\n", newWords.size() > 60 ? " ..." : "");
    std::printf("meta: steps %lld, tokens %lld, loss %.4f; wrote %s\n", meta[0], meta[1], oldLoss,
                outPath.c_str());
    return 0;
}
