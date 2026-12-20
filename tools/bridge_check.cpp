// bridge_check.cpp — offline check of the decoder, the web and the reply loop
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "corpus_boot.h"
#include "headspace.h"
#include "iris_language.h"
#include "palm.h"
#include "palm_bridge.h"
#include "semantic_web.h"

int main(int argc, char** argv) {
    auto t0 = std::chrono::steady_clock::now();
    auto sentences = iris::corpus::trainingSentences(
        [](const std::string&) {}, 500000);
    std::fprintf(stderr, "sentences: %zu (%.1fs)\n", sentences.size(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    try {
        iris::semweb::Web::get().build(sentences, [](const std::string&) {});
    } catch (...) {}
    auto ws = iris::semweb::Web::get().stats();
    std::fprintf(stderr, "web: %zu nodes, %zu edges, %zu triples\n", ws.nodes, ws.edges, ws.triples);
    {
        // The loose "the X of the Y" rule used to give "work part-of ...".
        bool clean = true;
        for (const auto& rt : iris::semweb::Web::get().relationTokens("work", 8))
            if (rt.rfind("part-of:", 0) == 0) clean = false;
        const auto derivedWork = iris::semweb::Web::get().derive({"work"}, 8);
        for (const auto& d : derivedWork)
            if (d.find("part-of") != std::string::npos) clean = false;
        std::fprintf(stderr, "web facts for 'work' clean: %s (%zu derived, %zu tokens)\n",
                     clean ? "yes" : "no", derivedWork.size(),
                     iris::semweb::Web::get().relationTokens("work", 8).size());
    }

    bool loaded = iris::palm::Model::get().load("model/palm.bin");
    std::fprintf(stderr, "model loaded: %d\n", (int)loaded);
    if (!loaded) {
        iris::palm::Model::get().boot(sentences, 0.0, [](const std::string&) {});
    }
    auto ms = iris::palm::Model::get().stats();
    std::fprintf(stderr, "model: ready=%d vocab=%d params=%lld loss=%.3f steps=%lld\n",
                 (int)ms.ready, ms.vocab, ms.params, ms.loss, ms.steps);

    iris::CognitiveField f;
    f.phi = 0.6;
    f.curiosity = 0.5;
    f.certainty = 0.7;
    f.workspace = 0.3;
    f.qualia = 0.2;
    f.valid = true;
    iris::Percept p;
    p.phi = 0.6;
    p.attention = 0.3;

    std::vector<std::string> prompts = {
        "what is a cat?",
        "what is a computer?",
        "how does the internet work?",
        "tell me about the ocean",
        "why is the sky blue?",
        "what is a dog?",
        "why does a man want money?"};
    for (int i = 1; i < argc; ++i) prompts.push_back(argv[i]);
    for (const auto& q : prompts) {
        std::string r = iris::palmbridge::reply(q, f, p);
        auto st = iris::palmbridge::stats();
        std::printf("Q: %s\nA: %s\n   q=%.3f coh=%.2f attempts=%d violations=%d derived=%zu rel=%zu "
                    "tree=%zu grounded=%zu%s | %s\n",
                    q.c_str(), r.c_str(), st.last_quality, st.last_coherence, st.last_attempts,
                    st.last_violations, st.last_derived.size(), st.last_relation_tokens.size(),
                    st.last_tree.size(), st.last_grounded.size(),
                    st.last_tree_search ? " (search)" : "", st.last_trace.c_str());
        if (!st.last_grounded.empty()) {
            std::printf("   world:");
            for (const auto& g : st.last_grounded)
                std::printf(" %s@(%.1f,%.1f,%.1f h%.1f)", g.word.c_str(), g.x, g.y, g.z, g.ground);
            std::printf("\n");
        }
        if (!st.last_relation_tokens.empty() || !st.last_tree.empty()) {
            std::printf("   rel:");
            for (const auto& t : st.last_relation_tokens) std::printf(" %s", t.c_str());
            std::printf(" | tree:");
            for (const auto& t : st.last_tree) std::printf(" [%s]", t.c_str());
            std::printf("\n");
        }
    }
    return 0;
}
