// web_check.cpp — a small check of the semantic web and its rules
#include "semantic_web.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using iris::semweb::Web;

int main() {
    std::vector<std::vector<std::string>> sentences = {
        {"a", "cat", "is", "a", "pet"},
        {"a", "pet", "is", "an", "animal"},
        {"a", "dog", "is", "a", "pet"},
        {"an", "animal", "such", "as", "a", "cat"},
        {"the", "tail", "is", "part", "of", "a", "cat"},
        {"the", "wheel", "is", "part", "of", "a", "car"},
        // Noise that the strict patterns must not turn into facts:
        {"the", "work", "of", "the", "government"},
        {"the", "film", "is", "an", "upcoming", "american", "film"},
        {"the", "whale", "is", "a", "delegated", "spouter"},
        {"the", "ship", "brings", "the", "captain"},
        {"rain", "causes", "flood"},
        {"fire", "makes", "smoke"},
        {"cats", "are", "animals"},
        {"war", "is", "the", "opposite", "of", "peace"},
        {"a", "cat", "a", "kind", "of", "animal"},
        {"the", "cat", "chased", "the", "mouse"},
        {"the", "dog", "chased", "the", "cat"},
        {"the", "cat", "sat", "on", "the", "mat"},
        {"the", "mat", "is", "warm"},
        {"the", "dog", "sat", "on", "the", "mat"},
        {"a", "computer", "is", "a", "machine"},
        {"a", "machine", "is", "a", "device"},
        {"the", "engine", "is", "part", "of", "a", "car"},
    };
    auto t0 = std::chrono::steady_clock::now();
    Web::get().build(sentences, [](const std::string& l) { std::cout << "[log] " << l << "\n"; });
    std::cout << "build ms: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - t0)
                     .count()
              << "\n";

    auto st = Web::get().stats();
    std::cout << "stats: nodes=" << st.nodes << " edges=" << st.edges
              << " triples=" << st.triples << " rules=" << st.rules << "\n";

    auto check = [](const std::string& name, bool ok) {
        std::cout << (ok ? "PASS " : "FAIL ") << name << "\n";
    };

    std::vector<std::string> chain;
    check("direct cat is-a pet", Web::get().prove("cat", "is-a", "pet"));
    check("2-hop cat is-a animal",
          Web::get().prove("cat", "is-a", "animal", &chain, 3));
    std::cout << "  chain:";
    for (const auto& w : chain) std::cout << " " << w;
    std::cout << "\n";
    check("3-hop computer is-a device", Web::get().prove("computer", "is-a", "device"));
    check("tail part-of cat", Web::get().prove("tail", "part-of", "cat"));
    check("wheel part-of car", Web::get().prove("wheel", "part-of", "car"));
    check("antonym symmetry", Web::get().prove("peace", "antonym", "war"));
    check("rain causes flood", Web::get().prove("rain", "cause", "flood"));
    check("no false is-a", !Web::get().prove("cat", "is-a", "car"));
    // Tightened extraction: no loose "the X of the Y", no adjective or
    // participle objects, and no "brings" cause facts.
    check("no part-of from 'the X of the Y'",
          !Web::get().prove("work", "part-of", "government"));
    check("no is-a from adjective", !Web::get().prove("film", "is-a", "upcoming") &&
                                       !Web::get().prove("film", "is-a", "american"));
    check("no is-a from participle", !Web::get().prove("whale", "is-a", "delegated"));
    check("no cause from 'brings'", !Web::get().prove("ship", "cause", "captain"));
    check("no cause from 'makes'", !Web::get().prove("fire", "cause", "smoke"));
    auto film_facts = Web::get().lookup("film", 20);
    bool film_noise = false;
    for (const auto& t : film_facts)
        if (t.relation == "is-a" && (t.object == "upcoming" || t.object == "american" ||
                                      t.object == "delegated"))
            film_noise = true;
    check("lookup hides weak or modifier facts", !film_noise);

    auto sp = Web::get().spread({"cat"}, 3, 6);
    std::cout << "spread(cat):";
    for (const auto& kv : sp) std::cout << " " << kv.first << "=" << kv.second;
    std::cout << "\n";

    auto rel = Web::get().relationTokens("cat", 6);
    std::cout << "relationTokens(cat):";
    for (const auto& r : rel) std::cout << " " << r;
    std::cout << "\n";

    auto der = Web::get().derive({"cat"}, 6);
    std::cout << "derive(cat):";
    bool der_ok = true;
    for (const auto& d : der) {
        std::cout << " [" << d << "]";
        if (d.find("work") != std::string::npos || d.find("cornelius") != std::string::npos)
            der_ok = false;
    }
    std::cout << "\n";
    check("derive keeps only solid facts", der_ok && !der.empty());
    auto rel_work = Web::get().relationTokens("work", 6);
    check("relationTokens(work) has no part-of",
          std::none_of(rel_work.begin(), rel_work.end(),
                       [](const std::string& r) { return r.rfind("part-of:", 0) == 0; }));

    int v = 0;
    check("contradiction cat is not an animal",
          Web::get().contradicts({"cat", "is", "not", "an", "animal", "."}, &v));
    std::cout << "  violations=" << v << "\n";
    v = 0;
    check("contradiction war is peace",
          Web::get().contradicts({"war", "is", "peace", "."}, &v));
    v = 0;
    check("no contradiction cat is warm",
          !Web::get().contradicts({"the", "cat", "is", "a", "pet", "."}, &v));

    // Vector-symbolic binding.
    const int dim = 256;
    auto vec = Web::encodeTriple("cat", "eats", "fish", dim);
    std::vector<std::string> cands = {"dog", "fish", "mat", "car", "computer"};
    auto got = Web::unbind("OBJ", vec, cands, dim);
    check("unbind OBJ -> fish", got == "fish");
    std::vector<std::string> subj_cands = {"cat", "dog", "mat", "car", "rain"};
    auto got_s = Web::unbind("SUBJ", vec, subj_cands, dim);
    check("unbind SUBJ -> cat", got_s == "cat");
    std::cout << "  unbind OBJ=" << got << " SUBJ=" << got_s << "\n";

    auto g = Web::get().ground({"cat"}, 64);
    double n2 = 0;
    for (float x : g) n2 += x * x;
    check("ground unit length", std::abs(n2 - 1.0) < 1e-3);
    check("ground deterministic", g == Web::get().ground({"cat"}, 64));

    Web::get().learn("a lynx is a cat");
    check("learned is-a lynx cat", Web::get().prove("lynx", "is-a", "cat"));
    check("learned 2-hop lynx is-a pet", Web::get().prove("lynx", "is-a", "pet"));
    // A third hop: tiger is-a lynx is-a cat is-a pet (depth 3 from tiger).
    Web::get().learn("a tiger is a lynx");

    // Depth-3 tree search over derived claims.
    {
        int pruned = 0;
        auto tree = Web::get().deriveTree({"tiger"}, 3, 12, &pruned);
        std::cout << "deriveTree(tiger):";
        bool deep_ok = false, cap_ok = true, conf_ok = true;
        for (const auto& c : tree) {
            std::cout << " [" << c.path << " d" << c.depth << " c" << c.confidence << "]";
            if (c.depth < 1 || c.depth > 3) cap_ok = false;
            if (c.path == "tiger is-a lynx is-a cat is-a pet" && c.depth == 3) deep_ok = true;
            if (c.confidence <= 0.0 || c.confidence > 1.0) conf_ok = false;
        }
        std::cout << " (pruned " << pruned << ")\n";
        check("deriveTree tiger reaches depth 3 (tiger is-a lynx is-a cat is-a pet)", deep_ok);
        check("deriveTree respects depth cap 3", cap_ok);
        check("deriveTree confidence is in (0, 1]", conf_ok);
        auto tree1 = Web::get().deriveTree({"tiger"}, 1, 12);
        bool shallow = !tree1.empty();
        for (const auto& c : tree1)
            if (c.depth != 1) shallow = false;
        check("deriveTree depth 1 has only direct claims", shallow);
        auto tree2 = Web::get().deriveTree({"computer"}, 3, 12);
        bool two_hop = false;
        for (const auto& c : tree2)
            if (c.path == "computer is-a machine is-a device" && c.depth == 2) two_hop = true;
        check("deriveTree computer reaches machine -> device", two_hop);
        auto tree_cap = Web::get().deriveTree({"cat", "dog", "computer", "car"}, 3, 2);
        check("deriveTree respects maxClaims", tree_cap.size() <= 2);
        auto tree_unknown = Web::get().deriveTree({"zzzznotaword"}, 3, 12);
        check("deriveTree unknown word is empty", tree_unknown.empty());
    }

    std::cout << "snapshot(cat): " << Web::get().snapshot("cat") << "\n";
    return 0;
}
