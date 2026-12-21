// semantic_web.cpp — a typed web of meaning, and reasoning over it
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
#include "semantic_web.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace iris {
namespace semweb {
namespace {

// ── small helpers ────────────────────────────────────────────────────────

std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&]() {
        if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    };
    for (unsigned char c : text) {
        if (std::isalnum(c) || c == '\'') {
            cur.push_back((char)std::tolower(c));
        } else {
            flush();
            if (c == '.' || c == '!' || c == '?' || c == ',' || c == ';' || c == ':') {
                out.push_back(std::string(1, (char)c));
            }
        }
    }
    flush();
    return out;
}

bool isPunct(const std::string& s) {
    return s.size() == 1 && !std::isalnum((unsigned char)s[0]);
}

std::vector<std::string> wordsOnly(const std::vector<std::string>& toks) {
    std::vector<std::string> out;
    out.reserve(toks.size());
    for (const auto& t : toks)
        if (!isPunct(t)) out.push_back(t);
    return out;
}

bool isStop(const std::string& w) {
    static const std::unordered_set<std::string> stop = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am",
        "of", "to", "in", "on", "at", "for", "with", "by", "from", "as", "and",
        "or", "but", "not", "no", "so", "if", "then", "than", "that", "this",
        "these", "those", "it", "its", "he", "she", "they", "we", "you", "i",
        "his", "her", "their", "our", "my", "your", "me", "him", "them", "us",
        "who", "whom", "whose", "which", "what", "when", "where", "why", "how",
        "there", "here", "have", "has", "had", "do", "does", "did", "will",
        "would", "can", "could", "shall", "should", "may", "might", "must",
        "one", "ones", "some", "any", "all", "many", "much", "more", "most",
        "very", "also", "just", "only", "such", "own", "same", "other", "into",
        "over", "under", "about", "after", "before", "between", "through",
        "during", "without", "within", "up", "down", "out", "off", "again",
        "once", "really", "quite", "too", "both", "each", "few", "several",
        "every", "either", "neither", "another", "thing", "things", "something",
        "anything", "nothing", "everything", "until", "almost", "always", "alway",
        "around", "upon", "toward", "towards"};
    return stop.count(w) != 0;
}

// A crude singular form, enough to tie "cats" to "cat".
std::string stem(const std::string& w) {
    if (w.size() > 4 && w.compare(w.size() - 3, 3, "ies") == 0)
        return w.substr(0, w.size() - 3) + "y";
    if (w.size() > 3 && w.back() == 's' && w[w.size() - 2] != 's' && w[w.size() - 2] != 'u' &&
        w[w.size() - 2] != 'i')
        return w.substr(0, w.size() - 1);
    return w;
}

bool usable(const std::string& w) {
    if (w.size() < 2) return false;
    if (isStop(w)) return false;
    for (unsigned char c : w)
        if (!std::isalnum(c) && c != '\'') return false;
    return true;
}

// A relation fact (is-a, part-of, cause, antonym, svo) must reach this
// confidence before proofs, derived facts, relation tokens or the API use it.
// "near" and "next" are distributional links, not claims, and stay below it.
constexpr double FACT_FLOOR = 0.60;

bool isFactRelation(const std::string& r) { return r != "near" && r != "next"; }

bool solid(const std::string& r, double conf) {
    return !isFactRelation(r) || conf >= FACT_FLOOR;
}

// Words that usually stand in front of a noun ("an american actor", "an
// upcoming film") or are adverbs and participles. "X is a Y" drops them: they
// are not kinds of Y, and they made triples like "whale is-a delegated".
bool isModifier(const std::string& raw) {
    const std::string w = stem(raw);
    static const std::unordered_set<std::string> stop = {
        "upcoming", "american", "new", "old", "first", "last", "great", "good",
        "bad", "best", "worst", "other", "same", "own", "only", "very", "more",
        "most", "many", "much", "few", "little", "big", "small", "large", "long",
        "short", "high", "low", "real", "true", "false", "full", "empty", "free",
        "open", "closed", "dead", "alive", "young", "able", "unable", "sure",
        "certain", "possible", "impossible", "likely", "unlikely", "main", "major",
        "minor", "early", "late", "modern", "recent", "current", "former", "future",
        "next", "previous", "white", "black", "red", "blue", "green", "dark",
        "light", "hard", "easy", "strong", "weak", "rich", "poor", "happy", "sad",
        "common", "general", "public", "private", "local", "national",
        "international", "original", "special", "single", "whole", "up", "down",
        "noisy", "scientific", "delegated", "spouting", "anomalous", "mammiferous",
        "far", "near", "multiple", "greatest", "active", "annual", "metropolitan",
        "formidable", "bicameral", "different", "queer", "bare", "pale", "brazen",
        "brief", "broad", "broken", "ultra", "conservative", "critical", "native",
        "western", "eastern", "northern", "southern", "african", "asian", "european",
        "british", "english", "french", "german", "italian", "spanish", "chinese",
        "japanese", "korean", "mexican", "irish", "scottish", "swedish", "norwegian",
        "danish", "dutch", "greek", "roman", "russian", "indian", "israeli",
        "lebanese", "nigerian", "serbian", "chilean", "canadian", "australian",
        "austrian", "two", "three", "four", "five", "six", "seven", "eight",
        "nine", "ten"
    };
    if (stop.count(w)) return true;
    bool digits = !w.empty();
    for (unsigned char c : w) if (!std::isdigit(c)) { digits = false; break; }
    if (digits) return true;
    const auto ends = [&](const char* suf) {
        const std::size_t n = std::char_traits<char>::length(suf);
        return w.size() > n && w.compare(w.size() - n, n, suf) == 0;
    };
    if (w.size() >= 5 && ends("ly")) return true;    // quickly, only, early
    if (w.size() >= 5 && ends("ed")) return true;     // delegated, released
    if (w.size() >= 6 && ends("ing")) return true;    // spouting, upcoming
    if (w.size() >= 6 && ends("ical")) return true;   // critical, physical
    if (w.size() >= 5 && ends("ous")) return true;    // anomalous, mammiferous
    if (w.size() >= 5 && ends("ish")) return true;    // childish
    if (w.size() >= 5 && ends("ful")) return true;    // powerful
    if (w.size() >= 5 && ends("less")) return true;   // helpless
    return false;
}

std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= (std::uint64_t)c;
        h *= 1099511628211ULL;
    }
    return h;
}

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void hashVec(const std::string& key, int dim, std::vector<float>& out) {
    out.assign((std::size_t)dim, 0.0f);
    const std::uint64_t h = fnv1a(key);
    double n2 = 0.0;
    for (int j = 0; j < dim; ++j) {
        const std::uint64_t z = splitmix64(h + 0x9e3779b97f4a7c15ULL * (std::uint64_t)(j + 1));
        const float v = ((float)(z >> 40) / 16777216.0f) * 2.0f - 1.0f;
        out[(std::size_t)j] = v;
        n2 += (double)v * (double)v;
    }
    if (n2 > 1e-12) {
        const float inv = (float)(1.0 / std::sqrt(n2));
        for (auto& v : out) v *= inv;
    }
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double d = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        d += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return d / std::sqrt(na * nb);
}

void convolve(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& out) {
    const int d = (int)a.size();
    out.assign((std::size_t)d, 0.0f);
    if (d == 0 || (int)b.size() != d) return;
    for (int j = 0; j < d; ++j) {
        double acc = 0.0;
        for (int k = 0; k < d; ++k) {
            const int idx = (j - k + d) % d;
            acc += (double)a[(std::size_t)k] * (double)b[(std::size_t)idx];
        }
        out[(std::size_t)j] = (float)acc;
    }
    double n2 = 0.0;
    for (float v : out) n2 += (double)v * (double)v;
    if (n2 > 1e-12) {
        const float inv = (float)(1.0 / std::sqrt(n2));
        for (auto& v : out) v *= inv;
    }
}

std::uint64_t pairKey(int a, int b) {
    return ((std::uint64_t)(std::uint32_t)a << 32) | (std::uint32_t)b;
}

}  // namespace

// ── the singleton ────────────────────────────────────────────────────────

namespace {

class Impl {
public:
    mutable std::mutex mu;

    // Counts from the corpus.
    std::unordered_map<std::string, int> ids;
    std::vector<std::string> names;
    std::vector<std::uint64_t> uni;

    // The typed graph used by spreading activation. Weighted, directed.
    std::map<std::string, std::map<std::string, double>> adj;

    // Explicit semantic triples.
    std::vector<Triple> triples;
    std::set<std::string> triple_keys;
    std::unordered_map<std::string, int> triple_index;    // key -> triple index
    std::unordered_map<std::string, int> triple_support;  // key -> extra sightings
    std::map<std::string, std::vector<int>> mention;      // word -> triple indices
    std::map<std::pair<std::string, std::string>, std::map<std::string, double>> out_rel;
    std::map<std::pair<std::string, std::string>, std::map<std::string, double>> in_rel;

    bool built = false;

    static std::string key(const std::string& s, const std::string& r, const std::string& o) {
        return s + '\x1f' + r + '\x1f' + o;
    }

    void addEdge(const std::string& a, const std::string& b, double w) {
        if (a == b || w <= 0.0) return;
        double& slot = adj[a][b];
        if (w > slot) slot = w;
    }

    void addTriple(const std::string& s, const std::string& r, const std::string& o,
                   double conf, const std::string& src) {
        if (s.empty() || o.empty() || s == o) return;
        const std::string k = key(s, r, o);
        auto ki = triple_index.find(k);
        if (ki != triple_index.end()) {
            // A seen fact keeps one entry. Each new sighting raises its
            // confidence a little; "user" stays the source when the user said it.
            Triple& t = triples[(std::size_t)ki->second];
            if (src == "user") t.source = "user";
            double nc = std::max(t.confidence, conf);
            if (isFactRelation(r)) {
                const int extra = ++triple_support[k];
                nc = std::min(0.99, nc + 0.05 * (double)extra);
            }
            if (nc > t.confidence) {
                t.confidence = nc;
                double& f = out_rel[{s, r}][o];
                if (nc > f) f = nc;
                double& b = in_rel[{o, r}][s];
                if (nc > b) b = nc;
            }
            return;
        }
        if (triples.size() >= 250000) return;
        triple_keys.insert(k);
        const int idx = (int)triples.size();
        triple_index.emplace(k, idx);
        triple_support.emplace(k, 0);
        triples.push_back(Triple{s, r, o, conf, src});
        mention[s].push_back(idx);
        mention[o].push_back(idx);
        double& f = out_rel[{s, r}][o];
        if (conf > f) f = conf;
        double& b = in_rel[{o, r}][s];
        if (conf > b) b = conf;
        // Solid facts and near links take part in spreading as weak undirected
        // links; weak pattern noise stays out of the graph.
        if (solid(r, conf)) {
            addEdge(s, o, 0.6 * conf);
            addEdge(o, s, 0.6 * conf);
        }
    }

    // Extract pattern triples from one word sequence (no punctuation).
    //
    // Only clear patterns produce facts, and both sides must be usable
    // noun-like words: modifiers ("american", "upcoming", participles) are
    // rejected. A first sighting gets the pattern confidence; each repeat
    // sighting raises it in addTriple. Facts below FACT_FLOOR never reach
    // proofs, derived facts or the reply loop.
    void extractPatterns(const std::vector<std::string>& w, const std::string& src) {
        const std::size_t n = w.size();
        if (n < 3) return;
        const double base = (src == "user") ? 0.90 : 0.70;
        auto nounish = [](const std::string& s) { return usable(s) && !isModifier(s); };
        auto article = [](const std::string& t) { return t == "a" || t == "an" || t == "the"; };
        // A word that closes a noun phrase: a verb, auxiliary, conjunction or
        // preposition. Nouns such as "thing" are not here, so "a braver thing"
        // does not turn "braver" into a kind.
        auto phraseEnd = [](const std::string& t) {
            static const std::unordered_set<std::string> ends = {
                "is", "are", "was", "were", "be", "been", "being", "am", "has", "have",
                "had", "do", "does", "did", "can", "could", "will", "would", "shall",
                "should", "may", "might", "must", "and", "or", "but", "that", "which",
                "who", "whom", "whose", "when", "where", "while", "if", "then", "than",
                "because", "as", "in", "on", "at", "for", "with", "by", "from", "to",
                "of", "about", "into", "over", "after", "before", "between", "through",
                "during", "without", "within", "upon", "up", "down", "out", "off", "not",
                "no", "so", "very", "also", "just", "only", "such", "same", "other",
                "more", "most", "too", "quite"
            };
            return ends.count(t) != 0;
        };

        // "X is a Y", "X is an Y"
        for (std::size_t i = 1; i + 2 < n; ++i) {
            if (w[i] == "is" || w[i] == "are" || w[i] == "was" || w[i] == "were") {
                if (w[i + 1] == "a" || w[i + 1] == "an") {
                    // "an american actor" is an adjective in front of a noun:
                    // when another content word follows, this is not "X is-a
                    // american". Only a phrase that ends (or meets a verb or
                    // function word) gives a kind.
                    const bool phraseEnds = i + 3 >= n || phraseEnd(w[i + 3]) || isModifier(w[i + 3]);
                    const std::string s = stem(w[i - 1]);
                    const std::string o = stem(w[i + 2]);
                    if (phraseEnds && nounish(s) && nounish(o) && s != o)
                        addTriple(s, "is-a", o, base, src);
                } else if (w[i] == "are" && nounish(w[i - 1]) && nounish(w[i + 1]) &&
                           w[i - 1].size() > 3 && w[i - 1].back() == 's' &&
                           w[i + 1].size() > 3 && w[i + 1].back() == 's') {
                    // "cats are animals": both sides plural.
                    const std::string s = stem(w[i - 1]);
                    const std::string o = stem(w[i + 1]);
                    if (usable(s) && usable(o) && s != o)
                        addTriple(s, "is-a", o, base * 0.9, src);
                }
            }
        }

        // "Y such as (a/an) X"
        for (std::size_t i = 1; i + 2 < n; ++i) {
            if (w[i] == "such" && w[i + 1] == "as") {
                std::size_t xi = i + 2;
                if (article(w[xi]) && xi + 1 < n) ++xi;
                const std::string o = stem(w[i - 1]);
                const std::string s = stem(w[xi]);
                if (nounish(s) && nounish(o) && s != o)
                    addTriple(s, "is-a", o, base * 0.9, src);
            }
        }

        // "X is a kind of Y", "a X, a kind of Y"
        for (std::size_t i = 1; i + 2 < n; ++i) {
            if ((w[i] == "kind" || w[i] == "type") && w[i + 1] == "of") {
                const std::string o = stem(w[i + 2]);
                std::string s;
                if (i >= 2 && (w[i - 1] == "a" || w[i - 1] == "an")) {
                    if (i >= 3 && (w[i - 2] == "is" || w[i - 2] == "are")) {
                        if (i >= 4) s = stem(w[i - 3]);
                    } else {
                        s = stem(w[i - 2]);
                    }
                }
                if (nounish(s) && nounish(o) && s != o)
                    addTriple(s, "is-a", o, base + 0.10, src);
            }
        }

        // part-of: only the explicit "X is (a) part of Y". The loose "the X of
        // the Y" rule produced thousands of wrong facts ("work part-of
        // cornelius") and is gone.
        for (std::size_t i = 1; i + 2 < n; ++i) {
            if (w[i] == "part" && w[i + 1] == "of") {
                std::string s;
                if (i >= 2 && w[i - 1] == "is") s = stem(w[i - 2]);
                else if (i >= 3 && (w[i - 1] == "a" || w[i - 1] == "an") && w[i - 2] == "is")
                    s = stem(w[i - 3]);
                if (s.empty()) continue;
                std::size_t oi = i + 2;
                if ((w[oi] == "a" || w[oi] == "an" || w[oi] == "the") && oi + 1 < n) ++oi;
                const std::string o = stem(w[oi]);
                if (nounish(s) && nounish(o) && s != o)
                    addTriple(s, "part-of", o, base + 0.15, src);
            }
        }

        // cause: only "X causes Y" and "X leads to Y". "makes", "brings" and
        // the noun "cause" matched phrases like "makes haste" and "final
        // cause" and are gone.
        for (std::size_t i = 0; i + 2 < n; ++i) {
            if (!nounish(w[i])) continue;
            if (w[i + 1] == "causes") {
                const std::string s = stem(w[i]);
                const std::string o = stem(w[i + 2]);
                if (nounish(s) && nounish(o) && s != o)
                    addTriple(s, "cause", o, base * 0.9, src);
            }
            if (w[i + 1] == "leads" && w[i + 2] == "to" && i + 3 < n) {
                const std::string s = stem(w[i]);
                const std::string o = stem(w[i + 3]);
                if (nounish(s) && nounish(o) && s != o)
                    addTriple(s, "cause", o, base * 0.9, src);
            }
        }

        // antonym: "X is the opposite of Y"
        for (std::size_t i = 3; i + 2 < n; ++i) {
            if (w[i] == "opposite" && w[i + 1] == "of" && w[i - 1] == "the" &&
                (w[i - 2] == "is" || w[i - 2] == "are")) {
                const std::string s = stem(w[i - 3]);
                std::size_t xi = i + 2;
                if (article(w[xi]) && xi + 1 < n) ++xi;
                const std::string o = stem(w[xi]);
                if (nounish(s) && nounish(o) && s != o)
                    addTriple(s, "antonym", o, base + 0.20, src);
            }
        }
    }

    // ── locked readers ───────────────────────────────────────────────────

    std::vector<std::pair<std::string, double>>
    spreadLocked(const std::vector<std::string>& seeds, int steps, int topK) const {
        std::unordered_map<std::string, double> p, np;
        std::vector<std::string> seen_seeds;
        for (const auto& s0 : seeds) {
            const std::string s = stem(s0);
            if (s.empty()) continue;
            if (adj.find(s) == adj.end() && adj.find(s0) == adj.end()) continue;
            const std::string& key = (adj.find(s) != adj.end()) ? s : s0;
            if (p.find(key) == p.end()) seen_seeds.push_back(key);
            p[key] += 1.0;
        }
        if (p.empty()) return {};
        const double total_seed = (double)p.size();
        for (auto& kv : p) kv.second /= total_seed;
        const double alpha = 0.15;

        for (int it = 0; it < std::max(1, steps); ++it) {
            np.clear();
            for (const auto& kv : p) {
                auto it_adj = adj.find(kv.first);
                if (it_adj == adj.end()) continue;
                double sum = 0.0;
                for (const auto& e : it_adj->second) sum += e.second;
                if (sum <= 1e-12) continue;
                for (const auto& e : it_adj->second)
                    np[e.first] += (1.0 - alpha) * kv.second * (e.second / sum);
            }
            for (const auto& sd : seen_seeds) np[sd] += alpha / total_seed;
            p.swap(np);
        }

        std::unordered_set<std::string> seed_set(seen_seeds.begin(), seen_seeds.end());
        std::vector<std::pair<std::string, double>> out;
        for (const auto& kv : p) {
            if (seed_set.count(kv.first)) continue;
            if (kv.second <= 1e-9) continue;
            out.emplace_back(kv.first, kv.second);
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        if ((int)out.size() > topK) out.resize((std::size_t)topK);
        return out;
    }

    bool directLocked(const std::string& a, const std::string& r, const std::string& b) const {
        auto it = out_rel.find({a, r});
        if (it == out_rel.end()) return false;
        auto jt = it->second.find(b);
        return jt != it->second.end() && solid(r, jt->second);
    }

    bool proveLocked(const std::string& a, const std::string& r, const std::string& b,
                     std::vector<std::string>* chain, int maxHops) const {
        const std::string sa = stem(a), sb = stem(b);
        if (sa == sb) return false;
        auto finish = [&](const std::vector<std::string>& words) {
            if (chain) *chain = words;
            return true;
        };
        // Direct.
        if (directLocked(sa, r, sb)) return finish({sa, r, sb});
        if (r == "near" || r == "antonym") {
            if (directLocked(sb, r, sa)) return finish({sa, r, sb});
            return false;
        }
        if (r != "is-a" && r != "part-of" && r != "cause") return false;

        // BFS over forward edges of the same relation.
        struct Node { std::string w; std::vector<std::string> path; };
        std::vector<Node> frontier{{sa, {sa}}};
        std::unordered_set<std::string> visited{sa};
        for (int hop = 1; hop <= std::max(1, maxHops); ++hop) {
            std::vector<Node> next;
            for (const auto& nd : frontier) {
                auto it = out_rel.find({nd.w, r});
                if (it == out_rel.end()) continue;
                for (const auto& kv : it->second) {
                    if (!solid(r, kv.second)) continue;
                    const std::string& to = kv.first;
                    if (visited.count(to)) continue;
                    std::vector<std::string> path = nd.path;
                    path.push_back(r);
                    path.push_back(to);
                    if (to == sb) return finish(path);
                    visited.insert(to);
                    next.push_back(Node{to, std::move(path)});
                }
            }
            frontier.swap(next);
            if (frontier.empty()) break;
            if (frontier.size() > 500) frontier.resize(500);
        }
        return false;
    }

    bool contradictsLocked(const std::vector<std::string>& replyWords, int* violations) const {
        int count = 0;
        // Split into clauses at punctuation.
        std::vector<std::string> clause;
        auto check = [&](const std::vector<std::string>& w) {
            const std::size_t n = w.size();
            auto det = [](const std::string& s) {
                return s == "a" || s == "an" || s == "the" || s == "very" || s == "more" ||
                       s == "most" || s == "too" || s == "so" || s == "really" || s == "quite";
            };
            for (std::size_t i = 0; i < n; ++i) {
                const bool link = (w[i] == "is" || w[i] == "are" || w[i] == "was" ||
                                   w[i] == "were" || w[i] == "isn't" || w[i] == "aren't");
                if (!link) continue;
                std::size_t l = i;
                while (l > 0 && det(w[l - 1])) --l;
                if (l == 0) continue;
                const std::string left = stem(w[l - 1]);
                bool neg = (w[i] == "isn't" || w[i] == "aren't");
                std::size_t r = i + 1;
                while (r < n && (w[r] == "not" || w[r] == "never" || w[r] == "no")) {
                    neg = true;
                    ++r;
                }
                while (r < n && det(w[r])) ++r;
                if (r >= n) continue;
                const std::string right = stem(w[r]);
                if (!usable(left) || !usable(right) || left == right) continue;
                if (neg) {
                    if (proveLocked(left, "is-a", right, nullptr, 3) ||
                        proveLocked(left, "part-of", right, nullptr, 2)) {
                        ++count;
                    }
                } else {
                    if (directLocked(left, "antonym", right) ||
                        directLocked(right, "antonym", left)) {
                        ++count;
                    }
                }
            }
        };
        for (const auto& t : replyWords) {
            if (isPunct(t)) {
                if (!clause.empty()) check(clause);
                clause.clear();
            } else {
                clause.push_back(t);
            }
        }
        if (!clause.empty()) check(clause);
        if (violations) *violations = count;
        return count > 0;
    }

    std::vector<std::string> deriveLocked(const std::vector<std::string>& promptWords,
                                          int maxDerived) const {
        std::vector<std::string> out;
        std::set<std::string> seen;
        for (const auto& raw : promptWords) {
            const std::string s = stem(raw);
            if (!usable(s)) continue;
            // 1 and 2 hop is-a / part-of / cause.
            for (const char* rel : {"is-a", "part-of", "cause"}) {
                auto it = out_rel.find({s, rel});
                if (it == out_rel.end()) continue;
                // strongest objects first
                std::vector<std::pair<std::string, double>> objs(it->second.begin(),
                                                                 it->second.end());
                std::sort(objs.begin(), objs.end(), [](const auto& a, const auto& b) {
                    if (a.second != b.second) return a.second > b.second;
                    return a.first < b.first;
                });
                int taken = 0;
                for (const auto& kv : objs) {
                    if (!solid(rel, kv.second)) continue;
                    if ((int)out.size() >= maxDerived) return out;
                    std::string line = s + " " + rel + " " + kv.first;
                    if (seen.insert(line).second) out.push_back(line);
                    // second hop
                    auto it2 = out_rel.find({kv.first, rel});
                    if (it2 != out_rel.end()) {
                        int t2 = 0;
                        for (const auto& k2 : it2->second) {
                            if (!solid(rel, k2.second)) continue;
                            if ((int)out.size() >= maxDerived) return out;
                            if (k2.first == s) continue;
                            std::string line2 =
                                s + " " + rel + " " + k2.first + " (2 hops)";
                            if (seen.insert(line2).second) out.push_back(line2);
                            if (++t2 >= 2) break;
                        }
                    }
                    if (++taken >= 3) break;
                }
            }
        }
        return out;
    }

    // Tree search over derived claims: root words are prompt words, each edge
    // is a rule step on a forward fact relation (is-a, part-of, cause). The
    // rule engine (proveLocked) checks every step; a step it does not prove,
    // or a step that repeats a word on the path, is pruned. Depth is capped
    // at 3 so the tree cannot run away on the noisy corpus graph.
    std::vector<Claim> deriveTreeLocked(const std::vector<std::string>& seeds, int maxDepth,
                                        int maxClaims, int* pruned) const {
        std::vector<Claim> out;
        int prunedCount = 0;
        maxDepth = std::max(1, std::min(maxDepth, 3));
        maxClaims = std::max(1, maxClaims);
        struct Node {
            std::string root;              // seed the chain starts from
            std::string word;              // word at the end of the chain
            std::vector<std::string> path; // word, rel, word, rel, ...
            double conf = 1.0;             // weakest edge on the chain
        };
        auto byConf = [](const std::pair<std::string, double>& a,
                         const std::pair<std::string, double>& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        };
        std::set<std::tuple<std::string, std::string, std::string>> seen;
        std::set<std::string> rootSeen;
        std::vector<Node> frontier;
        for (const auto& raw : seeds) {
            const std::string s = stem(raw);
            if (!usable(s) || !rootSeen.insert(s).second) continue;
            frontier.push_back(Node{s, s, {s}, 1.0});
        }
        static const char* const rels[] = {"is-a", "part-of", "cause"};
        for (int depth = 1; depth <= maxDepth && !frontier.empty(); ++depth) {
            std::vector<Node> next;
            for (const auto& nd : frontier) {
                for (const char* rel : rels) {
                    auto it = out_rel.find({nd.word, rel});
                    if (it == out_rel.end()) continue;
                    std::vector<std::pair<std::string, double>> objs(it->second.begin(),
                                                                     it->second.end());
                    std::sort(objs.begin(), objs.end(), byConf);
                    int taken = 0;
                    for (const auto& kv : objs) {
                        const std::string& to = kv.first;
                        if (!solid(rel, kv.second)) continue;
                        // Rule engine check: the step must be provable and
                        // must not return to a word already on the path.
                        const bool cycle = std::find(nd.path.begin(), nd.path.end(), to) !=
                                           nd.path.end();
                        if (cycle || !proveLocked(nd.word, rel, to, nullptr, 1)) {
                            ++prunedCount;
                            continue;
                        }
                        const double conf = std::min(nd.conf, kv.second);
                        std::vector<std::string> path = nd.path;
                        path.push_back(rel);
                        path.push_back(to);
                        std::string readable = path[0];
                        for (std::size_t j = 1; j + 1 < path.size(); j += 2)
                            readable += " " + path[j] + " " + path[j + 1];
                        Claim c;
                        c.subject = nd.root;
                        c.relation = rel;
                        c.object = to;
                        c.depth = depth;
                        c.confidence = conf;
                        c.path = readable;
                        if (seen.insert({nd.root, rel, to}).second) out.push_back(c);
                        next.push_back(Node{nd.root, to, std::move(path), conf});
                        if (++taken >= 4) break;
                    }
                }
            }
            frontier.swap(next);
            if (frontier.size() > 200) frontier.resize(200);
        }
        std::sort(out.begin(), out.end(), [](const Claim& a, const Claim& b) {
            if (a.confidence != b.confidence) return a.confidence > b.confidence;
            if (a.depth != b.depth) return a.depth > b.depth;
            if (a.subject != b.subject) return a.subject < b.subject;
            if (a.relation != b.relation) return a.relation < b.relation;
            return a.object < b.object;
        });
        if ((int)out.size() > maxClaims) out.resize((std::size_t)maxClaims);
        if (pruned) *pruned = prunedCount;
        return out;
    }

    std::vector<std::pair<std::string, double>> neighboursLocked(const std::string& word,
                                                                 int topK) const {
        const std::string w = stem(word);
        std::map<std::string, double> acc;
        auto it = adj.find(w);
        if (it != adj.end())
            for (const auto& kv : it->second) acc[kv.first] = std::max(acc[kv.first], kv.second);
        auto it2 = adj.find(word);
        if (it2 != adj.end())
            for (const auto& kv : it2->second) acc[kv.first] = std::max(acc[kv.first], kv.second);
        std::vector<std::pair<std::string, double>> out(acc.begin(), acc.end());
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        if ((int)out.size() > topK) out.resize((std::size_t)topK);
        return out;
    }

    std::string snapshotLocked(const std::string& word) const {
        const std::string w = stem(word);
        auto it = mention.find(w);
        if (it == mention.end()) return {};
        std::map<std::string, std::vector<std::string>> byrel;
        for (int idx : it->second) {
            const Triple& t = triples[(std::size_t)idx];
            if (!solid(t.relation, t.confidence)) continue;
            if (t.subject == w) byrel[t.relation].push_back(t.object);
            else byrel[t.relation].push_back("~" + t.subject);
        }
        if (byrel.empty()) return {};
        static const char* order[] = {"is-a", "part-of", "cause", "antonym", "svo", "near"};
        std::ostringstream o;
        o << w;
        int parts = 0;
        for (const char* rel : order) {
            auto r = byrel.find(rel);
            if (r == byrel.end() || r->second.empty()) continue;
            if (parts < 4) o << " · " << rel << ": ";
            int k = 0;
            for (const auto& v : r->second) {
                if (k) o << ", ";
                o << v;
                if (++k >= 4) break;
            }
            ++parts;
        }
        if (parts == 0) o << " · " << it->second.size() << " links";
        return o.str();
    }
};

Impl& impl() {
    static Impl g;
    return g;
}

std::vector<std::pair<std::string, std::string>> antonymSeeds() {
    return {{"hot", "cold"},     {"big", "small"},     {"good", "bad"},
            {"light", "dark"},   {"up", "down"},       {"fast", "slow"},
            {"love", "hate"},    {"day", "night"},     {"happy", "sad"},
            {"open", "close"},   {"young", "old"},     {"rich", "poor"},
            {"strong", "weak"},  {"new", "old"},       {"near", "far"},
            {"true", "false"},   {"life", "death"},    {"war", "peace"},
            {"begin", "end"},    {"full", "empty"}};
}

}  // namespace

// ── Web ──────────────────────────────────────────────────────────────────

Web& Web::get() {
    static Web w;
    return w;
}

void Web::build(const std::vector<std::vector<std::string>>& sentences,
                const std::function<void(const std::string&)>& log) {
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);

    const auto t0 = std::chrono::steady_clock::now();

    // Pass 1: ids and unigram counts.
    for (const auto& s : sentences) {
        if (s.size() < 2) continue;
        for (const auto& tok : s) {
            if (isPunct(tok)) continue;
            auto it = d.ids.find(tok);
            if (it == d.ids.end()) {
                if (d.names.size() >= 120000) continue;
                const int id = (int)d.names.size();
                d.ids.emplace(tok, id);
                d.names.push_back(tok);
                d.uni.push_back(0);
                it = d.ids.find(tok);
            }
            d.uni[(std::size_t)it->second]++;
        }
    }

    // Pass 2: bigrams (next) and co-occurrence (near).
    std::unordered_map<std::uint64_t, std::uint32_t> bi;
    std::unordered_map<std::uint64_t, std::uint32_t> co;
    bi.reserve(1 << 20);
    co.reserve(1 << 21);
    std::vector<int> line;
    for (const auto& s : sentences) {
        line.clear();
        for (const auto& tok : s) {
            if (isPunct(tok)) continue;
            auto it = d.ids.find(tok);
            if (it == d.ids.end()) continue;
            line.push_back(it->second);
        }
        for (std::size_t i = 0; i < line.size(); ++i) {
            if (i > 0) bi[pairKey(line[i - 1], line[i])]++;
            for (std::size_t j = i + 1; j < line.size() && j <= i + 4; ++j)
                if (line[i] != line[j]) co[pairKey(line[i], line[j])]++;
        }
    }

    std::uint64_t total_words = 0;
    for (auto c : d.uni) total_words += c;
    if (total_words == 0) {
        d.built = true;
        return;
    }

    // next edges: top followers of each word by P(next | word).
    {
        std::unordered_map<int, std::vector<std::pair<int, double>>> best;
        for (const auto& kv : bi) {
            const int a = (int)(kv.first >> 32);
            const int b = (int)(kv.first & 0xffffffffu);
            if (d.uni[(std::size_t)a] == 0) continue;
            const double p = (double)kv.second / (double)d.uni[(std::size_t)a];
            if (p < 0.03 || kv.second < 2) continue;
            auto& v = best[a];
            v.emplace_back(b, p);
        }
        for (auto& kv : best) {
            auto& v = kv.second;
            std::sort(v.begin(), v.end(), [](const auto& x, const auto& y) {
                if (x.second != y.second) return x.second > y.second;
                return x.first < y.first;
            });
            if (v.size() > 8) v.resize(8);
            const std::string& a = d.names[(std::size_t)kv.first];
            for (const auto& e : v) d.addEdge(a, d.names[(std::size_t)e.first], e.second);
        }
    }

    // near edges: PPMI over the co-occurrence window, top 4 per word.
    {
        std::unordered_map<int, std::vector<std::pair<int, double>>> best;
        for (const auto& kv : co) {
            const int a = (int)(kv.first >> 32);
            const int b = (int)(kv.first & 0xffffffffu);
            if (a >= b) continue;
            if (kv.second < 4) continue;
            const std::string& sa = d.names[(std::size_t)a];
            const std::string& sb = d.names[(std::size_t)b];
            // Content words only: a "near" edge between "the" and "cat"
            // says nothing about meaning.
            if (!usable(sa) || !usable(sb)) continue;
            const double ua = (double)d.uni[(std::size_t)a];
            const double ub = (double)d.uni[(std::size_t)b];
            if (ua < 5 || ub < 5) continue;
            const double ppmi = std::log(((double)kv.second * (double)total_words) / (ua * ub));
            if (ppmi < 2.0) continue;
            const double conf = std::min(1.0, ppmi / 10.0);
            best[a].emplace_back(b, conf);
            best[b].emplace_back(a, conf);
        }
        for (auto& kv : best) {
            auto& v = kv.second;
            std::sort(v.begin(), v.end(), [](const auto& x, const auto& y) {
                if (x.second != y.second) return x.second > y.second;
                return x.first < y.first;
            });
            if (v.size() > 4) v.resize(4);
            const std::string& a = d.names[(std::size_t)kv.first];
            for (const auto& e : v)
                d.addTriple(a, "near", d.names[(std::size_t)e.first], e.second, "corpus");
        }
    }

#ifndef IRIS_WEB_NO_SEEDS
    // Seed antonym pairs, strongest evidence the graph starts with.
    for (const auto& p : antonymSeeds()) {
        d.addTriple(p.first, "antonym", p.second, 0.95, "seed");
        d.addTriple(p.second, "antonym", p.first, 0.95, "seed");
    }
#endif

    // Pass 3: pattern triples.
    for (const auto& s : sentences) {
        if (s.size() < 3) continue;
        const auto w = wordsOnly(s);
        if (w.size() >= 3) d.extractPatterns(w, "corpus");
    }

    d.built = true;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    if (log) {
        std::size_t edges = 0;
        for (const auto& kv : d.adj) edges += kv.second.size();
        std::size_t solid_facts = 0;
        for (const auto& t : d.triples)
            if (isFactRelation(t.relation) && t.confidence >= FACT_FLOOR) ++solid_facts;
        std::ostringstream o;
        o << "semantic web: " << d.names.size() << " words, " << edges << " links, "
          << d.triples.size() << " triples (" << solid_facts << " solid facts) in " << ms
          << " ms";
        log(o.str());
    }
}

void Web::learn(const std::string& text) {
    auto& d = impl();
    const auto toks = tokenize(text);
    const auto w = wordsOnly(toks);
    std::lock_guard<std::mutex> lock(d.mu);
    for (const auto& t : w) {
        if (d.ids.find(t) == d.ids.end()) {
            const int id = (int)d.names.size();
            d.ids.emplace(t, id);
            d.names.push_back(t);
            d.uni.push_back(1);
        }
    }
    if (w.size() >= 3) d.extractPatterns(w, "user");
    // Consecutive words get a light next link so a new word joins the web.
    for (std::size_t i = 0; i + 1 < w.size(); ++i) {
        d.addEdge(w[i], w[i + 1], 0.4);
        d.addEdge(w[i + 1], w[i], 0.2);
    }
    d.built = true;
}

std::size_t Web::preload(const std::vector<std::string>& tokens) {
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    std::size_t added = 0;
    for (const auto& tok : tokens) {
        if (tok.empty() || tok[0] == '<') continue;  // special tags stay out
        if (d.ids.find(tok) != d.ids.end()) continue;
        if (d.names.size() >= 120000) break;
        const int id = (int)d.names.size();
        d.ids.emplace(tok, id);
        d.names.push_back(tok);
        d.uni.push_back(0);
        ++added;
    }
    return added;
}

bool Web::contains(const std::string& word) const {
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    return d.ids.find(word) != d.ids.end() || d.ids.find(stem(word)) != d.ids.end();
}

std::vector<std::pair<std::string, double>>
Web::spread(const std::vector<std::string>& seeds, int steps, int topK) const {
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    return d.spreadLocked(seeds, steps, topK);
}

std::vector<std::pair<std::string, double>> Web::neighbours(const std::string& word,
                                                            int topK) const {
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    return d.neighboursLocked(word, topK);
}

std::vector<std::string> Web::relationTokens(const std::string& word, int maxTokens) const {
    static const char* order[] = {"is-a", "part-of", "cause", "antonym", "svo"};
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    const std::string w = stem(word);
    std::vector<std::string> out;
    for (const char* rel : order) {
        auto it = d.out_rel.find({w, rel});
        if (it == d.out_rel.end()) continue;
        std::vector<std::pair<std::string, double>> objs(it->second.begin(), it->second.end());
        std::sort(objs.begin(), objs.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        for (const auto& kv : objs) {
            if (!solid(rel, kv.second)) continue;
            if ((int)out.size() >= maxTokens) return out;
            out.push_back(std::string(rel) + ":" + kv.first);
        }
    }
    return out;
}

std::vector<Triple> Web::lookup(const std::string& word, int max) const {
    static const std::map<std::string, int> rank = {{"is-a", 0}, {"part-of", 1}, {"cause", 2},
                                                    {"antonym", 3}, {"svo", 4}, {"near", 5}};
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    std::vector<Triple> out;
    auto it = d.mention.find(stem(word));
    if (it == d.mention.end()) return out;
    std::set<int> seen;
    for (int idx : it->second) {
        if (!seen.insert(idx).second) continue;
        const Triple& t = d.triples[(std::size_t)idx];
        if (!solid(t.relation, t.confidence)) continue;
        out.push_back(t);
    }
    std::sort(out.begin(), out.end(), [](const Triple& a, const Triple& b) {
        auto ra = rank.find(a.relation), rb = rank.find(b.relation);
        const int wa = ra == rank.end() ? 9 : ra->second;
        const int wb = rb == rank.end() ? 9 : rb->second;
        if (wa != wb) return wa < wb;
        if (a.confidence != b.confidence) return a.confidence > b.confidence;
        return a.subject < b.subject;
    });
    if ((int)out.size() > max) out.resize((std::size_t)max);
    return out;
}

bool Web::prove(const std::string& a, const std::string& relation, const std::string& b,
                std::vector<std::string>* chain, int maxHops) const {
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    return d.proveLocked(a, relation, b, chain, maxHops);
}

std::vector<std::string> Web::derive(const std::vector<std::string>& promptWords,
                                     int maxDerived) const {
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    return d.deriveLocked(promptWords, maxDerived);
}

std::vector<Claim> Web::deriveTree(const std::vector<std::string>& promptWords, int maxDepth,
                                   int maxClaims, int* pruned) const {
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    return d.deriveTreeLocked(promptWords, maxDepth, maxClaims, pruned);
}

bool Web::contradicts(const std::vector<std::string>& replyWords, int* violations) const {
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    return d.contradictsLocked(replyWords, violations);
}

std::vector<float> Web::ground(const std::vector<std::string>& seeds, int dim) const {
    auto& d = impl();
    if (dim <= 0) dim = 64;
    std::vector<float> out((std::size_t)dim, 0.0f);
    std::vector<std::pair<std::string, double>> spread_out;
    {
        std::lock_guard<std::mutex> lock(d.mu);
        spread_out = d.spreadLocked(seeds, 3, 32);
    }
    std::vector<float> v;
    for (const auto& s : seeds) {
        hashVec("w:" + s, dim, v);
        for (int j = 0; j < dim; ++j) out[(std::size_t)j] += v[(std::size_t)j];
    }
    for (const auto& kv : spread_out) {
        hashVec("w:" + kv.first, dim, v);
        const float w = (float)(kv.second * 12.0);
        for (int j = 0; j < dim; ++j) out[(std::size_t)j] += v[(std::size_t)j] * w;
    }
    double n2 = 0.0;
    for (float x : out) n2 += (double)x * (double)x;
    if (n2 > 1e-12) {
        const float inv = (float)(1.0 / std::sqrt(n2));
        for (auto& x : out) x *= inv;
    }
    return out;
}

std::vector<float> Web::bind(const std::string& role, const std::string& word, int dim) {
    std::vector<float> a, b, out;
    hashVec("role:" + role, dim, a);
    hashVec("word:" + word, dim, b);
    convolve(a, b, out);
    return out;
}

std::vector<float> Web::bundle(const std::vector<std::vector<float>>& items) {
    if (items.empty()) return {};
    const std::size_t dim = items[0].size();
    std::vector<float> out(dim, 0.0f);
    for (const auto& it : items) {
        if (it.size() != dim) continue;
        for (std::size_t j = 0; j < dim; ++j) out[j] += it[j];
    }
    double n2 = 0.0;
    for (float x : out) n2 += (double)x * (double)x;
    if (n2 > 1e-12) {
        const float inv = (float)(1.0 / std::sqrt(n2));
        for (auto& x : out) x *= inv;
    }
    return out;
}

std::string Web::unbind(const std::string& role, const std::vector<float>& vec,
                        const std::vector<std::string>& candidates, int dim) {
    std::vector<float> a;
    hashVec("role:" + role, dim, a);
    // The approximate inverse of a circular-convolution vector is its reverse.
    std::vector<float> inv((std::size_t)dim, 0.0f);
    for (int j = 0; j < dim; ++j) inv[(std::size_t)((dim - j) % dim)] = a[(std::size_t)j];
    std::vector<float> est;
    convolve(inv, vec, est);
    std::string best;
    double best_c = -2.0;
    std::vector<float> cv;
    for (const auto& c : candidates) {
        hashVec("word:" + c, dim, cv);
        const double cs = cosine(cv, est);
        if (cs > best_c) {
            best_c = cs;
            best = c;
        }
    }
    return best;
}

std::vector<float> Web::encodeTriple(const std::string& s, const std::string& rel,
                                     const std::string& o, int dim) {
    return bundle({bind("SUBJ", s, dim), bind("REL", rel, dim), bind("OBJ", o, dim)});
}

Stats Web::stats() const {
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    Stats st;
    st.built = d.built;
    st.nodes = d.names.size();
    std::size_t edges = 0;
    for (const auto& kv : d.adj) edges += kv.second.size();
    st.edges = edges;
    st.triples = d.triples.size();
    st.rules = 4;  // symmetry (near, antonym), transitive is-a, transitive part-of
    return st;
}

std::string Web::snapshot(const std::string& word) const {
    auto& d = impl();
    std::lock_guard<std::mutex> lock(d.mu);
    return d.snapshotLocked(word);
}

}  // namespace semweb
}  // namespace iris
