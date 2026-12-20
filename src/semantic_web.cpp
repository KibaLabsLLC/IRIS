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
        "anything", "nothing", "everything"};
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
    std::map<std::string, std::vector<int>> mention;  // word -> triple indices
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
        if (triple_keys.count(k)) {
            // Raise the confidence of a seen triple, never duplicate it.
            auto it = mention.find(s);
            if (it != mention.end()) {
                for (int idx : it->second) {
                    Triple& t = triples[(std::size_t)idx];
                    if (t.relation == r && t.object == o && conf > t.confidence) {
                        t.confidence = conf;
                        if (src == "user") t.source = "user";
                    }
                }
            }
            return;
        }
        if (triples.size() >= 250000) return;
        triple_keys.insert(k);
        const int idx = (int)triples.size();
        triples.push_back(Triple{s, r, o, conf, src});
        mention[s].push_back(idx);
        mention[o].push_back(idx);
        double& f = out_rel[{s, r}][o];
        if (conf > f) f = conf;
        double& b = in_rel[{o, r}][s];
        if (conf > b) b = conf;
        // Triples take part in spreading as weak undirected links.
        addEdge(s, o, 0.6 * conf);
        addEdge(o, s, 0.6 * conf);
    }

    // Extract pattern triples from one word sequence (no punctuation).
    void extractPatterns(const std::vector<std::string>& w, const std::string& src) {
        const std::size_t n = w.size();
        if (n < 3) return;
        const double base = (src == "user") ? 0.8 : 0.6;

        // "X is a Y", "X is an Y"
        for (std::size_t i = 1; i + 2 < n; ++i) {
            if (w[i] == "is" || w[i] == "are" || w[i] == "was" || w[i] == "were") {
                if (w[i + 1] == "a" || w[i + 1] == "an") {
                    const std::string s = stem(w[i - 1]);
                    const std::string o = stem(w[i + 2]);
                    if (usable(s) && usable(o) && s != o)
                        addTriple(s, "is-a", o, base, src);
                } else if (w[i] == "are" && usable(w[i - 1]) && usable(w[i + 1]) &&
                           w[i - 1].size() > 3 && w[i - 1].back() == 's' &&
                           w[i + 1].size() > 3 && w[i + 1].back() == 's') {
                    const std::string s = stem(w[i - 1]);
                    const std::string o = stem(w[i + 1]);
                    if (usable(s) && usable(o) && s != o)
                        addTriple(s, "is-a", o, base * 0.7, src);
                }
            }
        }

        // "Y such as X"
        for (std::size_t i = 1; i + 2 < n; ++i) {
            if (w[i] == "such" && w[i + 1] == "as") {
                const std::string o = stem(w[i - 1]);
                const std::string s = stem(w[i + 2]);
                if (usable(s) && usable(o) && s != o)
                    addTriple(s, "is-a", o, base * 0.8, src);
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
                if (usable(s) && usable(o) && s != o)
                    addTriple(s, "is-a", o, base, src);
            }
        }

        // part-of: "the X of the Y", "X is part of Y", "X is a part of Y"
        for (std::size_t i = 1; i + 1 < n; ++i) {
            if (w[i] == "part" && w[i + 1] == "of") {
                std::string s;
                if (i >= 2 && w[i - 1] == "is") s = stem(w[i - 2]);
                else if (i >= 3 && w[i - 1] == "a" && w[i - 2] == "is") s = stem(w[i - 3]);
                if (!s.empty() && i + 2 < n) {
                    std::size_t oi = i + 2;
                    if ((w[oi] == "a" || w[oi] == "an" || w[oi] == "the") && oi + 1 < n) ++oi;
                    const std::string o = stem(w[oi]);
                    if (usable(s) && usable(o) && s != o)
                        addTriple(s, "part-of", o, base + 0.1, src);
                }
            }
            if (w[i] == "of" && i >= 2 && (w[i - 2] == "the" || w[i - 2] == "a" || w[i - 2] == "an")) {
                const std::string s = stem(w[i - 1]);
                std::string o;
                if (w[i + 1] == "the" || w[i + 1] == "a" || w[i + 1] == "an") {
                    if (i + 2 < n) o = stem(w[i + 2]);
                } else {
                    o = stem(w[i + 1]);
                }
                if (usable(s) && usable(o) && s != o)
                    addTriple(s, "part-of", o, base * 0.7, src);
            }
        }

        // cause: "X causes Y", "X makes Y", "X leads to Y"
        for (std::size_t i = 0; i + 2 < n; ++i) {
            if (!usable(w[i])) continue;
            if (w[i + 1] == "causes" || w[i + 1] == "cause" || w[i + 1] == "makes" ||
                w[i + 1] == "make") {
                const std::string s = stem(w[i]);
                const std::string o = stem(w[i + 2]);
                if (usable(s) && usable(o) && s != o)
                    addTriple(s, "cause", o, base * 0.8, src);
            }
            if (w[i + 1] == "leads" && w[i + 2] == "to" && i + 3 < n) {
                const std::string s = stem(w[i]);
                const std::string o = stem(w[i + 3]);
                if (usable(s) && usable(o) && s != o)
                    addTriple(s, "cause", o, base * 0.7, src);
            }
            if (w[i + 1] == "brings" || w[i + 1] == "bring") {
                if (i + 2 < n) {
                    const std::string s = stem(w[i]);
                    const std::string o = stem(w[i + 2]);
                    if (usable(s) && usable(o) && s != o)
                        addTriple(s, "cause", o, base * 0.5, src);
                }
            }
        }

        // antonym: "X is the opposite of Y"
        for (std::size_t i = 3; i + 2 < n; ++i) {
            if (w[i] == "opposite" && w[i + 1] == "of" && w[i - 1] == "the" &&
                (w[i - 2] == "is" || w[i - 2] == "are")) {
                const std::string s = stem(w[i - 3]);
                const std::string o = stem(w[i + 2]);
                if (usable(s) && usable(o) && s != o)
                    addTriple(s, "antonym", o, base + 0.15, src);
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
        return it != out_rel.end() && it->second.count(b) != 0;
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
                    if ((int)out.size() >= maxDerived) return out;
                    std::string line = s + " " + rel + " " + kv.first;
                    if (seen.insert(line).second) out.push_back(line);
                    // second hop
                    auto it2 = out_rel.find({kv.first, rel});
                    if (it2 != out_rel.end()) {
                        int t2 = 0;
                        for (const auto& k2 : it2->second) {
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
            if (t.subject == w) byrel[t.relation].push_back(t.object);
            else byrel[t.relation].push_back("~" + t.subject);
        }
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
        std::ostringstream o;
        o << "semantic web: " << d.names.size() << " words, " << edges << " links, "
          << d.triples.size() << " triples in " << ms << " ms";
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
        out.push_back(d.triples[(std::size_t)idx]);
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
