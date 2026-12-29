// palm_bridge.cpp — the cognitive cycle that answers with the PaLM-style decoder
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// One turn runs five steps, all in this file:
//   parse     the prompt words become seeds in the semantic web
//   retrieve  spreading activation and relation tokens give context words;
//             the rule engine derives facts the prompt implies
//   propose   next-token logits from the decoder, biased by the web (grounding),
//             the prompt (answer bonus) and the cognitive substrate (workspace
//             anchors, phi, qualia, curiosity, goals)
//   select    K attempts are drawn; the rule engine rejects contradictions and
//             scores what each attempt grounds and answers
//   commit    the best attempt is returned as one English sentence
#include "palm_bridge.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "palm.h"
#include "semantic_web.h"

namespace iris {
namespace palmbridge {
namespace {

using palm::Model;
using semweb::Web;

using Clock = std::chrono::steady_clock;

std::recursive_mutex g_boot_mu;
std::mutex g_stats_mu;
std::atomic<bool> g_booted{false};
std::atomic<bool> g_stop{false};
std::thread g_trainer;
std::vector<std::vector<std::string>> g_sentences;  // held for the trainer
std::function<void(const std::string&)> g_log;
Stats g_last;
double g_boot_seconds = 0.0;

// Tuning for the reply loop; setTuning / tuning expose it to the bench.
std::mutex g_tuning_mu;
Tuning g_tuning;

// Evidence weight a word needs to count as grounded for the topic.
constexpr double kGroundEvidence = 0.15;

// Preload state: every decoder token is put in the semantic web and grounded
// on the Perlin island once, before the first reply.
std::mutex g_preload_mu;
bool g_preloaded = false;
std::size_t g_preloaded_tokens = 0;
std::size_t g_preload_web_added = 0;
std::size_t g_preload_headspace = 0;

void ensurePreloaded(Model& model) {
    std::lock_guard<std::mutex> lk(g_preload_mu);
    if (g_preloaded) return;
    const int V = model.vocabSize();
    std::vector<std::string> words;
    words.reserve((std::size_t)std::max(0, V));
    for (int id = 0; id < V; ++id) {
        std::string w;
        try { w = model.tokenOf(id); } catch (...) {}
        if (w.empty() || w.front() == '<') continue;  // special tags stay out
        words.push_back(w);
    }
    if (words.empty()) return;
    try { g_preload_web_added = Web::get().preload(words); } catch (...) {}
    try { g_preload_headspace = headspace::World::get().preload(words); } catch (...) {}
    g_preloaded_tokens = words.size();
    g_preloaded = true;
}

// Joins the trainer on shutdown, before the globals above are destroyed.
struct JoinOnExit {
    ~JoinOnExit() {
        g_stop.store(true);
        if (g_trainer.joinable()) {
            if (g_trainer.get_id() == std::this_thread::get_id()) g_trainer.detach();
            else g_trainer.join();
        }
    }
};
JoinOnExit g_join_guard;

void logLine(const std::string& line) {
    std::function<void(const std::string&)> fn;
    {
        std::lock_guard<std::recursive_mutex> lk(g_boot_mu);
        fn = g_log;
    }
    if (!fn) return;
    try { fn(line); } catch (...) {}
}

double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }
double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

std::string lowerAscii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

bool isPunctToken(const std::string& t) {
    if (t.empty()) return false;
    for (unsigned char c : t) {
        if (std::isalnum(c)) return false;
        if (c == '\'' || c == '\xE2' || c == '\x80' || c == '\x99' || c == '\x9C' || c == '\x9D') continue;
        if (std::string(".,;:!?()[]{}-/\\\"`~*_+=").find((char)c) != std::string::npos) continue;
        return false;
    }
    return true;
}

bool isWordLike(const std::string& t) {
    if (t.size() < 2) return false;
    int alpha = 0;
    for (unsigned char c : t) {
        if (std::isalpha(c)) ++alpha;
        else if (c != '\'' && c != '-') return false;
    }
    return alpha >= 2;
}

const std::unordered_set<std::string>& stopWords() {
    static const std::unordered_set<std::string> s = {
        "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for",
        "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
        "am", "do", "does", "did", "done", "have", "has", "had", "having", "will",
        "would", "shall", "should", "can", "could", "may", "might", "must", "this",
        "that", "these", "those", "it", "its", "he", "she", "they", "them", "his",
        "her", "their", "we", "us", "our", "you", "your", "i", "my", "me", "not",
        "no", "yes", "so", "if", "then", "than", "too", "very", "just", "also",
        "about", "into", "over", "after", "before", "between", "out", "up", "down",
        "off", "again", "what", "which", "who", "whom", "whose", "when", "where",
        "why", "how", "there", "here", "all", "any", "each", "every", "some", "such",
        "own", "same", "other", "more", "most", "only", "new", "one", "two", "let",
        "don", "doesn", "isn", "wasn", "aren", "weren", "get", "got", "make", "made",
        "like", "really", "thing", "things", "say", "says", "said", "tell", "ask",
        "asks", "asked", "please", "thanks", "thank", "hello", "hi", "ok", "okay",
        "explain", "describe", "define", "mean", "means", "meaning", "know", "think",
        "want", "need", "give", "show", "name", "called", "word", "words", "it's",
        "that's", "what's", "how's", "there's", "can't", "won't", "don't"
    };
    return s;
}

const std::unordered_set<std::string>& determiners() {
    static const std::unordered_set<std::string> s = {
        "the", "a", "an", "this", "that", "these", "those", "my", "your", "his",
        "her", "its", "our", "their", "some", "any", "no", "every", "each", "another"
    };
    return s;
}

// Wh-words ask; they are not the subject of the answer.
const std::unordered_set<std::string>& whWords() {
    static const std::unordered_set<std::string> s = {
        "what", "who", "whom", "whose", "which", "why", "how", "when", "where"
    };
    return s;
}

const std::unordered_set<std::string>& subjectPronouns() {
    static const std::unordered_set<std::string> s = {
        "i", "you", "he", "she", "it", "we", "they"
    };
    return s;
}

const std::unordered_set<std::string>& auxiliaries() {
    static const std::unordered_set<std::string> s = {
        "is", "are", "was", "were", "am", "be", "been", "being", "do", "does",
        "did", "have", "has", "had", "can", "could", "will", "would", "shall",
        "should", "may", "might", "must"
    };
    return s;
}

// Words that do not follow a determiner: "the how", "a be", "my not".
const std::unordered_set<std::string>& notAfterDeterminer() {
    static const std::unordered_set<std::string> s = {
        "is", "are", "was", "were", "am", "be", "been", "being", "do", "does",
        "did", "have", "has", "had", "can", "could", "will", "would", "shall",
        "should", "may", "might", "must", "not", "of", "to", "in", "on", "at",
        "for", "with", "by", "from", "as", "and", "or", "but", "if", "than",
        "then", "so", "what", "who", "whom", "whose", "which", "why", "how",
        "when", "where", "i", "you", "he", "she", "it", "we", "they", "me",
        "him", "us", "them", "my", "your", "his", "her", "its", "our", "their",
        "this", "that", "these", "those", "there", "here", "very", "more", "most",
        "also", "too", "only", "just"
    };
    return s;
}

// Relation labels: real nouns in a reply ("a kind of fish"), but also the
// frame of a definition. As content words they must earn their place like any
// other noun; they are not free filler.
const std::unordered_set<std::string>& relationLabels() {
    static const std::unordered_set<std::string> s = {"kind", "part", "cause", "opposite",
                                                           "type"};
    return s;
}

bool wantsAn(const std::string& w) {
    if (w.empty()) return false;
    const char c = (char)std::tolower((unsigned char)w[0]);
    if (c != 'a' && c != 'e' && c != 'i' && c != 'o' && c != 'u') return false;
    static const char* const keepA[] = {"uni", "use", "usu", "eu", "one"};
    for (const char* p : keepA)
        if (w.rfind(p, 0) == 0) return false;
    return true;
}

bool silentH(const std::string& w) {
    static const char* const h[] = {"hour", "honest", "honor", "honour", "heir"};
    for (const char* p : h)
        if (w.rfind(p, 0) == 0) return true;
    return false;
}

// Nouns that do not take "a"/"an": "a money", "a information".
const std::unordered_set<std::string>& noArticle() {
    static const std::unordered_set<std::string> s = {
        "money", "information", "advice", "furniture", "luggage", "baggage", "knowledge",
        "research", "health", "weather", "traffic", "rice", "bread", "milk", "sugar",
        "salt", "music", "evidence", "homework", "clothing", "jewelry", "jewellery", "fun",
        "happiness", "sadness", "anger", "fear", "peace", "war", "news", "air"
    };
    return s;
}

// "a elephant" / "an table" / "a hour" are wrong articles.
bool articleMismatch(const std::string& art, const std::string& next) {
    if (next.empty() || !std::isalpha((unsigned char)next[0])) return false;
    if ((art == "a" || art == "an") && noArticle().count(next)) return true;
    if (art == "a") return wantsAn(next) && !silentH(next);
    if (art == "an") return !wantsAn(next) && !silentH(next);
    return false;
}

// Words that cannot end a sentence: determiners, auxiliaries, prepositions,
// conjunctions and question words all ask for a word after them.
const std::unordered_set<std::string>& danglingEnd() {
    static const std::unordered_set<std::string> s = {
        "the", "a", "an", "this", "that", "these", "those", "my", "your", "his",
        "her", "its", "our", "their", "i", "me", "him", "us", "them", "and", "or",
        "but", "of", "to", "in", "on",
        "at", "for", "with", "by", "from", "as", "than", "then", "is", "are",
        "was", "were", "am", "be", "been", "being", "do", "does", "did", "have",
        "has", "had", "can", "could", "will", "would", "shall", "should", "may",
        "might", "must", "not", "if", "because", "very", "more", "most", "what",
        "who", "whom", "whose", "which", "why", "how", "when", "where"
    };
    return s;
}

// Nouns that take a plural verb without an -s, and a few words that end in
// -s but are singular. Used by the simple subject-verb agreement check.
const std::unordered_set<std::string>& pluralInvariant() {
    static const std::unordered_set<std::string> s = {
        "people", "police", "cattle", "men", "women", "children", "mice", "feet",
        "teeth", "fish", "sheep", "media", "data", "you", "we", "they", "there",
        "these", "those", "all", "both", "many", "few", "some", "other", "others",
        "always", "never", "often", "sometimes", "still", "also", "just", "only",
        "not", "who", "which", "that"
    };
    return s;
}

const std::unordered_set<std::string>& singularS() {
    static const std::unordered_set<std::string> s = {
        "this", "its", "his", "us", "news", "series", "species", "physics",
        "mathematics", "politics", "economics", "ethics", "means", "gas", "bus", "lens",
        "chaos", "cosmos", "always", "sometimes", "perhaps", "towards", "besides",
        "across", "christmas", "tennis", "jeans", "paris", "athens", "texas", "kansas"
    };
    return s;
}

// A word that closes a sentence when it is left hanging: determiners,
// auxiliaries, prepositions, conjunctions, pronouns and question words.
const std::unordered_set<std::string>& hangingWords() {
    static const std::unordered_set<std::string> s = {
        "the", "a", "an", "and", "or", "but", "that", "which", "who", "whom",
        "whose", "when", "where", "why", "how", "what", "this", "these", "those",
        "its", "his", "her", "their", "your", "my", "our", "he", "she", "it",
        "they", "we", "you", "of", "to", "in", "on", "at", "for", "with",
        "by", "from", "as", "be", "been", "being", "am", "is", "are", "was",
        "were", "do", "does", "did", "have", "has", "had", "can", "could", "will",
        "would", "shall", "should", "may", "might", "must", "not", "very"
    };
    return s;
}

void trimTail(std::vector<std::string>& out) {
    while (!out.empty() && isPunctToken(out.back()) && out.back() != "." &&
           out.back() != "!" && out.back() != "?")
        out.pop_back();
    while (out.size() > 3 && hangingWords().count(out.back())) out.pop_back();
}

bool looksPlural(const std::string& w) {
    if (w.empty()) return false;
    // "fish" and "sheep" take a plural verb but also take "a"/"an".
    if (w == "fish" || w == "sheep") return false;
    if (pluralInvariant().count(w)) return true;
    if (singularS().count(w)) return false;
    if (w.size() > 3 && w.ends_with("s") && !w.ends_with("ss")) return true;
    return false;
}

// A quality word is used without an article: "cat is domestic", "sky is blue".
// The test is a suffix rule plus the common short qualities that have no
// telling ending.
bool looksAdjective(const std::string& w) {
    static const std::unordered_set<std::string> common = {
        "blue", "wide", "hard", "old", "new", "good", "great", "little", "small",
        "large", "big", "long", "short", "high", "low", "white", "black", "red", "dark",
        "light", "young", "hot", "cold", "warm", "dry", "wet", "full", "empty", "open",
        "closed", "free", "real", "true", "false", "main", "top", "best", "better",
        "worse", "own", "same", "other", "silent", "quiet", "loud", "clean", "dirty",
        "safe", "sure", "ready", "able", "living", "dead", "human", "natural", "modern",
        "ancient", "common", "single", "whole", "half", "public", "private", "local",
        "national", "general", "special", "certain", "strong", "weak", "soft", "heavy",
        "thin", "thick", "deep", "shallow", "bright", "plain", "simple", "easy",
        "difficult", "possible", "important", "different", "similar", "poor", "rich", "happy",
        "sad", "angry", "afraid", "glad", "sorry", "fine", "nice", "kind", "wild", "tame",
        "alive", "alone", "popular", "famous", "right", "wrong", "early", "late", "final",
        "present", "past", "future", "former", "latter"
    };
    if (common.count(w)) return true;
    if (w.size() < 4) return false;
    static const char* const suffixes[] = {"ical", "ic", "ial", "ual", "ious", "ous",
                                           "ive", "able", "ible", "ful", "less", "ish", "ary",
                                           "ory", "ant", "ent", "ed", "ing"};
    static const std::unordered_set<std::string> notIsh = {
        "radish", "vanish", "finish", "publish", "punish", "furnish", "flourish", "abolish",
        "accomplish", "astonish", "diminish", "establish", "extinguish", "perish", "polish"
    };
    for (const char* s : suffixes) {
        const std::size_t k = std::string(s).size();
        if (w.size() > k && w.compare(w.size() - k, k, s) == 0) {
            // "fish", "dish", "wish" and verbs like "publish" are not qualities.
            if (std::string(s) == "ish" && (w.size() < 6 || notIsh.count(w))) continue;
            return true;
        }
    }
    return false;
}

// A token with no vowel is an abbreviation or noise ("pdf", "tv"); it is not
// a good word for a plain definition.
bool hasVowel(const std::string& w) {
    for (char c : w) {
        if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y') return true;
    }
    return false;
}
// "dog are", "ships is": the simple number check for a non-pronoun subject.
bool numberMismatch(const std::string& subject, const std::string& verb) {
    if (subject.empty()) return false;
    if (verb == "are" || verb == "were") {
        if (subjectPronouns().count(subject)) return false;
        if (pluralInvariant().count(subject)) return false;
        return !looksPlural(subject);
    }
    if (verb == "is" || verb == "was") {
        if (subject == "i" || subject == "you" || subject == "he" || subject == "she" ||
            subject == "it")
            return false;
        if (subject == "we" || subject == "they") return true;
        if (singularS().count(subject)) return false;
        return looksPlural(subject);
    }
    return false;
}

const std::unordered_set<std::string>& badStarts() {
    static const std::unordered_set<std::string> s = {
        "of", "to", "in", "on", "at", "for", "with", "by", "from", "and", "or", "but",
        "so", "because", "as", "than", "then", "nor", "yet", "into", "about", "over",
        "after", "before", "between", "through", "during", "under", "against",
        "without", "within", "upon", "if", "though", "although", "while", "whether"
    };
    return s;
}

// Words that glue a sentence together; they may repeat without the repetition
// penalty. Only content words pay for repeating.
const std::unordered_set<std::string>& glueWords() {
    static const std::unordered_set<std::string> s = {
        "the", "a", "an", "of", "to", "in", "on", "at", "for", "and", "or", "but",
        "is", "are", "was", "were", "be", "been", "that", "this", "it", "he", "she",
        "they", "we", "you", "i", "his", "her", "their", "our", "my", "your", "as",
        "with", "by", "from", "not", "so", "if", "than", "then", "there", "which",
        "who", "when", "where", "how", "what", "can", "could", "will", "would", "may"
    };
    return s;
}

// Content words carry the meaning of a reply. Glue words and punctuation do
// not; relation labels ("part", "kind", "cause") do, so they cannot be used
// as free filler between a determiner and a clause.
bool isContentWord(const std::string& t) {
    if (t.empty() || isPunctToken(t)) return false;
    if (glueWords().count(t)) return false;
    return true;
}

// Web neighbours of a word (any relation), cached per thread.
const std::unordered_set<std::string>& webLinks(const std::string& w) {
    static thread_local std::unordered_map<std::string, std::unordered_set<std::string>> cache;
    auto it = cache.find(w);
    if (it != cache.end()) return it->second;
    if (cache.size() > 16384) cache.clear();
    std::unordered_set<std::string> set;
    try {
        // Only a real web tie counts (weight >= 0.25); a trace of co-occurrence
        // from dialogue ("cat said") is not a link to the topic.
        for (const auto& nb : Web::get().neighbours(w, 24))
            if (nb.second >= 0.25) set.insert(nb.first);
    } catch (...) {}
    return cache.emplace(w, std::move(set)).first->second;
}

// Coherence: each content word of the reply must sit in the topic (prompt,
// derived fact or web evidence) or follow the content word before it, and that
// word must itself be anchored. A relation label ("kind", "part") may stand
// on the noun after it: "whale is a kind of fish". Returns the share of content
// words that pass.
double coherenceOf(const std::vector<std::string>& words,
                   const std::unordered_set<std::string>& promptSet,
                   const std::unordered_set<std::string>& derivedSet,
                   const std::unordered_set<std::string>& groundedSet) {
    int content = 0, coherent = 0;
    auto inTopic = [&](const std::string& w) {
        return promptSet.count(w) || derivedSet.count(w) || groundedSet.count(w);
    };
    // A word is tied to the core of the prompt when the web links it straight
    // to a prompt or derived word. Longer chains are not enough: a chain of
    // links can walk from "ocean" to "team" to "season" and leave the topic.
    auto coreLink = [&](const std::string& w) {
        for (const auto& t : promptSet)
            if (webLinks(t).count(w) != 0) return true;
        for (const auto& t : derivedSet)
            if (webLinks(t).count(w) != 0) return true;
        return false;
    };
    auto anchored = [&](const std::string& w) { return inTopic(w) || coreLink(w); };
    for (std::size_t i = 0; i < words.size(); ++i) {
        const std::string& w = words[i];
        if (!isContentWord(w)) continue;
        ++content;
        bool ok = anchored(w);
        if (!ok && relationLabels().count(w)) {
            for (std::size_t j = i + 1; j < words.size(); ++j) {
                if (!isContentWord(words[j])) continue;
                ok = anchored(words[j]);
                break;
            }
        }
        if (ok) ++coherent;
    }
    return content > 0 ? (double)coherent / (double)content : 0.0;
}

// Attach these to the word before them, with no space.
bool attachesLeft(const std::string& t) {
    return t == "." || t == "," || t == "!" || t == "?" || t == ";" || t == ":" ||
           t == "'s" || t == "n't" || t == "'re" || t == "'ve" || t == "'ll" ||
           t == "'d" || t == "'m" || t == "\xE2\x80\x99s" || t == "%";
}

// The corpus tokenizer writes "it's" as two tokens: "it" and "s". Join the
// clipped endings back with an apostrophe.
bool isClippedEnding(const std::string& t) {
    return t == "s" || t == "t" || t == "re" || t == "ve" || t == "ll" ||
           t == "d" || t == "m";
}

std::string joinWords(const std::vector<std::string>& words) {
    std::string out;
    for (std::size_t i = 0; i < words.size(); ++i) {
        const std::string& w = words[i];
        if (i == 0) {
            out = w;
        } else if (attachesLeft(w)) {
            out += w;
        } else if (isClippedEnding(w) && !words[i - 1].empty() &&
                   std::isalpha((unsigned char)words[i - 1].back())) {
            out += "'" + w;
        } else {
            out += " " + w;
        }
    }
    return out;
}

// One row of the all-token scan: a decoder token checked against the web and
// the Perlin headspace in one pass, before the reply is drawn.
struct ScanRow {
    bool topic = false;      // in the prompt, a derived fact or the grounded set
    bool linked = false;     // web neighbour of a topic word
    bool inWeb = false;      // holds a node in the semantic web
    bool content = false;
    bool hasHome = false;    // holds a home on the Perlin island
    bool grounded = false;   // web tie and an island home
    double evidence = 0.0;
    double linkWeight = 0.0;
    double height = 0.0;
};

// One sampled attempt.
struct Attempt {
    std::vector<std::string> words;
    double score = 0.0;
    double lp = 0.0;        // mean log-probability of the drawn tokens (top-24)
    double lpNorm = 0.0;
    double coverage = 0.0;  // share of prompt content words the reply answers
    double grounding = 0.0; // share of reply tokens the web grounds
    double coherence = 0.0; // share of reply content words tied to the topic
    double grammar = 0.0;   // 1 when the grammar gate passes
    double derived = 0.0;   // share of derived facts whose words the reply uses
    int violations = 0;     // rule-engine contradictions
    bool valid = false;
    bool planned = false;   // built from a web claim or grounded evidence
};

// Words that make a clause a sentence: an auxiliary or a common verb, or a
// past/gerund form. A reply without one reads as a list of nouns.
bool hasVerb(const std::vector<std::string>& w) {
    static const std::unordered_set<std::string> verbs = {
        "is", "are", "was", "were", "be", "been", "am", "has", "have", "had",
        "do", "does", "did", "can", "could", "will", "would", "shall", "should",
        "may", "might", "must", "means", "seems", "makes", "gives", "keeps",
        "lives", "works", "helps", "tells", "shows", "comes", "goes", "takes",
        "uses", "needs", "has", "hold", "holds", "stands", "lies", "sits",
        "walks", "runs", "eats", "sleeps", "speaks", "thinks", "knows", "wants"
    };
    for (const auto& t : w) {
        if (verbs.count(t)) return true;
        if (t.size() > 3 && (t.ends_with("ed") || t.ends_with("ing"))) return true;
    }
    return false;
}

// Grammar breaks of a reply. A hard break fails the gate; a soft break only
// lowers the grammar score, so the trace never calls a broken sentence clean.
struct GrammarBreaks {
    int hard = 0;
    int soft = 0;
};

GrammarBreaks grammarBreaks(const std::vector<std::string>& w) {
    GrammarBreaks g;
    if (w.size() < 4) { ++g.hard; return g; }
    if (badStarts().count(w.front())) ++g.hard;
    if (!hasVerb(w)) ++g.hard;
    const auto& det = determiners();
    for (std::size_t i = 1; i < w.size(); ++i) {
        if (det.count(w[i]) && det.count(w[i - 1])) ++g.hard;
        // A clipped ending ("s", "t", "d") never follows a determiner:
        // no "the's".
        if (det.count(w[i - 1]) && isClippedEnding(w[i])) ++g.hard;
        // "the how", "a be", "my not": the determiner has no noun after it.
        if (det.count(w[i - 1]) && notAfterDeterminer().count(w[i])) ++g.hard;
        // "a elephant", "an table".
        if (articleMismatch(w[i - 1], w[i])) ++g.hard;
        // "a videos", "a dogs": no plural noun behind a singular article.
        if ((w[i - 1] == "a" || w[i - 1] == "an") && looksPlural(w[i])) ++g.hard;
        // "is videos", "was ships": a singular be-verb takes no plural noun.
        if ((w[i - 1] == "is" || w[i - 1] == "was") && isContentWord(w[i]) &&
            looksPlural(w[i]) && !pluralInvariant().count(w[i]) && !singularS().count(w[i]))
            ++g.hard;
        // "a domestic.", "the red and": an adjective behind a determiner
        // needs a noun after it. ("a big dog" passes; "a domestic" does not.)
        if (det.count(w[i - 1]) && looksAdjective(w[i])) {
            if (i + 1 >= w.size() || isPunctToken(w[i + 1]) ||
                !isContentWord(w[i + 1]) || hangingWords().count(w[i + 1]) ||
                looksAdjective(w[i + 1]))
                ++g.soft;
        }
        // "and of", "or to": a conjunction joins words, not a preposition.
        if ((w[i - 1] == "and" || w[i - 1] == "or" || w[i - 1] == "but") &&
            (w[i] == "of" || w[i] == "to" || w[i] == "in" || w[i] == "for" ||
             w[i] == "with" || w[i] == "by" || w[i] == "from"))
            ++g.soft;
    }
    // A sentence cannot end on a determiner, auxiliary, preposition or
    // conjunction: "... not to be.", "... of the.".
    {
        std::size_t end = w.size();
        while (end > 0 && isPunctToken(w[end - 1])) --end;
        if (end > 0 && danglingEnd().count(w[end - 1])) ++g.hard;
    }
    std::unordered_map<std::string, int> count;
    for (const auto& t : w) {
        if (isPunctToken(t) || glueWords().count(t)) continue;
        if (++count[t] >= 3) ++g.hard;
    }
    static const std::unordered_set<std::string> bePresent = {
        "is", "are", "was", "were", "am", "be"
    };
    static const std::unordered_set<std::string> beForms = {
        "is", "are", "was", "were", "am", "be", "been"
    };
    for (std::size_t i = 0; i + 1 < w.size(); ++i) {
        // "are been", "is been": "been" needs have/has/had before it.
        if (bePresent.count(w[i]) && w[i + 1] == "been") ++g.hard;
        // Subject pronoun and be-verb agreement.
        const std::string& s = w[i];
        const std::string& v = w[i + 1];
        if (s == "i" && (v == "is" || v == "are")) ++g.hard;
        else if (s == "you" && (v == "is" || v == "was")) ++g.hard;
        else if ((s == "he" || s == "she" || s == "it") && (v == "are" || v == "were")) ++g.hard;
        else if ((s == "we" || s == "they") && (v == "is" || v == "was")) ++g.hard;
        // "dog are", "ships is": noun number and be-verb agreement.
        if ((v == "is" || v == "was" || v == "are" || v == "were") && numberMismatch(s, v))
            ++g.hard;
    }
    // "was not." with no word after "not": the negation dangles.
    for (std::size_t i = 0; i + 2 < w.size(); ++i) {
        if (beForms.count(w[i]) && w[i + 1] == "not" && isPunctToken(w[i + 2])) ++g.soft;
    }
    return g;
}

// The gate: a reply has to be a sentence, not a bag of words.
bool passesGate(const std::vector<std::string>& w) {
    return grammarBreaks(w).hard == 0;
}

double grammarScore(const std::vector<std::string>& w) {
    const GrammarBreaks g = grammarBreaks(w);
    if (g.hard > 0) return 0.0;
    return clamp01(1.0 - 0.25 * (double)g.soft);
}

// "how are you", "how are you doing", "how do you feel", "how's it going",
// "how is everything": a question about the system's own state. The match
// keeps only these state forms, so a question that opens the same way but
// asks about something else ("how is it made?", "how are they?", "how are
// you built?") goes through the decoder.
bool isSelfStateQuestion(const std::vector<std::string>& words) {
    std::vector<std::string> w;
    for (const auto& t : words) {
        if (t.empty() || isPunctToken(t)) continue;
        w.push_back(t);
    }
    // "how's" can arrive as one token or split into "how", "'", "s".
    if (!w.empty() && (w[0] == "how's" || w[0] == "how\xE2\x80\x99s")) {
        w[0] = "how";
        w.insert(w.begin() + 1, "is");
    } else if (w.size() >= 2 && w[0] == "how" && w[1] == "s") {
        w[1] = "is";
    }
    if (w.empty() || w[0] != "how") return false;
    // A state opener accepts only a short list of state words after it. Any
    // other word makes it a general question.
    auto tailOk = [&](std::size_t from, std::initializer_list<const char*> ok) {
        if (w.size() <= from) return true;
        for (const char* t : ok)
            if (w[from] == t) return true;
        return false;
    };
    if (w.size() >= 2 && (w[1] == "are" || w[1] == "r")) {
        if (w.size() == 2) return true;
        if (w[2] == "you" || w[2] == "u")
            return tailOk(3, {"doing", "going", "feeling", "today", "now", "tonight",
                              "keeping", "holding"});
        if (w[2] == "things") return tailOk(3, {"going", "today", "now"});
        return false;
    }
    if (w.size() >= 4 && (w[1] == "do" || w[1] == "does") &&
        (w[2] == "you" || w[2] == "u") && w[3] == "feel" &&
        tailOk(4, {"today", "now", "tonight"}))
        return true;
    if (w.size() >= 2 && w[1] == "is") {
        if (w.size() == 2) return true;
        if (w[2] == "everything" || w[2] == "life")
            return tailOk(3, {"going", "today", "now"});
        if (w[2] == "it") return tailOk(3, {"going"});
        return false;
    }
    return false;
}

// One word for the state the field is in; the same words Observer uses.
std::string fieldMood(const CognitiveField& f) {
    if (f.valence < -0.25) return f.phi > 0.55 ? "heavy" : "low";
    if (f.valence > 0.25) return f.arousal > 0.60 ? "bright" : "warm";
    if (f.arousal > 0.65) return "alert";
    if (f.phi > 0.60) return "clear";
    return "steady";
}

std::string fieldTrustWord(const CognitiveField& f) {
    if (f.trust < 0.40) return "low";
    if (f.trust > 0.70) return "high";
    return "moderate";
}

// The base temperature comes from the substrate: curiosity and arousal open
// the sampling, certainty and a strong quale close it.
double baseTemperature(const CognitiveField& f, const Percept& p) {
    double curiosity = clamp01(f.curiosity > 0.0 ? f.curiosity : 0.5);
    double arousal = clamp01(std::max(f.arousal, p.arousal));
    double certainty = f.valid ? clamp01(f.certainty) : 0.5;
    double qualia = clamp01(f.qualia);
    return clampd(0.50 + 0.25 * curiosity + 0.08 * arousal - 0.20 * (certainty - 0.5) -
                      0.08 * qualia,
                  0.40, 0.90);
}

// Score one attempt: how well it reads, how much of the prompt it answers,
// how much of it the web grounds, whether it passes the gate, how many
// derived facts it touches, whether its content words stay on the topic, and
// the price of any contradiction.
void finalizeAttempt(Attempt& at, const std::unordered_set<std::string>& promptSet,
                     const std::unordered_set<std::string>& derivedSet,
                     const std::unordered_set<std::string>& groundedSet,
                     bool needPrompt, bool needLink) {
    static const auto& glue = glueWords();
    int promptHit = 0;
    for (const auto& s : promptSet) {
        for (const auto& w : at.words) {
            if (w == s) { ++promptHit; break; }
        }
    }
    at.coverage = promptSet.empty() ? 0.0 : clamp01((double)promptHit / (double)promptSet.size());

    // A reply that never names a prompt word does not answer the prompt.
    at.valid = passesGate(at.words) && (!needPrompt || promptHit > 0);
    at.grammar = grammarScore(at.words);

    int content = 0, grounded = 0;
    for (const auto& w : at.words) {
        if (glue.count(w) || isPunctToken(w)) continue;
        ++content;
        if (promptSet.count(w) || derivedSet.count(w) || groundedSet.count(w)) ++grounded;
    }
    at.grounding = content > 0 ? (double)grounded / (double)content : 0.0;
    at.coherence = coherenceOf(at.words, promptSet, derivedSet, groundedSet);

    if (!derivedSet.empty()) {
        int hits = 0;
        for (const auto& d : derivedSet) {
            for (const auto& w : at.words) {
                if (w == d) { ++hits; break; }
            }
        }
        at.derived = clamp01((double)hits / (double)derivedSet.size());
    }

    try {
        int v = 0;
        Web::get().contradicts(at.words, &v);
        at.violations = v;
    } catch (...) { at.violations = 0; }

    // A clean, topic-anchored sentence leads. The decoder is small, so its
    // confidence is one signal among several rather than the main one: the
    // sentence shape, the grammar score and an honest coherence score carry
    // more weight than the decoder's mean log-probability.
    static const std::unordered_set<std::string> linkVerbs = {
        "is", "are", "was", "were", "has", "have", "had", "can", "will", "may",
        "means", "lives"
    };
    const double subjectFirst =
        (!at.words.empty() && promptSet.count(at.words.front())) ? 1.0 : 0.0;
    const double linkSecond =
        (at.words.size() >= 2 && linkVerbs.count(at.words[1])) ? 1.0 : 0.0;
    const double linkBonus = needLink ? 0.05 : 0.02;
    // A sentence that runs past 8 words loses a little for every extra word:
    // a coherent reply says one thing and stops. A planned sentence from a
    // proven web claim or grounded evidence is credited a little over a drawn
    // one, so a fact does not lose to a fluent guess. The decoder's
    // log-probability carries little weight because the model is small; the
    // grammar, coherence and grounding scores do most of the work.
    const double overLength = at.words.size() > 8 ? (double)(at.words.size() - 8) : 0.0;
    at.score = 0.06 * at.lpNorm + 0.16 * at.coverage + 0.17 * at.grounding +
               0.23 * at.grammar + 0.24 * at.coherence + 0.02 * at.derived +
               0.02 * subjectFirst + linkBonus * linkSecond + 0.05 * (at.planned ? 1.0 : 0.0) -
               0.015 * overLength - 0.40 * (double)at.violations;
}

// A planned sentence from a solid web claim for a definition question:
// "Cat is a pet." The decoder scores it like any drawn attempt, so it is kept
// only when it scores best.
bool buildClaimAttempt(const std::string& subject, const std::vector<int>& promptIds,
                       const std::vector<std::string>& tokens, int V,
                       const std::unordered_map<std::string, double>& evidence,
                       const std::unordered_set<std::string>& promptSet,
                       const std::unordered_set<std::string>& derivedSet,
                       const std::unordered_set<std::string>& groundedSet,
                       bool needPrompt, bool needLink, Attempt& out) {
    if (subject.empty()) return false;
    Model& model = Model::get();
    std::string object;
    double bestConf = -1.0;
    double bestEv = -1.0;
    try {
        for (const auto& t : Web::get().lookup(subject, 16)) {
            if (t.relation != "is-a" || t.subject != subject) continue;
            if (!isWordLike(t.object) || stopWords().count(t.object)) continue;
            if (relationLabels().count(t.object) || notAfterDeterminer().count(t.object)) continue;
            if (t.object == subject || !hasVowel(t.object)) continue;
            if (!Web::get().prove(subject, "is-a", t.object, nullptr, 1)) continue;
            const auto eit = evidence.find(t.object);
            const double ev = eit != evidence.end() ? eit->second : 0.0;
            // Evidence weights within 0.05 count as a tie; the alphabetically
            // first word breaks it so the pick is stable across runs.
            if (t.confidence > bestConf + 1e-9 ||
                (std::fabs(t.confidence - bestConf) <= 1e-9 &&
                 (ev > bestEv + 0.05 ||
                  (std::fabs(ev - bestEv) <= 0.05 && t.object < object)))) {
                bestConf = t.confidence;
                bestEv = ev;
                object = t.object;
            }
        }
    } catch (...) { return false; }
    if (object.empty()) return false;
    Attempt at;
    const std::string be = looksPlural(subject) ? "are" : "is";
    if (looksAdjective(object)) at.words = {subject, be, object, "."};
    else at.words = {subject, be, wantsAn(object) ? "an" : "a", object, "."};
    // Teacher-forced confidence under the decoder. Words outside the decoder
    // vocabulary (the closing ".") are left out of the score; they used to
    // fail the whole plan, which kept every claim plan out of the loop.
    const int ctx = model.config().ctx > 0 ? model.config().ctx : 96;
    std::vector<int> ids = promptIds;
    double lpSum = 0.0;
    int lpN = 0;
    for (const auto& w : at.words) {
        if ((int)ids.size() > ctx - 1)
            ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (ctx - 1)));
        int id = -1;
        for (int i = 0; i < V; ++i)
            if (tokens[(std::size_t)i] == w) { id = i; break; }
        if (id < 0) continue;
        std::vector<float> lg;
        try { lg = model.logits(ids); } catch (...) { break; }
        if ((int)lg.size() != V) break;
        double mx = (double)lg[0];
        for (float v : lg) mx = std::max(mx, (double)v);
        double Z = 0.0;
        for (float v : lg) Z += std::exp((double)v - mx);
        if (!(Z > 0.0) || !std::isfinite(Z)) break;
        // Log-space probability: a very unlikely word makes the mean fall, it
        // does not throw the claim away.
        lpSum += (double)lg[(std::size_t)id] - mx - std::log(Z);
        ++lpN;
        ids.push_back(id);
    }
    at.lp = lpN > 0 ? lpSum / (double)lpN : -6.0;
    at.lpNorm = clamp01((at.lp + 4.0) / 4.0);
    at.planned = true;
    finalizeAttempt(at, promptSet, derivedSet, groundedSet, needPrompt, needLink);
    out = at;
    return true;
}

// A short sentence from the strongest web evidence about the subject: the
// subject, a linking verb, and one grounded word the web ties to it ("Cat is
// domestic.", "Sky is blue."). It is a general frame, not a stored answer; the
// decoder scores it and a drawn attempt can still beat it. Only words above
// the evidence bar fill the frame, and a word that cannot stand in a frame is
// skipped before the top candidates are picked, so it cannot hide a usable
// word behind it.
bool buildEvidenceAttempt(const std::string& subject,
                          const std::unordered_map<std::string, double>& evidence,
                          const std::vector<int>& promptIds,
                          const std::vector<std::string>& tokens, int V,
                          const std::unordered_set<std::string>& promptSet,
                          const std::unordered_set<std::string>& derivedSet,
                          const std::unordered_set<std::string>& groundedSet,
                          bool needPrompt, bool needLink, Attempt& out) {
    if (subject.empty()) return false;
    Model& model = Model::get();
    struct Cand {
        std::string word;
        double link = 0.0;
        double ev = 0.0;
    };
    std::vector<Cand> cands;
    try {
        for (const auto& nb : Web::get().neighbours(subject, 24)) {
            const std::string& w = nb.first;
            if (nb.second < 0.30) continue;
            if (!isWordLike(w) || w.size() < 3 || !hasVowel(w)) continue;
            if (stopWords().count(w) || glueWords().count(w) || whWords().count(w) ||
                subjectPronouns().count(w) || auxiliaries().count(w) ||
                determiners().count(w) || relationLabels().count(w))
                continue;
            // A noun from the question is not evidence about it:
            // "Man is money." answers nothing. A quality word from the
            // question still fits ("Sky is blue.").
            if (promptSet.count(w) && !looksAdjective(w)) continue;
            // A plural neighbour cannot stand in the frame ("country is
            // quadlings"); a singular count noun cannot follow a plural
            // subject ("ships are a sail").
            if (looksPlural(w)) continue;
            if (looksPlural(subject) && !looksAdjective(w) && !noArticle().count(w)) continue;
            auto it = evidence.find(w);
            const double ev = it != evidence.end() ? it->second : 0.0;
            if (ev < 0.15) continue;  // the word must be grounded evidence
            cands.push_back({w, nb.second, ev});
        }
    } catch (...) { return false; }
    if (cands.empty()) return false;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.ev != b.ev) return a.ev > b.ev;
        return a.link > b.link;
    });
    if (cands.size() > 2) cands.resize(2);

    const std::string be = looksPlural(subject) ? "are" : "is";
    const int ctx = model.config().ctx > 0 ? model.config().ctx : 96;
    Attempt best;
    bool have = false;
    auto scoreFrame = [&](const std::vector<std::string>& words, Attempt& at) {
        at.words = words;
        std::vector<int> ids = promptIds;
        double lpSum = 0.0;
        int lpN = 0;
        for (const auto& w : at.words) {
            if ((int)ids.size() > ctx - 1)
                ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (ctx - 1)));
            int id = -1;
            for (int i = 0; i < V; ++i)
                if (tokens[(std::size_t)i] == w) { id = i; break; }
            if (id < 0) continue;
            std::vector<float> lg;
            try { lg = model.logits(ids); } catch (...) { break; }
            if ((int)lg.size() != V) break;
            double mx = (double)lg[0];
            for (float v : lg) mx = std::max(mx, (double)v);
            double Z = 0.0;
            for (float v : lg) Z += std::exp((double)v - mx);
            if (!(Z > 0.0) || !std::isfinite(Z)) break;
            lpSum += (double)lg[(std::size_t)id] - mx - std::log(Z);
            ++lpN;
            ids.push_back(id);
        }
        at.lp = lpN > 0 ? lpSum / (double)lpN : -6.0;
        at.lpNorm = clamp01((at.lp + 4.0) / 4.0);
        at.planned = true;
        finalizeAttempt(at, promptSet, derivedSet, groundedSet, needPrompt, needLink);
    };
    for (const auto& c : cands) {
        // A quality word takes no article ("cat is domestic", "sky is blue");
        // a mass noun takes none ("country is air"); a count noun takes one
        // ("machine is a computer").
        Attempt at;
        if (looksAdjective(c.word) || noArticle().count(c.word))
            scoreFrame({subject, be, c.word, "."}, at);
        else
            scoreFrame({subject, be, wantsAn(c.word) ? "an" : "a", c.word, "."}, at);
        if (at.valid && (!have || at.score > best.score)) { best = at; have = true; }
    }
    if (!have) return false;
    out = best;
    return true;
}

// A plain answer about the system's own state for "how are you": the mood
// and the trust are read from the field the turn runs in. It is scored like
// any drawn attempt, so the thought trace shows the same numbers.
bool buildSelfReportAttempt(const CognitiveField& field, const std::vector<int>& promptIds,
                            const std::vector<std::string>& tokens, int V,
                            const std::unordered_set<std::string>& promptSet,
                            const std::unordered_set<std::string>& derivedSet,
                            const std::unordered_set<std::string>& groundedSet,
                            bool needPrompt, bool needLink, Attempt& out) {
    Model& model = Model::get();
    Attempt at;
    // The first clause names the prompt word, so the reply answers what was
    // asked: "how everything is", "how i am doing", "how I feel".
    at.words = {"you", "ask", "how"};
    if (promptSet.count("everything")) {
        at.words.push_back("everything");
        at.words.push_back("is");
    } else if (promptSet.count("things")) {
        at.words.push_back("things");
        at.words.push_back("are");
    } else if (promptSet.count("life")) {
        at.words.push_back("life");
        at.words.push_back("is");
    } else if (promptSet.count("doing")) {
        at.words.push_back("i");
        at.words.push_back("am");
        at.words.push_back("doing");
    } else if (promptSet.count("going")) {
        at.words.push_back("it");
        at.words.push_back("is");
        at.words.push_back("going");
    } else if (promptSet.count("it")) {
        at.words.push_back("it");
        at.words.push_back("is");
    } else {
        at.words.push_back("i");
        at.words.push_back("feel");
    }
    at.words.insert(at.words.end(),
                    {".", "i", "feel", fieldMood(field), ",", "and", "my", "trust", "is",
                     fieldTrustWord(field), "."});
    const int ctx = model.config().ctx > 0 ? model.config().ctx : 96;
    std::vector<int> ids = promptIds;
    double lpSum = 0.0;
    int lpN = 0;
    for (const auto& w : at.words) {
        if ((int)ids.size() > ctx - 1)
            ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (ctx - 1)));
        std::vector<float> lg;
        try { lg = model.logits(ids); } catch (...) { break; }
        if ((int)lg.size() != V) break;
        int id = -1;
        for (int i = 0; i < V; ++i)
            if (tokens[(std::size_t)i] == w) { id = i; break; }
        if (id < 0) break;
        double mx = (double)lg[0];
        for (float v : lg) mx = std::max(mx, (double)v);
        double Z = 0.0;
        for (float v : lg) Z += std::exp((double)v - mx);
        if (!(Z > 0.0) || !std::isfinite(Z)) break;
        lpSum += (double)lg[(std::size_t)id] - mx - std::log(Z);
        ++lpN;
        ids.push_back(id);
    }
    at.lp = lpN > 0 ? lpSum / (double)lpN : -4.0;
    at.lpNorm = clamp01((at.lp + 4.0) / 4.0);
    at.planned = true;
    finalizeAttempt(at, promptSet, derivedSet, groundedSet, needPrompt, needLink);
    out = at;
    return true;
}

// Draw one attempt from the decoder with the web and the substrate biasing
// every step.
Attempt drawAttempt(const std::vector<std::string>& tokens, int V, int unk, int eos,
                    int userTag, int irisTag, const std::vector<int>& promptIds,
                    const std::vector<int>& answerIds, int openId,
                    const std::vector<double>& staticBias,
                    const std::vector<ScanRow>& scan, const Tuning& tun,
                    const std::unordered_set<std::string>& promptSet,
                    const std::unordered_set<std::string>& derivedSet,
                    const std::unordered_set<std::string>& groundedSet, bool needPrompt,
                    bool needLink, double coherencePenalty, double temperature,
                    std::mt19937_64& rng, int maxNew) {
    Attempt at;
    Model& model = Model::get();
    const int ctx = model.config().ctx > 0 ? model.config().ctx : 96;

    std::vector<int> ids = promptIds;
    if ((int)ids.size() > ctx - 1) ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (ctx - 1)));

    std::unordered_map<int, int> used;
    std::unordered_set<std::string> seenTri;
    std::unordered_set<std::string> seenQuad;
    std::unordered_map<int, float> prevProb;  // look-back: last step's top distribution
    double lpSum = 0.0;
    int lpN = 0;
    int contentUsed = 0;

    std::vector<std::pair<double, int>> cand;
    cand.reserve((std::size_t)V);
    std::vector<double> row((std::size_t)V, 0.0);

    const auto& det = determiners();
    const auto& glue = glueWords();
    // When the context ends on the prompt's subject word, that word is the
    // opening of the reply. The decoder continues from it as it does in a
    // corpus sentence, so the reply starts on the prompt and stays fluent.
    // `openId` is that subject word (-1 when the subject is not in the
    // vocabulary); relation tokens before it are context, not reply words.
    if (openId >= 0 && openId < V && !tokens[(std::size_t)openId].empty()) {
        at.words.push_back(tokens[(std::size_t)openId]);
        used[openId] = 1;
    }
    // Words tied straight to the core of the prompt (the prompt words and
    // their derived facts). The coherence guard allows only these words and
    // the topic words themselves; a content word must earn its place.
    std::unordered_set<std::string> coreLinks;
    for (const auto& s : promptSet)
        for (const auto& nb : webLinks(s)) coreLinks.insert(nb);
    for (const auto& s : derivedSet)
        for (const auto& nb : webLinks(s)) coreLinks.insert(nb);
    if (!at.words.empty() && isContentWord(at.words.front())) ++contentUsed;

    for (int step = 0; step < maxNew; ++step) {
        std::vector<float> lg;
        try { lg = model.logits(ids); } catch (...) { break; }
        if ((int)lg.size() != V) break;

        const std::string lastWord = at.words.empty() ? std::string() : at.words.back();
        // Words that tended to follow the last word in the corpus keep the
        // sentence fluent while the decoder is still learning.
        static thread_local std::unordered_map<std::string, std::unordered_map<int, double>> flowCache;
        const std::unordered_map<int, double>* flow = nullptr;
        if (!lastWord.empty()) {
            auto fit = flowCache.find(lastWord);
            if (fit == flowCache.end()) {
                std::unordered_map<int, double> m;
                try {
                    for (const auto& nb : Web::get().neighbours(lastWord, 24)) {
                        // Weak corpus followers stay out of the fluency bonus.
                        if (nb.second < 0.25) continue;
                        const int nid = Model::get().idOf(nb.first);
                        if (nid > 0) m[nid] = nb.second;
                    }
                } catch (...) {}
                fit = flowCache.emplace(lastWord, std::move(m)).first;
            }
            flow = &fit->second;
        }
        static const std::unordered_set<int> tagIds = {Model::get().unkId(), Model::get().userTagId(),
                                                       Model::get().irisTagId(), Model::get().eosId()};
        const bool verbSoFar = hasVerb(at.words);
        cand.clear();
        for (int id = 0; id < V; ++id) {
            if (id == unk || id == userTag || id == irisTag) continue;
            if (id == eos) {
                // End the sentence only when it is already a full clause.
                if (at.words.size() < 3 || !verbSoFar) continue;
                if (danglingEnd().count(at.words.back())) continue;
            }
            const std::string& t = tokens[(std::size_t)id];
            if (t.empty() || isPunctToken(t)) continue;
            if (at.words.empty() && step == 0 && badStarts().count(t)) continue;
            if (!lastWord.empty() && det.count(t) && det.count(lastWord)) continue;
            if (!lastWord.empty() && det.count(lastWord) && isClippedEnding(t)) continue;
            // "the how", "a be", "my not": the determiner asks for a noun.
            if (!lastWord.empty() && det.count(lastWord) && notAfterDeterminer().count(t))
                continue;
            // "a elephant", "an table".
            if (!lastWord.empty() && articleMismatch(lastWord, t)) continue;
            // "a videos": no plural noun behind a singular article.
            if (!lastWord.empty() && (lastWord == "a" || lastWord == "an") &&
                looksPlural(t))
                continue;
            // "is videos": a singular be-verb takes no plural noun.
            if ((lastWord == "is" || lastWord == "was") && isContentWord(t) &&
                looksPlural(t) && !pluralInvariant().count(t) && !singularS().count(t))
                continue;
            // Auxiliary and pronoun agreement: never draw "are been",
            // "you is" / "he are" / "dog are".
            if (!lastWord.empty()) {
                static const std::unordered_set<std::string> bePre = {
                    "is", "are", "was", "were", "am", "be"
                };
                if (bePre.count(lastWord) && t == "been") continue;
                if (lastWord == "i" && (t == "is" || t == "are")) continue;
                if (lastWord == "you" && (t == "is" || t == "was")) continue;
                if ((lastWord == "he" || lastWord == "she" || lastWord == "it") &&
                    (t == "are" || t == "were")) continue;
                if ((lastWord == "we" || lastWord == "they") &&
                    (t == "is" || t == "was")) continue;
                if ((t == "is" || t == "was" || t == "are" || t == "were") &&
                    numberMismatch(lastWord, t))
                    continue;
            }
            double s = (double)lg[(std::size_t)id] + staticBias[(std::size_t)id];
            // The end of a sentence is a real choice: a clause with a verb and
            // at least one anchored content word after the subject can stop.
            if (id == eos && verbSoFar && contentUsed >= 2) s += 1.5;
            // The prompt words are in reach at the start of the reply. After
            // that the decoder leads, so the sentence stays fluent.
            if (!tagIds.count(id)) {
                bool isPromptWord = false;
                for (int pi : answerIds) if (pi == id) { isPromptWord = true; break; }
                if (isPromptWord && used.find(id) == used.end())
                    s += step == 0 ? 2.5 : (step == 1 ? 1.2 : (step == 2 ? 0.6 : 0.2));
            }
            if (flow) {
                auto fl = flow->find(id);
                if (fl != flow->end()) s += 0.6 * fl->second;
            }
            // A sentence that ends on "was not." / "is not." dangles.
            if (isPunctToken(t) && at.words.size() >= 2 && lastWord == "not") {
                static const std::unordered_set<std::string> bePre2 = {
                    "is", "are", "was", "were", "am", "be", "been"
                };
                if (bePre2.count(at.words[at.words.size() - 2])) s -= 2.5;
            }
            // A definition question ("what is a cat?") reads best when a
            // linking verb follows the subject; the relation tokens in the
            // context can pull the decoder away from it, so push it lightly.
            if (needLink && step == 0 && openId >= 0 && at.words.size() == 1) {
                static const std::unordered_set<std::string> linkWords = {"is", "are", "was", "were"};
                if (linkWords.count(t)) s += 4.0;
            }
            // Coherence guard: every content word must be a topic word or
            // directly tied to the prompt core. In hard mode an unanchored
            // content word is never drawn.
            if ((coherencePenalty > 0.0 || tun.coherenceHard) && isContentWord(t)) {
                const bool topic = promptSet.count(t) || derivedSet.count(t) ||
                                   groundedSet.count(t);
                if (!topic && !coreLinks.count(t)) {
                    if (tun.coherenceHard) continue;
                    s -= coherencePenalty;
                }
            }
            auto uit = used.find(id);
            if (uit != used.end() && !glue.count(t)) {
                // A content word is used once, and only once.
                if (uit->second >= 1) continue;
                s -= 5.0;
            } else if (uit != used.end()) {
                s -= tun.glueRepeatPenalty * (double)uit->second;
            }
            if (at.words.size() >= 2) {
                std::string key = std::to_string(ids[ids.size() - 2]) + "," +
                                  std::to_string(ids[ids.size() - 1]) + "," + std::to_string(id);
                if (seenTri.count(key)) s -= 5.0;
            }
            if (tun.fourgramPenalty > 0.0 && ids.size() >= 3) {
                std::string qkey = std::to_string(ids[ids.size() - 3]) + "," +
                                   std::to_string(ids[ids.size() - 2]) + "," +
                                   std::to_string(ids[ids.size() - 1]) + "," + std::to_string(id);
                if (seenQuad.count(qkey)) s -= tun.fourgramPenalty;
            }
            cand.emplace_back(s, id);
        }
        if (cand.empty()) break;

        const std::size_t topN = std::min<std::size_t>(24, cand.size());
        std::partial_sort(cand.begin(), cand.begin() + (long)topN, cand.end(),
                          [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                              return a.first > b.first;
                          });

        const double T = std::max(0.05, temperature);
        double mx = cand[0].first;
        double Z = 0.0;
        for (std::size_t i = 0; i < topN; ++i) {
            double e = std::exp((cand[i].first - mx) / T);
            row[i] = e;
            Z += e;
        }
        if (!(Z > 0.0) || !std::isfinite(Z)) break;

        // Look-back decoding (Lu et al. 2023, simplified): when this step's
        // distribution moves far from the previous step (KL), tokens whose
        // probability rose the most are penalised, so the reply does not
        // drift to a new subject.
        if (tun.lookback > 0.0 && !prevProb.empty()) {
            double kl = 0.0;
            for (std::size_t i = 0; i < topN; ++i) {
                const double pc = row[i] / Z;
                const auto pi = prevProb.find(cand[i].second);
                const double pp = pi != prevProb.end() ? (double)pi->second : 1e-4;
                kl += pc * std::log(pc / pp);
            }
            if (kl > tun.lookbackThreshold) {
                const double z0 = Z;
                Z = 0.0;
                for (std::size_t i = 0; i < topN; ++i) {
                    const double pc = row[i] / z0;
                    const auto pi = prevProb.find(cand[i].second);
                    const double pp = pi != prevProb.end() ? (double)pi->second : 1e-4;
                    const double rise = std::max(0.0, pc - pp);
                    row[i] *= std::exp(-tun.lookback * 10.0 * rise);
                    Z += row[i];
                }
            }
        }
        {
            std::unordered_map<int, float> curProb;
            for (std::size_t i = 0; i < topN; ++i)
                curProb[cand[i].second] = (float)(row[i] / Z);
            prevProb.swap(curProb);
        }

        std::uniform_real_distribution<double> u(0.0, 1.0);
        double r = u(rng) * Z;
        std::size_t pick = topN - 1;
        double acc = 0.0;
        for (std::size_t i = 0; i < topN; ++i) {
            acc += row[i];
            if (r <= acc) { pick = i; break; }
        }
        const double p = std::max(1e-12, row[pick] / Z);
        lpSum += std::log(p);
        ++lpN;

        const int id = cand[pick].second;
        if (id == eos) break;
        const std::string t = tokens[(std::size_t)id];
        used[id]++;
        if (at.words.size() >= 2) {
            std::string key = std::to_string(ids[ids.size() - 2]) + "," +
                              std::to_string(ids[ids.size() - 1]) + "," + std::to_string(id);
            seenTri.insert(key);
        }
        if (ids.size() >= 3) {
            std::string qkey = std::to_string(ids[ids.size() - 3]) + "," +
                               std::to_string(ids[ids.size() - 2]) + "," +
                               std::to_string(ids[ids.size() - 1]) + "," + std::to_string(id);
            seenQuad.insert(qkey);
        }
        if (id != eos) at.words.push_back(t);
        if (id != eos && isContentWord(t)) ++contentUsed;
        ids.push_back(id);
        if ((int)ids.size() > ctx) ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - ctx));
        if (t == "." || t == "!" || t == "?") break;
    }

    // Trim a hanging tail before the attempt is judged, so the gate and the
    // reply see the same sentence.
    trimTail(at.words);
    at.lp = lpN > 0 ? lpSum / (double)lpN : -6.0;
    at.lpNorm = clamp01((at.lp + 4.0) / 4.0);
    finalizeAttempt(at, promptSet, derivedSet, groundedSet, needPrompt, needLink);
    return at;
}

std::string trainerLoop() {
    // Let the server start before the first background session.
    for (int i = 0; i < 400 && !g_stop.load(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    while (!g_stop.load()) {
        try {
            if (Model::get().ready()) {
                Model::get().trainMore(g_sentences, 40.0, g_log);
                Model::get().save();
                auto s = Model::get().stats();
                logLine("palm bridge: background training — loss " +
                        std::to_string(s.loss) + ", steps " + std::to_string(s.steps));
            }
        } catch (...) {}
        for (int i = 0; i < 100 && !g_stop.load(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return std::string();
}

}  // namespace

void boot(const std::vector<std::vector<std::string>>& sentences,
          const std::function<void(const std::string&)>& log) {
    std::lock_guard<std::recursive_mutex> lk(g_boot_mu);
    if (g_booted.load()) return;
    g_log = log;
    try {
        const auto t0 = Clock::now();
        g_sentences = sentences;

        logLine("palm bridge: building the semantic web (" +
                std::to_string(g_sentences.size()) + " sentences)");
        try { Web::get().build(g_sentences, log); } catch (...) {}
        const auto ws = Web::get().stats();
        logLine("palm bridge: web — " + std::to_string(ws.nodes) + " nodes, " +
                std::to_string(ws.edges) + " edges, " + std::to_string(ws.triples) +
                " triples");

        logLine("palm bridge: training the decoder (budget 90 s)");
        try { Model::get().boot(g_sentences, 90.0, log); } catch (...) {}
        const auto ms = Model::get().stats();
        logLine("palm bridge: decoder — " + std::to_string(ms.params) + " params, loss " +
                std::to_string(ms.loss) + ", steps " + std::to_string(ms.steps) +
                ", " + std::to_string((int)ms.seconds) + " s");

        // Preload every decoder token into the semantic web and the 3D Perlin
        // headspace once, before the first reply.
        ensurePreloaded(Model::get());
        logLine("palm bridge: preloaded all tokens — " + std::to_string(g_preloaded_tokens) +
                " tokens, " + std::to_string(g_preload_web_added) + " new web nodes, " +
                std::to_string(g_preload_headspace) + " headspace homes");

        {
            std::lock_guard<std::mutex> sl(g_stats_mu);
            g_last.ready = Model::get().ready();
            g_last.web_built = ws.built;
            g_last.preloaded_tokens = g_preloaded_tokens;
        }
        g_boot_seconds = std::chrono::duration<double>(Clock::now() - t0).count();
        g_stop.store(false);
        g_booted.store(true);

        if (!g_trainer.joinable() && Model::get().ready()) {
            logLine("palm bridge: boot took " + std::to_string((int)g_boot_seconds) +
                    " s; background trainer starts");
            g_trainer = std::thread([] { trainerLoop(); });
        }
    } catch (...) {
        logLine("palm bridge: boot failed, legacy reply path stays in use");
    }
}

bool ready() {
    try { return Model::get().ready(); } catch (...) { return false; }
}

std::string reply(const std::string& input, const CognitiveField& field,
                  const Percept& percept, std::uint64_t seed) {
    try {
        if (!ready()) return std::string();
        Model& model = Model::get();
        Web& web = Web::get();
        const int V = model.vocabSize();
        if (V <= 0) return std::string();
        ensurePreloaded(model);

        // ── 1. parse ─────────────────────────────────────────────────────
        std::vector<std::string> inWords = Model::words(input);
        if (inWords.empty()) return std::string();
        const bool selfState = isSelfStateQuestion(inWords);

        static const std::unordered_set<std::string> stop = stopWords();
        std::vector<std::string> seeds;
        std::unordered_set<std::string> seedSet;
        for (const auto& w : inWords) {
            if (!isWordLike(w) || stop.count(w) || seedSet.count(w)) continue;
            seedSet.insert(w);
            seeds.push_back(w);
        }
        if (seeds.empty()) {
            for (const auto& w : inWords) {
                if (!isWordLike(w) || seedSet.count(w)) continue;
                seedSet.insert(w);
                seeds.push_back(w);
            }
            // "how are you" has no content word. Rank the fallback so a
            // pronoun subject comes first: the reply opens on "you", not on
            // the question word or an auxiliary.
            auto rank = [](const std::string& w) {
                if (subjectPronouns().count(w)) return 0;
                if (auxiliaries().count(w)) return 2;
                if (whWords().count(w)) return 3;
                return 1;
            };
            std::stable_sort(seeds.begin(), seeds.end(),
                             [&](const std::string& a, const std::string& b) {
                                 return rank(a) < rank(b);
                             });
        }
        if (seeds.empty()) return std::string();

        // ── 2. retrieve ──────────────────────────────────────────────────
        std::unordered_map<std::string, double> evidence;  // word -> raw evidence
        auto addEvidence = [&](const std::string& w, double v) {
            if (!isWordLike(w) || stop.count(w) || !std::isfinite(v)) return;
            evidence[w] += v;
        };
        std::unordered_set<std::string> promptSet;
        for (const auto& s : seeds) {
            promptSet.insert(s);
            addEvidence(s, 1.0);
        }
        // Only the stronger part of the corpus evidence reaches the reply:
        // tiny spread mass, weak neighbours and long tail fact targets are
        // dropped so the topic set stays tight as the corpus grows.
        std::vector<std::pair<std::string, double>> spread;
        try { spread = web.spread(seeds, 3, 24); } catch (...) {}
        for (const auto& [w, mass] : spread) {
            if (mass < 0.03) continue;
            addEvidence(w, clamp01(mass) * 0.6);
        }
        for (const auto& s : seeds) {
            try {
                for (const auto& n : web.neighbours(s, 4)) {
                    if (n.second < 0.25) continue;
                    addEvidence(n.first, n.second * 0.30);
                }
            } catch (...) {}
        }
        for (const auto& s : seeds) {
            try {
                for (const auto& rt : web.relationTokens(s, 4)) {
                    const std::size_t colon = rt.find(':');
                    if (colon != std::string::npos && colon + 1 < rt.size())
                        addEvidence(lowerAscii(rt.substr(colon + 1)), 0.20);
                }
            } catch (...) {}
        }

        std::vector<std::string> derived;
        try { derived = web.derive(seeds, 8); } catch (...) {}

        // Depth-3 tree search over derived claims: only for why/how/compare
        // questions. Each node is a claim (subject relation object); a step
        // the rule engine cannot prove, or that repeats a word, is pruned.
        // The chains are added to the derived facts the reply may use.
        bool treeShape = false;
        {
            static const std::unordered_set<std::string> shape = {
                "why", "how", "compare", "compared", "versus", "vs",
                "difference", "differ", "cause", "reason"
            };
            for (const auto& w : inWords) {
                if (shape.count(w)) { treeShape = true; break; }
            }
        }
        std::vector<semweb::Claim> treeClaims;
        std::vector<std::string> treeLines;
        int treePruned = 0;
        if (treeShape) {
            try { treeClaims = web.deriveTree(seeds, 3, 12, &treePruned); } catch (...) {}
            for (const auto& c : treeClaims)
                treeLines.push_back(c.path + " (depth " + std::to_string(c.depth) + ")");
        }
        std::unordered_set<std::string> derivedSet;
        for (const auto& d : derived) {
            for (const auto& w : Model::words(d)) {
                if (!isWordLike(w) || stop.count(w)) continue;
                if (w == "hops" || w == "hop" || w == "derived" || w == "rule" ||
                    w == "part" || w == "kind" || w == "type" || w == "svo" ||
                    w == "depth") continue;
                derivedSet.insert(w);
                addEvidence(w, 0.25);
            }
        }
        // Tree claims add the words of deeper chains to the derived set and a
        // light evidence bump. A word the 2-hop derive step already added
        // keeps its weight once; deeper claims count a little less.
        for (const auto& c : treeClaims) {
            const double w = clampd(0.22 - 0.04 * (double)(c.depth - 1), 0.10, 0.22);
            for (const auto& wd : Model::words(c.path)) {
                if (!isWordLike(wd) || stop.count(wd) || wd == "depth") continue;
                if (derivedSet.insert(wd).second) addEvidence(wd, w);
            }
        }
        for (const auto& a : field.anchors) {
            const std::string w = lowerAscii(a);
            if (isWordLike(w) && !stop.count(w))
                addEvidence(w, 0.5 * (0.5 + clamp01(field.workspace)));
        }
        // The headspace offers the words it holds near the player (the focused
        // word and nearby pins). They join the evidence like light anchors, so
        // moving, pinning and focusing in the 3D world change what the reply
        // talks about.
        try {
            for (const auto& fw : headspace::World::get().focusWords()) {
                if (isWordLike(fw.word) && !stop.count(fw.word))
                    addEvidence(fw.word, 0.45 * clamp01(fw.weight));
            }
        } catch (...) {}
        // A question about the system's own state is grounded in the field:
        // the words of the answer count as evidence of this turn.
        if (selfState) {
            addEvidence("feel", 1.0);
            addEvidence("trust", 1.0);
            addEvidence(fieldMood(field), 1.0);
            addEvidence(fieldTrustWord(field), 1.0);
        }
        // Words the web has tied to the prompt strongly enough to count as
        // grounded: the reply uses them to stay on topic.
        // Grounded topic words: the strongest few pieces of evidence, so a
        // large corpus cannot flood the reply loop with weak associations.
        std::unordered_set<std::string> groundedSet;
        {
            std::vector<std::pair<std::string, double>> strong;
            for (const auto& [w, v] : evidence)
                if (v >= kGroundEvidence && w.size() > 1) strong.emplace_back(w, v);
            std::sort(strong.begin(), strong.end(), [](const auto& a, const auto& b) {
                if (a.second != b.second) return a.second > b.second;
                return a.first < b.first;
            });
            if (strong.size() > 12) strong.resize(12);
            for (const auto& [w, v] : strong) groundedSet.insert(w);
        }
        // An open goal pulls the words that answer the prompt.
        if (field.goal > 0.0) {
            for (const auto& s : seeds) addEvidence(s, 0.5 * clamp01(field.goal));
        }

        // The substrate opens or closes the bias: phi couples the layers, so
        // high integration means the web speaks louder.
        const double phi = clamp01(field.phi);
        const double biasScale = 0.6 + 0.8 * phi;

        // ── 3. propose ───────────────────────────────────────────────────
        // Relation tokens in the context window (K-BERT style): the top solid
        // triples of the prompt entities are written as words before the
        // mention, e.g. "kind animal kind pet ... cat". Each relation has a
        // one-word label the vocabulary knows (is-a -> kind, part-of -> part,
        // cause -> cause, antonym -> opposite); the two-word "is a" label and
        // the "of" of "part of" are left out because they read as grammar
        // and pulled the reply away from the subject (measured: link_second
        // 0.476 -> 0.667 with "is a", 0.762 with one-word labels). Salience
        // is how many prompt words touch the same triple; at most 4 triples,
        // 12 tokens. With no in-vocabulary triple the context is unchanged.
        std::vector<std::string> relationTokensUsed;
        std::vector<int> relationIds;
        {
            struct RelTok { std::string token, rel, target; int salience = 0, order = 0; };
            std::vector<RelTok> all;
            std::unordered_map<std::string, std::size_t> idx;
            for (const auto& s : seeds) {
                std::vector<std::string> rts;
                try { rts = web.relationTokens(s, 3); } catch (...) {}
                for (const auto& rt : rts) {
                    const std::size_t colon = rt.find(':');
                    if (colon == std::string::npos || colon + 1 >= rt.size()) continue;
                    const auto it = idx.find(rt);
                    if (it == idx.end()) {
                        RelTok e;
                        e.token = rt;
                        e.rel = rt.substr(0, colon);
                        e.target = lowerAscii(rt.substr(colon + 1));
                        e.salience = 1;
                        e.order = (int)all.size();
                        idx.emplace(rt, all.size());
                        all.push_back(e);
                    } else {
                        all[it->second].salience += 1;
                    }
                }
            }
            std::sort(all.begin(), all.end(), [](const RelTok& a, const RelTok& b) {
                if (a.salience != b.salience) return a.salience > b.salience;
                return a.order < b.order;
            });
            if (all.size() > 4) all.resize(4);
            for (const auto& e : all) {
                const int tid = model.idOf(e.target);
                if (tid == model.unkId()) continue;
                std::vector<int> triple;
                auto put = [&](const std::string& w) {
                    const int id = model.idOf(w);
                    if (id != model.unkId()) triple.push_back(id);
                };
                if (e.rel == "is-a") { put("kind"); }
                else if (e.rel == "part-of") { put("part"); }
                else if (e.rel == "cause") { put("cause"); }
                else if (e.rel == "antonym") { put("opposite"); }
                else if (e.rel != "svo") continue;
                triple.push_back(tid);
                if ((int)(relationIds.size() + triple.size()) > 12) break;
                relationIds.insert(relationIds.end(), triple.begin(), triple.end());
                relationTokensUsed.push_back(e.token);
            }
        }

        // The reply opens on the prompt's subject. The decoder continues from
        // that word, which is how it learned sentences in the corpus. When the
        // subject is not in the vocabulary, the known question words stay as
        // context and the decoder starts freely. `openId` is the subject word
        // when it is in the vocabulary; `answerIds` are the prompt words the
        // reply gets a bonus for naming.
        std::vector<int> promptIds;
        std::vector<int> answerIds;
        int openId = -1;
        for (const auto& s : seeds) {
            const int id = model.idOf(s);
            if (id != model.unkId()) { openId = id; break; }
        }
        if (openId >= 0) {
            for (int id : relationIds) promptIds.push_back(id);
            promptIds.push_back(openId);
            answerIds.push_back(openId);
        } else {
            promptIds.push_back(model.userTagId());
            for (const auto& w : inWords) {
                const int id = model.idOf(w);
                if (id != model.unkId()) {
                    promptIds.push_back(id);
                    answerIds.push_back(id);
                }
            }
            promptIds.push_back(model.irisTagId());
        }

        std::vector<std::string> tokens((std::size_t)V);
        for (int id = 0; id < V; ++id) {
            try { tokens[(std::size_t)id] = model.tokenOf(id); } catch (...) {}
        }

        // ── 3a. scan: process all tokens at once ───────────────────────────
        // Every decoder token is checked in one pass: does it hold a web node,
        // is it tied to the topic by the web, and where is its home on the
        // Perlin island? The drawing loop reads this table, so no token is
        // looked up in the web or the headspace one at a time.
        std::unordered_map<std::string, double> anchorLinks;
        {
            auto markLinks = [&](const std::string& a) {
                try {
                    for (const auto& nb : web.neighbours(a, 24)) {
                        if (nb.second < 0.25) continue;
                        auto it = anchorLinks.find(nb.first);
                        if (it == anchorLinks.end() || nb.second > it->second)
                            anchorLinks[nb.first] = nb.second;
                    }
                } catch (...) {}
            };
            for (const auto& w : promptSet) markLinks(w);
            for (const auto& w : derivedSet) markLinks(w);
            for (const auto& w : groundedSet) markLinks(w);
        }
        std::vector<ScanRow> scan((std::size_t)V);
        std::size_t scanWebGrounded = 0, scanHomes = 0;
        headspace::World* hwPtr = nullptr;
        try { hwPtr = &headspace::World::get(); } catch (...) {}
        for (int id = 0; id < V; ++id) {
            const std::string& t = tokens[(std::size_t)id];
            ScanRow& r = scan[(std::size_t)id];
            if (t.empty() || t.front() == '<') continue;
            r.content = isContentWord(t);
            try { r.inWeb = web.contains(t); } catch (...) {}
            r.topic = promptSet.count(t) || derivedSet.count(t) || groundedSet.count(t);
            const auto al = anchorLinks.find(t);
            if (al != anchorLinks.end()) {
                r.linked = true;
                r.linkWeight = al->second;
            }
            const auto ev = evidence.find(t);
            if (ev != evidence.end()) r.evidence = ev->second;
            if (hwPtr) {
                try {
                    const headspace::TokenGround g = hwPtr->ground(t);
                    r.hasHome = !g.word.empty();
                    r.height = g.ground;
                } catch (...) {}
            }
            r.grounded = r.inWeb && r.hasHome && (r.topic || r.linked || r.evidence >= kGroundEvidence);
            if (r.grounded) ++scanWebGrounded;
            if (r.hasHome) ++scanHomes;
        }
        std::vector<double> staticBias((std::size_t)V, 0.0);
        for (int id = 0; id < V; ++id) {
            const ScanRow& r = scan[(std::size_t)id];
            if (r.evidence > 0.0)
                staticBias[(std::size_t)id] = clampd(biasScale * 1.6 * r.evidence, 0.0, 4.0);
            if (promptSet.count(tokens[(std::size_t)id]))
                staticBias[(std::size_t)id] += biasScale * 1.5;
            // A token the web ties to a topic word starts with a light grounded
            // bonus; this is the scan's grounding reaching the draw.
            if (r.linked && r.content)
                staticBias[(std::size_t)id] += biasScale * 0.35 * r.linkWeight;
        }
        const Tuning tun = tuning();

        // Only a prompt word the decoder can write can be required in the reply.
        bool needPrompt = false;
        for (const auto& s : promptSet) {
            if (model.idOf(s) != model.unkId()) { needPrompt = true; break; }
        }
        // A definition question asks for "X is ...".
        const bool needLink = inWords.size() >= 2 &&
                              (inWords[0] == "what" || inWords[0] == "who") &&
                              (inWords[1] == "is" || inWords[1] == "are" ||
                               inWords[1] == "was" || inWords[1] == "were");
        const double curiosity = clamp01(field.curiosity > 0.0 ? field.curiosity : 0.5);
        const double pe = clamp01(field.prediction_error);
        int K = (int)std::lround(3.0 + 2.0 * curiosity + 1.0 * pe);
        K = (int)clampd((double)K, 3.0, 6.0);

        const double T0 = baseTemperature(field, percept);

        // A definition question can be answered by a planned sentence from a
        // solid web claim ("Cat is a pet."); it is scored like a drawn attempt.
        Attempt plan;
        bool havePlan = false;
        if (selfState) {
            try {
                havePlan = buildSelfReportAttempt(field, promptIds, tokens, V, promptSet,
                                                  derivedSet, groundedSet, needPrompt,
                                                  needLink, plan);
            } catch (...) { havePlan = false; }
        } else if (openId >= 0 && (needLink || inWords[0] == "tell" || inWords[0] == "why" ||
                                  inWords[0] == "how" || inWords[0] == "compare")) {
            const std::string& subject = tokens[(std::size_t)openId];
            Attempt claim, evid;
            bool haveClaim = false, haveEvid = false;
            try {
                haveClaim = buildClaimAttempt(subject, promptIds, tokens, V, evidence,
                                              promptSet, derivedSet, groundedSet, needPrompt,
                                              needLink, claim) && claim.valid;
            } catch (...) { haveClaim = false; }
            try {
                haveEvid = buildEvidenceAttempt(subject, evidence, promptIds, tokens, V,
                                                promptSet, derivedSet, groundedSet, needPrompt,
                                                needLink, evid) && evid.valid;
            } catch (...) { haveEvid = false; }
            // A typed is-a claim is the stronger fact; web evidence replaces it
            // only when it scores clearly better.
            if (haveClaim && (!haveEvid || claim.score + 0.05 >= evid.score)) {
                plan = claim;
                havePlan = true;
            } else if (haveEvid) {
                plan = evid;
                havePlan = true;
            }
        }
        if (selfState) K = 0;  // no draws: the self-state sentence is the plan

        const std::uint64_t tick = (std::uint64_t)std::chrono::high_resolution_clock::now()
                                       .time_since_epoch().count();
        const std::uint64_t clockSeed = tick ^ ((std::uint64_t)(std::uintptr_t)&field << 1) ^
                                        ((std::uint64_t)inWords.size() * 0x9e3779b97f4a7c15ULL);
        std::mt19937_64 rng(seed != 0 ? seed : clockSeed);

        Attempt best, bestRaw;
        bool haveBest = false, haveRaw = false;
        std::vector<Attempt> validAttempts;
        if (havePlan && !plan.words.empty()) {
            bestRaw = plan;
            haveRaw = true;
            if (plan.valid && plan.violations == 0) {
                best = plan;
                haveBest = true;
                validAttempts.push_back(plan);
            }
        }
        for (int a = 0; a < K; ++a) {
            const double T = clampd(T0 + 0.07 * ((double)a - 0.5 * (double)(K - 1)), 0.40, 1.10);
            Attempt at = drawAttempt(tokens, V, model.unkId(), model.eosId(),
                                     model.userTagId(), model.irisTagId(), promptIds,
                                     answerIds, openId,
                                     staticBias, scan, tun, promptSet, derivedSet, groundedSet,
                                     needPrompt, needLink, tun.coherencePenalty, T, rng, 10);
            if (at.words.empty()) continue;
            if (!haveRaw || at.score > bestRaw.score) { bestRaw = at; haveRaw = true; }
            if (at.valid && at.violations == 0) {
                validAttempts.push_back(at);
                if (!haveBest || at.score > best.score) { best = at; haveBest = true; }
            }
        }
        // When every attempt failed the gate, try a few more with the sampler
        // open: a valid sentence is better than an unchecked fragment.
        for (int a = 0; a < 10 && !haveBest; ++a) {
            const double T = clampd(T0 + 0.05 * (double)a, 0.45, 1.15);
            Attempt at = drawAttempt(tokens, V, model.unkId(), model.eosId(),
                                     model.userTagId(), model.irisTagId(), promptIds,
                                     answerIds, openId,
                                     staticBias, scan, tun, promptSet, derivedSet, groundedSet,
                                     needPrompt, needLink, tun.coherencePenalty, T, rng, 10);
            if (at.words.empty()) continue;
            if (!haveRaw || at.score > bestRaw.score) { bestRaw = at; haveRaw = true; }
            if (at.valid && at.violations == 0) {
                validAttempts.push_back(at);
                if (!haveBest || at.score > best.score) { best = at; haveBest = true; }
            }
        }
        // Grounding tie-break: when a valid attempt has more grounded content
        // words and its score is within 0.02 of the top score, keep the more
        // grounded one. The grammar gate is unchanged: a hard break still
        // fails the gate, and the trace reports the kept attempt's real score
        // and grammar breaks.
        bool groundingPick = false;
        if (haveBest) {
            const double topScore = best.score;
            const double topGrounding = best.grounding;
            for (const auto& va : validAttempts) {
                if (va.score < topScore - 0.02) continue;
                if (va.grounding > best.grounding + 1e-9 ||
                    (std::fabs(va.grounding - best.grounding) <= 1e-9 &&
                     va.score > best.score + 1e-9))
                    best = va;
            }
            groundingPick = best.grounding > topGrounding + 1e-9;
        }
        if (!haveRaw) return std::string();
        const Attempt& kept = haveBest ? best : bestRaw;

        // ── 4/5. select and commit ───────────────────────────────────────
        std::vector<std::string> out = kept.words;
        if (out.empty()) return std::string();
        if (isPunctToken(out.back()) && out.back() != "." && out.back() != "!" && out.back() != "?") {
            while (!out.empty() && isPunctToken(out.back())) out.pop_back();
        }
        // A sentence ends on a content word, not on a hanging glue word such as
        // "and" or "the".
        trimTail(out);
        if (out.empty()) return std::string();
        const std::string lastTok = out.back();
        if (lastTok != "." && lastTok != "!" && lastTok != "?") out.push_back(".");

        // "a" takes "an" before a vowel sound ("an american", but "a united state").
        static const char* const keepA[] = {"uni", "use", "usu", "eu", "one"};
        for (std::size_t i = 0; i + 1 < out.size(); ++i) {
            if (out[i] != "a") continue;
            const std::string& nxt = out[i + 1];
            if (nxt.empty()) continue;
            const char c0 = (char)std::tolower((unsigned char)nxt[0]);
            if (c0 != 'a' && c0 != 'e' && c0 != 'i' && c0 != 'o' && c0 != 'u') continue;
            bool keep = false;
            for (const char* p : keepA) {
                if (nxt.rfind(p, 0) == 0) { keep = true; break; }
            }
            if (!keep) out[i] = "an";
        }

        // Every token of the reply is grounded at its home in the 3D Perlin
        // world; the reply becomes the world's trail.
        std::vector<headspace::TokenGround> groundedNow;
        std::size_t homeTokens = 0, webTied = 0;
        std::unordered_set<std::string> homePlaces;
        try {
            headspace::World& hw = headspace::World::get();
            hw.commitReply(out);
            for (const auto& w : out) {
                if (w.empty() || isPunctToken(w)) continue;
                const headspace::TokenGround g = hw.ground(w);
                groundedNow.push_back(g);
                if (!g.word.empty()) {
                    ++homeTokens;
                    homePlaces.insert(w + "@" + std::to_string((int)std::llround(g.x)) +
                                      "," + std::to_string((int)std::llround(g.z)));
                }
                const int wid = model.idOf(w);
                if (wid >= 0 && wid < V && scan[(std::size_t)wid].grounded) ++webTied;
                else if (groundedSet.count(w)) ++webTied;
            }
        } catch (...) {}

        std::string text = joinWords(out);
        for (char& c : text) {
            if (std::isalpha((unsigned char)c)) {
                c = (char)std::toupper((unsigned char)c);
                break;
            }
        }
        // The pronoun is written with a capital letter, as in the corpus.
        for (std::size_t pos = 0; pos < text.size(); ++pos) {
            if (text[pos] != 'i') continue;
            const bool leftOk = pos == 0 || !std::isalpha((unsigned char)text[pos - 1]);
            const bool rightOk = pos + 1 >= text.size() ||
                                 !std::isalnum((unsigned char)text[pos + 1]) || text[pos + 1] == '\'';
            if (leftOk && rightOk) text[pos] = 'I';
        }

        // The thought process of this turn, step by step, from the numbers
        // the cycle actually used.
        std::vector<ThoughtStep> thought;
        {
            ThoughtStep t;
            t.step = "parse";
            {
                std::ostringstream n;
                n << "seeds";
                for (std::size_t i = 0; i < seeds.size() && i < 6; ++i)
                    n << (i ? ", " : " ") << seeds[i];
                if (seeds.size() > 6) n << " +" << (seeds.size() - 6);
                n << " (" << inWords.size() << " input tokens)";
                t.note = n.str();
            }
            thought.push_back(t);

            t = ThoughtStep{};
            t.step = "retrieve";
            {
                std::ostringstream n;
                n << evidence.size() << " evidence words, " << derived.size()
                  << " derived facts";
                if (treeShape)
                    n << ", tree " << treeLines.size() << " claims (" << treePruned << " pruned)";
                else
                    n << ", no tree search (fact question)";
                t.note = n.str();
            }
            thought.push_back(t);

            t = ThoughtStep{};
            t.step = "scan";
            {
                std::ostringstream n;
                n << V << " decoder tokens, " << scanWebGrounded << " web-grounded, "
                  << scanHomes << " with a headspace home, " << g_preloaded_tokens
                  << " preloaded";
                t.note = n.str();
            }
            thought.push_back(t);

            t = ThoughtStep{};
            t.step = "propose";
            if (selfState) {
                t.note = "self-state answer planned from the observed field (no draw)";
            } else {
                std::ostringstream n;
                n << K << " attempts, " << relationTokensUsed.size()
                  << " relation tokens, coherence guard " << std::fixed
                  << std::setprecision(2) << tun.coherencePenalty
                  << (tun.coherenceHard ? " (hard)" : "");
                t.note = n.str();
            }
            thought.push_back(t);

            t = ThoughtStep{};
            t.step = "select";
            {
                const GrammarBreaks keptBreaks = grammarBreaks(kept.words);
                const char* pickLabel =
                    haveBest ? (groundingPick ? "grounded valid" : "best valid") : "best raw";
                char buf[420];
                if (selfState)
                    std::snprintf(buf, sizeof(buf),
                        "kept the planned self-state sentence: score %.3f, lp %.3f, "
                        "coverage %.2f, grounding %.2f, coherence %.2f, grammar %.2f "
                        "(hard %d, soft %d), derived %.2f, contradictions %d",
                        kept.score, kept.lpNorm, kept.coverage, kept.grounding,
                        kept.coherence, kept.grammar, keptBreaks.hard, keptBreaks.soft,
                        kept.derived, kept.violations);
                else
                    std::snprintf(buf, sizeof(buf),
                        "kept %s attempt of %d: score %.3f, lp %.3f, coverage %.2f, "
                        "grounding %.2f, coherence %.2f, grammar %.2f (hard %d, soft %d), "
                        "derived %.2f, contradictions %d",
                        pickLabel, K, kept.score, kept.lpNorm,
                        kept.coverage, kept.grounding, kept.coherence, kept.grammar,
                        keptBreaks.hard, keptBreaks.soft, kept.derived, kept.violations);
                t.note = buf;
            }
            thought.push_back(t);

            t = ThoughtStep{};
            t.step = "commit";
            {
                std::ostringstream n;
                n << out.size() << " tokens: " << homeTokens << " with a headspace home ("
                  << homePlaces.size() << " places), " << webTied << " grounded: \""
                  << text << "\"";
                t.note = n.str();
            }
            thought.push_back(t);
        }

        const double z = clamp01(curiosity * 0.5 + pe * 0.5 - 0.25);
        {
            std::lock_guard<std::mutex> sl(g_stats_mu);
            g_last.last_attempts = K;
            g_last.last_quality = kept.score;
            g_last.last_violations = kept.violations;
            g_last.last_valid = haveBest;
            g_last.last_lp = kept.lpNorm;
            g_last.last_coverage = kept.coverage;
            g_last.last_grounding = kept.grounding;
            g_last.last_coherence = kept.coherence;
            g_last.last_grammar = kept.grammar;
            g_last.last_text = text;
            g_last.last_grounded = groundedNow;
            g_last.last_relation_tokens = relationTokensUsed;
            g_last.last_tree_search = treeShape;
            g_last.last_tree = treeLines;
            g_last.last_derived = derived;
            g_last.last_thought = thought;
            g_last.preloaded_tokens = g_preloaded_tokens;
            g_last.scan_tokens = (std::size_t)V;
            g_last.scan_web_grounded = scanWebGrounded;
            g_last.scan_headspace_grounded = scanHomes;
            const bool keptPlan = havePlan && kept.words == plan.words;
            const GrammarBreaks keptBreaks = grammarBreaks(kept.words);
            const char* pickLabel =
                haveBest ? (groundingPick ? "grounded valid" : "best valid") : "best raw";
            char buf[1400];
            if (selfState)
                std::snprintf(buf, sizeof(buf),
                              "planned self-state reply from the observed field (score %.3f: "
                              "lp %.2f cov %.2f ground %.2f coh %.2f grammar %.2f hard %d "
                              "soft %d); scan %zu/web %zu/home %zu; t=%.2f",
                              kept.score, kept.lpNorm, kept.coverage, kept.grounding,
                              kept.coherence, kept.grammar, keptBreaks.hard, keptBreaks.soft,
                              (std::size_t)V, scanWebGrounded, scanHomes, z);
            else
                std::snprintf(buf, sizeof(buf),
                              "kept the %s attempt of %d (score %.3f: lp %.2f cov %.2f "
                              "ground %.2f coh %.2f grammar %.2f hard %d soft %d derived %.2f, "
                              "%d contradictions); rel %zu tree %zu/%d plan %s; scan %zu/web "
                              "%zu/home %zu; t=%.2f",
                              pickLabel, K, kept.score,
                              kept.lpNorm, kept.coverage, kept.grounding, kept.coherence,
                              kept.grammar, keptBreaks.hard, keptBreaks.soft, kept.derived,
                              kept.violations,
                              relationTokensUsed.size(), treeLines.size(), treePruned,
                              keptPlan ? "kept" : (havePlan ? "not kept" : "none"),
                              (std::size_t)V, scanWebGrounded, scanHomes, z);
            g_last.last_trace = buf;
        }
        return text;
    } catch (...) {
        return std::string();
    }
}

Stats stats() {
    Stats s;
    try {
        const auto ms = Model::get().stats();
        s.ready = ms.ready;
        s.vocab = ms.vocab;
        s.params = (int)std::min<long long>(ms.params, 2000000000LL);
        s.loss = ms.loss;
        s.steps = ms.steps;
        const auto ws = Web::get().stats();
        s.web_built = ws.built;
        s.web_nodes = ws.nodes;
        s.web_edges = ws.edges;
        s.web_triples = ws.triples;
    } catch (...) {}
    std::lock_guard<std::mutex> sl(g_stats_mu);
    s.last_attempts = g_last.last_attempts;
    s.last_quality = g_last.last_quality;
    s.last_violations = g_last.last_violations;
    s.last_valid = g_last.last_valid;
    s.last_lp = g_last.last_lp;
    s.last_coverage = g_last.last_coverage;
    s.last_grounding = g_last.last_grounding;
    s.last_coherence = g_last.last_coherence;
    s.last_grammar = g_last.last_grammar;
    s.last_text = g_last.last_text;
    s.last_grounded = g_last.last_grounded;
    s.last_relation_tokens = g_last.last_relation_tokens;
    s.last_tree_search = g_last.last_tree_search;
            s.last_tree = g_last.last_tree;
        s.last_derived = g_last.last_derived;
        s.last_thought = g_last.last_thought;
    s.last_trace = g_last.last_trace;
    s.preloaded_tokens = g_last.preloaded_tokens;
    s.scan_tokens = g_last.scan_tokens;
    s.scan_web_grounded = g_last.scan_web_grounded;
    s.scan_headspace_grounded = g_last.scan_headspace_grounded;
    return s;
}

void setTuning(const Tuning& t) {
    std::lock_guard<std::mutex> lk(g_tuning_mu);
    g_tuning = t;
}

Tuning tuning() {
    std::lock_guard<std::mutex> lk(g_tuning_mu);
    return g_tuning;
}

void save() {
    try { Model::get().save(); } catch (...) {}
}

void stop() {
    g_stop.store(true);
    if (g_trainer.joinable()) {
        if (g_trainer.get_id() == std::this_thread::get_id()) g_trainer.detach();
        else g_trainer.join();
    }
}

}  // namespace palmbridge
}  // namespace iris
