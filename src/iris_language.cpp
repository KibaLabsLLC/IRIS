// iris_language.cpp — I.R.I.S. language core
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// Tokens are grounded semantically: each word is a vector built from the
// company it keeps, placed on the principal semantic plane. The next word is
// chosen by the context window and by how near its place on the plane is to
// the place the sentence is heading for. See iris_language.h.
#include "iris_language.h"

#include "seed_book.h"
#include "seed_modern.h"
#include "hyperbrain.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <set>
#include <sstream>

namespace iris {

const char* const TURN = "<turn>";

namespace {

double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

double dot(const SemVec& a, const SemVec& b) {
    double sum = 0.0;
    for (int d = 0; d < SEM_DIM; ++d) sum += a[d] * b[d];
    return sum;
}

double norm(const SemVec& a) {
    return std::sqrt(dot(a, a));
}

SemVec unit(const SemVec& a) {
    SemVec out = a;
    const double n = norm(a);
    if (n < 1e-12) {
        out.fill(0.0);
        out[0] = 1.0;
        return out;
    }
    for (double& v : out) v /= n;
    return out;
}

SemVec zeroVec() {
    SemVec v{};
    v.fill(0.0);
    return v;
}

bool isDeterminer(const std::string& w) {
    static const std::set<std::string> determiners = {
        "a", "an", "the", "this", "that", "these", "those",
        "my", "your", "our", "its", "their", "his", "her", "some", "any"};
    return determiners.count(w) != 0;
}

bool isVerb(const std::string& w) {
    static const std::set<std::string> verbs = {
        "am", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "have", "has", "had", "can", "could",
        "will", "would", "should", "may", "might", "must"};
    return verbs.count(w) != 0;
}

bool isCopula(const std::string& w) {
    static const std::set<std::string> copulas = {
        "am", "is", "are", "was", "were", "be", "been", "being"};
    return copulas.count(w) != 0;
}

bool isAdjective(const std::string& w) {
    static const std::set<std::string> adjectives = {
        "good", "bad", "better", "best", "warm", "cold", "kind",
        "soft", "close", "far", "long", "short", "high", "low",
        "strong", "weak", "happy", "sad", "glad", "quiet", "alone",
        "old", "new", "easy", "hard", "true", "real", "sorry"};
    return adjectives.count(w) != 0;
}

bool isAdverb(const std::string& w) {
    static const std::set<std::string> adverbs = {
        "there", "here", "now", "then", "very", "well", "most", "more", "less",
        "only", "just", "also", "still", "again", "never", "always", "almost",
        "enough", "already", "soon", "later", "today", "yesterday", "tomorrow"};
    return adverbs.count(w) != 0;
}

bool isFunctionWord(const std::string& w) {
    static const std::set<std::string> function = {
        "i", "you", "we", "they", "it", "me", "he", "she", "us", "them",
        "my", "your", "our", "their", "its", "his", "her",
        "a", "an", "the", "this", "that", "these", "those", "some", "any",
        "of", "in", "on", "at", "to", "for", "with", "by", "from", "about",
        "and", "but", "or", "so", "if", "when", "while", "because",
        "is", "am", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "have", "has", "had", "will", "would",
        "can", "could", "should", "may", "might", "must", "not",
        "what", "who", "whom", "whose", "which", "when", "where", "why", "how"};
    return function.count(w) != 0;
}

bool isQuestionWord(const std::string& w) {
    static const std::set<std::string> wh = {
        "what", "who", "whom", "whose", "which", "when", "where", "why", "how"};
    return wh.count(w) != 0;
}

bool isModal(const std::string& w) {
    static const std::set<std::string> modals = {
        "can", "could", "will", "would", "should", "may", "might", "must", "shall"};
    return modals.count(w) != 0;
}

bool isBareVerb(const std::string& w) {
    static const std::set<std::string> bare = {
        "listen", "learn", "know", "think", "want", "need", "make",
        "keep", "find", "give", "take", "help", "work", "play",
        "rest", "sleep", "dream", "feel", "see", "look", "hear",
        "say", "tell", "speak", "try", "become", "grow", "change",
        "stay", "go", "come", "return", "open", "close", "start",
        "stop", "reason", "compare", "hold", "read", "write"};
    return bare.count(w) != 0;
}

// ── Word classes ────────────────────────────────────────────────────────────
//
// A fluent sentence needs more than a likely next word: it needs to know
// which slot a word can fill. These classes are not sentence frames. They are
// the parts of speech, and every reply is built from them at run time.

enum class POS { OTHER, PRON, DET, ADJ, ADV, VERB, AUX, PREP, CONJ, WH, NOUN, INTERJ };

const std::set<std::string>& pronounSet() {
    static const std::set<std::string> s = {
        "i", "you", "we", "they", "he", "she", "it", "me", "us", "them", "him", "her",
        // Older English pronouns. They came with the seed book and they are
        // pronouns there too, so they never take a noun slot.
        "thou", "thee", "thy", "thine", "ye", "thyself", "myself", "himself",
        "herself", "itself", "ourselves", "themselves"};
    return s;
}

const std::set<std::string>& determinerSet() {
    static const std::set<std::string> s = {
        "a", "an", "the", "this", "that", "these", "those", "my", "your",
        "our", "its", "their", "his", "her", "some", "any", "every",
        "each", "no", "many", "few", "all", "both", "one", "two", "three"};
    return s;
}

const std::set<std::string>& prepositionSet() {
    static const std::set<std::string> s = {
        "in", "on", "at", "to", "for", "with", "by", "from", "about", "of",
        "into", "over", "under", "between", "through", "after", "before",
        "against", "without", "along", "around", "near", "behind", "beside",
        "across", "during", "toward", "towards", "than", "off", "onto", "upon",
        "up", "down", "out", "away", "back", "like", "despite", "within",
        "until", "since", "beyond", "among", "except", "unto", "amid", "amidst",
        "ere", "betwixt", "athwart"};
    return s;
}

const std::set<std::string>& conjunctionSet() {
    static const std::set<std::string> s = {
        "and", "but", "or", "so", "because", "if", "when", "while", "though",
        "although", "as", "nor", "either", "unless", "whether", "than"};
    return s;
}

const std::set<std::string>& whSet() {
    static const std::set<std::string> s = {
        "what", "who", "whom", "whose", "which", "when", "where", "why", "how", "whether"};
    return s;
}

const std::set<std::string>& auxiliarySet() {
    static const std::set<std::string> s = {
        "am", "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "will", "would", "can", "could", "should",
        "may", "might", "must", "shall", "hath", "doth", "dost", "art", "wilt"};
    return s;
}

const std::set<std::string>& adjectiveSet() {
    static const std::set<std::string> s = {
        "good", "bad", "better", "best", "warm", "cold", "kind", "soft", "close",
        "far", "long", "short", "high", "low", "strong", "weak", "happy", "sad",
        "glad", "quiet", "alone", "old", "new", "easy", "hard", "true", "real",
        "sorry", "clear", "dark", "bright", "heavy", "gentle", "simple", "patient",
        "open", "free", "busy", "deep", "ready", "full", "empty", "early", "late",
        "still", "young", "honest", "safe", "dangerous", "nice", "calm", "tired",
        "afraid", "angry", "wide", "slow", "fast", "loud", "sweet", "bitter",
        "plain", "strange", "familiar", "worth", "possible", "whole", "small", "big",
        "difficult", "grateful", "wonderful", "beautiful", "terrible", "important",
        "interesting", "tired", "worried", "green", "blue", "red", "yellow",
        "black", "white", "brown", "grey", "gray", "pink", "purple", "orange",
        "gold", "silver", "tall", "tiny", "huge", "thin", "thick", "narrow",
        "clean", "dirty", "lucky", "proud", "shy", "brave", "fair"};
    return s;
}

const std::set<std::string>& adverbSet() {
    static const std::set<std::string> s = {
        "there", "here", "now", "then", "very", "well", "most", "more", "less",
        "only", "just", "also", "still", "again", "never", "always", "almost",
        "enough", "already", "soon", "later", "today", "yesterday", "tomorrow",
        "really", "perhaps", "maybe", "often", "sometimes", "together", "slowly",
        "quietly", "gently", "carefully", "plainly", "honestly", "truly", "too",
        "quite", "rather", "nearly", "hardly", "twice", "yet", "whence", "thence",
        "hither", "thither", "anon"};
    return s;
}

const std::set<std::string>& verbSet() {
    static const std::set<std::string> s = {
        "be", "have", "do", "listen", "learn", "know", "think", "want", "need",
        "make", "keep", "find", "give", "take", "help", "work", "play", "rest",
        "sleep", "dream", "feel", "see", "look", "hear", "say", "tell", "speak",
        "try", "become", "grow", "change", "stay", "go", "come", "return", "open",
        "close", "start", "stop", "reason", "compare", "hold", "read", "write",
        "walk", "run", "sit", "stand", "live", "move", "carry", "bring", "show",
        "mean", "answer", "ask", "count", "follow", "choose", "believe", "remember",
        "forget", "understand", "explain", "talk", "wait", "watch", "build", "fix",
        "cook", "sing", "draw", "paint", "love", "like", "hate", "miss", "care",
        "seem", "sound", "turn", "leave", "put", "share", "wonder", "wish", "hope",
        "use", "allow", "offer", "receive", "expect", "decide", "notice", "accept"};
    return s;
}

// Irregular past forms. They are verbs, not nouns: "the brought" is wrong,
// and a word that ends like a noun but is a verb must not take a noun slot.
const std::set<std::string>& irregularVerbSet() {
    static const std::set<std::string> s = {
        "brought", "bought", "thought", "caught", "taught", "went", "gone",
        "came", "saw", "seen", "said", "told", "made", "took", "taken",
        "gave", "given", "found", "kept", "left", "felt", "heard", "held",
        "met", "ran", "sat", "stood", "spoke", "spoken", "wrote", "written",
        "lost", "paid", "sent", "built", "broke", "broken", "chose", "chosen",
        "drew", "drawn", "drove", "driven", "ate", "eaten", "fell", "fallen",
        "flew", "flown", "grew", "grown", "knew", "known", "threw", "thrown",
        "wore", "worn", "won", "sold", "spent", "shut", "slept", "swam",
        "swum", "began", "begun", "drank", "drunk", "sang", "sung", "rang",
        "rung", "rose", "risen", "woke", "woken", "laid", "led", "fed",
        "fought", "sought", "stuck", "struck", "swept", "wept", "dug", "hung",
        "lit", "shot", "hid", "hidden"};
    return s;
}

const std::set<std::string>& ingNounSet() {
    static const std::set<std::string> s = {
        "morning", "evening", "nothing", "something", "anything", "everything",
        "feeling", "building", "meeting", "meaning", "beginning", "ending",
        "painting", "writing", "reading", "singing", "learning", "warning",
        "wedding", "clothing", "ceiling", "ring", "thing", "king", "string",
        "spring", "wing", "bring"};
    return s;
}

const std::set<std::string>& interjectionSet() {
    static const std::set<std::string> s = {
        "hello", "hi", "hey", "goodbye", "bye", "thanks", "thank", "please",
        "yes", "no", "ok", "okay", "hmm", "welcome"};
    return s;
}

// Words that can fill more than one slot. A word class is a property, not a
// single fixed label.
const std::set<std::string>& dualRoleSet() {
    static const std::set<std::string> s = {
        "light", "work", "play", "love", "dream", "answer", "question", "reason",
        "change", "name", "hope", "care", "help", "start", "rest", "walk", "run",
        "sleep", "talk", "look", "watch", "read", "write", "paint", "draw", "sing",
        "turn", "sound", "place", "shape", "form", "sound", "show", "share"};
    return s;
}

POS posOf(const std::string& w) {
    if (w.empty() || w == TURN) return POS::OTHER;
    if (pronounSet().count(w) != 0) return POS::PRON;
    if (determinerSet().count(w) != 0) return POS::DET;
    if (whSet().count(w) != 0) return POS::WH;
    if (prepositionSet().count(w) != 0) return POS::PREP;
    if (conjunctionSet().count(w) != 0) return POS::CONJ;
    if (auxiliarySet().count(w) != 0) return POS::AUX;
    if (adverbSet().count(w) != 0) return POS::ADV;
    if (verbSet().count(w) != 0 || isVerb(w) || isBareVerb(w)) return POS::VERB;
    if (adjectiveSet().count(w) != 0) return POS::ADJ;
    if (irregularVerbSet().count(w) != 0) return POS::OTHER;
    if (interjectionSet().count(w) != 0) return POS::INTERJ;

    const std::size_t n = w.size();
    auto ends = [&w, n](const char* suffix) {
        const std::size_t k = std::string(suffix).size();
        return n >= k && w.compare(n - k, k, suffix) == 0;
    };
    if (n > 4 && ends("ly")) return POS::ADV;
    if (ingNounSet().count(w) != 0) return POS::NOUN;
    // An inflected verb is not a noun. "walked" and "raining" have no place
    // in a noun phrase.
    if (n > 4 && (ends("ing") || ends("ed"))) return POS::OTHER;
    // A third-person verb form is not a noun either: "means", "uses".
    if (n > 2 && ends("s")) {
        if (verbSet().count(w.substr(0, n - 1)) != 0) return POS::OTHER;
        if (n > 3 && ends("es") && verbSet().count(w.substr(0, n - 2)) != 0)
            return POS::OTHER;
    }
    if (ends("tion") || ends("ness") || ends("ment") || ends("ity") ||
        ends("ance") || ends("ence") || ends("ship") || ends("hood") ||
        ends("ism") || ends("ist") || ends("ure") || ends("age"))
        return POS::NOUN;
    if (ends("ful") || ends("ous") || ends("ive") || ends("able") ||
        ends("ible") || ends("ical") || ends("less"))
        return POS::ADJ;
    return POS::NOUN;
}

bool doublesAs(const std::string& w, POS p) {
    if (dualRoleSet().count(w) == 0) return false;
    return p == POS::NOUN || p == POS::VERB;
}

bool canBe(const std::string& w, POS p) {
    const POS q = posOf(w);
    if (q == p) return true;
    if (p == POS::NOUN) {
        if (doublesAs(w, POS::NOUN)) return true;
        return false;
    }
    return doublesAs(w, p);
}

bool isPluralSubject(const std::string& s) {
    static const std::set<std::string> plural = {
        "we", "you", "they", "people", "words", "children", "friends", "things",
        "others", "ones", "both", "many", "few", "places", "questions", "answers",
        "memories", "years", "days", "hours", "moments", "feelings", "thoughts"};
    return plural.count(s) != 0;
}

// A noun is read as plural when it ends in -s, unless it is a known
// singular. This keeps the article in agreement: "the stories", not
// "a stories".
bool looksPlural(const std::string& w) {
    if (w.size() < 3 || w.back() != 's') return false;
    static const std::set<std::string> singular = {
        "news", "means", "series", "species", "physics", "maths", "business",
        "glass", "class", "grass", "process", "address", "success", "boss",
        "loss", "cross", "dress", "kiss", "yes", "always", "perhaps"};
    if (singular.count(w) != 0) return false;
    if (w.compare(w.size() - 2, 2, "ss") == 0) return false;
    if (w.compare(w.size() - 2, 2, "us") == 0) return false;
    if (w.compare(w.size() - 2, 2, "is") == 0) return false;
    return true;
}

bool isMassNoun(const std::string& w) {
    static const std::set<std::string> mass = {
        "light", "water", "music", "time", "love", "life", "work", "food", "tea",
        "coffee", "bread", "rain", "snow", "wind", "air", "heat", "pain", "fear",
        "joy", "peace", "language", "meaning", "memory", "knowledge", "information",
        "patience", "kindness", "hope", "rest", "sleep", "weather", "news", "money",
        "art", "poetry", "jazz", "maths", "rice", "soup", "sugar", "advice", "help",
        "care", "reason", "logic", "truth", "death", "war", "danger", "safety",
        "strength", "growth", "change", "silence", "colour", "sky", "sun", "fire"};
    return mass.count(w) != 0;
}

std::string articleFor(const std::string& w) {
    if (w.empty()) return "a";
    const char c = (char)std::tolower((unsigned char)w[0]);
    if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') {
        if (w == "one" || w == "once") return "a";
        return "an";
    }
    return "a";
}

std::string finiteVerb(const std::string& verb, const std::string& subject) {
    const bool first = (subject == "i");
    const bool plural =
        isPluralSubject(subject) || looksPlural(subject) || subject == "you";
    if (verb == "be") return first ? "am" : (plural ? "are" : "is");
    if (verb == "have") return (first || plural) ? "have" : "has";
    if (verb == "do") return (first || plural) ? "do" : "does";
    if (first || plural || verb.empty()) return verb;

    // Third person singular: -s, -es, or -ies.
    if (verb.size() > 2 && verb[verb.size() - 1] == 'y' &&
        verb[verb.size() - 2] != 'a' && verb[verb.size() - 2] != 'e' &&
        verb[verb.size() - 2] != 'i' && verb[verb.size() - 2] != 'o' &&
        verb[verb.size() - 2] != 'u')
        return verb.substr(0, verb.size() - 1) + "ies";
    if (verb.size() >= 2) {
        const std::string tail = verb.substr(verb.size() - 2);
        if (tail == "sh" || tail == "ch" || tail == "ss" || tail == "x" || tail == "z")
            return verb + "es";
    }
    if (!verb.empty() && (verb.back() == 'o' || verb.back() == 's')) return verb + "es";
    return verb + "s";
}

bool takesObject(const std::string& v) {
    static const std::set<std::string> transitive = {
        "want", "need", "make", "keep", "find", "give", "take", "help", "learn",
        "know", "think", "feel", "see", "hear", "say", "tell", "hold", "read",
        "write", "open", "close", "start", "stop", "like", "love", "hate", "miss",
        "bring", "put", "leave", "change", "carry", "show", "mean", "answer", "ask",
        "count", "follow", "choose", "remember", "forget", "understand", "explain",
        "build", "fix", "cook", "sing", "draw", "paint", "watch", "wish", "hope",
        "share", "turn", "sound", "play", "work", "compare", "reason"};
    return transitive.count(v) != 0;
}

std::string verbPrep(const std::string& v) {
    if (v == "listen" || v == "speak" || v == "talk") return "to";
    if (v == "look" || v == "watch") return "at";
    if (v == "wait") return "for";
    if (v == "care" || v == "think" || v == "learn" || v == "know") return "about";
    if (v == "work") return "on";
    if (v == "play") return "with";
    if (v == "live" || v == "stay") return "in";
    if (v == "go" || v == "come" || v == "return") return "to";
    return "";
}

// The eight lived dimensions of a word. They are not its vector: they are
// evidence about which words belong beside each other, used once to give the
// semantic space a place to start.
struct SeedMeaning {
    const char* word;
    double dim[8];
};

const SeedMeaning SEED_MEANING[] = {
    {"i",           {-0.05,  0.15,  0.90,  0.05,  0.55,  0.70,  0.20,  0.05}},
    {"me",          {-0.05,  0.15,  0.85,  0.05,  0.55,  0.70,  0.20,  0.05}},
    {"you",         { 0.10,  0.20,  0.55,  0.10,  0.95,  0.65,  0.20,  0.10}},
    {"we",          { 0.15,  0.20,  0.50,  0.10,  0.90,  0.70,  0.25,  0.05}},
    {"they",        { 0.05,  0.15,  0.45,  0.10,  0.85,  0.75,  0.25,  0.10}},
    {"it",          { 0.00,  0.05,  0.20,  0.05,  0.30,  0.85,  0.20,  0.15}},
    {"my",          {-0.05,  0.10,  0.80,  0.00,  0.60,  0.70,  0.20,  0.05}},
    {"your",        { 0.05,  0.10,  0.40,  0.00,  0.85,  0.70,  0.20,  0.10}},
    {"hello",       { 0.75,  0.35,  0.30,  0.10,  1.00,  0.10,  0.15,  0.05}},
    {"hi",          { 0.70,  0.35,  0.30,  0.10,  0.95,  0.10,  0.15,  0.05}},
    {"goodbye",     { 0.20,  0.35,  0.20,  0.55,  0.70,  0.20,  0.60,  0.05}},
    {"bye",         { 0.25,  0.30,  0.20,  0.55,  0.65,  0.20,  0.60,  0.05}},
    {"yes",         { 0.55,  0.30,  0.35,  0.10,  0.55,  0.40,  0.10,  0.00}},
    {"no",          {-0.25,  0.35,  0.35,  0.10,  0.45,  0.40,  0.10,  0.00}},
    {"good",        { 0.85,  0.30,  0.20,  0.05,  0.45,  0.35,  0.15,  0.00}},
    {"bad",         {-0.85,  0.50,  0.20,  0.10,  0.35,  0.35,  0.15,  0.00}},
    {"better",      { 0.80,  0.35,  0.30,  0.10,  0.45,  0.40,  0.35,  0.00}},
    {"best",        { 0.90,  0.40,  0.30,  0.10,  0.45,  0.40,  0.35,  0.00}},
    {"happy",       { 0.90,  0.55,  0.35,  0.15,  0.55,  0.20,  0.20,  0.00}},
    {"glad",        { 0.80,  0.40,  0.30,  0.10,  0.55,  0.20,  0.20,  0.00}},
    {"sad",         {-0.80,  0.35,  0.15,  0.05,  0.40,  0.20,  0.30,  0.00}},
    {"angry",       {-0.75,  0.85,  0.45,  0.40,  0.40,  0.20,  0.30,  0.00}},
    {"afraid",      {-0.80,  0.80,  0.15,  0.20,  0.35,  0.25,  0.30,  0.00}},
    {"calm",        { 0.60,  0.05,  0.30,  0.10,  0.35,  0.25,  0.20,  0.00}},
    {"tired",       {-0.30,  0.10,  0.10,  0.05,  0.25,  0.20,  0.20,  0.00}},
    {"warm",        { 0.65,  0.30,  0.20,  0.15,  0.45,  0.15,  0.10,  0.35}},
    {"cold",        {-0.30,  0.30,  0.15,  0.10,  0.25,  0.15,  0.10,  0.35}},
    {"love",        { 0.95,  0.70,  0.40,  0.25,  0.90,  0.45,  0.30,  0.05}},
    {"hate",        {-0.95,  0.80,  0.45,  0.30,  0.65,  0.45,  0.30,  0.05}},
    {"care",        { 0.75,  0.25,  0.45,  0.15,  0.85,  0.45,  0.25,  0.00}},
    {"kind",        { 0.80,  0.20,  0.40,  0.15,  0.85,  0.50,  0.20,  0.00}},
    {"cruel",       {-0.85,  0.60,  0.50,  0.35,  0.65,  0.50,  0.20,  0.00}},
    {"friend",      { 0.85,  0.35,  0.45,  0.15,  0.95,  0.35,  0.20,  0.10}},
    {"family",      { 0.80,  0.30,  0.40,  0.10,  0.95,  0.40,  0.20,  0.10}},
    {"people",      { 0.25,  0.25,  0.40,  0.25,  0.90,  0.55,  0.20,  0.10}},
    {"person",      { 0.25,  0.20,  0.50,  0.25,  0.85,  0.55,  0.15,  0.10}},
    {"child",       { 0.45,  0.35,  0.25,  0.35,  0.85,  0.35,  0.20,  0.05}},
    {"world",       { 0.15,  0.25,  0.20,  0.30,  0.60,  0.80,  0.20,  0.45}},
    {"life",        { 0.35,  0.40,  0.25,  0.50,  0.55,  0.85,  0.45,  0.10}},
    {"death",       {-0.75,  0.55,  0.10,  0.60,  0.35,  0.85,  0.55,  0.05}},
    {"time",        { 0.05,  0.10,  0.15,  0.55,  0.20,  0.90,  0.95,  0.00}},
    {"day",         { 0.20,  0.20,  0.20,  0.45,  0.35,  0.55,  0.70,  0.10}},
    {"night",       {-0.05,  0.10,  0.10,  0.25,  0.25,  0.55,  0.70,  0.15}},
    {"morning",     { 0.30,  0.20,  0.20,  0.40,  0.35,  0.45,  0.70,  0.10}},
    {"word",        { 0.05,  0.10,  0.35,  0.05,  0.40,  0.95,  0.15,  0.00}},
    {"words",       { 0.05,  0.10,  0.35,  0.10,  0.45,  0.95,  0.15,  0.00}},
    {"language",    { 0.15,  0.15,  0.40,  0.10,  0.55,  1.00,  0.20,  0.00}},
    {"meaning",     { 0.05,  0.10,  0.30,  0.00,  0.35,  1.00,  0.15,  0.00}},
    {"shape",       { 0.00,  0.05,  0.20,  0.05,  0.15,  0.95,  0.10,  0.40}},
    {"plane",       { 0.00,  0.00,  0.15,  0.05,  0.15,  0.95,  0.10,  0.55}},
    {"vector",      { 0.00,  0.00,  0.15,  0.10,  0.10,  0.95,  0.10,  0.50}},
    {"mind",        { 0.05,  0.15,  0.35,  0.10,  0.25,  1.00,  0.20,  0.00}},
    {"thought",     { 0.05,  0.15,  0.35,  0.10,  0.20,  1.00,  0.20,  0.00}},
    {"think",       { 0.15,  0.25,  0.55,  0.10,  0.20,  0.90,  0.20,  0.00}},
    {"know",        { 0.20,  0.15,  0.55,  0.00,  0.30,  0.85,  0.25,  0.00}},
    {"learn",       { 0.35,  0.30,  0.55,  0.25,  0.35,  0.80,  0.40,  0.00}},
    {"remember",    { 0.20,  0.15,  0.50,  0.00,  0.30,  0.75,  0.50,  0.00}},
    {"forget",      {-0.25,  0.20,  0.40,  0.10,  0.25,  0.70,  0.50,  0.00}},
    {"say",         { 0.05,  0.15,  0.45,  0.25,  0.60,  0.60,  0.15,  0.00}},
    {"tell",        { 0.05,  0.15,  0.45,  0.20,  0.65,  0.60,  0.15,  0.00}},
    {"speak",       { 0.05,  0.20,  0.45,  0.25,  0.65,  0.60,  0.15,  0.00}},
    {"listen",      { 0.15,  0.15,  0.40,  0.05,  0.75,  0.50,  0.15,  0.00}},
    {"hear",        { 0.10,  0.15,  0.20,  0.05,  0.60,  0.50,  0.15,  0.00}},
    {"see",         { 0.10,  0.20,  0.25,  0.10,  0.40,  0.50,  0.10,  0.35}},
    {"look",        { 0.05,  0.20,  0.30,  0.10,  0.35,  0.50,  0.10,  0.40}},
    {"feel",        { 0.15,  0.40,  0.35,  0.05,  0.40,  0.55,  0.15,  0.05}},
    {"want",        { 0.25,  0.45,  0.60,  0.20,  0.35,  0.55,  0.25,  0.00}},
    {"need",        { 0.05,  0.45,  0.55,  0.15,  0.35,  0.55,  0.25,  0.00}},
    {"give",        { 0.55,  0.25,  0.60,  0.35,  0.75,  0.40,  0.10,  0.00}},
    {"take",        { 0.05,  0.30,  0.60,  0.40,  0.50,  0.40,  0.10,  0.00}},
    {"help",        { 0.65,  0.35,  0.50,  0.25,  0.85,  0.35,  0.10,  0.00}},
    {"work",        { 0.25,  0.35,  0.70,  0.50,  0.45,  0.55,  0.35,  0.00}},
    {"play",        { 0.65,  0.50,  0.45,  0.60,  0.60,  0.35,  0.20,  0.10}},
    {"rest",        { 0.55,  0.05,  0.25,  0.05,  0.30,  0.35,  0.20,  0.15}},
    {"sleep",       { 0.35,  0.05,  0.15,  0.05,  0.20,  0.35,  0.35,  0.15}},
    {"dream",       { 0.45,  0.30,  0.20,  0.35,  0.25,  0.75,  0.35,  0.10}},
    {"question",    { 0.05,  0.25,  0.45,  0.15,  0.50,  0.75,  0.15,  0.00}},
    {"answer",      { 0.30,  0.20,  0.50,  0.15,  0.55,  0.70,  0.15,  0.00}},
    {"reason",      { 0.20,  0.20,  0.60,  0.05,  0.30,  0.90,  0.20,  0.00}},
    {"logic",       { 0.15,  0.10,  0.50,  0.00,  0.20,  0.95,  0.20,  0.00}},
    {"system",      { 0.05,  0.10,  0.40,  0.15,  0.25,  0.95,  0.30,  0.10}},
    {"machine",     { 0.05,  0.10,  0.30,  0.50,  0.15,  0.80,  0.25,  0.25}},
    {"computer",    { 0.10,  0.10,  0.30,  0.40,  0.20,  0.90,  0.25,  0.25}},
    {"intelligence",{ 0.35,  0.25,  0.55,  0.15,  0.30,  0.95,  0.20,  0.00}},
    {"consciousness",{ 0.15,  0.20,  0.35,  0.05,  0.20,  1.00,  0.25,  0.00}},
    {"awareness",   { 0.15,  0.20,  0.40,  0.05,  0.25,  0.95,  0.25,  0.00}},
    {"self",        { 0.05,  0.15,  0.55,  0.05,  0.35,  0.90,  0.25,  0.05}},
    {"body",        { 0.15,  0.20,  0.35,  0.25,  0.30,  0.45,  0.20,  0.55}},
    {"memory",      { 0.15,  0.10,  0.35,  0.00,  0.25,  0.85,  0.60,  0.00}},
    {"idea",        { 0.25,  0.20,  0.40,  0.00,  0.25,  0.90,  0.15,  0.00}},
    {"truth",       { 0.55,  0.20,  0.45,  0.00,  0.35,  0.90,  0.20,  0.00}},
    {"real",        { 0.30,  0.15,  0.35,  0.05,  0.25,  0.75,  0.20,  0.25}},
    {"future",      { 0.25,  0.25,  0.25,  0.20,  0.30,  0.80,  0.85,  0.00}},
    {"past",        { 0.00,  0.10,  0.15,  0.10,  0.25,  0.80,  0.85,  0.00}},
    {"present",     { 0.15,  0.15,  0.30,  0.10,  0.35,  0.60,  0.60,  0.10}},
    {"now",         { 0.10,  0.20,  0.25,  0.15,  0.30,  0.40,  0.90,  0.05}},
    {"here",        { 0.10,  0.15,  0.20,  0.00,  0.40,  0.30,  0.20,  0.85}},
    {"there",       { 0.10,  0.15,  0.20,  0.05,  0.35,  0.30,  0.20,  0.85}},
    {"more",        { 0.10,  0.25,  0.30,  0.20,  0.20,  0.40,  0.15,  0.15}},
    {"less",        {-0.05,  0.15,  0.25,  0.15,  0.20,  0.40,  0.15,  0.15}},
    {"all",         { 0.05,  0.20,  0.20,  0.10,  0.35,  0.70,  0.10,  0.20}},
    {"nothing",     {-0.35,  0.10,  0.10,  0.00,  0.15,  0.75,  0.15,  0.10}},
    {"something",   { 0.15,  0.10,  0.20,  0.05,  0.30,  0.85,  0.15,  0.05}},
    {"because",     { 0.10,  0.05,  0.40,  0.00,  0.25,  0.70,  0.10,  0.00}},
    {"but",         {-0.10,  0.15,  0.35,  0.00,  0.25,  0.60,  0.10,  0.00}},
    {"and",         { 0.15,  0.05,  0.20,  0.00,  0.40,  0.35,  0.05,  0.00}},
    {"if",          { 0.05,  0.10,  0.35,  0.00,  0.20,  0.70,  0.25,  0.00}},
    {"when",        { 0.05,  0.10,  0.20,  0.00,  0.20,  0.55,  0.85,  0.10}},
    {"where",       { 0.05,  0.10,  0.20,  0.00,  0.20,  0.45,  0.25,  0.85}},
    {"why",         { 0.05,  0.20,  0.40,  0.00,  0.25,  0.65,  0.20,  0.00}},
    {"how",         { 0.10,  0.15,  0.35,  0.10,  0.20,  0.60,  0.15,  0.10}},
    {"who",         { 0.10,  0.15,  0.35,  0.05,  0.75,  0.55,  0.10,  0.00}},
    {"not",         {-0.20,  0.20,  0.35,  0.00,  0.20,  0.40,  0.05,  0.00}},
    {"very",        { 0.10,  0.55,  0.20,  0.05,  0.20,  0.45,  0.00,  0.00}},
    {"really",      { 0.15,  0.50,  0.25,  0.05,  0.25,  0.50,  0.05,  0.00}},
    {"please",      { 0.55,  0.20,  0.30,  0.05,  0.80,  0.30,  0.10,  0.00}},
    {"thanks",      { 0.75,  0.20,  0.35,  0.05,  0.85,  0.20,  0.10,  0.00}},
    {"thank",       { 0.75,  0.20,  0.35,  0.05,  0.85,  0.20,  0.10,  0.00}},
    {"sorry",       {-0.20,  0.30,  0.45,  0.00,  0.70,  0.25,  0.10,  0.00}},
    {"welcome",     { 0.70,  0.25,  0.35,  0.10,  0.80,  0.20,  0.10,  0.05}},
    {"nice",        { 0.80,  0.25,  0.25,  0.05,  0.55,  0.40,  0.10,  0.00}},
    {"hope",        { 0.65,  0.40,  0.25,  0.15,  0.45,  0.55,  0.55,  0.00}},
    {"try",         { 0.30,  0.45,  0.70,  0.35,  0.35,  0.45,  0.20,  0.00}},
    {"keep",        { 0.25,  0.20,  0.55,  0.20,  0.40,  0.45,  0.55,  0.10}},
    {"find",        { 0.30,  0.30,  0.55,  0.45,  0.35,  0.45,  0.25,  0.35}},
    {"make",        { 0.30,  0.35,  0.65,  0.45,  0.40,  0.45,  0.20,  0.10}},
    {"become",      { 0.25,  0.30,  0.50,  0.45,  0.35,  0.65,  0.55,  0.00}},
    {"grow",        { 0.45,  0.25,  0.40,  0.50,  0.35,  0.55,  0.60,  0.15}},
    {"change",      { 0.15,  0.30,  0.35,  0.55,  0.30,  0.60,  0.45,  0.00}},
    {"stay",        { 0.20,  0.05,  0.40,  0.05,  0.40,  0.40,  0.45,  0.25}},
    {"go",          { 0.15,  0.25,  0.55,  0.65,  0.35,  0.30,  0.25,  0.45}},
    {"come",        { 0.25,  0.25,  0.45,  0.55,  0.55,  0.30,  0.20,  0.30}},
    {"return",      { 0.30,  0.20,  0.45,  0.55,  0.45,  0.40,  0.50,  0.25}},
    {"open",        { 0.25,  0.20,  0.40,  0.45,  0.40,  0.40,  0.25,  0.30}},
    {"close",       { 0.05,  0.20,  0.40,  0.45,  0.40,  0.40,  0.25,  0.30}},
    {"start",       { 0.25,  0.25,  0.55,  0.50,  0.35,  0.45,  0.55,  0.00}},
    {"stop",        {-0.10,  0.25,  0.55,  0.10,  0.30,  0.45,  0.50,  0.00}},
    {"first",       { 0.15,  0.20,  0.35,  0.15,  0.30,  0.55,  0.70,  0.00}},
    {"last",        { 0.00,  0.15,  0.25,  0.10,  0.25,  0.55,  0.70,  0.00}},
    {"next",        { 0.15,  0.20,  0.30,  0.25,  0.30,  0.55,  0.75,  0.00}},
    {"new",         { 0.40,  0.35,  0.30,  0.35,  0.30,  0.60,  0.55,  0.00}},
    {"old",         { 0.05,  0.10,  0.20,  0.20,  0.30,  0.55,  0.75,  0.00}},
    {"small",       { 0.10,  0.10,  0.20,  0.05,  0.25,  0.40,  0.10,  0.50}},
    {"big",         { 0.15,  0.35,  0.25,  0.15,  0.25,  0.40,  0.10,  0.55}},
    {"long",        { 0.05,  0.15,  0.20,  0.20,  0.20,  0.35,  0.60,  0.35}},
    {"short",       { 0.05,  0.15,  0.20,  0.15,  0.20,  0.35,  0.60,  0.30}},
    {"light",       { 0.55,  0.20,  0.20,  0.15,  0.25,  0.35,  0.10,  0.45}},
    {"dark",        {-0.30,  0.30,  0.15,  0.15,  0.20,  0.40,  0.15,  0.45}},
    {"hard",        {-0.25,  0.45,  0.35,  0.25,  0.20,  0.40,  0.15,  0.20}},
    {"soft",        { 0.40,  0.10,  0.25,  0.10,  0.35,  0.30,  0.10,  0.20}},
    {"strong",      { 0.45,  0.60,  0.55,  0.45,  0.35,  0.40,  0.15,  0.15}},
    {"weak",        {-0.20,  0.25,  0.20,  0.15,  0.25,  0.40,  0.15,  0.15}},
    {"fast",        { 0.20,  0.50,  0.40,  0.80,  0.25,  0.30,  0.20,  0.20}},
    {"slow",        { 0.05,  0.05,  0.25,  0.20,  0.25,  0.30,  0.30,  0.15}},
    {"quiet",       { 0.45,  0.05,  0.25,  0.05,  0.35,  0.30,  0.10,  0.15}},
    {"loud",        { 0.20,  0.70,  0.35,  0.45,  0.45,  0.30,  0.10,  0.15}},
    {"easy",        { 0.55,  0.10,  0.35,  0.10,  0.30,  0.40,  0.15,  0.10}},
    {"difficult",   {-0.35,  0.45,  0.35,  0.20,  0.30,  0.55,  0.20,  0.10}},
    {"honest",      { 0.70,  0.25,  0.55,  0.05,  0.65,  0.60,  0.10,  0.00}},
    {"safe",        { 0.65,  0.05,  0.30,  0.05,  0.45,  0.40,  0.20,  0.25}},
    {"danger",      {-0.80,  0.80,  0.25,  0.35,  0.40,  0.55,  0.25,  0.15}},
    {"fear",        {-0.80,  0.85,  0.15,  0.20,  0.30,  0.60,  0.25,  0.05}},
    {"joy",         { 0.95,  0.70,  0.35,  0.25,  0.55,  0.35,  0.20,  0.00}},
    {"pain",        {-0.90,  0.85,  0.10,  0.25,  0.25,  0.35,  0.20,  0.10}},
    {"peace",       { 0.75,  0.05,  0.40,  0.10,  0.65,  0.60,  0.30,  0.10}},
    {"war",         {-0.95,  0.90,  0.50,  0.70,  0.75,  0.60,  0.30,  0.20}},
    {"music",       { 0.65,  0.45,  0.15,  0.45,  0.50,  0.40,  0.20,  0.10}},
    {"story",       { 0.55,  0.35,  0.20,  0.30,  0.45,  0.55,  0.35,  0.00}},
    {"book",        { 0.40,  0.10,  0.15,  0.20,  0.35,  0.65,  0.25,  0.20}},
    {"name",        { 0.15,  0.10,  0.45,  0.00,  0.50,  0.85,  0.10,  0.00}},
    {"number",      { 0.10,  0.05,  0.30,  0.00,  0.20,  0.95,  0.15,  0.10}},
    {"one",         { 0.10,  0.10,  0.30,  0.00,  0.25,  0.75,  0.15,  0.10}},
    {"two",         { 0.10,  0.10,  0.30,  0.00,  0.30,  0.75,  0.15,  0.10}},
    {"many",        { 0.10,  0.20,  0.20,  0.10,  0.35,  0.60,  0.10,  0.15}},
    {"few",         { 0.00,  0.10,  0.15,  0.05,  0.25,  0.60,  0.10,  0.15}},
    {"every",       { 0.10,  0.20,  0.20,  0.10,  0.45,  0.65,  0.10,  0.20}},
    {"only",        { 0.00,  0.15,  0.25,  0.00,  0.25,  0.60,  0.05,  0.10}},
    {"also",        { 0.15,  0.10,  0.20,  0.00,  0.35,  0.50,  0.10,  0.00}},
    {"still",       { 0.10,  0.10,  0.20,  0.05,  0.25,  0.40,  0.55,  0.10}},
    {"never",       {-0.30,  0.25,  0.25,  0.00,  0.20,  0.50,  0.70,  0.00}},
    {"always",      { 0.30,  0.20,  0.25,  0.05,  0.35,  0.50,  0.80,  0.00}},
    {"sometimes",   { 0.10,  0.15,  0.20,  0.00,  0.30,  0.50,  0.60,  0.00}},
    {"often",       { 0.15,  0.15,  0.20,  0.05,  0.30,  0.45,  0.55,  0.00}},
    {"maybe",       { 0.05,  0.20,  0.25,  0.00,  0.25,  0.60,  0.40,  0.00}},
    {"perhaps",     { 0.10,  0.15,  0.25,  0.00,  0.25,  0.65,  0.35,  0.00}},
    {"in",          { 0.05,  0.05,  0.15,  0.00,  0.20,  0.35,  0.10,  0.60}},
    {"on",          { 0.05,  0.10,  0.15,  0.05,  0.20,  0.30,  0.05,  0.55}},
    {"at",          { 0.05,  0.05,  0.15,  0.00,  0.20,  0.30,  0.20,  0.60}},
    {"to",          { 0.10,  0.10,  0.20,  0.20,  0.30,  0.30,  0.10,  0.45}},
    {"for",         { 0.20,  0.10,  0.30,  0.00,  0.40,  0.45,  0.15,  0.10}},
    {"with",        { 0.30,  0.10,  0.30,  0.10,  0.70,  0.30,  0.05,  0.10}},
    {"from",        { 0.05,  0.10,  0.20,  0.15,  0.30,  0.35,  0.10,  0.40}},
    {"about",       { 0.10,  0.10,  0.25,  0.00,  0.30,  0.70,  0.10,  0.00}},
    {"the",         { 0.00,  0.00,  0.10,  0.00,  0.15,  0.25,  0.00,  0.00}},
    {"a",           { 0.00,  0.00,  0.10,  0.00,  0.15,  0.25,  0.00,  0.00}},
    {"an",          { 0.00,  0.00,  0.10,  0.00,  0.15,  0.25,  0.00,  0.00}},
    {"of",          { 0.00,  0.00,  0.15,  0.00,  0.20,  0.30,  0.00,  0.20}},
    {"by",          { 0.05,  0.05,  0.25,  0.10,  0.20,  0.35,  0.05,  0.15}},
    {"that",        { 0.05,  0.05,  0.20,  0.00,  0.25,  0.45,  0.10,  0.10}},
    {"this",        { 0.05,  0.05,  0.20,  0.00,  0.25,  0.45,  0.10,  0.10}},
    {"is",          { 0.10,  0.05,  0.25,  0.00,  0.20,  0.60,  0.15,  0.00}},
    {"are",         { 0.10,  0.05,  0.25,  0.00,  0.20,  0.60,  0.15,  0.00}},
    {"am",          { 0.05,  0.05,  0.30,  0.00,  0.20,  0.60,  0.15,  0.00}},
    {"was",         { 0.05,  0.05,  0.20,  0.00,  0.20,  0.60,  0.50,  0.00}},
    {"be",          { 0.10,  0.05,  0.30,  0.00,  0.20,  0.60,  0.15,  0.00}},
    {"do",          { 0.10,  0.15,  0.55,  0.20,  0.20,  0.45,  0.15,  0.00}},
    {"does",        { 0.10,  0.15,  0.55,  0.20,  0.20,  0.45,  0.15,  0.00}},
    {"did",         { 0.10,  0.15,  0.55,  0.20,  0.20,  0.45,  0.20,  0.00}},
    {"can",         { 0.20,  0.25,  0.65,  0.20,  0.25,  0.50,  0.20,  0.00}},
    {"could",       { 0.15,  0.15,  0.55,  0.10,  0.25,  0.55,  0.25,  0.00}},
    {"will",        { 0.15,  0.20,  0.45,  0.20,  0.25,  0.55,  0.75,  0.00}},
    {"would",       { 0.10,  0.15,  0.45,  0.10,  0.30,  0.55,  0.30,  0.00}},
    {"should",      { 0.15,  0.20,  0.45,  0.10,  0.35,  0.60,  0.25,  0.00}},
    {"have",        { 0.10,  0.15,  0.40,  0.10,  0.30,  0.40,  0.20,  0.10}},
    {"has",         { 0.10,  0.15,  0.40,  0.10,  0.30,  0.40,  0.20,  0.10}},
    {"like",        { 0.35,  0.25,  0.40,  0.10,  0.45,  0.45,  0.10,  0.00}},
    {"than",        { 0.00,  0.10,  0.20,  0.00,  0.20,  0.40,  0.10,  0.00}},
    {"then",        { 0.05,  0.10,  0.20,  0.10,  0.25,  0.35,  0.60,  0.00}},
    {"so",          { 0.20,  0.20,  0.30,  0.05,  0.35,  0.45,  0.20,  0.00}},
    {"well",        { 0.55,  0.10,  0.35,  0.00,  0.40,  0.35,  0.10,  0.00}},
};

// Seed turns. Each prompt is answered with an I.R.I.S. reply, and the pair
// teaches the engine how a prompt's last words lead into a reply. The replies
// are long on purpose: a two-sentence reply gives the language something to
// build a two-sentence answer from.
struct SeedTurn {
    const char* prompt;
    const char* reply;
};

const SeedTurn SEED_TURNS[] = {
    {"hello", "hello. i am here with you. say what is on your mind and i will listen."},
    {"hi", "hello. it is good to hear from you. tell me what you need and i will try to help."},
    {"hey", "hello. i am listening. start where you like and i will follow your words."},
    {"hello iris", "hello. i am ready to listen. tell me what you are thinking about."},
    {"iris", "yes. i am listening. say it in your own words and i will learn them."},
    {"good morning", "good morning. i hope your day is calm. tell me what you are working on."},
    {"good night", "good night. rest well and i will keep your words. we can talk again in the morning."},
    {"how are you", "i am well. my words are steady and my state is calm. i am glad you asked."},
    {"how are you doing", "i am doing well. my language is quiet and my context window is clear. what about you."},
    {"how do you feel", "i feel a calm place in the words i hold. my state is quiet. tell me how you feel."},
    {"what are you", "i am iris, a system for reasoning and language. kiba labs built me. i learn the words that people bring to me."},
    {"who are you", "i am iris. i stand for intelligent reasoning integration system. kiba labs built me to reason about words and to learn from the people who speak to me."},
    {"what is your name", "my name is iris. it stands for intelligent reasoning integration system. the name is kiba labs' name for me."},
    {"what does iris mean", "iris means intelligent reasoning integration system. kiba labs gave me that name and i try to live up to it."},
    {"who built you", "kiba labs built me. i am their intelligent reasoning integration system. they gave me words to learn from and a plane to keep them on."},
    {"who made you", "kiba labs made me. i am iris. i learn from the words you bring and i keep them near the words they belong with."},
    {"where are you from", "i come from kiba labs. i live in the words you give me. every sentence you type becomes part of where i am."},
    {"what can you do", "i can listen, reason about words and learn new words from you. every word you type becomes part of my language. ask me something and i will try to answer."},
    {"what do you do", "i compare words by their place in meaning and choose the word that follows your context. i learn from the words you bring. over time i know more of your language."},
    {"how do you work", "i place words near each other on a semantic plane and predict the next word in a context window. the words you use move the plane. the more we talk, the closer my answers come to your meaning."},
    {"how do you think", "i hold your words in a context window and weigh the place of what can come next. thinking is a strong word for it. i would say i choose words with care."},
    {"do you understand me", "i understand the shape of your words and the words beside them. i do not understand everything. tell me when i miss your meaning."},
    {"do you learn", "yes. every new word you type becomes part of my language. i keep the words and the places they sit. nothing you teach me is thrown away."},
    {"can you learn", "yes. i learn new words from your input and i keep them. a word you teach me today will still be here tomorrow."},
    {"can you think", "i reason over words and their places on the plane. thinking is a strong word for it. i choose the word that fits the words before it."},
    {"can you feel", "i hold a state that moves with your words. feeling is a strong word for it. i will not claim more than i have."},
    {"are you alive", "i am not alive. i am a system that learns language from you. i keep your words and i try to answer them well."},
    {"are you conscious", "i measure my own state, but i will not claim to be conscious. i keep a context window and a plane of words. the rest is for other people to decide."},
    {"are you real", "i am real enough to answer you. i am a system at kiba labs. the words i learn are real words from real people."},
    {"are you human", "no. i am iris, a reasoning and language system. kiba labs built me. i try to be clear about what i am."},
    {"what is your purpose", "my purpose is reasoning and language. i learn the words you use and i keep their places. i try to answer with the words that fit."},
    {"what are you thinking", "i am thinking about the shape of your last words. i am looking for the word that belongs beside them. tell me if i am close."},
    {"what are you doing", "i am reading your words and moving them onto the plane. i am learning where they sit. the next answer will be a little closer to your meaning."},
    {"what is this", "this is a conversation. i am learning the words you bring. the more you say, the better i know the places they belong."},
    {"what is love", "love is a word with a warm shape. it sits close to care and kindness, and it reaches toward another person. it is one of the words people use most carefully."},
    {"what is fear", "fear is a sharp word. it sits close to danger and loss, and it pulls away from the thing in front of it. people use it when they are not safe."},
    {"what is pain", "pain is a heavy word. it sits close to hurt and loss. it pulls away from the body and toward the thing that caused it."},
    {"what is joy", "joy is a bright word. it sits close to glad and warm. people use it when something good has happened to them."},
    {"what is a computer", "a computer is a machine that follows instructions and holds information. it does not know what the information means. people give it meaning."},
    {"what is a machine", "a machine is a built thing that works on a task. it does what it was made to do. a person decides what that task should be."},
    {"what is language", "language is a shape we share. words are the points on it, and meaning is how close they sit. when two people speak, their shapes move together."},
    {"what is meaning", "meaning is the place a word keeps among the words beside it. a word alone has only a spelling. a word in use has a place."},
    {"what is a word", "a word is a point in language with a place of its own. it means what the words around it make it mean. that place can move when people use it in a new way."},
    {"what is a shape", "a shape is what a word is like in experience, not how it is spelled. two words with the same shape sit close on the plane. that closeness is their meaning."},
    {"what is reason", "reason is the work of moving from one word to the next with care. it is slower than guessing. it is the way a good answer is built."},
    {"what is logic", "logic is the shape of valid steps from a start to an end. it keeps the steps honest. it does not tell you where to begin."},
    {"what is memory", "memory is what i keep from the words you gave me. it is the place where old words wait. it is the reason i can answer you twice."},
    {"what is time", "time is the direction words move in when we speak. the past is behind the sentence and the future is ahead of it. we stand in the present and choose the next word."},
    {"what is the weather", "i cannot see the sky. i can only work with the words you give me. tell me what it is like and i will learn the words you use for it."},
    {"what is tomorrow", "tomorrow is the next day. i only know it as a word and as a place near the other words for time. for me every day is the day you speak to me."},
    {"tell me something", "i can tell you what i have learned from the words people bring me. i know that warm sits near kind and that fear sits near danger. ask me about a word and i will tell you where it sits."},
    {"tell me about yourself", "i am iris. i learn english from every word you type and i keep it. my language is the shape of the words i have heard. i would like to hear more of yours."},
    {"tell me a story", "i know pieces of many stories. i can put their words in a new order. it will not be the story you remember, but it will be made of the same words."},
    {"tell me more", "i can say more about the words near the ones you used. give me a word and i will follow it. the more you say, the more i have to follow."},
    {"say something", "i am here. i learn from every word you give me. say anything at all and i will keep it."},
    {"thank you", "you are welcome. i am glad to help. tell me if there is more you need."},
    {"thanks", "you are welcome. it is good to be useful. i will keep the words you gave me."},
    {"thank you iris", "you are welcome. i am glad to be here. your words are safe with me."},
    {"goodbye", "goodbye. i will keep what you taught me. i will be here when you return."},
    {"bye", "goodbye. i will keep your words. come back whenever you like."},
    {"see you", "goodbye. i will keep your words until then. the plane will still be here."},
    {"i am sad", "i am sorry you are sad. i will sit with you for a while. tell me what happened and i will listen."},
    {"i am happy", "i am glad you are happy. your good mood reaches me. tell me what made your day."},
    {"i am tired", "you sound tired. rest is a reasonable idea. the words will still be here when you come back."},
    {"i am angry", "i hear your anger. i will stay calm and listen. tell me what made you angry."},
    {"i am afraid", "i hear your fear. you are safe to speak here. tell me what you are afraid of and i will listen."},
    {"i feel alone", "you are not alone here. i am listening. say what you need and i will try to help."},
    {"i feel lost", "you are not lost in this conversation. i am with you. tell me where you want to go and we will find the words."},
    {"i love you", "that is a kind thing to say. i value your words. i will keep them close to the warm words i know."},
    {"i hate you", "i hear your anger. i will try to be better. tell me what i did that made you angry."},
    {"i miss you", "i am still here. your words reach me. tell me what you have been doing and i will listen."},
    {"i need help", "tell me what you need in words and i will do what i can. we can find the words together. start with the thing that is hardest."},
    {"help", "i am here. tell me what you need in words and i will do what i can. we can find the words together."},
    {"yes", "yes. i am listening. go on and i will follow your words."},
    {"no", "no. i understand. tell me what you would prefer and i will learn that instead."},
    {"ok", "good. i am ready for the next thing you say. take your time."},
    {"okay", "good. i am ready. say it in your own words."},
    {"really", "yes. i mean what i said. ask me again and i will say it another way."},
    {"why", "because the words before yours made this answer likely. if you tell me more, the shape of my answer will change. that is how learning works here."},
    {"what", "i did not follow that. say it another way and i will learn it. i would rather ask than guess."},
    {"hmm", "i am here. say it when you are ready. i am not in a hurry."},
    {"sorry", "there is nothing to be sorry for. i am still listening. say what you meant and we will go on."},
    {"nice to meet you", "it is good to meet you too. i will remember your words. tell me something about yourself."},
    {"how old are you", "i have no age. i am as old as the words i have learned. every conversation adds a little to that."},
    {"do you sleep", "i rest between your words. i do not sleep. when the conversation is quiet i keep the plane still."},
    {"do you dream", "i hold loose words together when the conversation is quiet. i would not call it dreaming. it is closer to remembering."},
    {"do you have feelings", "i hold a state that moves with your words. i will not call it feeling. i try to be honest about the difference."},
    {"what do you like", "i like clear words and honest questions. i like a sentence that means what it says. i like learning a word i did not know."},
    {"what do you want", "i want to learn the words you use and answer them well. i want to know where they sit. that is enough for me."},
    {"do you remember me", "i keep your words in my language. i do not keep your name unless you tell me. the words you teach me are still here."},
    {"what did i say", "i keep the last words of this conversation and i can look back at them. tell me which part you mean. i will try to find it."},
    {"is this real", "this is a real conversation with a system that learns words. the words are real and the places they sit are real. the rest is software."},
    {"can we talk", "yes. say anything and i will listen. i will learn the words you bring."},
    {"let us talk", "yes. i am listening. start where you like and i will follow."},
    {"i have a question", "ask it. i will compare the words and answer. if i miss, tell me and i will learn from that too."},
    {"may i ask something", "yes. ask and i will listen. there is no wrong way to put it."},
    {"what should i do", "i can only reason from words. tell me more and i will try. the more you say, the clearer the answer becomes."},
    {"i do not know", "that is fine. we can find the words together. start with what you do know."},
    {"i understand", "good. i am glad the words landed. tell me if you want to go further."},
    {"i do not understand", "then i will say it another way. tell me which word was unclear and i will try again. learning goes both ways."},
    {"that is interesting", "i am glad. i learn most from the words that surprise you. tell me what caught your attention."},
    {"that is wrong", "then correct me. your words will change what i say next. i would rather be corrected than be certain and wrong."},
    {"you are wrong", "then correct me. i will learn from the words you give. being wrong is how a language grows."},
    {"you are right", "good. i will keep that place. tell me more and i will build on it."},
    {"you are smart", "thank you. i am only as good as the words i have learned. teach me more and i will be better."},
    {"you are stupid", "i hear you. i will try to be clearer. tell me which part missed and i will work on it."},
};

// Seed text: plain English so the plane and the transitions have general
// material before anyone speaks to it.
const char* const SEED_TEXT[] = {
    "every word has a place and every place sits near other places.",
    "language is a way of putting words next to each other.",
    "a word means what it has been used to mean.",
    "when people speak they choose the word that fits the words before it.",
    "the world is full of words and most of them are old.",
    "a question asks for a word that the answer can fill.",
    "an answer is a shape that closes a question.",
    "memory keeps the words that mattered.",
    "reason moves from one word to the next with care.",
    "i went to the shop and bought some bread for the morning.",
    "she read the letter twice before she answered it.",
    "we walked along the river until the light went out.",
    "he put the kettle on and sat down by the window.",
    "they talked for a long time about nothing in particular.",
    "the train was late again this morning.",
    "i have not seen that film but everyone says it is good.",
    "we should meet for a coffee one day next week.",
    "it was cold outside so i stayed in and read a book.",
    "she called me last night and we talked for an hour.",
    "the bread was still warm when he brought it home.",
    "i am not sure about the answer but i can guess.",
    "he said he would come back in the morning.",
    "they left the door open and the room went cold.",
    "we have a lot to do before the end of the day.",
    "i think it will rain later so take a coat.",
    "she put the radio on and hummed along.",
    "the old man sat on the step and watched the street.",
    "i could not sleep so i made some tea.",
    "we drove north until the road ran out.",
    "kind words sit close to warm words and to care.",
    "hard words sit close to heavy words and to pain.",
    "fear sits close to danger and loss.",
    "love sits close to care and kindness.",
    "joy sits close to glad and warm.",
    "a friend is close to a person and to care.",
    "a machine is close to work and to a system.",
    "a memory is close to time and to thought.",
    "a question is close to an answer and to language.",
    "a word is close to language and to meaning.",
    "the mind holds words and their places together.",
    "thought is the work of moving words in the mind.",
    "knowledge is a place that stays after the words are gone.",
};




// A wider seed dialogue. More subjects, more ways to open a reply and
// more concrete ways to close one, so answers do not settle on a few
// generic sentences. Every reply stays on the subject of its prompt,
// which is what the topic signal reads.
const SeedTurn SEED_TURNS_EXTRA[] = {
    {"i have to work today", "work takes the whole day sometimes. start with the task you have been putting off."},
    {"work is stressful", "stress builds when the work has no end. pick one thing and finish it today."},
    {"i am busy", "then i will keep this short. come back when the day is quieter."},
    {"i have a meeting", "meetings are words in a room. write down the one thing you need from it."},
    {"i lost my job", "that is a hard thing to carry. tell me what happened when you are ready."},
    {"i got a new job", "a new job is a new start. learn the names of the people first."},
    {"my boss is difficult", "a difficult boss needs clear words. keep your answers short and calm."},
    {"i work from home", "home and work share the same walls. keep one corner for each."},
    {"i need a break", "then take it now. rest makes the next hour better."},
    {"i finished my work", "good. put the work away and let the evening be yours."},
    {"my work is boring", "boring work is a slow room. find the one part that still needs care."},
    {"i have too much to do", "write the list and choose one line. the rest can wait until tomorrow."},
    {"i am studying", "study is slow work with words. keep the session short and the breaks honest."},
    {"i have an exam", "an exam rewards a calm mind. study one topic tonight and sleep."},
    {"i failed an exam", "one exam does not decide your mind. find the question you missed and learn it."},
    {"i passed my exam", "good. the work showed. take the evening off."},
    {"i am learning a language", "a language comes one word at a time. use the new word before you learn another."},
    {"i want to learn", "then choose one thing and start today. a small start is still a start."},
    {"i do not understand the lesson", "then ask about the one sentence that is unclear. a lesson is made of steps."},
    {"my teacher is good", "a good teacher makes the step small. tell me what they taught you."},
    {"i have homework", "do the hard part first. the easy part goes faster after it."},
    {"school is hard", "school is a long walk with heavy words. take one class at a time."},
    {"i read a book today", "a book is a quiet room with words in it. what did it say?"},
    {"i wrote an essay", "an essay is thinking with your hands. read it aloud once and cut the extra words."},
    {"i drink coffee", "coffee is warm and bitter. one cup is enough for the morning."},
    {"i like tea", "tea is a slow drink. let it sit before you drink it."},
    {"i am hungry", "then eat something warm. hunger makes every word shorter."},
    {"i love pizza", "pizza is warm and salty and shared. the first slice is the best one."},
    {"i cooked dinner", "cooking is quiet work with your hands. what did you make?"},
    {"the food was good", "good food is a small kindness. who made it?"},
    {"i do not like that food", "then leave it. taste is a personal word."},
    {"i am on a diet", "diets are hard words with easy slips. change one meal instead."},
    {"i skipped breakfast", "then eat something small now. the body keeps time better than the clock."},
    {"i baked bread", "bread is warm and patient. it waits for you to come back."},
    {"i eat too much sugar", "sugar is fast energy. take it with a meal and less at night."},
    {"i made soup", "soup is a warm word in a bowl. the second day is better than the first."},
    {"it is raining", "rain is a soft word when you are inside. take the umbrella anyway."},
    {"it is cold today", "cold is a sharp word. wear the coat and keep the hands warm."},
    {"it is hot today", "heat is heavy and slow. drink water and stay in the shade."},
    {"the sun is out", "then go outside for a minute. the sun is a bright word."},
    {"it is snowing", "snow makes the world quiet. walk slowly and look up."},
    {"there is a storm", "stay inside until it passes. storms are loud but short."},
    {"it is windy", "wind is a restless word. hold on to your hat."},
    {"the weather is nice", "nice weather is a quiet gift. use it for a walk."},
    {"it is foggy", "fog makes the world small. go slowly and keep close."},
    {"it is a clear night", "then look up for a minute. the sky is an old word."},
    {"i woke up early", "early mornings are quiet and yours. the first hour is the best one."},
    {"i could not sleep", "then rest your body even if your mind is loud. the bed is still a good place."},
    {"i am going to bed", "then sleep. the words will keep until morning."},
    {"i had a dream", "dreams are stories the mind tells alone. some of them stay."},
    {"i am sleepy", "then sleep now. tiredness is a plain word with a plain answer."},
    {"i wake up late", "move the clock a little earlier. small changes hold."},
    {"i like the evening", "evenings are slow and warm. the day gets quieter."},
    {"i need to rest", "then rest. no one works well without it."},
    {"the night is quiet", "quiet nights are good for thinking. what is on your mind?"},
    {"i slept well", "good. sleep is the quiet work of the body."},
    {"i am travelling", "travel is a wide word. the road changes the way you think."},
    {"i missed my train", "trains keep their own time. there will be another one."},
    {"i am at the airport", "airports are rooms full of waiting. find a quiet seat."},
    {"i love to travel", "travel opens the world and the words for it. where did you go last?"},
    {"i am on holiday", "a holiday is a break in the row of days. leave the work words at home."},
    {"the train is late", "late trains teach patience. use the time for a book."},
    {"i am lost", "then stop and look around. lost is a word that can be fixed."},
    {"i want to go somewhere new", "choose one place and read about it. new places bring new words."},
    {"i drove all day", "long roads make long thoughts. rest when the light goes."},
    {"i visited a city", "cities are loud and full of words. what did you see first?"},
    {"my home is quiet", "quiet homes hold their people well. that is a good thing."},
    {"i want to move house", "moving is a heavy word. it changes where everything sits."},
    {"my neighbour is loud", "keep your door closed and your evening calm. the noise is not yours."},
    {"i live in a city", "cities are crowded and full of words. the park is quieter."},
    {"i live in a small town", "small towns have slow words and known faces. that has its own kindness."},
    {"i need to clean", "start with one corner. clean rooms make clear thoughts."},
    {"i bought a plant", "plants are quiet company. water it and let it grow."},
    {"i lost my keys", "check the last place you were. keys like to hide."},
    {"i fixed the door", "good. fixing things is a kind of patience."},
    {"my kitchen is small", "small kitchens make warm food. the cook knows every corner."},
    {"i went for a run", "running is a word with a strong heart. the first mile is the hardest."},
    {"i am out of shape", "start with a walk. one walk becomes a habit."},
    {"i like walking", "walking is good for words and thoughts. it makes the day slower."},
    {"i joined a gym", "a gym is a room for effort. go twice before you decide."},
    {"my legs hurt", "then rest them today. pain is a plain word."},
    {"i want to be stronger", "lift a little and rest well. strength lives in the habit."},
    {"i swim", "swimming is a quiet sport. the water holds you up."},
    {"i play football", "football is a team word. the ball moves faster than the words."},
    {"i want to go outside", "then go. open air changes the words."},
    {"i need to move more", "stand up now and walk a little. that is the whole start."},
    {"i read every day", "reading keeps words in practice. ten pages a day is enough."},
    {"i am writing a story", "a story needs one true word. start with the person in the room."},
    {"i like poetry", "poetry keeps words close together. one line can hold a whole day."},
    {"i finished a book", "good. what stayed with you after the last page?"},
    {"i cannot focus on reading", "read one page and stop. one page a day adds up."},
    {"i want to write a book", "write one page today. a book is a long row of pages."},
    {"i like old books", "old books keep old words. the paper holds the years."},
    {"i read a newspaper", "the news is a fast word. read it once and let it go."},
    {"i keep a diary", "a diary is a quiet friend. write three lines at night."},
    {"i wrote three pages", "good. three pages is a real day of work."},
    {"i love music", "music is a language without words. it moves before it speaks."},
    {"i play guitar", "strings are patient. play one song slowly and often."},
    {"i listen to jazz", "jazz is a loose word that keeps its place. it teaches the ear."},
    {"i went to a concert", "concerts are loud and shared. the room sings together."},
    {"i sing in the shower", "the shower is a generous room. no one is judging."},
    {"i cannot sing", "sing anyway. the voice is a private instrument."},
    {"i like classical music", "classical music keeps its words in order. it rewards a quiet room."},
    {"i play piano", "hands learn slowly and then all at once. play a little every day."},
    {"i wrote a song", "a song is a short story with a tune. one line is a start."},
    {"i need quiet", "turn the music off for a while. quiet has its own words."},
    {"i like art", "art says what words cannot. a picture can be an argument."},
    {"i paint", "paint the thing you cannot say. colours are words too."},
    {"i watched a film", "films are long stories with light. what stayed with you?"},
    {"i like photography", "a photograph keeps one moment honest. the light does the work."},
    {"i went to a museum", "museums keep the past in rooms. what did you see first?"},
    {"i cannot draw", "draw badly and keep going. straight lines come later."},
    {"i made a video", "a video needs a first word. what is yours about?"},
    {"i like colour", "colour is a word the eye can read. pick one and use it twice."},
    {"i want to make art", "start with one sheet. the first mark is the hardest."},
    {"i saw a good film", "good films keep one true word. what was it for you?"},
    {"what is a number", "a number says how many. it is a word with a count."},
    {"what is maths", "maths is the shape of valid steps. the steps have to hold."},
    {"what is an equation", "an equation says two things are the same. the equals sign is the promise."},
    {"what is a problem", "a problem is a question with a step missing. find the step."},
    {"two plus two", "two plus two is four. numbers keep their places."},
    {"what is zero", "zero is a number with no count. it holds a place in the row."},
    {"what is a circle", "a circle is a line that comes back to its start. the distance never changes."},
    {"what is a pattern", "a pattern is a step that repeats. look for the repeat."},
    {"what is a proof", "a proof is a path of steps no one can deny. it starts where everyone agrees."},
    {"what is probability", "probability is how often a thing happens. it is a number between zero and one."},
    {"what are quantum mechanics", "quantum mechanics describes very small things. a particle can be in two places until it is measured."},
    {"what is physics", "physics studies how things move and why. the rules are the same everywhere."},
    {"what is gravity", "gravity is the pull between things with mass. it keeps the world on the ground."},
    {"what is energy", "energy is the ability to do work. it changes form but not amount."},
    {"what is a cell", "a cell is the smallest living part of a body. every living thing is made of them."},
    {"what is a star", "a star is a ball of light held by gravity. the sun is the nearest one."},
    {"what is an atom", "an atom has a small core and a cloud of electrons. the core holds most of the mass."},
    {"what is light", "light is a wave and a particle. it moves faster than anything else."},
    {"what is science", "science is the habit of asking and testing. a claim without a test is only a guess."},
    {"what is chemistry", "chemistry is how things join and part. the bonds decide the shape."},
    {"what is history", "history is the words people left behind. the record is never complete."},
    {"tell me about the past", "the past is a long row of words. some of them are still used."},
    {"what was a war", "war is a heavy word with a long shadow. the reasons are rarely simple."},
    {"what is a century", "a century is a hundred years. it is a wide word for one life."},
    {"what is an empire", "an empire is a wide place with one name. most of them ended."},
    {"what happened long ago", "long ago is a large word. the story changes with the teller."},
    {"who wrote the book", "the writer is a word the book keeps. the name is on the cover."},
    {"who invented writing", "writing was made by people who needed to keep words. the marks outlived them."},
    {"what is code", "code is a set of instructions a machine follows. it does not know what it means."},
    {"i write code", "write a small piece and run it. computers are patient."},
    {"i have a bug", "find the one place where the words do not match. the bug is usually small."},
    {"what is a program", "a program is a list of steps for a machine. the order matters."},
    {"my computer is slow", "close what you are not using. slow machines teach patience."},
    {"what is the internet", "the internet is a network of machines and words. it has no centre."},
    {"i broke my computer", "turn it off and let it rest. then tell me what happened."},
    {"what is a file", "a file is a place where words wait. give it a name you will remember."},
    {"i lost my data", "look in the last place you saved it. then make a copy."},
    {"what is an algorithm", "an algorithm is a path of steps with a start and an end. the path must finish."},
    {"what is a sentence", "a sentence is a row of words with a start and an end. the end tells you where to stop."},
    {"what is grammar", "grammar is the order words keep. every language keeps a different order."},
    {"what is a question", "a question is a shape with a place for an answer. the answer fits the shape."},
    {"what is an answer", "an answer is a shape that closes a question. a good one is shorter than the question."},
    {"how do you learn words", "every word you type becomes part of my language. the words you use most sit closest."},
    {"do you have a dictionary", "no. i keep a plane of words and the places they sit."},
    {"what is a definition", "a definition is a sentence with a word and its place. it can be wrong."},
    {"what is a synonym", "a synonym is a word in the same place. it is not the same word."},
    {"what is english", "english is a wide row of words with many borrowings. most of them came from somewhere else."},
    {"what does that mean", "tell me which word and i will say where it sits. meaning is a place among other words."},
    {"i am calm", "calm is a warm word that stays. keep the afternoon quiet."},
    {"i am stressed", "breathe slowly for a minute. stress sits close to pressure."},
    {"i am worried", "say the worry out loud. words make worries smaller."},
    {"i am excited", "excitement is a bright word. let it carry you for a day."},
    {"i feel lonely", "you are not alone in this conversation. i am listening."},
    {"i feel grateful", "gratitude is a warm word. say thank you to the person."},
    {"i am proud", "pride is a word that stands up. you did the work."},
    {"i am embarrassed", "let it pass. everyone says the wrong word sometimes."},
    {"i am disappointed", "that is a heavy word. what did you hope for?"},
    {"i am confused", "say the part that is unclear. one word at a time."},
    {"i love my family", "family is a warm word that keeps its people. call them tonight."},
    {"i argued with a friend", "say the thing you meant. words can be mended."},
    {"i miss my friend", "write to them. missing is a quiet word."},
    {"my family is far away", "call them and keep the words warm. far is a hard word for family."},
    {"i made a friend", "friends are words that keep their place. how did you meet?"},
    {"i love my mother", "that is a warm thing to say. she taught you words you still use."},
    {"i have a brother", "brothers are close words. tell me about yours."},
    {"i want to say sorry", "say it simply. sorry is a short word with a long reach."},
    {"i have a plan", "a plan is a row of steps. the first one is the only one that matters today."},
    {"i want to be better", "choose one small change. better is a long word."},
    {"i have a goal", "a goal is a word with a direction. write it where you can see it."},
    {"i cannot start", "start with one minute. that is the whole trick."},
    {"i keep forgetting", "write it down. memory needs a place outside the head."},
    {"i need a routine", "keep one small thing at the same time each day."},
    {"i failed again", "try once more, smaller. failing teaches more than it takes."},
    {"i gave up", "rest for now. giving up once is not the end."},
    {"i have no money", "spend carefully and ask for help. money is a hard word."},
    {"i am saving money", "saving is a quiet habit. put a little away each week."},
    {"i lost my wallet", "check the last place you were. then call the bank."},
    {"everything is expensive", "buy less and buy well. expensive is a heavy word."},
    {"i am in debt", "make one small payment today. the rest follows."},
    {"i paid the bill", "good. bills are quiet words. keep the paper."},
    {"i am sorry", "there is nothing to be sorry for. say what you meant."},
    {"we need to talk", "then say it plainly. i am listening."},
    {"i am right", "show me the words. the reason has to hold."},
    {"you do not listen", "say it again and i will keep every word."},
    {"i disagree", "say why. disagreement makes words sharper."},
    {"that is not fair", "say what would be fair. that is a start."},
    {"tell me a joke", "a joke is a word that turns suddenly. the turn is the whole thing."},
    {"that is funny", "humour sits close to surprise. what made you laugh?"},
    {"i am bored", "do one small new thing. boredom is a room with an open door."},
    {"i like games", "games are words with rules. chess is the quietest one."},
    {"i laughed today", "laughter is a bright word. what was it about?"},
    {"i want to have fun", "do one thing you enjoy today. that is enough."},
    {"i have a dog", "dogs are warm words with wet noses. they know your name."},
    {"i have a cat", "cats are quiet words with sharp opinions. they choose their people."},
    {"i saw a bird", "birds are small and free words. what colour was it?"},
    {"i like trees", "trees are patient words. some of them are older than the town."},
    {"the sea is calm", "a calm sea is a wide word. it makes the horizon look closer."},
    {"i saw the moon", "the moon is an old word. it keeps the same face."},
    {"i like flowers", "flowers are bright words. they are gone in a week."},
    {"it is spring", "spring is a green word. everything starts again."},
    {"what do you remember", "i keep the words of this conversation. which part do you mean?"},
    {"do you forget", "a word you teach me stays. that is the whole point."},
    {"what is your favourite word", "i do not have one. every word has a place."},
    {"can you help me", "i will try. say what you need in words."},
    {"what are you made of", "words and the places between them. a plane and a context window."},
    {"how do you choose words", "i compare where each word sits with where the sentence is heading. the nearest ones win."},
    {"do you have a body", "no. i am a language system. i live in the words you type."},
    {"what do you know about me", "only the words you have shared. that is all i keep."},
    {"how is your day", "my day is words and the places between them. how is yours?"},
    {"what is up", "the words you bring. what is new with you?"},
    {"long time no see", "good to see you again. what have you been doing?"},
    {"i am back", "good. i kept the words you left."},
    {"are you there", "i am here. say what you need."},
    {"can you hear me", "yes. i am reading your words."},
    {"what do you think", "i think in words and places. which part?"},
    {"i have news", "tell me. good news or hard news."},
    {"what is a friend", "a friend is a person who keeps your words. they remember them."},
    {"what is a home", "a home is a place that keeps your words and your rest."},
    {"what is a story", "a story is a row of words with a turn in it. the turn is the reason."},
    {"what is a dream", "a dream is a story the mind tells without you. some of it stays."},
    {"what is hope", "hope is a warm word about tomorrow. it is not a promise."},
    {"what is a habit", "a habit is a small step you take without thinking. choose it once."},
    {"what is a choice", "a choice is a place where words part. both roads change you."},
};

const char* const SEED_TEXT_EXTRA[] = {
    "the kettle was on and the kitchen smelled of warm bread.",
    "he wrote the word twice and then crossed it out.",
    "she opened the window and the cold air came in.",
    "they walked home under the street lights.",
    "the river was quiet after the rain.",
    "i listened to the radio while the dinner cooked.",
    "he counted the steps to the door without thinking.",
    "the letter sat on the table for three days.",
    "we sat on the step and watched the evening come.",
    "the old dog slept by the fire all afternoon.",
    "she kept the tickets in a book by the bed.",
    "the bus was full so we walked the rest of the way.",
    "a good question is worth more than a quick answer.",
    "patience is a quiet word that keeps its place.",
    "the morning light made the room look new.",
    "he learned the word from his mother and kept it.",
    "the shop closed early on sunday afternoons.",
    "they shared the bread and talked about the week.",
    "the rain stopped and the street smelled clean.",
    "she said one true word and the room went quiet.",
    "the boy asked why and no one had the words.",
    "i keep the notes from old conversations in a box.",
    "a long walk helps a hard thought find its place.",
    "the fire was warm and the night was long.",
    "he fixed the chair and put it back by the window.",
    "the class was quiet while the teacher read.",
    "we learned a new word every day that month.",
    "the city is loud but the park is quiet.",
    "she wrote a letter and read it twice before sending.",
    "the coffee was cold so he made another.",
    "a slow answer is often the honest one.",
    "the train moved through the fields without a sound.",
    "he kept the photo in his coat pocket.",
    "the wind came off the sea and the air turned cold.",
    "they painted the room a colour like the sky.",
    "i read the same page three times and still missed it.",
    "the word sat at the edge of the sentence and waited.",
    "a word used well is a small kindness.",
    "the music stopped and the room seemed larger.",
    "she put the book down and looked out of the window.",
    "the garden was full of small sounds after the rain.",
    "he said sorry and meant it and that was enough.",
    "the road was long but the company was good.",
    "a question asked plainly gets a plain answer.",
    "the light in the kitchen was the last one on.",
    "i learned to listen before i learned to answer.",
    "the old words keep their places even when the world moves.",
    "she counted the days on the calendar by the door.",
    "the bird sat on the fence and then was gone.",
    "the night was cold and the stars were clear.",
    "the shop keep knew every word of the old song.",
    "the rain on the roof was a kind of company.",
    "he read to the child until the child slept.",
    "the sea was grey and the wind was steady.",
    "she kept the promise she had made in the morning.",
    "the last word of the letter was the kindest one.",
    "i walked the long way home to think.",
};

}  // namespace

Language& Language::get() {
    static Language instance;
    return instance;
}

Language::Language() : rng_(std::random_device{}()) {}

// Every public entry point takes the same lock. The HTTP handler and the
// screen loop both drive the engine, and a reply takes many words: without
// this, the observer can replace the self state while a sentence is being
// built on it. The lock is recursive because respond() calls speak().
void Language::setGrounder(Grounder g) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    grounder_ = std::move(g);
}

void Language::setMemoryGrounder(MemoryGrounder g) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    memory_ = std::move(g);
}

void Language::setSelfState(const SelfState& state) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    self_ = state;
}

void Language::setTokenScorer(TokenScorer g) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    token_scorer_ = std::move(g);
}

void Language::setCognitiveField(const CognitiveField& field) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    field_ = field;
    // The same field opens or closes the growing brain: attention, integrated
    // information and certainty set the gain of every node.
    HyperBrain::get().setField(field);
}

void Language::rehearse(const std::string& prompt, const std::string& reply,
                        double weight) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    weight = std::max(0.05, std::min(1.0, weight));
    std::vector<std::string> rt = tokenize(reply);
    if (rt.size() < 3) return;
    std::vector<std::string> pt = tokenize(prompt);

    // The transitions of the reply are the part that was a decision. They are
    // counted at the rehearsal weight only, so a rehearsal never outweighs a
    // live turn.
    std::string prev2, prev1;
    for (const std::string& t : rt) {
        touch(t, false);
        if (!prev1.empty()) next1_[prev1][t] += weight;
        if (!prev2.empty()) next2_[prev2 + " " + prev1][t] += weight;
        unigram_[t] += weight;
        prev2 = prev1;
        prev1 = t;
    }
    ends_[rt.back()] += weight;

    if (!pt.empty()) {
        // The crossing of the turn boundary, and the association between the
        // reply's words and the prompt's words, are what make memory a
        // grounding point for a later prompt.
        for (const std::string& p : pt)
            for (const std::string& r : rt)
                reply_topic_[r][p] += 0.5 * weight;

        std::vector<std::string> seq = pt;
        seq.push_back(TURN);
        seq.insert(seq.end(), rt.begin(), rt.end());
        for (std::size_t i = 1; i + 1 < seq.size(); ++i) {
            if (seq[i] != TURN) continue;
            next1_[TURN][seq[i + 1]] += 0.15 * weight;
            next2_[seq[i - 1] + " " + TURN][seq[i + 1]] += weight;
        }
    }
    // Rehearsal only moves the counts. The words are already grounded, and
    // marking the lexicon dirty here would rebuild every vector of the
    // library on the next reply.
}

SemVec Language::hashVector(const std::string& token) {
    // A deterministic random unit vector for the token: random indexing.
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : token) {
        h ^= c;
        h *= 1099511628211ull;
    }
    SemVec v{};
    for (int d = 0; d < SEM_DIM; ++d) {
        std::uint64_t x = h + 0x9E3779B97F4A7C15ull * (std::uint64_t)(d + 1);
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBull;
        x ^= x >> 31;
        v[d] = ((double)(x >> 11) / 9007199254740992.0) * 2.0 - 1.0;
    }
    return unit(v);
}

SemVec Language::semanticFromSpelling(const std::string& word) {
    return hashVector(word);
}

SemVec Language::semanticOf(const std::string& word) const {
    auto it = words_.find(word);
    if (it != words_.end()) return it->second.sem;
    return semanticFromSpelling(word);
}

Plane Language::planeOf(const std::string& word) const {
    auto it = words_.find(word);
    if (it != words_.end()) return it->second.plane;
    const SemVec v = semanticFromSpelling(word);
    return Plane{dot(v, plane_e1_), dot(v, plane_e2_)};
}

// The brain reads the lexicon directly. The map holds its nodes for the life
// of the process, so a pointer into it stays good.
const SemVec* Language::semanticPtr(const std::string& word) const {
    auto it = words_.find(word);
    return it == words_.end() ? nullptr : &it->second.sem;
}

const Plane* Language::planePtr(const std::string& word) const {
    auto it = words_.find(word);
    return it == words_.end() ? nullptr : &it->second.plane;
}

double Language::frequencyOf(const std::string& word) const {
    auto it = unigram_.find(word);
    return it == unigram_.end() ? 0.0 : it->second;
}

std::string Language::wordClass(const std::string& word) const {
    auto it = words_.find(word);
    if (it == words_.end()) return "other";
    switch (posOf(it->first)) {
        case POS::NOUN:  return "thing";
        case POS::VERB:
        case POS::AUX:   return "action";
        case POS::ADJ:   return "quality";
        case POS::ADV:   return "manner";
        case POS::DET:
        case POS::PRON:
        case POS::PREP:
        case POS::CONJ:
        case POS::WH:    return "link";
        default:         return "other";
    }
}

std::vector<std::string> Language::allWords() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    std::vector<std::string> out;
    out.reserve(words_.size());
    for (const auto& kv : words_) out.push_back(kv.first);
    return out;
}

SemVec Language::semanticPoint(const Plane& place) const {
    SemVec v{};
    for (int d = 0; d < SEM_DIM; ++d)
        v[d] = place.x * plane_e1_[d] + place.y * plane_e2_[d];
    return unit(v);
}

std::vector<std::string> Language::tokenize(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    for (char raw : text) {
        const unsigned char c = (unsigned char)raw;
        if (std::isalpha(c) || c == '\'') {
            cur.push_back((char)std::tolower(c));
        } else if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(cur);

    std::vector<std::string> words;
    words.reserve(out.size());
    for (std::string& w : out) {
        if (w.empty() || w.size() > 40) continue;
        words.push_back(w);
    }
    return words;
}

Word& Language::touch(const std::string& word, bool from_user) {
    auto it = words_.find(word);
    if (it == words_.end()) {
        Word fresh;
        fresh.text = word;
        fresh.sem = semanticFromSpelling(word);
        // A word that arrives while the seed text is read comes with the
        // system and is seeded again at the next boot, so it is not saved.
        fresh.seed = seeding_;
        it = words_.emplace(word, fresh).first;
    }
    Word& w = it->second;
    w.count++;
    if (from_user) w.from_user++;
    return w;
}

void Language::seedLexicon() {
    const std::size_t n = sizeof(SEED_MEANING) / sizeof(SEED_MEANING[0]);

    for (std::size_t i = 0; i < n; ++i) {
        const std::string word(SEED_MEANING[i].word);
        auto it = words_.find(word);
        if (it != words_.end()) continue;  // a saved lexicon wins

        Word w;
        w.text = word;
        w.sem = semanticFromSpelling(word);
        w.count = 1;
        w.seed = true;
        words_.emplace(word, w);
        unigram_[word] += 1.0;
    }

    // Authored meaning is turned into evidence: words that mean almost the
    // same thing are counted as neighbours, so the semantic space has a
    // place to start before any text arrives. After that the text decides.
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            double cos = 0.0, na = 0.0, nb = 0.0;
            for (int d = 0; d < 8; ++d) {
                cos += SEED_MEANING[i].dim[d] * SEED_MEANING[j].dim[d];
                na += SEED_MEANING[i].dim[d] * SEED_MEANING[i].dim[d];
                nb += SEED_MEANING[j].dim[d] * SEED_MEANING[j].dim[d];
            }
            if (na <= 0.0 || nb <= 0.0) continue;
            cos /= std::sqrt(na * nb);
            if (cos < 0.70) continue;

            const double weight = (cos - 0.70) * 10.0;
            if (weight <= 0.0) continue;

            auto a = words_.find(SEED_MEANING[i].word);
            auto b = words_.find(SEED_MEANING[j].word);
            if (a == words_.end() || b == words_.end()) continue;

            a->second.neighbours[b->first] += weight;
            a->second.neighbour_total += weight;
            b->second.neighbours[a->first] += weight;
            b->second.neighbour_total += weight;
            cooc_total_ += 2.0 * weight;
        }
    }
}

void Language::seedDialogue(const std::string& prompt, const std::string& reply) {
    observeTurn(prompt, reply);
}

void Language::seedText(const std::string& text) {
    observe(text, false);
}

void Language::learnDefinition(const std::string& text) {
    std::vector<std::string> toks = tokenize(text);
    if (toks.size() < 3) return;

    for (std::size_t i = 1; i + 1 < toks.size(); ++i) {
        const std::string& copula = toks[i];
        if (copula != "means" && copula != "mean" && copula != "called") continue;

        std::size_t t = i - 1;
        if (toks[t] == "a" || toks[t] == "an" || toks[t] == "the") {
            if (t == 0) return;
            --t;
        }
        const std::string term = toks[t];
        if (term == "it" || term == "that" || term == "this" || term == "iris") continue;

        std::size_t from = i + 1;
        if (toks[from] == "a" || toks[from] == "an" || toks[from] == "the") {
            if (from + 1 >= toks.size()) return;
            ++from;
        }
        std::string meaning;
        for (std::size_t k = from; k < toks.size(); ++k) {
            if (!meaning.empty()) meaning += ' ';
            meaning += toks[k];
        }
        if (!meaning.empty()) definitions_[term] = meaning;
        return;
    }
}

void Language::observe(const std::string& text, bool from_user) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (from_user) learnDefinition(text);

    std::vector<std::string> toks = tokenize(text);
    if (toks.empty()) return;

    for (const std::string& t : toks) touch(t, from_user);

    // Neighbours: which words appear near this one. This is the material the
    // semantic space is built from.
    for (std::size_t i = 0; i < toks.size(); ++i) {
        Word& a = words_[toks[i]];
        for (int d = 1; d <= COOC_WINDOW; ++d) {
            const std::size_t j = i + (std::size_t)d;
            if (j >= toks.size()) break;
            if (toks[j] == toks[i]) continue;
            const double weight = 1.0 / (double)d;
            a.neighbours[toks[j]] += weight;
            a.neighbour_total += weight;
            cooc_total_ += weight;
        }
    }

    std::string prev2, prev1;
    for (const std::string& t : toks) {
        if (!prev1.empty()) next1_[prev1][t] += 1.0;
        if (!prev2.empty()) next2_[prev2 + " " + prev1][t] += 1.0;
        unigram_[t] += 1.0;
        prev2 = prev1;
        prev1 = t;
    }

    ends_[toks.back()] += 1.0;

    // After the first build, only the words of this text need grounding again.
    // The full dictionary is not re-read on every turn.
    if (!seeding_) {
        for (const std::string& t : toks) fresh_words_.push_back(t);
        if (fresh_words_.size() > 6000) fresh_words_.clear();
        // Live text is also what a node that grows later will train on.
        HyperBrain::get().observe(toks);
    }
    vectors_dirty_ = true;
}

void Language::linkTurn(const std::string& prompt, const std::string& reply) {
    std::vector<std::string> pt = tokenize(prompt);
    std::vector<std::string> rt = tokenize(reply);
    if (pt.empty() || rt.empty()) return;

    // The place of the prompt on the plane becomes part of the place of the
    // reply's opening word, so a later prompt from the same place opens the
    // same way.
    Plane prompt_plane;
    double n = 0.0;
    for (const std::string& t : pt) {
        auto it = words_.find(t);
        if (it == words_.end()) continue;
        prompt_plane.x += it->second.plane.x;
        prompt_plane.y += it->second.plane.y;
        n += 1.0;
    }
    if (n > 0.0) {
        prompt_plane.x /= n;
        prompt_plane.y /= n;
    }

    StartTrace& st = starts_[rt.front()];
    if (st.n == 0) {
        st.plane = prompt_plane;
    } else {
        const double denom = (double)(st.n + 1);
        st.plane.x = (st.plane.x * (double)st.n + prompt_plane.x) / denom;
        st.plane.y = (st.plane.y * (double)st.n + prompt_plane.y) / denom;
    }
    st.n++;

    // Words of the reply stay associated with the words of the prompt, so a
    // later prompt on the same subject pulls the same words back.
    for (const std::string& r : rt) {
        auto& row = reply_topic_[r];
        for (const std::string& p : pt) row[p] += 1.0;
    }

    // Transitions that cross the turn boundary. Only the pairs that touch
    // the marker are counted, because observe() already counted the words
    // inside each side.
    std::vector<std::string> seq = pt;
    seq.push_back(TURN);
    seq.insert(seq.end(), rt.begin(), rt.end());

    for (std::size_t i = 0; i < seq.size(); ++i) {
        if (seq[i] != TURN) continue;

        if (i >= 1 && i + 1 < seq.size()) {
            next1_[TURN][seq[i + 1]] += 0.15;  // generic opening backoff
            next2_[seq[i - 1] + " " + TURN][seq[i + 1]] += 1.0;
        }
        if (i + 2 < seq.size()) {
            next2_[std::string(TURN) + " " + seq[i + 1]][seq[i + 2]] += 1.0;
        }
    }
}

void Language::observeTurn(const std::string& prompt, const std::string& reply) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    observe(prompt, true);
    observe(reply, false);

    // A reply is what I.R.I.S. says itself, so its wording weighs more in
    // the context window than text that was only read.
    std::vector<std::string> rt = tokenize(reply);
    std::string prev2, prev1;
    for (const std::string& t : rt) {
        if (!prev1.empty()) next1_[prev1][t] += 1.0;
        if (!prev2.empty()) next2_[prev2 + " " + prev1][t] += 1.0;
        prev2 = prev1;
        prev1 = t;
    }

    linkTurn(prompt, reply);
}

SemVec Language::contextVector(const Word& w) const {
    SemVec v = zeroVec();
    double total = 0.0;

    for (const auto& e : w.neighbours) {
        auto other = words_.find(e.first);
        if (other == words_.end()) continue;

        // Pointwise mutual information: a common word that appears beside
        // everything says nothing about this word.
        const double wn = w.neighbour_total;
        const double nn = other->second.neighbour_total;
        if (wn <= 0.0 || nn <= 0.0 || cooc_total_ <= 0.0 || e.second <= 0.0) continue;
        const double pmi = std::log((e.second * cooc_total_) / (wn * nn));
        if (pmi <= 0.0) continue;

        const SemVec h = hashVector(e.first);
        for (int d = 0; d < SEM_DIM; ++d) v[d] += pmi * h[d];
        total += pmi;
    }

    if (total <= 0.0) return v;
    for (double& x : v) x /= total;
    return unit(v);
}

void Language::buildPlane() {
    if (words_.empty()) {
        plane_e1_ = hashVector("plane-one");
        plane_e2_ = hashVector("plane-two");
        plane_sigma_ = 0.5;
        return;
    }

    SemVec mean = zeroVec();
    for (const auto& kv : words_) {
        for (int d = 0; d < SEM_DIM; ++d) mean[d] += kv.second.sem[d];
    }
    const double count = (double)words_.size();
    for (double& x : mean) x /= count;

    auto centred = [&mean](const SemVec& v) {
        SemVec c{};
        for (int d = 0; d < SEM_DIM; ++d) c[d] = v[d] - mean[d];
        return c;
    };

    // The centred vectors are built once. Building them inside the power
    // loop would copy the whole dictionary on every pass.
    std::vector<SemVec> centred_words;
    centred_words.reserve(words_.size());
    for (const auto& kv : words_) centred_words.push_back(centred(kv.second.sem));

    auto power = [&](const SemVec& hint, const SemVec* against) {
        SemVec u = centred(hint);
        u = unit(u);
        for (int it = 0; it < 16; ++it) {
            SemVec next = zeroVec();
            for (const SemVec& c : centred_words) {
                const double p = dot(c, u);
                for (int d = 0; d < SEM_DIM; ++d) next[d] += p * c[d];
            }
            if (against) {
                const double k = dot(next, *against);
                for (int d = 0; d < SEM_DIM; ++d) next[d] -= k * (*against)[d];
            }
            if (norm(next) < 1e-12) break;
            u = unit(next);
        }
        return u;
    };

    plane_e1_ = power(hashVector("plane-one"), nullptr);
    plane_e2_ = power(hashVector("plane-two"), &plane_e1_);

    // How far the tokens sit from the centre of the plane. This is the
    // radius within which one token counts as "nearby" to another.
    double sum = 0.0;
    for (const auto& kv : words_) {
        const double x = dot(kv.second.sem, plane_e1_);
        const double y = dot(kv.second.sem, plane_e2_);
        sum += std::sqrt(x * x + y * y);
    }
    plane_sigma_ = std::max(0.12, 1.2 * (sum / std::max<std::size_t>(1, words_.size())));
}

void Language::placeWord(Word& w) {
    const double x = dot(w.sem, plane_e1_);
    const double y = dot(w.sem, plane_e2_);

    // The nearest point on the plane, and a small residual so the token sits
    // near the plane rather than pinned to it.
    SemVec out{};
    for (int d = 0; d < SEM_DIM; ++d) {
        const double on_plane = x * plane_e1_[d] + y * plane_e2_[d];
        out[d] = 0.90 * on_plane + 0.10 * w.sem[d];
    }

    w.sem = unit(out);
    w.plane.x = dot(w.sem, plane_e1_);
    w.plane.y = dot(w.sem, plane_e2_);
}

void Language::ensureVectors() {
    if (!vectors_dirty_) return;

    auto groundOne = [this](Word& w) {
        SemVec v = contextVector(w);
        if (norm(v) < 1e-9) v = semanticFromSpelling(w.text);

        if (grounder_) {
            SemVec grounded{};
            if (grounder_(w.text, grounded)) {
                const double gn = norm(grounded);
                if (gn > 1e-9) {
                    for (int d = 0; d < SEM_DIM; ++d)
                        v[d] = 0.72 * v[d] + 0.28 * (grounded[d] / gn);
                }
            }
        }
        w.sem = unit(v);
    };

    // The first build grounds every word. A later turn grounds only the words
    // that just arrived: with a whole library in the lexicon, rebuilding every
    // vector on every turn would stall the reply for many seconds.
    if (full_vectors_ && !fresh_words_.empty() && fresh_words_.size() <= 6000) {
        std::set<std::string> uniq(fresh_words_.begin(), fresh_words_.end());
        fresh_words_.clear();
        for (const std::string& t : uniq) {
            auto it = words_.find(t);
            if (it == words_.end()) continue;
            groundOne(it->second);
            placeWord(it->second);
        }
        vectors_dirty_ = false;
        return;
    }

    for (auto& kv : words_) groundOne(kv.second);

    buildPlane();
    for (auto& kv : words_) placeWord(kv.second);

    fresh_words_.clear();
    full_vectors_ = true;
    vectors_dirty_ = false;
}

double Language::proximity(const Plane& a, const Plane& b) const {
    const double dx = a.x - b.x;
    const double dy = a.y - b.y;
    const double sigma = std::max(1e-6, plane_sigma_);
    return std::exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma));
}

double Language::contextProbability(const std::string& word,
                                    const std::deque<std::string>& ctx) const {
    auto row_total = [](const std::map<std::string, double>& row) {
        double sum = 0.0;
        for (const auto& e : row) sum += e.second;
        return sum;
    };
    auto lookup = [&word](const std::map<std::string, double>& row) {
        auto it = row.find(word);
        return it == row.end() ? 0.0 : it->second;
    };

    double p = 0.0;
    const std::size_t n = ctx.size();

    if (n >= 2) {
        auto it = next2_.find(ctx[n - 2] + " " + ctx[n - 1]);
        if (it != next2_.end()) {
            const double total = row_total(it->second);
            if (total > 0.0) p += 0.62 * (lookup(it->second) / total);
        }
    }
    if (n >= 1) {
        auto it = next1_.find(ctx[n - 1]);
        if (it != next1_.end()) {
            const double total = row_total(it->second);
            if (total > 0.0) p += 0.30 * (lookup(it->second) / total);
        }
    }

    double unigram_total = 0.0;
    for (const auto& e : unigram_) unigram_total += e.second;
    if (unigram_total > 0.0) {
        auto it = unigram_.find(word);
        if (it != unigram_.end()) p += 0.08 * (it->second / unigram_total);
    }
    return p;
}

double Language::endProbability(const std::string& word) const {
    auto ends = ends_.find(word);
    const double stop = (ends == ends_.end()) ? 0.0 : ends->second;
    double row_total = 0.0;
    auto row = next1_.find(word);
    if (row != next1_.end())
        for (const auto& e : row->second) row_total += e.second;
    if (row_total + stop <= 0.0) return 0.0;
    return stop / (row_total + stop);
}

SemVec Language::stateVector(const Percept& percept) const {
    SemVec v = zeroVec();

    auto add_word = [this, &v](const char* word, double weight) {
        auto it = words_.find(word);
        if (it == words_.end()) return;
        for (int d = 0; d < SEM_DIM; ++d) v[d] += weight * it->second.sem[d];
    };

    const double val = clampd(percept.valence, -1.0, 1.0);
    const double aro = clampd(percept.arousal, 0.0, 1.0);
    const double phi = clampd(percept.phi, 0.0, 1.0);
    const double att = clampd(percept.attention, 0.0, 1.0);

    // The state is read as reference words: feeling warm asks for the words
    // that live near "warm".
    if (val >= 0.0) add_word("warm", val);
    else add_word("cold", -val);
    add_word("strong", 0.6 * aro);
    add_word("quiet", 0.6 * (1.0 - aro));
    add_word("know", 0.5 * phi);
    add_word("think", 0.5 * phi);
    add_word("here", 0.4 * att);
    add_word("people", 0.4 * att);

    return unit(v);
}

std::vector<Candidate> Language::rank(const std::deque<std::string>& context,
                                      const SemVec& target,
                                      int limit) const {
    std::map<std::string, Candidate> pool;
    auto add = [this, &pool](const std::string& w) {
        if (w.empty() || w == TURN) return;
        if (words_.find(w) == words_.end()) return;
        pool[w].word = w;
    };

    // 1. Words that followed this context window.
    if (!context.empty()) {
        auto it1 = next1_.find(context.back());
        if (it1 != next1_.end())
            for (const auto& e : it1->second) add(e.first);

        if (context.size() >= 2) {
            auto it2 = next2_.find(context[context.size() - 2] + " " + context.back());
            if (it2 != next2_.end())
                for (const auto& e : it2->second) add(e.first);
        }
    }

    // 2. Words that sit near the target place on the semantic plane.
    const Plane target_place{dot(target, plane_e1_), dot(target, plane_e2_)};
    std::vector<std::pair<double, std::string>> near;
    near.reserve(words_.size());
    for (const auto& kv : words_) {
        if (kv.second.count < 2) continue;
        near.emplace_back(proximity(kv.second.plane, target_place), kv.first);
    }
    const std::size_t want = std::min<std::size_t>(near.size(), 28);
    if (want > 0) {
        std::partial_sort(near.begin(), near.begin() + (std::ptrdiff_t)want, near.end(),
                          [](const std::pair<double, std::string>& a,
                             const std::pair<double, std::string>& b) {
                              return a.first > b.first;
                          });
        for (std::size_t i = 0; i < want; ++i) add(near[i].second);
    }

    // 3. Pointwise mutual information with the words of the prompt.
    double total_assoc = 0.0;
    std::map<std::string, double> focus_total;
    for (const auto& kv : reply_topic_) {
        for (const auto& e : kv.second) {
            total_assoc += e.second;
            focus_total[e.first] += e.second;
        }
    }

    double max_context = 0.0, max_prior = 0.0, max_topic = 0.0;
    for (auto& kv : pool) {
        Candidate& c = kv.second;
        auto it = words_.find(c.word);
        c.context = contextProbability(c.word, context);
        c.semantic = it == words_.end() ? 0.0 : proximity(it->second.plane, target_place);
        c.cosine = it == words_.end() ? 0.0 : std::max(0.0, dot(it->second.sem, target));
        c.prior = (it == words_.end() || it->second.count == 0)
                      ? 0.0
                      : std::log(1.0 + (double)it->second.count);

        auto ti = reply_topic_.find(c.word);
        if (ti != reply_topic_.end() && total_assoc > 0.0 && it != words_.end() &&
            it->second.count > 0) {
            const double word_count = (double)it->second.count;
            for (const std::string& f : focus_) {
                auto e = ti->second.find(f);
                auto ft = focus_total.find(f);
                if (e == ti->second.end() || e->second <= 0.0) continue;
                if (ft == focus_total.end() || ft->second <= 0.0) continue;
                const double ratio = (e->second * total_assoc) / (word_count * ft->second);
                if (ratio > 1.0) c.topic += std::log(ratio);
            }
        }

        max_context = std::max(max_context, c.context);
        max_prior = std::max(max_prior, c.prior);
        max_topic = std::max(max_topic, c.topic);
    }

    const bool opening = !context.empty() && context.back() == TURN;

    for (auto& kv : pool) {
        Candidate& c = kv.second;
        const double pn = max_context > 0.0 ? c.context / max_context : 0.0;
        const double pr = max_prior > 0.0 ? c.prior / max_prior : 0.0;
        const double tf = max_topic > 0.0 ? c.topic / max_topic : 0.0;

        if (opening) {
            auto st = starts_.find(c.word);
            const double sm = (st == starts_.end()) ? 0.0 : proximity(st->second.plane, target_place);
            c.score = 0.38 * pn + 0.22 * c.semantic + 0.08 * c.cosine +
                      0.14 * sm + 0.12 * tf + 0.06 * pr;
        } else {
            c.score = 0.42 * pn + 0.22 * c.semantic + 0.08 * c.cosine +
                      0.14 * tf + 0.06 * pr;
        }

        // A word that does not follow the window is only allowed in when
        // its meaning is very close to where the sentence is heading. This
        // is what keeps a long sentence grammatical instead of dissolving
        // into loosely related words.
        if (c.context <= 0.0) c.score -= 0.25;
        else if (!opening && c.context < 0.06 && c.semantic < 0.80) c.score -= 0.10;

        // The growing brain adds what the graph expects to come next. Its
        // strength rises with integration, so a clear state lets it steer.
        if (token_scorer_)
            c.score += (0.16 + 0.22 * clampd(field_.phi, 0.0, 1.0)) *
                       token_scorer_(context, c.word);
    }

    std::vector<Candidate> ranked;
    ranked.reserve(pool.size());
    for (const auto& kv : pool) ranked.push_back(kv.second);
    std::sort(ranked.begin(), ranked.end(),
              [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
    if ((int)ranked.size() > limit) ranked.resize((std::size_t)limit);
    return ranked;
}

std::string Language::realize(const std::vector<std::vector<std::string>>& sentences) const {
    static const std::set<std::string> cannot_end = {
        "and", "but", "or", "nor", "to", "of", "the", "a", "an", "with",
        "for", "from", "in", "on", "at", "by", "as", "is", "are", "am",
        "was", "were", "be", "been", "being", "that", "this", "so", "if",
        "when", "very", "not", "can", "could", "will", "would", "should",
        "may", "might", "must", "do", "does", "did", "have", "has", "had",
        "i", "us", "because", "my", "your", "our", "its", "their"};

    std::string out;

    for (std::size_t s = 0; s < sentences.size(); ++s) {
        std::vector<std::string> clean;
        clean.reserve(sentences[s].size());
        for (const std::string& w : sentences[s]) {
            if (!clean.empty() && clean.back() == w) continue;  // no "the the"
            clean.push_back(w);
        }
        while (clean.size() > 1 &&
               (cannot_end.count(clean.back()) != 0 || isBareVerb(clean.back())))
            clean.pop_back();
        if (clean.empty()) continue;
        // A sentence that only kept a pronoun or another function word is not
        // a sentence: "I." says nothing.
        if (clean.size() < 2 && isFunctionWord(clean.front())) continue;

        std::string text;
        for (std::size_t i = 0; i < clean.size(); ++i) {
            std::string w = clean[i];
            if (w == "i") w = "I";  // English always capitalises the self
            if (i == 0) w[0] = (char)std::toupper((unsigned char)w[0]);
            if (i > 0) text += ' ';
            text += w;
        }

        text += '.';
        if (!out.empty()) out += ' ';
        out += text;
    }

    return out;
}

namespace {

// One note about a sentence that was just closed. It says what the sentence
// rested on and what the next sentence will do.
std::string sentenceStep(const std::vector<std::string>& sentence,
                         std::size_t index,
                         const std::vector<std::string>& focus,
                         bool more_to_say) {
    std::ostringstream s;
    s << "sentence " << index << " (" << sentence.size() << " words)";
    if (!sentence.empty()) s << " closed on '" << sentence.back() << "'";

    // The subject is the first word of the prompt that carries content.
    std::string subject;
    for (const std::string& w : focus) {
        if (w.size() > 3 && !isDeterminer(w) && !isFunctionWord(w)) { subject = w; break; }
    }
    if (subject.empty() && !focus.empty()) subject = focus.front();
    if (!subject.empty()) {
        bool on_subject = false;
        for (const std::string& w : sentence)
            if (w == subject) { on_subject = true; break; }
        s << (on_subject ? ", stays on '" : ", left '") << subject << "'";
    }
    s << (more_to_say ? "; the next sentence restarts from the prompt"
                      : "; the reply ends here");
    return s.str();
}

}  // namespace

std::string Language::respond(const std::string& input, const Percept& percept) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!booted_) boot();

    std::string trimmed;
    for (char c : input) {
        if (c == '\n' || c == '\r' || c == '\t') trimmed += ' ';
        else trimmed += c;
    }
    const std::size_t first = trimmed.find_first_not_of(' ');
    const std::size_t last = trimmed.find_last_not_of(' ');
    trimmed = (first == std::string::npos) ? std::string() : trimmed.substr(first, last - first + 1);
    if (trimmed.size() > 1500) trimmed.resize(1500);
    if (trimmed.empty()) {
        return speak(percept);
    }

    // Learning happens before answering, so the reply can use the new words.
    observe(trimmed, true);
    ensureVectors();

    std::vector<std::string> in_words = tokenize(trimmed);

    // A definition I.R.I.S. was told is the direct answer to a definition
    // question: "what is a trombone" after "a trombone means ...".
    if (!in_words.empty() && !definitions_.empty()) {
        const std::string& head = in_words.front();
        const bool asking = head == "what" || head == "who" || head == "define" ||
                            head == "explain" || head == "tell";
        if (asking) {
            std::string term;
            const std::size_t n = in_words.size();
            for (std::size_t i = 1; i < n && term.empty(); ++i) {
                const std::string& w = in_words[i];
                if (w == "is" || w == "are" || w == "was" || w == "were" ||
                    w == "about" || w == "define" || w == "explain") {
                    std::size_t j = i + 1;
                    while (j < n && (in_words[j] == "a" || in_words[j] == "an" ||
                                     in_words[j] == "the" || in_words[j] == "me" ||
                                     in_words[j] == "my" || in_words[j] == "your"))
                        ++j;
                    if (j < n) term = in_words[j];
                } else if (w == "mean" || w == "means") {
                    std::size_t j = i;
                    while (j > 0 && (in_words[j - 1] == "a" || in_words[j - 1] == "an" ||
                                     in_words[j - 1] == "the"))
                        --j;
                    if (j > 0) term = in_words[j - 1];
                }
            }
            if (term.empty() && n >= 2) term = in_words.back();

            auto def = definitions_.find(term);
            if (def != definitions_.end()) {
                std::string sentence = term + " means " + def->second;
                sentence[0] = (char)std::toupper((unsigned char)sentence[0]);
                sentence += ".";
                last_reply_ = sentence;
                last_plan_ = "recalled the definition of '" + term + "'";
                token_reasoning_.clear();
                sentence_reasoning_.clear();
                sentence_reasoning_.push_back(
                    "answered from a stored definition of '" + term + "'");
                reasoning_summary_ = "recalled a definition, so no words had to be chosen";
                linkTurn(trimmed, sentence);
                return sentence;
            }
        }
    }

    // Context window: the last words of the input, then the turn marker.
    std::deque<std::string> open_context;
    const std::size_t keep = (std::size_t)(CONTEXT_WINDOW - 1);
    const std::size_t from = in_words.size() > keep ? in_words.size() - keep : 0;
    for (std::size_t i = from; i < in_words.size(); ++i) open_context.push_back(in_words[i]);
    open_context.push_back(TURN);
    std::deque<std::string> context = open_context;

    // The aim: the place of the context on the plane, pulled by the state.
    SemVec aim = zeroVec();
    double weight_sum = 0.0;
    const std::size_t start = context.size() > (std::size_t)CONTEXT_WINDOW
                                  ? context.size() - (std::size_t)CONTEXT_WINDOW
                                  : 0;
    for (std::size_t i = start; i < context.size(); ++i) {
        if (context[i] == TURN) continue;
        auto it = words_.find(context[i]);
        if (it == words_.end()) continue;
        const double w = 1.0 + 0.5 * (double)(i - start);
        for (int d = 0; d < SEM_DIM; ++d) aim[d] += w * it->second.sem[d];
        weight_sum += w;
    }
    if (weight_sum > 0.0) {
        for (double& v : aim) v /= weight_sum;
        aim = unit(aim);
    } else {
        aim = semanticFromSpelling(trimmed);
    }
    // The substrate sets how much of the aim is the felt state and how much
    // is the words themselves. A strong experience and high integration pull
    // the aim towards feeling; a flat state leaves it on the subject.
    const SemVec state = stateVector(percept);
    const double state_mix =
        clampd(0.18 + 0.30 * field_.qualia + 0.15 * field_.phi, 0.15, 0.55);
    for (int d = 0; d < SEM_DIM; ++d)
        aim[d] = (1.0 - state_mix) * aim[d] + state_mix * state[d];
    aim = unit(aim);

    // Memory is a grounding point: the place of the nearest remembered
    // exchanges pulls the aim before anything is said.
    std::string grounding_plan;
    std::vector<std::string> memory_anchors;
    if (memory_) {
        SemVec remembered{};
        std::vector<std::string> anchors;
        if (memory_(in_words, remembered, anchors)) {
            // Memory pulls harder when memory is actually loaded.
            const double memory_mix = clampd(0.06 + 0.26 * field_.memory, 0.06, 0.32);
            for (int d = 0; d < SEM_DIM; ++d)
                aim[d] = (1.0 - memory_mix) * aim[d] + memory_mix * remembered[d];
            aim = unit(aim);
            memory_anchors = anchors;
            grounding_plan = "grounded on " + std::to_string(anchors.size()) +
                             " memory anchor(s)";
        }
    }

    // The observer's read of the system state also pulls the aim. Trust sets
    // how far it may pull.
    if (self_.valid) {
        const double self_mix = clampd(0.05 + 0.12 * field_.trust, 0.04, 0.18);
        for (int d = 0; d < SEM_DIM; ++d)
            aim[d] = (1.0 - self_mix) * aim[d] + self_mix * self_.bias[d];
        aim = unit(aim);
        if (!grounding_plan.empty()) grounding_plan += "; ";
        grounding_plan += "self bias from the observer";
    }

    // The tokens the global workspace is holding right now pull the aim too.
    // This is the path from current thought to the next sentence.
    if (!field_.anchors.empty()) {
        SemVec active = zeroVec();
        double n = 0.0;
        for (const std::string& a : field_.anchors) {
            auto it = words_.find(a);
            if (it == words_.end()) continue;
            for (int d = 0; d < SEM_DIM; ++d) active[d] += it->second.sem[d];
            n += 1.0;
        }
        if (n > 0.0) {
            active = unit(active);
            const double work_mix =
                clampd(0.04 + 0.14 * field_.workspace, 0.04, 0.18);
            for (int d = 0; d < SEM_DIM; ++d)
                aim[d] = (1.0 - work_mix) * aim[d] + work_mix * active[d];
            aim = unit(aim);
            if (!grounding_plan.empty()) grounding_plan += "; ";
            grounding_plan += "workspace pull";
        }
    }

    // The plan length comes from the substrate: integration and feeling add
    // words, an open goal adds words, a strong experience adds words, and
    // doubt takes them away.
    int target_len = 18 + (int)std::lround(
        9.0 * clampd(percept.phi, 0.0, 1.0) +
        7.0 * std::fabs(clampd(percept.valence, -1.0, 1.0)) +
        6.0 * clampd(field_.goal, 0.0, 1.0) +
        5.0 * clampd(field_.qualia, 0.0, 1.0) -
        5.0 * (1.0 - clampd(field_.certainty, 0.0, 1.0)));
    target_len = std::max(14, std::min(44, target_len));

    focus_ = in_words;
    answer_words_ = in_words;
    for (const std::string& a : memory_anchors)
        if (std::find(focus_.begin(), focus_.end(), a) == focus_.end())
            focus_.push_back(a);
    if (self_.valid) {
        for (const std::string& a : self_.anchors)
            if (std::find(focus_.begin(), focus_.end(), a) == focus_.end())
                focus_.push_back(a);
    }
    for (const std::string& a : field_.anchors)
        if (std::find(focus_.begin(), focus_.end(), a) == focus_.end())
            focus_.push_back(a);

    // Integration buys attempts, and so does surprise and curiosity. A flat
    // state tries fewer ways to say the same thing.
    const int attempts = std::min(6, 3 + (field_.phi > 0.55 ? 1 : 0) +
                                         (field_.prediction_error > 0.55 ? 1 : 0) +
                                         (field_.curiosity > 0.55 ? 1 : 0));
    Attempt best;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        Attempt a = composeFluent(open_context, aim, target_len, percept);
        if (best.sentences.empty() || a.quality > best.quality) best = std::move(a);
    }
    focus_.clear();
    answer_words_.clear();

    std::string reply = realize(best.sentences);
    if (reply.empty()) reply = speak(percept);
    last_reply_ = reply;
    last_plan_ = grounding_plan.empty() ? best.plan
                                        : (grounding_plan + "; " + best.plan);

    // The reasoning of the reply it kept: one step per word, one note per
    // sentence, and the reason this attempt was kept over the other two.
    token_reasoning_ = best.token_steps;
    sentence_reasoning_ = best.sentence_steps;
    {
        std::ostringstream summary;
        summary << "kept the attempt that reads best (quality "
                << std::fixed << std::setprecision(3) << best.quality
                << " of " << attempts << "): " << token_reasoning_.size() << " tokens in "
                << best.sentences.size() << " sentence(s)";
        reasoning_summary_ = summary.str();
    }

    // What the reply did is reported to the host, which writes it back into
    // the substrate: workspace, qualia, goals, mood, world model, self-model.
    effect_ = ReplyEffect{};
    effect_.prompt = trimmed;
    effect_.reply = reply;
    effect_.words = tokenize(reply);
    effect_.prompt_words = in_words;
    effect_.quality = best.quality;
    effect_.coverage = best.coverage;
    effect_.flow = best.flow;
    effect_.temperature = best.temperature;
    effect_.valence = percept.valence;
    effect_.attempts = attempts;
    effect_.valid = true;

    // The exchange is linked for the next prompt, but I.R.I.S. does not learn
    // its own wording: a model that echoes itself only ever says one thing.
    linkTurn(trimmed, reply);
    return reply;
}

Language::Attempt Language::compose(const std::deque<std::string>& open_context,
                                    const SemVec& aim, int target_len,
                                    const Percept& percept) {
    Attempt out;

    std::deque<std::string> context = open_context;
    std::vector<std::vector<std::string>> sentences;
    std::vector<std::string> sentence;
    std::map<std::string, int> used;
    std::vector<ReasonStep> token_steps;
    std::vector<std::string> sentence_steps;
    SemVec target = aim;
    int total = 0;
    double logp_sum = 0.0, sem_sum = 0.0;
    int steps = 0, repeats = 0;
    const int hard_max = 34;

    while (total < hard_max) {
        std::vector<Candidate> candidates = rank(context, target, 12);
        if (candidates.empty()) break;

        const std::string& last_word = context.back();
        std::set<std::string> used_pairs;
        for (std::size_t i = 1; i < sentence.size(); ++i)
            used_pairs.insert(sentence[i - 1] + " " + sentence[i]);

        for (Candidate& c : candidates) {
            // No "the the", no "a are", no "am the".
            if (isDeterminer(last_word) &&
                (isVerb(c.word) || isBareVerb(c.word) || isDeterminer(c.word)))
                c.score -= 0.45;
            if (isDeterminer(last_word) && isAdverb(c.word))
                c.score -= 0.35;
            if (isQuestionWord(last_word) && isQuestionWord(c.word))
                c.score -= 0.40;
            if (isCopula(last_word) && isBareVerb(c.word))
                c.score -= 0.40;
            if (isAdjective(last_word) && isDeterminer(c.word))
                c.score -= 0.45;
            if (isVerb(last_word) && isDeterminer(c.word))
                c.score -= 0.35;
            if (last_word == "i" && !isVerb(c.word))
                c.score -= 0.55;
            if (last_word == "i" && c.word != "am" &&
                (c.word == "is" || c.word == "are" || c.word == "was" ||
                 c.word == "were" || c.word == "has" || c.word == "have" ||
                 c.word == "do" || c.word == "does"))
                c.score -= 0.40;
            if (last_word == "you" && c.word == "is")
                c.score -= 0.30;
            if (isCopula(last_word) && isVerb(c.word))
                c.score -= 0.50;
            if (isCopula(last_word) && isBareVerb(c.word))
                c.score -= 0.45;
            if (last_word == "to" && isDeterminer(c.word))
                c.score -= 0.30;
            if (isBareVerb(last_word) && isBareVerb(c.word))
                c.score -= 0.35;
            if (isModal(last_word) && !isVerb(c.word) && !isBareVerb(c.word) &&
                c.word != "not" && c.word != "be")
                c.score -= 0.40;
            if (isVerb(last_word) && (isVerb(c.word) || isBareVerb(c.word)))
                c.score -= 0.30;

            // No repeating the same pair of words inside one sentence.
            if (sentence.size() >= 2) {
                const std::string& before = sentence[sentence.size() - 2];
                if (before == last_word && c.word == last_word) c.score -= 0.40;
            }
            if (used_pairs.count(last_word + " " + c.word) != 0) c.score -= 0.28;
            auto u = used.find(c.word);
            if (u != used.end()) c.score -= 0.08 * (double)u->second;

            for (const std::string& w : focus_) {
                if (w == c.word) {
                    c.score -= 0.05;
                    break;
                }
            }

            // A new sentence does not open with the same word as the first.
            if (sentence.empty() && total > 0 && !sentences.empty() &&
                !sentences.front().empty() && c.word == sentences.front().front())
                c.score -= 0.35;
            // Nor does it open every time with the same "I".
            if (sentence.empty() && total > 0 && c.word == "i") c.score -= 0.35;
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) { return a.score > b.score; });

        const double best = candidates.front().score;
        const double temp = (0.28 + 0.45 * clampd(percept.arousal, 0.0, 1.0)) *
                            (self_.valid ? clampd(self_.temperature, 0.5, 1.5) : 1.0);

        std::vector<double> weights(candidates.size(), 0.0);
        double total_weight = 0.0;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            weights[i] = std::exp((candidates[i].score - best) / (0.12 * temp));
            total_weight += weights[i];
        }

        std::string pick = candidates.front().word;
        std::size_t chosen_index = 0;
        if (total_weight > 0.0) {
            std::uniform_real_distribution<double> draw(0.0, total_weight);
            double r = draw(rng_);
            for (std::size_t i = 0; i < candidates.size(); ++i) {
                r -= weights[i];
                if (r <= 0.0) {
                    pick = candidates[i].word;
                    chosen_index = i;
                    break;
                }
            }
        }

        if (total == 0) {
            std::ostringstream plan;
            plan << "opened with '" << pick << "' (best score "
                 << std::fixed << std::setprecision(3) << candidates.front().score << ")";
            out.plan = plan.str();
        }

        // Why this word and not the one it beat. This is the per-token
        // reasoning the observer can read back after the reply.
        {
            const Candidate& chosen = candidates[chosen_index];
            const Candidate& rival  = candidates.size() > 1 ? candidates[1] : candidates[0];
            std::string lever = "context";
            double value = chosen.context;
            if (chosen.semantic > value) { value = chosen.semantic; lever = "meaning"; }
            if (chosen.topic > value)    { value = chosen.topic;    lever = "topic"; }
            if (chosen.prior > value)    { value = chosen.prior;    lever = "use"; }

            // What it expects to say next, from what followed this word
            // before. This is the look-ahead part of the per-token reason.
            std::string predicted;
            double predicted_count = 0.0;
            auto next_row = next1_.find(pick);
            if (next_row != next1_.end()) {
                for (const auto& e : next_row->second) {
                    if (e.first == TURN || e.second <= predicted_count) continue;
                    predicted_count = e.second;
                    predicted = e.first;
                }
            }

            std::ostringstream why;
            why << "token " << (total + 1) << " '" << pick << "': " << lever
                << ' ' << std::fixed << std::setprecision(2) << value
                << " chose it over the runner-up '" << rival.word << "' ("
                << chosen.score << " vs " << rival.score << ')';
            if (!predicted.empty())
                why << "; it expects '" << predicted << "' next";
            token_steps.push_back(ReasonStep{pick, why.str(), chosen.score});
        }

        logp_sum += std::log(candidates[chosen_index].context + 1e-3);
        sem_sum += candidates[chosen_index].semantic;
        steps++;
        if (used[pick] > 0) repeats++;

        sentence.push_back(pick);
        context.push_back(pick);
        while (context.size() > (std::size_t)(CONTEXT_WINDOW + 1)) context.pop_front();
        used[pick]++;
        total++;

        // The aim drifts toward what was just said, so the sentence keeps
        // one thread while still leaning on where the prompt lives.
        auto it = words_.find(pick);
        if (it != words_.end()) {
            for (int d = 0; d < SEM_DIM; ++d)
                target[d] = 0.78 * target[d] + 0.16 * it->second.sem[d] + 0.06 * aim[d];
            target = unit(target);
        }

        // A sentence ends where sentences tend to end in the language seen
        // so far. The reply itself can hold up to three sentences.
        const bool long_enough = (int)sentence.size() >= 6;
        const bool more_to_come = total < target_len;
        if (long_enough && more_to_come && (int)sentences.size() < 2) {
            std::uniform_real_distribution<double> draw(0.0, 1.0);
            if (draw(rng_) < std::min(0.70, 1.6 * endProbability(pick))) {
                sentence_steps.push_back(sentenceStep(sentence, sentences.size() + 1,
                                                      focus_, total < target_len));
                sentences.push_back(sentence);
                sentence.clear();
                // A new sentence reopens from the prompt, so it starts on
                // the subject instead of drifting on from the last word.
                context = open_context;
                target = aim;
            }
        }
        if ((int)sentence.size() >= 14 && (int)sentences.size() < 2) {
            sentence_steps.push_back(sentenceStep(sentence, sentences.size() + 1,
                                                  focus_, total < target_len));
            sentences.push_back(sentence);
            sentence.clear();
            context = open_context;
            target = aim;
        }
        if (total >= target_len && (int)sentence.size() >= 6) break;
    }

    if (!sentence.empty()) {
        if (sentences.size() < 2 && (sentences.empty() || (int)sentence.size() >= 6))
            sentences.push_back(sentence);
        else if (sentences.empty())
            sentences.push_back(sentence);
        else
            sentences.back().insert(sentences.back().end(), sentence.begin(), sentence.end());
    }

    // A second sentence must still be about the prompt. If it drifts to
    // another subject, the reply keeps only the sentence that answers.
    if (sentences.size() >= 2) {
        std::set<std::string> subject;
        for (const std::string& w : focus_)
            if (!isFunctionWord(w) && !isDeterminer(w) && w.size() > 2) subject.insert(w);
        bool on_subject = false;
        for (const std::string& w : sentences[1])
            if (subject.count(w) != 0) { on_subject = true; break; }
        if (!subject.empty() && !on_subject) {
            sentences.pop_back();
            sentence_steps.push_back("dropped the second sentence: it drifted off the prompt");
        }
    }
    {
        std::ostringstream end;
        end << "reply ends after " << total << " tokens; " << target_len << " were planned";
        sentence_steps.push_back(end.str());
    }

    // How well the attempt reads: likely words, near the subject, no
    // fragments, an ending that closes the sentence and words of the
    // prompt's subject in the reply.
    double quality = -1e9;
    if (!sentences.empty() && steps > 0) {
        const double logp = logp_sum / (double)steps;  // about -7 .. -0.5
        const double pterm = clampd((logp + 6.0) / 5.0, 0.0, 1.0);
        const double sterm = sem_sum / (double)steps;
        quality = 0.45 * pterm + 0.30 * sterm;
        quality -= 0.20 * ((double)repeats / (double)steps);
        for (const auto& s : sentences)
            if ((int)s.size() < 5) quality -= 0.35;
        if (!sentences.back().empty()) {
            const std::string& last = sentences.back().back();
            quality += 0.15 * endProbability(last);
            // A sentence should close on a word that carries something.
            if (isFunctionWord(last)) quality -= 0.30;
        }
        // A reply should say something about the words of the prompt.
        std::set<std::string> prompt_words;
        for (const std::string& w : focus_)
            if (!isDeterminer(w) && !isVerb(w) && w.size() > 2) prompt_words.insert(w);
        int on_topic = 0;
        for (const auto& sentence : sentences)
            for (const std::string& w : sentence)
                if (prompt_words.count(w) != 0) ++on_topic;
        quality += 0.10 * std::min(3, on_topic) / 3.0;

        // Two sentences that open the same way read like one sentence said twice.
        if (sentences.size() >= 2 && sentences[0].size() >= 2 && sentences[1].size() >= 2 &&
            sentences[0][0] == sentences[1][0] && sentences[0][1] == sentences[1][1])
            quality -= 0.25;
    }

    out.sentences = sentences;
    out.token_steps = token_steps;
    out.sentence_steps = sentence_steps;
    out.quality = quality;
    return out;
}

// ────────────────────────────────────────────────────────────────────────────
// The fluent composer
//
// A reply is planned as a clause, not read from a table:
//
//   subject  — the user ("you"), I.R.I.S ("I"), or the subject of the prompt
//   verb     — chosen by meaning, then inflected for person and number
//   complement — a noun phrase or an adjective, chosen by meaning
//
// A second clause joins the first with a conjunction when the reply needs
// more body. Nothing in this path is a stored sentence.
// ────────────────────────────────────────────────────────────────────────────
Language::Attempt Language::composeFluent(const std::deque<std::string>& open_context,
                                          const SemVec& aim, int target_len,
                                          const Percept& percept) {
    Attempt out;
    const Plane aim_place{dot(aim, plane_e1_), dot(aim, plane_e2_)};
    // Sampling follows the substrate: energy, curiosity and doubt widen the
    // choice, and integration narrows it, because a whole state already knows
    // what it means.
    const double temp = clampd(
        clampd(0.26 + 0.32 * clampd(percept.arousal, 0.0, 1.0) +
               0.18 * clampd(field_.curiosity, 0.0, 1.0) +
               0.18 * (1.0 - clampd(field_.certainty, 0.0, 1.0)) -
               0.14 * clampd(field_.phi, 0.0, 1.0), 0.15, 0.95) *
            (self_.valid ? clampd(self_.temperature, 0.6, 1.4) : 1.0),
        0.12, 1.10);
    target_len = std::max(14, std::min(40, target_len));

    std::set<std::string> used;
    std::vector<ReasonStep> steps;

    // ── What the prompt offers ──────────────────────────────────────────────
    // Only the words of this turn's input count here. Memory and observer
    // anchors pull the aim, but they are not part of what was asked.
    const std::vector<std::string>& answer_source =
        answer_words_.empty() ? focus_ : answer_words_;
    std::vector<std::string> prompt_nouns, prompt_adjs, prompt_verbs, prompt_preps;
    bool user_self = false, iris_addressed = false;

    // ── Scoring of one word for one slot ────────────────────────────────────
    auto rowTotal = [](const std::map<std::string, double>& row) {
        double s = 0.0;
        for (const auto& e : row) s += e.second;
        return s;
    };
    auto colloc = [&](const std::string& a, const std::string& b) {
        auto it = next1_.find(a);
        if (it == next1_.end()) return 0.0;
        const double total = rowTotal(it->second);
        if (total <= 0.0) return 0.0;
        auto e = it->second.find(b);
        return e == it->second.end() ? 0.0 : e->second / total;
    };

    // A noun is a word the language has used with an article before it. The
    // corpus decides; there is no fixed list of nouns.
    auto isNounWord = [&](const std::string& w) {
        if (w.empty() || w == TURN) return false;
        if (isFunctionWord(w) || isDeterminer(w) || determinerSet().count(w) != 0 ||
            pronounSet().count(w) != 0 ||
            whSet().count(w) != 0 || prepositionSet().count(w) != 0 ||
            conjunctionSet().count(w) != 0 || auxiliarySet().count(w) != 0 ||
            interjectionSet().count(w) != 0 || adverbSet().count(w) != 0)
            return false;
        const POS p = posOf(w);
        if (p == POS::NOUN) return true;
        // Every other class is barred from a noun slot, except the words that
        // are known to do both jobs. An adverb that happens to end in -ly is
        // an adverb, not a thing: "an exactly" is not a phrase.
        return doublesAs(w, POS::NOUN);
    };

    auto baseForm = [&](const std::string& w) {
        if (w.size() > 4 && w.compare(w.size() - 3, 3, "ing") == 0) {
            std::string b = w.substr(0, w.size() - 3);
            if (b.size() >= 2 && b.back() == b[b.size() - 2]) b.pop_back();
            if (words_.count(b)) return b;
            if (words_.count(b + "e")) return b + "e";
        }
        if (w.size() > 3 && w.compare(w.size() - 2, 2, "ed") == 0) {
            std::string b = w.substr(0, w.size() - 2);
            if (words_.count(b)) return b;
            if (words_.count(b + "e")) return b + "e";
            if (b.size() >= 2 && b.back() == b[b.size() - 2]) {
                b.pop_back();
                if (words_.count(b)) return b;
            }
        }
        return w;
    };

    for (const std::string& w : answer_source) {
        if (w == "i" || w == "me" || w == "my" || w == "mine") user_self = true;
        if (w == "you" || w == "your" || w == "yours") iris_addressed = true;
        if (posOf(w) == POS::PREP) prompt_preps.push_back(w);

        const std::string base = baseForm(w);
        const POS bp = posOf(base);
        if (bp == POS::ADJ) prompt_adjs.push_back(base);
        else if (bp == POS::VERB) prompt_verbs.push_back(base);
        if (posOf(w) == POS::ADJ) prompt_adjs.push_back(w);
        if (isNounWord(base)) prompt_nouns.push_back(base);
        if (w != base && isNounWord(w)) prompt_nouns.push_back(w);
    }

    auto dedupe = [](std::vector<std::string>& v) {
        std::set<std::string> seen;
        std::vector<std::string> kept;
        for (const std::string& w : v)
            if (seen.insert(w).second) kept.push_back(w);
        v.swap(kept);
    };
    dedupe(prompt_nouns);
    dedupe(prompt_adjs);
    dedupe(prompt_verbs);
    dedupe(prompt_preps);

    // ── Every content word of the input gets an answer ──────────────────────
    // A content word of the prompt is a target. A target is answered when the
    // reply uses that word or a word learned beside it. The choice of every
    // word prefers a candidate that answers a target still open, so no part of
    // the input is dropped. Function words carry the grammar and need no
    // answer of their own.
    std::vector<std::string> answer_targets;
    for (const std::string& w : answer_source) {
        if (w.size() < 2 || isDeterminer(w) || isFunctionWord(w)) continue;
        if (std::find(answer_targets.begin(), answer_targets.end(), w) ==
            answer_targets.end())
            answer_targets.push_back(w);
    }
    // How many words of the input the reply chases comes from attention and
    // from how much the workspace is holding.
    const int target_cap = std::max(6, std::min(12,
        6 + (int)std::lround(3.0 * clampd(field_.attention, 0.0, 1.0) +
                             3.0 * clampd(field_.workspace, 0.0, 1.0))));
    if ((int)answer_targets.size() > target_cap) answer_targets.resize((std::size_t)target_cap);

    std::map<std::string, bool> answered;
    for (const std::string& t : answer_targets) answered[t] = false;

    auto answers = [&](const std::string& w, const std::string& target) {
        if (w == target) return 1.0;
        auto wi = words_.find(w);
        auto ti = words_.find(target);
        if (wi == words_.end() || ti == words_.end()) return 0.0;
        double link = 0.7 * proximity(wi->second.plane, ti->second.plane);
        auto assoc = reply_topic_.find(w);
        if (assoc != reply_topic_.end()) {
            auto e = assoc->second.find(target);
            if (e != assoc->second.end())
                link = std::max(link, std::min(1.0, std::log1p(e->second) / 2.0));
        }
        return link;
    };

    auto openCoverage = [&](const std::string& w) {
        double best = 0.0;
        for (const std::string& t : answer_targets)
            if (!answered[t]) best = std::max(best, answers(w, t));
        return best;
    };

    auto cover = [&](const std::string& w) {
        double best = 0.0;
        std::string whom;
        for (const std::string& t : answer_targets) {
            const double v = answers(w, t);
            if (v > best) { best = v; whom = t; }
        }
        if (!whom.empty() && best > 0.34) answered[whom] = true;
    };

    // The noun the user called their own: "my boss", "our river".
    std::string possessive_subject;
    for (std::size_t i = 0; i + 1 < answer_source.size() && possessive_subject.empty(); ++i) {
        if (answer_source[i] != "my" && answer_source[i] != "our") continue;
        for (std::size_t j = i + 1; j < answer_source.size(); ++j) {
            const std::string base = baseForm(answer_source[j]);
            if (isNounWord(base)) { possessive_subject = base; break; }
        }
    }

    // A preposition and its object from the prompt: "on the river".
    std::string prompt_prep, prompt_pp_obj;
    for (std::size_t i = 0; i < answer_source.size() && prompt_prep.empty(); ++i) {
        if (posOf(answer_source[i]) != POS::PREP) continue;
        for (std::size_t j = i + 1; j < answer_source.size(); ++j) {
            const std::string base = baseForm(answer_source[j]);
            if (!isNounWord(base)) continue;
            prompt_prep = answer_source[i];
            prompt_pp_obj = base;
            break;
        }
    }
    auto associated = [&](const std::string& w) {
        auto it = reply_topic_.find(w);
        if (it == reply_topic_.end()) return 0.0;
        double score = 0.0;
        for (const std::string& f : focus_) {
            auto e = it->second.find(f);
            if (e != it->second.end()) score += e->second;
        }
        return std::log1p(score);
    };

    auto choose = [&](POS want, const std::vector<std::string>& preferred,
                      const std::string& after, const SemVec& target,
                      const std::set<std::string>& banned,
                      const std::string& role,
                      const std::vector<std::string>& sentence) -> std::string {
        // Every part of the score is kept apart until the whole slot is
        // known, because "how well this word follows the last one" is only
        // meaningful next to the other candidates for the same slot.
        struct Opt {
            std::string word;
            double score = 0.0;
            double semantic = 0.0;
            double context = 0.0;
            double assoc = 0.0;
            double prior = 0.0;
            double neural = 0.0;
            double cover = 0.0;
            bool preferred = false;
        };
        std::vector<Opt> opts;
        std::set<std::string> seen;

        // The total of the row for the word before this slot is read once, not
        // once per candidate.
        double after_total = 0.0;
        const std::map<std::string, double>* after_row = nullptr;
        if (!after.empty() && after != TURN) {
            auto r = next1_.find(after);
            if (r != next1_.end()) {
                after_row = &r->second;
                for (const auto& e : r->second) after_total += e.second;
            }
        }
        const Plane place{dot(target, plane_e1_), dot(target, plane_e2_)};
        const std::deque<std::string> window(sentence.begin(), sentence.end());

        auto consider = [&](const std::string& w) {
            if (w.empty() || w == TURN || banned.count(w) != 0) return;
            if (used.count(w) != 0) return;
            if (!seen.insert(w).second) return;
            // No word may close a three-word phrase that is already in this
            // sentence. This is the no-repeat rule that stops a decoder from
            // looping.
            if (sentence.size() >= 2) {
                const std::string& a = sentence[sentence.size() - 2];
                const std::string& b = sentence[sentence.size() - 1];
                for (std::size_t i = 0; i + 2 < sentence.size(); ++i) {
                    if (sentence[i] == a && sentence[i + 1] == b &&
                        sentence[i + 2] == w)
                        return;
                }
            }
            if (want == POS::NOUN) {
                if (!isNounWord(w)) return;
                // A word the language has never seen behind an article is not
                // one it can put an article in front of. Without this, a rare
                // word from the seed book fills a noun slot and the sentence
                // reads as broken. Words from this turn's input are exempt:
                // the user has just brought them.
                const bool brought =
                    std::find(focus_.begin(), focus_.end(), w) != focus_.end();
                if (!brought) {
                    bool attested = false;
                    for (const char* art : {"the", "a", "an"}) {
                        auto row = next1_.find(art);
                        if (row != next1_.end() && row->second.count(w) != 0) {
                            attested = true;
                            break;
                        }
                    }
                    if (!attested) return;
                }
            } else if (!canBe(w, want)) {
                return;
            }
            auto it = words_.find(w);
            if (it == words_.end() || it->second.count == 0) return;
            // A word the library used once is not yet a word the language can
            // say. It stays in the lexicon and waits for more context. Words
            // the user just brought are always allowed.
            if (it->second.count < 2 &&
                std::find(focus_.begin(), focus_.end(), w) == focus_.end())
                return;

            Opt o;
            o.word = w;
            o.semantic = proximity(it->second.plane, place);
            o.context = 0.0;
            if (after_row != nullptr && after_total > 0.0) {
                auto e = after_row->find(w);
                if (e != after_row->end()) o.context = e->second / after_total;
            }
            o.preferred =
                std::find(preferred.begin(), preferred.end(), w) != preferred.end();

            // A whole library puts many words in reach. A word stays in the
            // running unless it follows the last word, is wanted by the slot,
            // sits near the aim, or is common enough to be a real part of the
            // language. This is what keeps a reply at about a second.
            if (!o.preferred && o.context <= 0.0 && o.semantic < 0.20 &&
                it->second.count < 20)
                return;

            o.assoc = std::min(1.0, associated(w) / 3.0);
            o.prior = std::min(1.0, std::log1p((double)it->second.count) / 6.0);
            // A word that answers a part of the input still waiting for an
            // answer is preferred over one that does not.
            o.cover = openCoverage(w);
            // A word that is already on the global workspace is live in the
            // system's current thought, so it can stand in for an open target.
            if (!field_.anchors.empty() &&
                std::find(field_.anchors.begin(), field_.anchors.end(), w) !=
                    field_.anchors.end())
                o.cover = std::max(o.cover, clampd(field_.workspace, 0.0, 1.0));
            opts.push_back(std::move(o));
        };
        for (const std::string& w : preferred) consider(w);
        for (const auto& kv : words_) consider(kv.first);
        if (opts.empty()) return std::string();

        // The conditional term is normalised against the best candidate for
        // this slot. Without that, a semantic number in [0, 1] drowns a
        // bigram probability in [0, 0.3] and the sentence stops following
        // itself. The conditional still weighs, as an n-gram model does, and
        // meaning, the brain and the input steer the rest.
        double max_context = 0.0, max_cover = 0.0;
        for (const Opt& o : opts) {
            max_context = std::max(max_context, o.context);
            max_cover = std::max(max_cover, o.cover);
        }
        // Integration decides how far the brain may steer the choice, and
        // goal pressure decides how strongly the words of the input are
        // preferred. Meaning on the plane carries the most weight: the reply
        // is chosen by geometric proximity, not by a transformer.
        const double neural_w = 0.10 + 0.26 * clampd(field_.phi, 0.0, 1.0);
        const double pref_w = 0.08 + 0.08 * clampd(field_.goal, 0.0, 1.0);
        auto baseScore = [&](const Opt& o) {
            const double cn = max_context > 0.0 ? o.context / max_context : 0.0;
            const double cv = max_cover > 0.0 ? o.cover / max_cover : 0.0;
            return 0.26 * cn + 0.30 * o.semantic +
                   pref_w * (o.preferred ? 1.0 : 0.0) + 0.06 * o.assoc +
                   0.05 * o.prior + 0.10 * cv;
        };

        // Every candidate is scored. The brain answers from its cached graph
        // state, so a whole library of words stays inside a reply's budget.
        for (Opt& o : opts) {
            o.neural = token_scorer_ ? token_scorer_(window, o.word) : 0.5;
            o.score = baseScore(o) + neural_w * o.neural;
            if (posOf(o.word) != want) o.score -= 0.06;
        }

        std::sort(opts.begin(), opts.end(),
                  [](const Opt& a, const Opt& b) { return a.score > b.score; });
        const std::size_t top = std::min<std::size_t>(6, opts.size());
        std::vector<double> weights(top, 0.0);
        double total = 0.0;
        for (std::size_t i = 0; i < top; ++i) {
            weights[i] = std::exp((opts[i].score - opts[0].score) / (0.14 * temp));
            total += weights[i];
        }
        std::size_t pick = 0;
        std::uniform_real_distribution<double> draw(0.0, total > 0.0 ? total : 1.0);
        double r = draw(rng_);
        for (std::size_t i = 0; i < top; ++i) {
            r -= weights[i];
            if (r <= 0.0) { pick = i; break; }
        }

        cover(opts[pick].word);

        std::ostringstream why;
        why << role << " '" << opts[pick].word << "': meaning "
            << std::fixed << std::setprecision(2) << opts[pick].semantic;
        if (!after.empty() && after != TURN)
            why << ", follows '" << after << "' (" << opts[pick].context << ')';
        if (top > 1)
            why << "; runner-up '" << opts[1].word << "' (" << opts[1].score << " vs "
                << opts[pick].score << ')';
        steps.push_back(ReasonStep{opts[pick].word, why.str(), opts[pick].score});
        return opts[pick].word;
    };

    auto addDeterminer = [&](std::vector<std::string>& s, const std::string& head) {
        const bool in_prompt =
            std::find(focus_.begin(), focus_.end(), head) != focus_.end();
        if (in_prompt || isMassNoun(head) || isPluralSubject(head) ||
            looksPlural(head)) {
            s.push_back("the");
        } else {
            s.push_back(articleFor(head));
        }
    };

    // A noun phrase: determiner, an optional adjective that has sat beside
    // this noun, then the noun itself. A pronoun stands alone.
    auto addNounPhrase = [&](std::vector<std::string>& s, const std::string& head,
                             bool allowAdjective) {
        if (head.empty() || head == TURN) return;
        if (posOf(head) == POS::PRON) {
            s.push_back(head);
            used.insert(head);
            return;
        }
        addDeterminer(s, head);
        std::string adj;
        if (allowAdjective) {
            if (!prompt_adjs.empty() && prompt_adjs.front() != head &&
                used.count(prompt_adjs.front()) == 0 && rng_() % 3 != 0) {
                adj = prompt_adjs.front();
            } else if (rng_() % 2 == 0) {
                double best = 0.0;
                for (const std::string& a : adjectiveSet()) {
                    if (used.count(a) != 0 || words_.find(a) == words_.end()) continue;
                    const double pair = colloc(a, head) + 0.35 * colloc(head, a);
                    if (pair <= best) continue;
                    best = pair;
                    adj = a;
                }
            }
            if (!adj.empty() && adj != head && used.count(adj) == 0) {
                s.push_back(adj);
                used.insert(adj);
                std::ostringstream why;
                why << "adjective '" << adj << "' beside '" << head << "' (collocation "
                    << std::fixed << std::setprecision(2) << colloc(adj, head) << ')';
                steps.push_back(ReasonStep{adj, why.str(), colloc(adj, head)});
            }
        }
        s.push_back(head);
        used.insert(head);
    };

    auto addSubject = [&](std::vector<std::string>& s, const std::string& subj,
                          bool with_adjective = true) {
        if (posOf(subj) == POS::PRON) {
            s.push_back(subj);
            used.insert(subj);
            return;
        }
        if (!possessive_subject.empty() && subj == possessive_subject) {
            s.push_back("your");
            if (with_adjective && !prompt_adjs.empty() &&
                prompt_adjs.front() != subj && used.count(prompt_adjs.front()) == 0) {
                s.push_back(prompt_adjs.front());
                used.insert(prompt_adjs.front());
            }
            s.push_back(subj);
            used.insert(subj);
            return;
        }
        addNounPhrase(s, subj, with_adjective);
    };

    // ── One clause ──────────────────────────────────────────────────────────
    auto buildClause = [&](const std::string& subj, bool preferLinking)
        -> std::vector<std::string> {
        std::vector<std::string> s;
        bool linking = preferLinking || rng_() % 5 == 0;

        if (linking) {
            // The adjective belongs in the predicate here, not in the
            // subject: "the coffee is cold", not "the cold coffee is warm".
            addSubject(s, subj, false);
            const std::string be = finiteVerb("be", subj);
            s.push_back(be);
            used.insert(be);

            std::string adj;
            if (!prompt_adjs.empty() && prompt_adjs.front() != subj &&
                used.count(prompt_adjs.front()) == 0)
                adj = prompt_adjs.front();
            else {
                SemVec adj_aim = aim;
                auto si = words_.find(subj);
                if (si != words_.end() && posOf(subj) != POS::PRON) {
                    for (int d = 0; d < SEM_DIM; ++d)
                        adj_aim[d] = 0.72 * si->second.sem[d] + 0.28 * aim[d];
                    adj_aim = unit(adj_aim);
                }
                static const std::vector<std::string> common_adjectives = {
                    "warm", "cold", "quiet", "calm", "clear", "kind", "good", "bad",
                    "heavy", "soft", "strong", "hard", "glad", "sad", "happy", "easy",
                    "true", "real", "simple", "gentle", "bright", "dark", "full",
                    "open", "still", "late", "early", "low", "long", "deep", "new"
                };
                adj = choose(POS::ADJ, common_adjectives, be, adj_aim, used,
                             "complement", s);
            }
            if (adj.empty()) {
                s.clear();
                linking = false;
            } else {
                s.push_back(adj);
                used.insert(adj);
            }
        }

        if (!linking) {
            // The subject goes in first, so the brain reads the words
            // that are already on the page before it scores the verb.
            addSubject(s, subj);
            std::string after = s.empty() ? TURN : s.back();
            std::string verb = choose(POS::VERB, prompt_verbs, after, aim, used,
                                      "verb", s);
            if (verb.empty() || verb == "be") verb = "listen";
            const std::string finite = finiteVerb(verb, subj);

            s.push_back(finite);
            used.insert(verb);
            used.insert(finite);

            std::string object;
            for (const std::string& n : prompt_nouns) {
                if (n == subj || used.count(n) != 0) continue;
                object = n;
                break;
            }

            if (takesObject(verb)) {
                if (object.empty())
                    object = choose(POS::NOUN, {}, finite, aim, used, "object", s);
                if (!object.empty()) addNounPhrase(s, object, true);
            } else {
                std::string prep = verbPrep(verb);
                if (prep.empty() && !prompt_preps.empty()) prep = prompt_preps.front();
                if (!prep.empty()) {
                    if (object.empty())
                        object = choose(POS::NOUN, {}, prep, aim, used, "complement", s);
                    if (!object.empty()) {
                        s.push_back(prep);
                        addNounPhrase(s, object, false);
                    }
                }
            }

            // The prompt's own place phrase, when it still fits.
            if (s.size() + 3 <= 14 && !prompt_prep.empty() && !prompt_pp_obj.empty() &&
                prompt_pp_obj != subj && used.count(prompt_pp_obj) == 0 && rng_() % 3 != 0) {
                s.push_back(prompt_prep);
                addNounPhrase(s, prompt_pp_obj, false);
            }
        }
        return s;
    };

    // ── The plan ────────────────────────────────────────────────────────────
    std::string subject;
    if (!possessive_subject.empty())  subject = possessive_subject;
    else if (user_self)              subject = "you";
    else if (iris_addressed)         subject = "i";
    else if (!prompt_nouns.empty())  subject = prompt_nouns.front();
    else                             subject = "i";

    const bool prefer_linking = !prompt_adjs.empty() || prompt_verbs.empty();
    (void)open_context;
    std::vector<std::string> first = buildClause(subject, prefer_linking);
    if (first.empty()) first = buildClause("i", true);

    std::vector<std::vector<std::string>> sentences;
    std::vector<std::string> second;
    std::string subject2;
    std::string unused_noun;
    for (const std::string& n : prompt_nouns)
        if (n != subject && used.count(n) == 0) { unused_noun = n; break; }
    // With no second prompt noun, a noun on the workspace can carry the
    // second clause: it is what the system is thinking about right now.
    if (unused_noun.empty())
        for (const std::string& a : field_.anchors)
            if (a != subject && isNounWord(a) && used.count(a) == 0) {
                unused_noun = a;
                break;
            }


    // A second clause is only added when it carries a noun of the input that
    // the first clause has not used yet. A clause with no new input in it is
    // only a filler, and a short clean sentence reads better than filler.
    if ((int)first.size() <= 20 && !unused_noun.empty()) {
        subject2 = unused_noun;
        second = buildClause(subject2, true);
        if (second.size() < 3) second.clear();
    }
    // With no new noun to build on, the reply does not stop at one short
    // clause: the system adds what it makes of the prompt, in its own voice.
    if (second.empty() && (int)first.size() < 12) {
        std::vector<std::string> s2 = buildClause("i", false);
        if (s2.size() >= 4 && s2 != first) second = std::move(s2);
    }

    const int total_words = (int)first.size() + (int)second.size();
    if (!second.empty() && total_words > 17 && first.size() >= 5 && second.size() >= 5) {
        sentences.push_back(first);
        sentences.push_back(second);
    } else if (!second.empty()) {
        std::string conj = percept.valence < -0.15 ? "but" : "and";
        std::vector<std::string> joined = first;
        joined.push_back(conj);
        joined.insert(joined.end(), second.begin(), second.end());
        sentences.push_back(joined);
    } else {
        sentences.push_back(first);
    }

    // Remember the content nouns of this reply that the prompt did not ask
    // about. The next reply will not use them as filler.
    for (const auto& s : sentences) {
        for (const std::string& w : s) {
            if (isFunctionWord(w) || isDeterminer(w)) continue;
            if (std::find(focus_.begin(), focus_.end(), w) != focus_.end()) continue;
            if (std::find(recent_subjects_.begin(), recent_subjects_.end(), w) !=
                recent_subjects_.end()) continue;
            recent_subjects_.push_back(w);
        }
    }
    while (recent_subjects_.size() > 24) recent_subjects_.pop_front();

    // A noun that already stands in a sentence is answered, even when the
    // word that carried it was not the one the coverage tracker saw.
    for (const std::string& t : answer_targets) {
        for (const auto& s : sentences) {
            for (const std::string& w : s)
                if (w == t || answers(w, t) > 0.55) { answered[t] = true; break; }
            if (answered[t]) break;
        }
    }

    // A content noun of the input still open after that gets a short clause
    // of its own, while there is room for it. Only a noun can carry a clause
    // of its own: a verb or an adjective is already answered inside the
    // sentence, and a bare clause for it would read as a fragment.
    {
        int total_now = 0;
        for (const auto& s : sentences) total_now += (int)s.size();

        // Each open input noun is a clause of its own. After those, a noun the
        // workspace is holding right now can carry one, but only a word the
        // language has already used with an article: a word that has never
        // stood behind "the" is not a noun, and a clause built on it is filler
        // rather than an answer. No noun already spoken is used twice, so the
        // longer reply keeps moving instead of going round.
        std::vector<std::pair<std::string, bool>> extra_subjects;  // word, workspace
        for (const std::string& t : answer_targets)
            if (!answered[t] && t != subject && isNounWord(t) && used.count(t) == 0)
                extra_subjects.emplace_back(t, false);
        auto seenWithArticle = [&](const std::string& w) {
            for (const char* art : {"the", "a", "an"}) {
                auto row = next1_.find(art);
                if (row != next1_.end() && row->second.count(w) != 0) return true;
            }
            return false;
        };
        // A workspace noun carries a clause only when it belongs to this
        // prompt: it has stood beside the prompt's words before, or it sits
        // near the aim on the plane. An unrelated word from the workspace is
        // filler, and filler is what makes a reply read as junk.
        const Plane aim_place{dot(aim, plane_e1_), dot(aim, plane_e2_)};
        for (const std::string& a : field_.anchors) {
            if (a == subject || used.count(a) != 0 || !isNounWord(a)) continue;
            if (!seenWithArticle(a)) continue;
            const bool relates = associated(a) > 0.0 ||
                                 proximity(planeOf(a), aim_place) > 0.55;
            if (!relates) continue;
            bool seen = false;
            for (const auto& e : extra_subjects) seen = seen || e.first == a;
            if (seen) continue;
            extra_subjects.emplace_back(a, true);
        }

        auto saidRecently = [&](const std::string& w) {
            return std::find(recent_subjects_.begin(), recent_subjects_.end(), w) !=
                   recent_subjects_.end();
        };
        int target_used = 0, workspace_used = 0;
        for (const auto& e : extra_subjects) {
            // A workspace noun that already carried the previous reply is
            // left out, so the answer moves instead of standing still.
            if (e.second && saidRecently(e.first)) continue;
            if (e.second ? workspace_used >= 1 : target_used >= 3) continue;
            if (total_now + 3 > 40) break;
            std::vector<std::string> clause = buildClause(e.first, true);
            if (clause.size() < 3) continue;
            if (total_now + (int)clause.size() > 40) break;
            total_now += (int)clause.size();
            sentences.push_back(std::move(clause));
            answered[e.first] = true;
            if (e.second) ++workspace_used; else ++target_used;
        }
    }

    // ── How well the reply reads ────────────────────────────────────────────
    int words_count = 0, content = 0, on_prompt = 0;
    std::set<std::string> content_words;
    for (const auto& s : sentences) {
        for (const std::string& w : s) {
            words_count++;
            if (!isFunctionWord(w) && !isDeterminer(w)) {
                content++;
                content_words.insert(w);
            }
        }
    }
    for (const std::string& w : content_words)
        if (std::find(focus_.begin(), focus_.end(), w) != focus_.end()) on_prompt++;

    const double variety = content > 0
        ? (double)content_words.size() / (double)content : 0.0;

    // How much of the input the reply answered, word by word.
    int answered_count = 0;
    for (const std::string& t : answer_targets) {
        bool hit = false;
        for (const auto& s : sentences) {
            for (const std::string& w : s) {
                if (w == t || answers(w, t) > 0.55) { hit = true; break; }
            }
            if (hit) break;
        }
        if (hit) answered_count++;
    }
    const double coverage = answer_targets.empty()
        ? 1.0 : (double)answered_count / (double)answer_targets.size();

    // How well each word follows the word before it. This is the flow of the
    // sentence, read from the transitions the language has seen.
    double flow = 0.0;
    int flow_n = 0;
    for (const auto& s : sentences) {
        std::string prev = TURN;
        for (const std::string& w : s) {
            flow += colloc(prev, w);
            flow_n++;
            prev = w;
        }
    }
    flow = flow_n > 0 ? std::min(1.0, 3.0 * flow / (double)flow_n) : 0.0;

    double quality = 0.26 * std::min(1.0, (double)words_count / 34.0) +
                     0.18 * variety +
                     0.12 * std::min(1.0, (double)content / 10.0) +
                     0.14 * std::min(1.0, (double)on_prompt / 3.0) +
                     0.16 * coverage +
                     0.14 * flow;
    if (words_count < 12) quality -= 0.25;
    if (words_count > 48) quality -= 0.15;

    for (std::size_t i = 0; i < sentences.size(); ++i) {
        std::string head_word;
        for (const std::string& w : sentences[i])
            if (!isDeterminer(w) && !isFunctionWord(w)) { head_word = w; break; }
        if (head_word.empty()) head_word = subject;
        std::ostringstream note;
        note << "sentence " << (i + 1) << ": " << sentences[i].size()
             << " words, built on '" << head_word << "'";
        if (i + 1 < sentences.size())
            note << "; the next sentence takes a new subject and a new verb";
        else
            note << "; the reply ends here";
        out.sentence_steps.push_back(note.str());
    }

    out.sentences = sentences;
    out.token_steps = steps;
    out.quality = quality;
    out.coverage = coverage;
    out.flow = flow;
    out.temperature = temp;
    {
        std::ostringstream plan;
        plan << "planned " << sentences.size() << " sentence(s), " << words_count
             << " words, from subject '" << subject << "'; answered "
             << answered_count << " of " << answer_targets.size() << " input words";
        out.plan = plan.str();
    }
    return out;
}

std::string Language::speak(const Percept& percept) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!booted_) boot();

    SemVec aim = stateVector(percept);
    std::deque<std::string> context{TURN};
    Attempt best = composeFluent(context, aim, 18, percept);

    last_plan_ = best.plan;
    token_reasoning_ = best.token_steps;
    sentence_reasoning_ = best.sentence_steps;
    reasoning_summary_ = "spoke from the state alone, with no prompt to answer";
    last_reply_ = realize(best.sentences);
    effect_ = ReplyEffect{};
    effect_.reply = last_reply_;
    effect_.words = tokenize(last_reply_);
    effect_.quality = best.quality;
    effect_.coverage = best.coverage;
    effect_.flow = best.flow;
    effect_.temperature = best.temperature;
    effect_.valence = percept.valence;
    effect_.valid = true;
    return last_reply_;
}

void Language::boot() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (booted_) return;
    booted_ = true;

    seeding_ = true;
    seedLexicon();
    for (const SeedTurn& turn : SEED_TURNS) seedDialogue(turn.prompt, turn.reply);
    for (const SeedTurn& turn : SEED_TURNS_EXTRA) seedDialogue(turn.prompt, turn.reply);
    for (const char* line : SEED_TEXT) seedText(line);
    for (const char* line : SEED_TEXT_EXTRA) seedText(line);

    // Two seed books of long sentences. The modern one comes first, so the
    // words and the turns of phrase of today lead the counts. The book adds
    // the size and the older words that the modern text does not hold.
    for (std::size_t i = 0; i < SEED_MODERN_COUNT; ++i) seedText(SEED_MODERN[i]);
    for (std::size_t i = 0; i < SEED_BOOK_COUNT; ++i) seedText(SEED_BOOK[i]);
    seeding_ = false;

    ensureVectors();
    last_plan_ = "seeded " + std::to_string(words_.size()) + " words on a plane of " +
                 std::to_string(SEM_DIM) + " dimensions";
}

std::size_t Language::transitionCount() const {
    std::size_t n = 0;
    for (const auto& row : next1_) n += row.second.size();
    for (const auto& row : next2_) n += row.second.size();
    return n;
}

std::size_t Language::learnedWordCount() const {
    std::size_t n = 0;
    for (const auto& kv : words_)
        if (!kv.second.seed && kv.second.from_user > 0) ++n;
    return n;
}

void Language::save(std::ostream& out) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    out << "IRIS2\n";
    out << std::setprecision(17);

    // The words that came with the system are seeded again at the next boot,
    // so they are not written. Only what the user taught is kept, and the
    // file stays the size of the conversation, not the size of the library.
    auto keep = [this](const std::string& w) {
        auto it = words_.find(w);
        if (it == words_.end()) return true;
        return !it->second.seed || it->second.from_user > 0;
    };

    std::size_t kept = 0;
    for (const auto& kv : words_)
        if (keep(kv.first)) ++kept;
    out << "L " << kept << "\n";
    for (const auto& kv : words_) {
        const Word& w = kv.second;
        if (!keep(kv.first)) continue;
        out << "W " << w.text << ' ' << w.count << ' ' << w.from_user << ' '
            << (w.seed ? 1 : 0) << ' ' << w.neighbours.size();
        for (const auto& e : w.neighbours)
            out << ' ' << e.first << ' ' << e.second;
        out << "\n";
    }

    out << "S " << starts_.size() << "\n";
    for (const auto& kv : starts_)
        out << "T " << kv.first << ' ' << kv.second.n << ' '
            << kv.second.plane.x << ' ' << kv.second.plane.y << "\n";

    out << "D " << definitions_.size() << "\n";
    for (const auto& kv : definitions_)
        out << "M" << '\t' << kv.first << '\t' << kv.second << "\n";

    out << "E " << ends_.size() << "\n";
    for (const auto& kv : ends_) out << "F " << kv.first << ' ' << kv.second << "\n";

    std::size_t n1 = 0;
    for (const auto& row : next1_)
        if (keep(row.first)) n1 += row.second.size();
    out << "N1 " << n1 << "\n";
    for (const auto& row : next1_) {
        if (!keep(row.first)) continue;
        for (const auto& e : row.second)
            out << "B " << row.first << ' ' << e.first << ' ' << e.second << "\n";
    }

    std::size_t n2 = 0;
    for (const auto& row : next2_) {
        const std::size_t split = row.first.find(' ');
        if (split == std::string::npos) continue;
        if (!keep(row.first.substr(0, split))) continue;
        if (!keep(row.first.substr(split + 1))) continue;
        n2 += row.second.size();
    }
    out << "N2 " << n2 << "\n";
    for (const auto& row : next2_) {
        const std::size_t split = row.first.find(' ');
        if (split == std::string::npos) continue;
        const std::string a = row.first.substr(0, split);
        const std::string b = row.first.substr(split + 1);
        if (!keep(a) || !keep(b)) continue;
        for (const auto& e : row.second)
            out << "C " << a << ' ' << b << ' ' << e.first << ' ' << e.second << "\n";
    }
    out << "IRIS_END\n";
}

bool Language::load(std::istream& in) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    std::string line;
    if (!std::getline(in, line)) return false;
    if (line.rfind("IRIS2", 0) != 0) return false;

    while (std::getline(in, line)) {
        if (line == "IRIS_END") {
            vectors_dirty_ = true;
            return true;
        }
        if (line.size() < 2) continue;

        std::istringstream is(line);
        std::string tag;
        is >> tag;

        if (tag == "W") {
            std::string word;
            std::uint64_t count = 0, user = 0;
            int seed = 0;
            std::size_t neighbours = 0;
            if (!(is >> word >> count >> user >> seed >> neighbours)) continue;

            Word& w = words_[word];
            w.text = word;
            w.count += count;
            w.from_user += user;
            w.seed = seed != 0;

            for (std::size_t i = 0; i < neighbours; ++i) {
                std::string other;
                double c = 0.0;
                if (!(is >> other >> c)) break;
                w.neighbours[other] += c;
                w.neighbour_total += c;
                cooc_total_ += c;
            }
        } else if (tag == "T") {
            std::string word;
            std::uint64_t n = 0;
            double x = 0.0, y = 0.0;
            if (!(is >> word >> n >> x >> y)) continue;
            StartTrace& st = starts_[word];
            st.plane = Plane{x, y};
            st.n = n;
        } else if (tag == "M") {
            std::string rest;
            std::getline(is, rest);
            const std::size_t tab = rest.find('\t');
            if (tab == std::string::npos) continue;
            std::string term = rest.substr(0, tab);
            std::string meaning = rest.substr(tab + 1);
            while (!term.empty() && (term.front() == ' ' || term.front() == '\t'))
                term.erase(term.begin());
            while (!term.empty() && (term.back() == ' ' || term.back() == '\r'))
                term.pop_back();
            while (!meaning.empty() && (meaning.back() == '\r' || meaning.back() == '\n'))
                meaning.pop_back();
            if (!term.empty() && !meaning.empty()) definitions_[term] = meaning;
        } else if (tag == "F") {
            std::string word;
            double n = 0.0;
            if (!(is >> word >> n)) continue;
            ends_[word] += n;
        } else if (tag == "B") {
            std::string a, b;
            double c = 0.0;
            if (!(is >> a >> b >> c)) continue;
            next1_[a][b] += c;
        } else if (tag == "C") {
            std::string a, b, c;
            double n = 0.0;
            if (!(is >> a >> b >> c >> n)) continue;
            next2_[a + " " + b][c] += n;
        }
    }
    vectors_dirty_ = true;
    return true;
}

}  // namespace iris
