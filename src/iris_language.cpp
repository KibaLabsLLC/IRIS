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

// A noun is read as plural when it ends in -s, unless it is a known
// singular. This keeps the article in agreement: "the stories", not
// "a stories".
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

void Language::setWebScorer(WebScorer g) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    web_scorer_ = std::move(g);
}

void Language::forEachLink(
    const std::function<void(const std::string&, const std::string&, double)>& fn) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    for (const auto& row : next1_) {
        std::vector<std::pair<double, std::string>> top;
        top.reserve(row.second.size());
        for (const auto& e : row.second) top.emplace_back(e.second, e.first);
        double total = 0.0;
        for (const auto& e : row.second) total += e.second;
        if (total <= 0.0) continue;
        const std::size_t keep = std::min<std::size_t>(4, top.size());
        std::partial_sort(top.begin(), top.begin() + (std::ptrdiff_t)keep, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (std::size_t i = 0; i < keep; ++i)
            fn(row.first, top[i].second, 0.55 * top[i].first / total);
    }
}

void Language::forEachNearestToken(
    int sample,
    const std::function<void(const std::string&, const std::string&, double)>& fn) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    std::vector<std::pair<std::string, Plane>> all;
    all.reserve(words_.size());
    for (const auto& kv : words_) all.emplace_back(kv.first, kv.second.plane);
    if (all.empty()) return;
    const std::size_t stride =
        std::max<std::size_t>(1, all.size() / (std::size_t)std::max(1, sample));
    for (std::size_t i = 0; i < all.size(); ++i) {
        double best = -1.0;
        std::size_t best_at = i;
        for (std::size_t j = 0; j < all.size(); j += stride) {
            if (j == i) continue;
            const double d = proximity(all[i].second, all[j].second);
            if (d > best) { best = d; best_at = j; }
        }
        if (best_at != i) fn(all[i].first, all[best_at].first, 0.35 * std::max(0.0, best));
    }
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
        unigram_total_ += 1.0;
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
        unigram_total_ += 1.0;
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

    // 1. Words that followed this context window. A common word has
    // thousands of followers, so only the strongest few hundred enter the
    // pool: a reply cannot weigh them all.
    auto addRow = [&](const std::map<std::string, double>& row, std::size_t keep) {
        std::vector<std::pair<double, std::string>> top;
        top.reserve(row.size());
        for (const auto& e : row) top.emplace_back(e.second, e.first);
        if (top.size() > keep) {
            std::partial_sort(top.begin(), top.begin() + (std::ptrdiff_t)keep,
                              top.end(),
                              [](const auto& a, const auto& b) {
                                  return a.first > b.first;
                              });
            top.resize(keep);
        }
        for (const auto& e : top) add(e.second);
    };
    if (!context.empty()) {
        auto it1 = next1_.find(context.back());
        if (it1 != next1_.end()) addRow(it1->second, 300);

        if (context.size() >= 2) {
            auto it2 = next2_.find(context[context.size() - 2] + " " + context.back());
            if (it2 != next2_.end()) addRow(it2->second, 150);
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

    // The row totals are read once per rank, not once per candidate. With a
    // library this large that is the difference between a fast reply and a
    // slow one.
    const std::map<std::string, double>* row1 = nullptr;
    const std::map<std::string, double>* row2 = nullptr;
    double row1_total = 0.0, row2_total = 0.0;
    if (!context.empty()) {
        auto it1 = next1_.find(context.back());
        if (it1 != next1_.end()) {
            row1 = &it1->second;
            for (const auto& e : it1->second) row1_total += e.second;
        }
    }
    if (context.size() >= 2) {
        auto it2 = next2_.find(context[context.size() - 2] + " " + context.back());
        if (it2 != next2_.end()) {
            row2 = &it2->second;
            for (const auto& e : it2->second) row2_total += e.second;
        }
    }
    auto contextProb = [&](const std::string& w) {
        double p = 0.0;
        if (row2 != nullptr && row2_total > 0.0) {
            auto e = row2->find(w);
            if (e != row2->end()) p += 0.62 * (e->second / row2_total);
        }
        if (row1 != nullptr && row1_total > 0.0) {
            auto e = row1->find(w);
            if (e != row1->end()) p += 0.30 * (e->second / row1_total);
        }
        if (unigram_total_ > 0.0) {
            auto e = unigram_.find(w);
            if (e != unigram_.end()) p += 0.08 * (e->second / unigram_total_);
        }
        return p;
    };

    double max_context = 0.0, max_prior = 0.0, max_topic = 0.0;
    for (auto& kv : pool) {
        Candidate& c = kv.second;
        auto it = words_.find(c.word);
        c.context = contextProb(c.word);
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
            c.score = 0.44 * pn + 0.16 * c.semantic + 0.05 * c.cosine +
                      0.16 * sm + 0.12 * tf + 0.07 * pr;
        } else {
            // What follows the last word carries the most: a word that has
            // never followed it needs a very close meaning to be used.
            c.score = 0.46 * pn + 0.26 * c.semantic + 0.06 * c.cosine +
                      0.10 * tf + 0.05 * pr;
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
            c.score += (0.10 + 0.14 * clampd(field_.phi, 0.0, 1.0)) *
                       token_scorer_(context, c.word);

        // The self web ties every word to the word before it and to the self
        // model, the brain and the field. A word that the web holds near the
        // last word and near the self is the word this system would say.
        if (web_scorer_ && !context.empty())
            c.score += 0.07 * web_scorer_(context.back(), c.word);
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
    // The subject of the question. This is the word the answer has to speak
    // about. It is read from the input, not poured into a slot.
    std::string topic;
    {
        static const std::set<std::string> asks = {
            "what", "who", "whom", "whose", "where", "when", "why", "how",
            "which", "tell", "explain", "define", "describe", "does", "do",
            "did", "can", "could", "would", "should", "will", "is", "are",
            "was", "were", "be", "been", "am", "i", "you", "we", "they",
            "he", "she", "it", "me", "my", "your", "our", "their", "this",
            "that", "these", "those", "about", "please", "hello", "hi", "ok",
            "okay", "let", "us", "say", "give", "make", "any", "some", "more",
            "most", "there", "here"};
        std::vector<std::string> content;
        for (const std::string& w : in_words) {
            if (w == TURN || asks.count(w) != 0 || isDeterminer(w) || isFunctionWord(w))
                continue;
            content.push_back(w);
        }
        // "Who wrote Hamlet?" asks about Hamlet, not about the writing. When
        // the first content word is a verb, the question's subject is the
        // word that follows it.
        static const std::set<std::string> acts = {
            "wrote", "write", "writes", "making", "made", "make", "build",
            "built", "invented", "discovered", "found", "played", "produced",
            "directed", "painted", "sang", "composed", "created", "founded"};
        if (content.size() >= 2 && acts.count(content[0]) != 0) topic = content.back();
        else if (!content.empty()) topic = content.front();
    }
    topic_ = topic;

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
    const int attempts = std::min(3, 2 + (field_.phi > 0.55 ? 1 : 0));
    Attempt best;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        Attempt a = generate(open_context, aim, target_len, percept);
        if (best.sentences.empty() || a.quality > best.quality) best = std::move(a);
    }
    focus_.clear();
    answer_words_.clear();
    topic_.clear();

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

    // Remember the trigrams of this reply, so the next search does not walk
    // the same phrase again.
    for (std::size_t i = 0; i + 2 < effect_.words.size(); ++i)
        recent_trigrams_.insert(effect_.words[i] + "\x1f" + effect_.words[i + 1] +
                                "\x1f" + effect_.words[i + 2]);
    while (recent_trigrams_.size() > 240) recent_trigrams_.erase(recent_trigrams_.begin());

    // The exchange is linked for the next prompt, but I.R.I.S. does not learn
    // its own wording: a model that echoes itself only ever says one thing.
    linkTurn(trimmed, reply);
    return reply;
}

Language::Attempt Language::generate(const std::deque<std::string>& open_context,
                                    const SemVec& aim, int target_len,
                                    const Percept& percept) {
    Attempt out;
    const Plane aim_place{dot(aim, plane_e1_), dot(aim, plane_e2_)};

    // How wide the search is, and how much the substrate lets it wander.
    const double temp = clampd(
        clampd(0.26 + 0.32 * clampd(percept.arousal, 0.0, 1.0) +
               0.18 * clampd(field_.curiosity, 0.0, 1.0) +
               0.18 * (1.0 - clampd(field_.certainty, 0.0, 1.0)) -
               0.14 * clampd(field_.phi, 0.0, 1.0), 0.15, 0.95) *
            (self_.valid ? clampd(self_.temperature, 0.6, 1.4) : 1.0),
        0.12, 1.10);
    target_len = std::max(10, std::min(40, target_len));
    const int max_words = std::min(14, target_len);
    const int beam_width = 5;
    const int branches = 4;

    // What the prompt asked about. These words are not slots and no sentence
    // is built around them: they only raise the score of a word that answers
    // them.
    const std::vector<std::string>& answer_source =
        answer_words_.empty() ? focus_ : answer_words_;
    std::vector<std::string> targets;
    for (const std::string& w : answer_source) {
        if (w.empty() || w == TURN || isFunctionWord(w) || isDeterminer(w)) continue;
        if (std::find(targets.begin(), targets.end(), w) != targets.end()) continue;
        targets.push_back(w);
    }

    auto colloc = [&](const std::string& a, const std::string& b) {
        auto it = next1_.find(a);
        if (it == next1_.end()) return 0.0;
        double total = 0.0;
        for (const auto& e : it->second) total += e.second;
        if (total <= 0.0) return 0.0;
        auto e = it->second.find(b);
        return e == it->second.end() ? 0.0 : e->second / total;
    };
    auto answers = [&](const std::string& w, const std::string& t) {
        if (w == t) return 1.0;
        auto it = words_.find(t);
        if (it != words_.end() && it->second.neighbours.count(w) != 0) return 0.6;
        return 0.0;
    };

    // The place of the question's subject on the plane, so a word beside it
    // can be told from a word about something else.
    SemVec topic_sem = zeroVec();
    bool have_topic = false;
    if (!topic_.empty()) {
        auto it = words_.find(topic_);
        if (it != words_.end()) { topic_sem = unit(it->second.sem); have_topic = true; }
    }
    auto beside_topic = [&](const std::string& w) {
        if (topic_.empty()) return false;
        if (w == topic_) return true;
        auto it = words_.find(topic_);
        return it != words_.end() && it->second.neighbours.count(w) != 0;
    };

    // One path through the sentence: the words so far, the context they make,
    // the prompt words they answered, and the score they have earned.
    struct Beam {
        std::vector<std::string> words;
        std::deque<std::string> ctx;
        std::set<std::string> answered;
        double score = 0.0;
        bool done = false;
    };
    std::vector<Beam> beams(1);
    beams[0].ctx = open_context;

    std::normal_distribution<double> jitter(0.0, 1.0);
    for (int step = 0; step < max_words; ++step) {
        std::vector<Beam> next;
        next.reserve(beams.size() * (std::size_t)branches);
        for (const Beam& beam : beams) {
            if (beam.done) { next.push_back(beam); continue; }

            std::vector<Candidate> pool = rank(beam.ctx, aim, 40);
            // The first word of the answer is the subject of the question.
            // If the pool does not hold it, it is placed in the pool here,
            // from its own meaning and its own counts.
            if (beam.words.empty() && !topic_.empty()) {
                bool present = false;
                for (const Candidate& c : pool)
                    if (c.word == topic_) { present = true; break; }
                auto it = words_.find(topic_);
                if (!present && it != words_.end()) {
                    Candidate t;
                    t.word = topic_;
                    t.semantic = proximity(it->second.plane, aim_place);
                    t.cosine = std::max(0.0, dot(unit(it->second.sem), aim));
                    const double total = unigram_total_ > 0.0 ? unigram_total_ : 1.0;
                    auto ui = unigram_.find(topic_);
                    t.prior = ui == unigram_.end() ? 0.0 : ui->second / total;
                    t.score = 0.30 * t.semantic + 0.10 * t.cosine + 0.10 * t.prior;
                    pool.push_back(std::move(t));
                }
            }
            std::vector<std::pair<double, const Candidate*>> picks;
            picks.reserve(branches * 4);
            for (const Candidate& c : pool) {
                if (c.word.empty() || c.word == TURN) continue;
                if (!beam.words.empty() && beam.words.back() == c.word) continue;
                if (beam.words.size() >= 3) {
                    const std::string& a = beam.words[beam.words.size() - 2];
                    const std::string& b = beam.words.back();
                    bool repeated = false;
                    for (std::size_t i = 0; i + 2 < beam.words.size(); ++i)
                        if (beam.words[i] == a && beam.words[i + 1] == b &&
                            beam.words[i + 2] == c.word) { repeated = true; break; }
                    if (repeated) continue;
                }
                // A grammar gate, not a slot: no two determiners in a row and
                // no sentence that opens on a preposition or a conjunction.
                if (!beam.words.empty() && isDeterminer(beam.words.back()) &&
                    isDeterminer(c.word)) continue;
                if (beam.words.empty() &&
                    (prepositionSet().count(c.word) != 0 ||
                     conjunctionSet().count(c.word) != 0)) continue;
                if (c.word.size() > 2 && c.word.compare(c.word.size() - 2, 2, "'s") == 0)
                    continue;

                double cover = 0.0;
                for (const std::string& t : targets) {
                    if (beam.answered.count(t) != 0) continue;
                    cover = std::max(cover, answers(c.word, t));
                }
                double s = c.score + 0.55 * cover;
                // The answer names the subject of the question, and then stays
                // beside it instead of circling a related topic.
                // The answer opens with the subject of the question, then
                // stays beside it.
                if (c.word == topic_ && beam.words.empty()) s += 1.60;
                else if (beside_topic(c.word)) s += 0.14;
                else if (have_topic && !isFunctionWord(c.word) && !isDeterminer(c.word)) {
                    auto wit = words_.find(c.word);
                    if (wit != words_.end() &&
                        dot(unit(wit->second.sem), topic_sem) < 0.10)
                        s -= 0.12;
                }
                // A phrase said in the last replies is a rut, not a thought.
                if (beam.words.size() >= 2) {
                    const std::string key = beam.words[beam.words.size() - 2] + "\x1f" +
                                            beam.words.back() + "\x1f" + c.word;
                    if (recent_trigrams_.count(key) != 0) s -= 0.55;
                }
                if (std::find(answer_source.begin(), answer_source.end(), c.word) !=
                    answer_source.end())
                    s += 0.22;
                if (beam.words.size() < 3 &&
                    std::find(answer_source.begin(), answer_source.end(), c.word) !=
                        answer_source.end())
                    s += 0.06;
                if (!beam.words.empty() && c.context <= 0.0) s -= 0.30;
                for (const std::string& w : beam.words)
                    if (w == c.word) { s -= (c.word == topic_ ? 0.45 : 0.15); break; }
                if (std::find(recent_subjects_.begin(), recent_subjects_.end(),
                              c.word) != recent_subjects_.end())
                    s -= 0.10;
                if (!beam.words.empty() && isDeterminer(beam.words.back()) &&
                    !isFunctionWord(c.word))
                    s += 0.10;
                // The substrate adds a little noise, so two searches do not
                // both walk the same single path.
                s += temp * 0.04 * jitter(rng_);
                picks.emplace_back(s, &c);
            }
            if (picks.empty()) {
                Beam done = beam;
                done.done = true;
                next.push_back(done);
                continue;
            }
            std::sort(picks.begin(), picks.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            const std::size_t keep = std::min<std::size_t>(branches, picks.size());
            for (std::size_t i = 0; i < keep; ++i) {
                const Candidate& c = *picks[i].second;
                Beam grown = beam;
                grown.words.push_back(c.word);
                grown.ctx.push_back(c.word);
                grown.score += picks[i].first;
                for (const std::string& t : targets)
                    if (grown.answered.count(t) == 0 && answers(c.word, t) > 0.55)
                        grown.answered.insert(t);
                const bool can_end = grown.words.size() >= 8 &&
                                     endProbability(c.word) > 0.10;
                if (can_end || (int)grown.words.size() >= max_words) grown.done = true;
                next.push_back(std::move(grown));
            }
        }
        // Length normalization keeps the search from always taking the
        // shortest path out.
        auto norm = [](const Beam& b) {
            const double len = std::max<std::size_t>(1, b.words.size());
            return b.score / std::pow(len, 0.7);
        };
        std::sort(next.begin(), next.end(),
                  [&](const Beam& a, const Beam& b) { return norm(a) > norm(b); });
        if ((int)next.size() > beam_width) next.resize((std::size_t)beam_width);
        beams.swap(next);

        bool all_done = true;
        for (const Beam& b : beams) all_done = all_done && b.done;
        if (all_done) break;
    }

    // The best finished path. Flow (how well each word follows the last)
    // breaks a tie between two paths with the same length.
    auto flowOf = [&](const Beam& b) {
        if (b.words.empty()) return 0.0;
        double flow = 0.0;
        std::string prev = TURN;
        for (const std::string& w : b.words) {
            flow += colloc(prev, w);
            prev = w;
        }
        return flow / (double)b.words.size();
    };
    const Beam* best_now = nullptr;
    double best_mix = -1e18;
    for (const Beam& b : beams) {
        const double len = std::max<std::size_t>(1, b.words.size());
        const double mix = b.score / std::pow(len, 0.7) + 0.6 * flowOf(b);
        if (mix > best_mix) { best_mix = mix; best_now = &b; }
    }

    std::vector<std::string> sentence;
    std::set<std::string> answered;
    if (best_now != nullptr) {
        sentence = best_now->words;
        answered = best_now->answered;
    }
    // A sentence does not end on glue, and a sentence of one function word is
    // not kept.
    while (!sentence.empty() &&
           (isFunctionWord(sentence.back()) || isDeterminer(sentence.back())))
        sentence.pop_back();
    if (sentence.size() == 2 && isFunctionWord(sentence.front())) sentence.clear();

    std::vector<std::vector<std::string>> sentences;
    if (!sentence.empty()) sentences.push_back(sentence);

    // A reply of one word is still a reply, but only when it carries meaning.
    if (sentences.empty()) {
        std::vector<Candidate> pool = rank(open_context, aim, 20);
        for (const Candidate& c : pool) {
            if (c.word.empty() || c.word == TURN || isFunctionWord(c.word)) continue;
            sentences.push_back({c.word});
            break;
        }
    }

    // The reasoning of the path that was kept: one note per word.
    std::vector<ReasonStep> steps;
    if (!sentences.empty()) {
        std::string prev = TURN;
        for (const std::string& w : sentences[0]) {
            const Word* entry = nullptr;
            auto it = words_.find(w);
            if (it != words_.end()) entry = &it->second;
            const double sem = entry == nullptr ? 0.0 : proximity(entry->plane, aim_place);
            std::ostringstream why;
            why << "word '" << w << "': meaning " << std::fixed << std::setprecision(2)
                << sem << ", follows '" << prev << "' (" << colloc(prev, w) << ")";
            steps.push_back(ReasonStep{w, why.str(), sem});
            prev = w;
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

    int answered_count = 0;
    for (const std::string& t : targets) {
        bool hit = answered.count(t) != 0;
        if (!hit) {
            for (const auto& s : sentences) {
                for (const std::string& w : s) {
                    if (answers(w, t) > 0.55) { hit = true; break; }
                }
                if (hit) break;
            }
        }
        if (hit) answered_count++;
    }
    const double coverage = targets.empty()
        ? 1.0 : (double)answered_count / (double)targets.size();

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

    bool said_topic = topic_.empty();
    for (const auto& s : sentences)
        for (const std::string& w : s)
            if (beside_topic(w)) said_topic = true;

    double quality = 0.22 * std::min(1.0, (double)words_count / 30.0) +
                     0.16 * (said_topic ? 1.0 : 0.0) +
                     0.10 * variety +
                     0.10 * std::min(1.0, (double)content / 10.0) +
                     0.14 * std::min(1.0, (double)on_prompt / 3.0) +
                     0.18 * coverage +
                     0.26 * flow;
    if (words_count < 12) quality -= 0.25;
    if (words_count > 48) quality -= 0.15;
    // A reply that never comes near the subject does not answer the question.
    if (!said_topic) quality -= 0.35;

    for (std::size_t i = 0; i < sentences.size(); ++i) {
        std::ostringstream note;
        note << "sentence " << (i + 1) << ": " << sentences[i].size()
             << " words, from the best of " << beam_width << " search paths";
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
        plan << "searched " << beam_width << " paths of " << max_words
             << " words and kept the best: " << words_count << " words; answered "
             << answered_count << " of " << targets.size() << " input words";
        out.plan = plan.str();
    }
    return out;
}

std::string Language::speak(const Percept& percept) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!booted_) boot();

    SemVec aim = stateVector(percept);
    std::deque<std::string> context{TURN};
    Attempt best = generate(context, aim, 18, percept);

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
