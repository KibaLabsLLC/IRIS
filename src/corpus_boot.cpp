// corpus_boot.cpp — the text the brain trains on at boot
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
#include "corpus_boot.h"

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

#include "iris_language.h"
#include "seed_book.h"
#include "seed_modern.h"

namespace iris {
namespace corpus {
namespace {

const char* const BOOK_PATH = "corpus/book.txt";
const char* const MODERN_PATH = "corpus/modern.txt";
const char* const SIMPLE_PATH = "corpus/simple_wiki.txt";
const char* const DRACOR_PATH = "corpus/dracor_am.txt";
const char* const BOOK_URL =
    "https://www.gutenberg.org/files/2701/2701-0.txt";
// More sources, more voices. The five novels first, then books chosen for the
// emotions, science and everyday dialogue; see docs/corpus_sources.md for the
// licenses. The brain learns how English is used across them, not only how
// one author wrote.
struct ExtraBook {
    const char* path;
    const char* id;
    const char* name;
};
const ExtraBook EXTRA_BOOKS[] = {
    {"corpus/gatsby.txt", "64317", "gatsby"},
    {"corpus/sherlock.txt", "1661", "sherlock"},
    {"corpus/frankenstein.txt", "84", "frankenstein"},
    {"corpus/pride.txt", "1342", "pride"},
    {"corpus/alice.txt", "11", "alice"},
    // Added sources (Project Gutenberg, public domain in the US):
    // Darwin on the emotions and on evolution, two children's novels, a
    // detective adventure, a ghost story, a secret-garden story, a Klondike
    // story, science fiction and a drawing-room comedy full of dialogue.
    {"corpus/darwin_emotions.txt", "1227", "darwin_emotions"},
    {"corpus/darwin_origin.txt", "1228", "darwin_origin"},
    {"corpus/tom_sawyer.txt", "74", "tom_sawyer"},
    {"corpus/treasure_island.txt", "120", "treasure_island"},
    {"corpus/wizard_oz.txt", "55", "wizard_oz"},
    {"corpus/christmas_carol.txt", "46", "christmas_carol"},
    {"corpus/secret_garden.txt", "17396", "secret_garden"},
    {"corpus/call_of_the_wild.txt", "215", "call_of_the_wild"},
    {"corpus/war_of_the_worlds.txt", "36", "war_of_the_worlds"},
    {"corpus/earnest.txt", "844", "earnest"},
    {"corpus/huckleberry_finn.txt", "76", "huckleberry_finn"},
};

// Old forms read wrong in a reply about today.
const std::set<std::string>& archaic() {
    static const std::set<std::string> set = {
        "thee", "thou", "thy", "thine", "thyself", "hath", "dost", "doth",
        "didst", "hast", "hadst", "shalt", "ye", "unto", "hither", "thither",
        "whither", "whence", "nay", "yea", "ere", "oft", "whosoever",
        "wherefore", "hereof", "therein", "thereon", "whereof"
    };
    return set;
}

bool junk(const std::string& s) {
    static const char* const bad[] = {
        "gutenberg", "transcriber", "etext", "proofread", "wikipedia",
        "retrieved", "archived", "isbn", "doi", "may refer to",
        "can refer to", "might mean", "may mean", "disambiguation",
        "this article", "see also", "external links"
    };
    for (const char* b : bad)
        if (s.find(b) != std::string::npos) return true;
    return false;
}

// A corpus file counts only when it holds real text. A failed or cut download
// can leave a missing or empty file; it is removed so the next boot retries.
bool usable(const std::string& path, std::size_t min_bytes = 1000) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(path, ec) &&
        std::filesystem::file_size(path, ec) >= min_bytes && !ec)
        return true;
    if (std::filesystem::exists(path, ec)) std::filesystem::remove(path, ec);
    return false;
}

// Python may be named python3 or python (Windows). Each script writes its
// output to a small log in corpus/ so a failed download can be read later.
bool runScript(const char* script, const std::string& args, const char* logPath) {
    for (const char* py : {"python3", "python"}) {
        const std::string cmd = std::string(py) + " " + script + " " + args +
                                " > " + logPath + " 2>&1";
        if (std::system(cmd.c_str()) == 0) return true;
    }
    return false;
}

std::string readAll(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

void stripBookHeader(std::string& text) {
    const std::string start = "*** START OF THE PROJECT GUTENBERG EBOOK";
    const std::string end = "*** END OF THE PROJECT GUTENBERG EBOOK";
    const std::size_t a = text.find(start);
    if (a != std::string::npos) {
        const std::size_t line = text.find('\n', a);
        if (line != std::string::npos) text.erase(0, line + 1);
    }
    const std::size_t b = text.find(end);
    if (b != std::string::npos) text.erase(b);
}

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// Split on sentence ends and keep the long ones. Short lines teach little and
// the very long ones make a position's context muddy.
void addText(const std::string& raw, std::vector<std::vector<std::string>>& out,
             std::size_t& tokens, std::size_t max_tokens,
             std::set<std::string>& seen) {
    std::string text = lower(raw);
    std::string sentence;
    auto flush = [&]() {
        if (!sentence.empty()) {
            std::vector<std::string> toks = Language::tokenize(sentence);
            sentence.clear();
            if (toks.size() < 6 || toks.size() > 60) return;
            std::string joined;
            bool old = false;
            for (const std::string& t : toks) {
                joined += t + " ";
                if (archaic().count(t) != 0) old = true;
            }
            if (old || junk(joined)) return;
            if (tokens + toks.size() > max_tokens) return;
            if (!seen.insert(joined).second) return;
            tokens += toks.size();
            out.push_back(std::move(toks));
        }
    };
    for (char c : text) {
        if (c == '.' || c == '!' || c == '?') {
            flush();
        } else if (c == '\n' || c == '\r') {
            sentence.push_back(' ');
        } else if (std::isalpha((unsigned char)c) || c == '\'' || c == ' ') {
            sentence.push_back(c);
        } else {
            sentence.push_back(' ');
        }
    }
    flush();
}

}  // namespace

std::vector<std::vector<std::string>> trainingSentences(
    const std::function<void(const std::string&)>& log, std::size_t max_tokens) {
    std::error_code ec;
    std::filesystem::create_directories("corpus", ec);

    // Download each corpus once. A failed download is not fatal: the compiled
    // corpus is read instead.
    if (!usable(BOOK_PATH)) {
        if (log) log("corpus: downloading the book");
        const std::string cmd =
            std::string("curl -fsSL --max-time 180 -o ") + BOOK_PATH + " '" +
            BOOK_URL + "' >/dev/null 2>&1";
        if ((std::system(cmd.c_str()) != 0 || !usable(BOOK_PATH)) && log)
            log("corpus: the book did not download, using the built-in book seed");
    }
    if (!usable(MODERN_PATH)) {
        if (log) log("corpus: downloading the modern text");
        const bool ok = runScript("tools/fetch_modern_corpus.py",
                                  std::string(MODERN_PATH) + " --days 1",
                                  "corpus/fetch_modern.log");
        if ((!ok || !usable(MODERN_PATH)) && log)
            log("corpus: the modern text did not download, using the built-in modern seed");
    }
    if (!usable(SIMPLE_PATH)) {
        if (log) log("corpus: downloading the Simple English Wikipedia text");
        const bool ok = runScript("tools/fetch_simple_wiki.py",
                                  std::string(SIMPLE_PATH) + " --limit 400",
                                  "corpus/fetch_simple.log");
        if ((!ok || !usable(SIMPLE_PATH)) && log)
            log("corpus: the Simple English text did not download");
    }
    if (!usable(DRACOR_PATH)) {
        if (log) log("corpus: downloading the DraCor American Drama dialogue");
        const bool ok = runScript("tools/fetch_dracor.py",
                                  std::string(DRACOR_PATH) + " --corpus am --limit 40",
                                  "corpus/fetch_dracor.log");
        if ((!ok || !usable(DRACOR_PATH)) && log)
            log("corpus: the DraCor dialogue did not download");
    }
    for (const ExtraBook& b : EXTRA_BOOKS) {
        if (usable(b.path)) continue;
        if (log) log(std::string("corpus: downloading ") + b.name);
        const std::string cmd =
            std::string("curl -fsSL --max-time 120 -o ") + b.path + " '" +
            "https://www.gutenberg.org/cache/epub/" + b.id + "/pg" + b.id +
            ".txt' >/dev/null 2>&1";
        if ((std::system(cmd.c_str()) != 0 || !usable(b.path)) && log)
            log(std::string("corpus: ") + b.name + " did not download");
    }

    std::vector<std::vector<std::string>> out;
    std::set<std::string> seen;
    std::size_t tokens = 0;

    // Each source logs how much of it entered the training text. The modern
    // text comes first, so its words lead the counts; Simple English follows
    // for plain sentences; then the DraCor spoken dialogue; then the books.
    // When a text file is missing (no network), its built-in seed takes its
    // place, so the modern words never drop out of the training text.
    auto addSource = [&](const std::string& name, const std::string& raw,
                         bool gutenbergHeader) -> bool {
        std::string text = raw;
        if (gutenbergHeader) stripBookHeader(text);
        if (text.empty()) return false;
        const std::size_t beforeS = out.size();
        const std::size_t beforeT = tokens;
        if (tokens < max_tokens) addText(text, out, tokens, max_tokens, seen);
        if (log)
            log("corpus: " + name + " — " + std::to_string(out.size() - beforeS) +
                " sentences, " + std::to_string(tokens - beforeT) + " words");
        return out.size() > beforeS;
    };
    auto addSeed = [&](const std::string& name, const char* const* seed,
                       std::size_t count) {
        const std::size_t beforeS = out.size();
        const std::size_t beforeT = tokens;
        for (std::size_t i = 0; i < count && tokens < max_tokens; ++i) {
            std::vector<std::string> toks = Language::tokenize(seed[i]);
            if (toks.size() < 6) continue;
            tokens += toks.size();
            out.push_back(std::move(toks));
        }
        if (log)
            log("corpus: " + name + " (built-in seed) — " +
                std::to_string(out.size() - beforeS) + " sentences, " +
                std::to_string(tokens - beforeT) + " words");
    };
    if (!addSource("modern wikipedia", readAll(MODERN_PATH), false))
        addSeed("modern wikipedia", SEED_MODERN, SEED_MODERN_COUNT);
    addSource("simple english wikipedia", readAll(SIMPLE_PATH), false);
    addSource("dracor american drama dialogue", readAll(DRACOR_PATH), false);
    if (!addSource("moby-dick", readAll(BOOK_PATH), true))
        addSeed("moby-dick", SEED_BOOK, SEED_BOOK_COUNT);
    for (const ExtraBook& b : EXTRA_BOOKS) {
        if (tokens >= max_tokens) break;
        addSource(b.name, readAll(b.path), true);
    }

    if (log) {
        std::ostringstream line;
        line << "corpus: " << out.size() << " sentences, " << tokens
             << " words for training";
        log(line.str());
    }
    return out;
}

}  // namespace corpus
}  // namespace iris
