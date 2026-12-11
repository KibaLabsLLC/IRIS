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
const char* const BOOK_URL =
    "https://www.gutenberg.org/files/2701/2701-0.txt";
// More books, more voices: an American novel, a detective story, a horror
// story, a comedy of manners and a children's book. The brain learns how
// English is used across them, not only how one author wrote.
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
        "can refer to", "this article", "see also", "external links"
    };
    for (const char* b : bad)
        if (s.find(b) != std::string::npos) return true;
    return false;
}

bool exists(const std::string& path) {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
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
    if (!exists(BOOK_PATH)) {
        if (log) log("corpus: downloading the book");
        const std::string cmd =
            std::string("curl -fsSL --max-time 180 -o ") + BOOK_PATH + " '" +
            BOOK_URL + "' >/dev/null 2>&1";
        if (std::system(cmd.c_str()) != 0 && log)
            log("corpus: the book did not download, using the built-in text");
    }
    if (!exists(MODERN_PATH)) {
        if (log) log("corpus: downloading the modern text");
        const std::string cmd =
            std::string("python3 tools/fetch_modern_corpus.py ") + MODERN_PATH +
            " --days 1 >/dev/null 2>&1";
        if (std::system(cmd.c_str()) != 0 && log)
            log("corpus: the modern text did not download, using the built-in text");
    }
    for (const ExtraBook& b : EXTRA_BOOKS) {
        if (exists(b.path)) continue;
        if (log) log(std::string("corpus: downloading ") + b.name);
        const std::string cmd =
            std::string("curl -fsSL --max-time 120 -o ") + b.path + " '" +
            "https://www.gutenberg.org/files/" + b.id + "/" + b.id +
            "-0.txt' >/dev/null 2>&1";
        std::system(cmd.c_str());
    }

    std::vector<std::vector<std::string>> out;
    std::set<std::string> seen;
    std::size_t tokens = 0;

    // The modern text comes first, so its words lead the counts, then the
    // books. A text with no header (the modern one) passes through unchanged.
    std::string modern = readAll(MODERN_PATH);
    if (!modern.empty())
        addText(modern, out, tokens, max_tokens, seen);
    for (const char* path : {BOOK_PATH}) {
        std::string text = readAll(path);
        stripBookHeader(text);
        if (!text.empty() && tokens < max_tokens)
            addText(text, out, tokens, max_tokens, seen);
    }
    for (const ExtraBook& b : EXTRA_BOOKS) {
        if (tokens >= max_tokens) break;
        std::string text = readAll(b.path);
        stripBookHeader(text);
        if (!text.empty()) addText(text, out, tokens, max_tokens, seen);
    }

    if (out.empty()) {
        if (log) log("corpus: no file on disk, training on the built-in corpus");
        for (std::size_t i = 0; i < SEED_MODERN_COUNT && tokens < max_tokens; ++i) {
            std::vector<std::string> toks = Language::tokenize(SEED_MODERN[i]);
            if (toks.size() < 6) continue;
            tokens += toks.size();
            out.push_back(std::move(toks));
        }
        for (std::size_t i = 0; i < SEED_BOOK_COUNT && tokens < max_tokens; ++i) {
            std::vector<std::string> toks = Language::tokenize(SEED_BOOK[i]);
            if (toks.size() < 6) continue;
            tokens += toks.size();
            out.push_back(std::move(toks));
        }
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
