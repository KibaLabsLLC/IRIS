// reply_bench.cpp — fixed-prompt benchmark for the decoder reply loop
//
// Build (from the repo root, after make has built obj/):
//   g++ -std=c++23 -O3 -march=native -pthread -fopenmp -Isrc tools/reply_bench.cpp \
//       obj/palm.o obj/semantic_web.o obj/palm_bridge.o obj/corpus_boot.o \
//       obj/seed_modern.o obj/seed_book.o obj/iris_language.o obj/hyperbrain.o \
//       -lm -fopenmp -o /tmp/reply_bench
//
// Decoding knobs (see palm_bridge.h Tuning): --coh X, --hard 0|1, --glue X,
// --fourgram X, --lookback X, --lb-threshold X.
//
// Use:
//   /tmp/reply_bench --save tools/reply_bench_baseline.txt
//       Record the numbers of the current code and model.
//   ... change the loop or the web, rebuild obj/palm_bridge.o ...
//   /tmp/reply_bench --compare tools/reply_bench_baseline.txt
//       Print the numbers before and after, with deltas.
//
// The benchmark uses the fixed prompts in tools/reply_prompts.txt, a fixed
// cognitive field and fixed per-prompt seeds, so the same model gives the same
// numbers. Every prompt is answered `runs` times (default 3) and the numbers
// are the mean over those runs.
//
// Options:
//   --prompts FILE  prompt file (default tools/reply_prompts.txt)
//   --model FILE    decoder weights (default model/palm.bin)
//   --runs N        replies per prompt (default 3)
//   --save FILE     write the measurements to FILE
//   --compare FILE  read FILE and print before/after deltas
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "corpus_boot.h"
#include "iris_language.h"
#include "palm.h"
#include "palm_bridge.h"
#include "semantic_web.h"

namespace {

const char* const kPromptsPath = "tools/reply_prompts.txt";
const char* const kModelPath = "model/palm.bin";

struct PromptRow {
    std::string prompt;
    std::string reply0;      // the reply of the first seed
    double coverage = 0.0;   // share of prompt words the reply names
    double valid = 0.0;      // the kept attempt passed the gate and rules (0/1)
    double subjectFirst = 0.0;  // reply opens on a prompt word (0/1)
    double linkSecond = 0.0; // definition prompts: linking verb after subject
    double length = 0.0;     // reply length in words
    double lp = 0.0;         // decoder confidence over its tokens (0..1)
    double grounding = 0.0;  // share of content words the web grounds
    double coherence = 0.0;  // share of content words tied to the topic
    double quality = 0.0;    // the bridge's score for the kept attempt
    bool definition = false;
};

struct Means {
    double coverage = 0.0, valid = 0.0, subjectFirst = 0.0, linkSecond = 0.0;
    double length = 0.0, lp = 0.0, grounding = 0.0, coherence = 0.0, quality = 0.0;
    int linkPrompts = 0;
};

std::vector<std::string> alphaWords(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    for (unsigned char c : text) {
        if (std::isalnum(c) || c == '\'') {
            cur.push_back((char)std::tolower(c));
        } else if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

const std::unordered_set<std::string>& functionWords() {
    static const std::unordered_set<std::string> s = {
        "a", "an", "the", "what", "who", "why", "how", "when", "where", "is", "are",
        "was", "were", "do", "does", "did", "tell", "me", "about", "of", "to", "in",
        "on", "at", "for", "and", "or", "with", "by", "from", "can", "could",
        "should", "would", "will"
    };
    return s;
}

std::unordered_set<std::string> promptContent(const std::string& prompt) {
    std::unordered_set<std::string> out;
    for (const auto& w : alphaWords(prompt)) {
        if (w.size() > 1 && !functionWords().count(w)) out.insert(w);
    }
    return out;
}

bool isDefinitionPrompt(const std::string& prompt) {
    const auto w = alphaWords(prompt);
    return w.size() >= 2 && (w[0] == "what" || w[0] == "who") &&
           (w[1] == "is" || w[1] == "are" || w[1] == "was" || w[1] == "were");
}

bool isLinkVerb(const std::string& w) {
    static const std::unordered_set<std::string> link = {
        "is", "are", "was", "were", "has", "have", "had", "can", "will", "may",
        "means", "lives"
    };
    return link.count(w) != 0;
}

Means meansOf(const std::vector<PromptRow>& rows) {
    Means m;
    if (rows.empty()) return m;
    double linkSum = 0.0;
    for (const auto& r : rows) {
        m.coverage += r.coverage;
        m.valid += r.valid;
        m.subjectFirst += r.subjectFirst;
        m.length += r.length;
        m.lp += r.lp;
        m.grounding += r.grounding;
        m.coherence += r.coherence;
        m.quality += r.quality;
        if (r.definition) {
            ++m.linkPrompts;
            linkSum += r.linkSecond;
        }
    }
    const double n = (double)rows.size();
    m.coverage /= n;
    m.valid /= n;
    m.subjectFirst /= n;
    m.length /= n;
    m.lp /= n;
    m.grounding /= n;
    m.coherence /= n;
    m.quality /= n;
    m.linkSecond = m.linkPrompts > 0 ? linkSum / (double)m.linkPrompts : 0.0;
    return m;
}

bool readPrompts(const std::string& path, std::vector<std::string>& out) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        std::size_t a = 0;
        while (a < line.size() && line[a] == ' ') ++a;
        line = line.substr(a);
        if (line.empty() || line[0] == '#') continue;
        out.push_back(line);
    }
    return !out.empty();
}

std::map<std::string, std::string> parseKeyValues(const std::string& line) {
    std::map<std::string, std::string> kv;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, '\t')) {
        const std::size_t eq = item.find('=');
        if (eq == std::string::npos) continue;
        kv[item.substr(0, eq)] = item.substr(eq + 1);
    }
    return kv;
}

double toDouble(const std::map<std::string, std::string>& kv, const std::string& key) {
    const auto it = kv.find(key);
    if (it == kv.end()) return 0.0;
    return std::atof(it->second.c_str());
}

void printMeansLine(const Means& m) {
    std::printf("mean: coverage=%.3f valid=%.3f subject_first=%.3f link_second=%.3f "
                "length=%.2f lp=%.3f grounding=%.3f coherence=%.3f quality=%.3f "
                "(link prompts=%d)\n",
                m.coverage, m.valid, m.subjectFirst, m.linkSecond, m.length, m.lp,
                m.grounding, m.coherence, m.quality, m.linkPrompts);
}

bool saveRun(const std::string& path, const std::string& modelPath, long long steps,
             double loss, int vocab, int runs, const std::vector<PromptRow>& rows) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    const Means m = meansOf(rows);
    f << "# reply_bench results (tab separated). Use --compare FILE to see deltas.\n";
    f << "# meta: model, steps, loss, vocab, prompts, runs\n";
    f << "# mean: coverage valid subject_first link_second link_prompts length lp "
         "grounding quality coherence\n";
    f << "# prompt: index coverage valid subject_first link_second length lp grounding "
         "quality reply0 prompt coherence\n";
    char buf[512];
    std::snprintf(buf, sizeof(buf), "meta\tmodel=%s\tsteps=%lld\tloss=%.4f\tvocab=%d\tprompts=%zu\truns=%d\n",
                  modelPath.c_str(), steps, loss, vocab, rows.size(), runs);
    f << buf;
    std::snprintf(buf, sizeof(buf),
                  "mean\tcoverage=%.4f\tvalid=%.4f\tsubject_first=%.4f\tlink_second=%.4f\t"
                  "link_prompts=%d\tlength=%.4f\tlp=%.4f\tgrounding=%.4f\tquality=%.4f\t"
                  "coherence=%.4f\n",
                  m.coverage, m.valid, m.subjectFirst, m.linkSecond, m.linkPrompts, m.length,
                  m.lp, m.grounding, m.quality, m.coherence);
    f << buf;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        std::snprintf(buf, sizeof(buf),
                      "prompt\t%zu\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t",
                      i + 1, r.coverage, r.valid, r.subjectFirst, r.linkSecond, r.length,
                      r.lp, r.grounding, r.quality);
        f << buf << r.reply0 << '\t' << r.prompt << '\t' << r.coherence << '\n';
    }
    return (bool)f;
}

bool compareRun(const std::string& path, long long curSteps, double curLoss,
                const Means& cur, const std::vector<PromptRow>& rows) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "reply bench: cannot read %s\n", path.c_str());
        return false;
    }
    std::map<std::string, std::string> baseMeta, curMeta;
    std::map<std::string, double> baseMean;
    struct BaseRow {
        double coverage = 0.0, valid = 0.0, linkSecond = 0.0, quality = 0.0;
        double coherence = 0.0;
        bool hasCoherence = false;
    };
    std::vector<BaseRow> baseRows;
    std::vector<std::string> basePrompts;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const std::size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        const std::string tag = line.substr(0, tab);
        const std::string rest = line.substr(tab + 1);
        if (tag == "meta") {
            baseMeta = parseKeyValues(line);
        } else if (tag == "mean") {
            const auto kv = parseKeyValues(line);
            for (const auto& [k, v] : kv) baseMean[k] = std::atof(v.c_str());
        } else if (tag == "prompt") {
            std::vector<std::string> cols;
            std::stringstream ss(line);
            std::string item;
            while (std::getline(ss, item, '\t')) cols.push_back(item);
            if (cols.size() < 12) continue;
            BaseRow br;
            br.coverage = std::atof(cols[2].c_str());
            br.valid = std::atof(cols[3].c_str());
            br.linkSecond = std::atof(cols[5].c_str());
            br.quality = std::atof(cols[9].c_str());
            if (cols.size() >= 13) {
                br.coherence = std::atof(cols[12].c_str());
                br.hasCoherence = true;
            }
            baseRows.push_back(br);
            basePrompts.push_back(cols[11]);
        }
    }
    if (baseMean.empty()) {
        std::fprintf(stderr, "reply bench: %s has no mean line\n", path.c_str());
        return false;
    }
    std::string baseSteps = "?";
    auto sit = baseMeta.find("steps");
    if (sit != baseMeta.end()) baseSteps = sit->second;
    std::string baseLoss = "?";
    auto lit = baseMeta.find("loss");
    if (lit != baseMeta.end()) baseLoss = lit->second;
    std::printf("compare %s (steps %s, loss %s) -> this run (steps %lld, loss %.3f)\n",
                path.c_str(), baseSteps.c_str(), baseLoss.c_str(), curSteps, curLoss);
    if (sit != baseMeta.end() && std::atoll(baseSteps.c_str()) != curSteps) {
        std::printf("note: the model differs (steps %s -> %lld); compare loop changes with "
                    "the same model\n", baseSteps.c_str(), curSteps);
    }

    const Means m = cur;
    const double curVals[] = {m.coverage, m.valid, m.subjectFirst, m.linkSecond,
                              m.length, m.lp, m.grounding, m.quality, m.coherence};
    const char* keys[] = {"coverage", "valid", "subject_first", "link_second",
                          "length", "lp", "grounding", "quality", "coherence"};
    const double baseLinkPrompts = baseMean.count("link_prompts") ? baseMean["link_prompts"] : 1.0;
    std::printf("%-14s %9s %9s %9s\n", "metric", "before", "after", "delta");
    for (int k = 0; k < 9; ++k) {
        const auto it = baseMean.find(keys[k]);
        if (it == baseMean.end()) {
            std::printf("%-14s %9s %9.3f %9s\n", keys[k], "-", curVals[k], "n/a");
            continue;
        }
        if (std::string(keys[k]) == "link_second" &&
            (m.linkPrompts == 0 || baseLinkPrompts == 0.0)) {
            std::printf("%-14s %9s %9s %9s\n", keys[k], "-", "-", "n/a");
            continue;
        }
        const double before = it->second;
        const double after = curVals[k];
        std::printf("%-14s %9.3f %9.3f %+9.3f\n", keys[k], before, after, after - before);
    }

    const std::size_t n = std::min(baseRows.size(), rows.size());
    bool anyPrompt = false;
    for (std::size_t i = 0; i < n; ++i) {
        const BaseRow& b = baseRows[i];
        const PromptRow& r = rows[i];
        const bool linkChanged = r.definition && std::fabs(b.linkSecond - r.linkSecond) > 0.0005;
        const bool cohChanged = b.hasCoherence && std::fabs(b.coherence - r.coherence) > 0.0005;
        if (std::fabs(b.coverage - r.coverage) <= 0.0005 &&
            std::fabs(b.valid - r.valid) <= 0.0005 &&
            std::fabs(b.quality - r.quality) <= 0.0005 && !linkChanged && !cohChanged)
            continue;
        if (!anyPrompt) {
            std::printf("\nprompt changes (mean over runs):\n");
            anyPrompt = true;
        }
        std::printf("  %2zu %-34s coverage %.2f -> %.2f  valid %.2f -> %.2f  quality %.3f -> %.3f",
                    i + 1, (i < basePrompts.size() ? basePrompts[i] : r.prompt).c_str(),
                    b.coverage, r.coverage, b.valid, r.valid, b.quality, r.quality);
        if (r.definition)
            std::printf("  link %.2f -> %.2f", b.linkSecond, r.linkSecond);
        if (b.hasCoherence)
            std::printf("  coherence %.2f -> %.2f", b.coherence, r.coherence);
        std::printf("\n");
    }
    if (!anyPrompt) std::printf("\nno prompt-level change.\n");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string promptsPath = kPromptsPath;
    std::string modelPath = kModelPath;
    std::string savePath, comparePath;
    int runs = 3;
    iris::palmbridge::Tuning tune;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--prompts" && i + 1 < argc) promptsPath = argv[++i];
        else if (a == "--model" && i + 1 < argc) modelPath = argv[++i];
        else if (a == "--runs" && i + 1 < argc) runs = std::max(1, std::atoi(argv[++i]));
        else if (a == "--save" && i + 1 < argc) savePath = argv[++i];
        else if (a == "--compare" && i + 1 < argc) comparePath = argv[++i];
        else if (a == "--coh" && i + 1 < argc) tune.coherencePenalty = std::atof(argv[++i]);
        else if (a == "--hard" && i + 1 < argc) tune.coherenceHard = std::atoi(argv[++i]) != 0;
        else if (a == "--glue" && i + 1 < argc) tune.glueRepeatPenalty = std::atof(argv[++i]);
        else if (a == "--fourgram" && i + 1 < argc) tune.fourgramPenalty = std::atof(argv[++i]);
        else if (a == "--lookback" && i + 1 < argc) tune.lookback = std::atof(argv[++i]);
        else if (a == "--lb-threshold" && i + 1 < argc)
            tune.lookbackThreshold = std::atof(argv[++i]);
        else {
            std::fprintf(stderr,
                         "usage: reply_bench [--prompts FILE] [--model FILE] [--runs N] "
                         "[--save FILE] [--compare FILE] [--coh X] [--hard 0|1] "
                         "[--glue X] [--fourgram X] [--lookback X] [--lb-threshold X]\n");
            return 2;
        }
    }
    iris::palmbridge::setTuning(tune);
    std::printf("reply bench: tuning coh=%.2f hard=%d glue=%.2f fourgram=%.2f lookback=%.2f "
                "lb_threshold=%.2f\n",
                tune.coherencePenalty, (int)tune.coherenceHard, tune.glueRepeatPenalty,
                tune.fourgramPenalty, tune.lookback, tune.lookbackThreshold);

    std::vector<std::string> prompts;
    if (!readPrompts(promptsPath, prompts)) {
        std::fprintf(stderr, "reply bench: no prompts in %s\n", promptsPath.c_str());
        return 1;
    }

    // The same corpus, web, field and percept as tools/bridge_check.cpp.
    auto sentences = iris::corpus::trainingSentences([](const std::string&) {});
    try {
        iris::semweb::Web::get().build(sentences, [](const std::string&) {});
    } catch (...) {}
    if (!iris::palm::Model::get().load(modelPath)) {
        std::fprintf(stderr, "reply bench: cannot load decoder %s\n", modelPath.c_str());
        return 1;
    }
    const auto ms = iris::palm::Model::get().stats();
    std::printf("reply bench: prompts=%zu runs=%d model=%s steps=%lld loss=%.3f vocab=%d\n",
                prompts.size(), runs, modelPath.c_str(), ms.steps, ms.loss, ms.vocab);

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

    std::vector<PromptRow> rows;
    rows.reserve(prompts.size());
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        const std::string& q = prompts[i];
        PromptRow row;
        row.prompt = q;
        row.definition = isDefinitionPrompt(q);
        const auto content = promptContent(q);
        double sumCov = 0.0, sumValid = 0.0, sumFirst = 0.0, sumLink = 0.0;
        double sumLen = 0.0, sumLp = 0.0, sumGround = 0.0, sumCoh = 0.0, sumQuality = 0.0;
        for (int r = 0; r < runs; ++r) {
            const std::uint64_t seed = 0x5EED000000000000ULL +
                                       (std::uint64_t)i * 1000003ULL +
                                       (std::uint64_t)r * 7919ULL + 1ULL;
            const std::string text = iris::palmbridge::reply(q, f, p, seed);
            const auto st = iris::palmbridge::stats();
            const auto words = alphaWords(text);
            if (r == 0) row.reply0 = text;
            sumCov += st.last_coverage;
            sumValid += st.last_valid ? 1.0 : 0.0;
            sumLp += st.last_lp;
            sumGround += st.last_grounding;
            sumCoh += st.last_coherence;
            sumQuality += st.last_quality;
            sumLen += (double)words.size();
            if (!words.empty() && content.count(words.front())) sumFirst += 1.0;
            if (row.definition && words.size() >= 2 && isLinkVerb(words[1])) sumLink += 1.0;
        }
        const double n = (double)runs;
        row.coverage = sumCov / n;
        row.valid = sumValid / n;
        row.subjectFirst = sumFirst / n;
        row.linkSecond = row.definition ? sumLink / n : 0.0;
        row.length = sumLen / n;
        row.lp = sumLp / n;
        row.grounding = sumGround / n;
        row.coherence = sumCoh / n;
        row.quality = sumQuality / n;
        rows.push_back(row);

        char linkBuf[16];
        std::snprintf(linkBuf, sizeof(linkBuf), "%.2f", row.linkSecond);
        std::printf("%2zu. %-34s cov %.2f valid %.2f first %.2f link %s len %4.1f "
                    "lp %.2f ground %.2f coh %.2f q %.2f\n",
                    i + 1, q.c_str(), row.coverage, row.valid, row.subjectFirst,
                    row.definition ? linkBuf : "n/a", row.length, row.lp, row.grounding,
                    row.coherence, row.quality);
        std::printf("    %s\n", row.reply0.empty() ? "(empty)" : row.reply0.c_str());
    }
    const Means m = meansOf(rows);
    std::printf("\n");
    printMeansLine(m);
    {
        const auto ps = iris::palmbridge::stats();
        std::printf("scan: preloaded=%zu tokens=%zu web_grounded=%zu headspace_grounded=%zu\n",
                    ps.preloaded_tokens, ps.scan_tokens, ps.scan_web_grounded,
                    ps.scan_headspace_grounded);
    }

    if (!savePath.empty()) {
        if (!saveRun(savePath, modelPath, ms.steps, ms.loss, ms.vocab, runs, rows)) {
            std::fprintf(stderr, "reply bench: cannot write %s\n", savePath.c_str());
            return 1;
        }
        std::printf("saved %s\n", savePath.c_str());
    }
    if (!comparePath.empty()) {
        std::printf("\n");
        if (!compareRun(comparePath, ms.steps, ms.loss, m, rows)) return 1;
    }
    return 0;
}
