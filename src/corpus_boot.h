// corpus_boot.h — the text the brain trains on at boot
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// The texts are downloaded once into ./corpus: Wikipedia intros for current
// words, Simple English Wikipedia for plain sentences, spoken dialogue from
// CC0 DraCor plays, and public-domain books (including Darwin's book on the
// emotions) for narrative and dialogue. The
// same text is read as long sentences and handed to the growing brain and the
// decoder. If the network is not there, the built-in corpora are used, so a
// boot never depends on a download.
#ifndef IRIS_CORPUS_BOOT_H
#define IRIS_CORPUS_BOOT_H

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace iris {
namespace corpus {

// Words kept for training when the caller gives no budget. The larger budget
// lets every downloaded source take part; see docs/corpus_sources.md.
constexpr std::size_t kDefaultMaxTokens = 1800000;

// Download the corpora when they are not on disk, then return their long
// sentences, modern text first. At most max_tokens words are returned.
std::vector<std::vector<std::string>> trainingSentences(
    const std::function<void(const std::string&)>& log,
    std::size_t max_tokens = kDefaultMaxTokens);

}  // namespace corpus
}  // namespace iris

#endif  // IRIS_CORPUS_BOOT_H
