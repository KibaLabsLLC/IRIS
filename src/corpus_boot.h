// corpus_boot.h — the text the brain trains on at boot
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// Both corpora are downloaded once into ./corpus: the book that gives the
// lexicon its size, and the modern text that gives it its current words. The
// same text is read as long sentences and handed to the growing brain, which
// trains on it for several epochs before the first reply.
//
// If the network is not there, the built-in corpora are used, so a boot never
// depends on a download.
#ifndef IRIS_CORPUS_BOOT_H
#define IRIS_CORPUS_BOOT_H

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace iris {
namespace corpus {

// Download the two corpora when they are not on disk, then return their long
// sentences, modern text first. At most max_tokens words are returned.
std::vector<std::vector<std::string>> trainingSentences(
    const std::function<void(const std::string&)>& log,
    std::size_t max_tokens = 220000);

}  // namespace corpus
}  // namespace iris

#endif  // IRIS_CORPUS_BOOT_H
