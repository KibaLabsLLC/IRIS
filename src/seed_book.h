// seed_book.h - long sentences for the lexicon
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
#ifndef IRIS_SEED_BOOK_H
#define IRIS_SEED_BOOK_H

#include <cstddef>

namespace iris {

// Long sentences from a public-domain text, in the order they appear.
extern const char* const SEED_BOOK[];
extern const std::size_t SEED_BOOK_COUNT;

}  // namespace iris

#endif  // IRIS_SEED_BOOK_H
