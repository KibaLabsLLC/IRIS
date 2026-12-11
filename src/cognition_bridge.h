// cognition_bridge.h — the link between the cognitive substrate and language
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// The substrate (integrated information, the global workspace, qualia, working
// memory, goals, the self-model, the emotional and motivational drives, the
// world model) is read into one field before a reply. The language core reads
// that field in every pathway: the aim, the plan length, the number of
// attempts, the sampling temperature, the number of input words it chases, the
// transformer weight and the weight of the input's own words.
//
// After the reply, the effect is written back: the words enter working memory,
// the reply becomes a quale, feeling, goals, the world model, the self-model,
// the drives and the emotional state all move. No pathway is one-way.
#ifndef IRIS_COGNITION_BRIDGE_H
#define IRIS_COGNITION_BRIDGE_H

#include <string>

#include "iris_language.h"

namespace iris {
namespace cognition {

// Read the live substrate into one field. Thread-safe.
CognitiveField read();

// Write a reply back into the substrate. Thread-safe.
void commit(const ReplyEffect& effect);

// One line that reports the field, for the screen and the API.
std::string report(const CognitiveField& field);

}  // namespace cognition
}  // namespace iris

#endif  // IRIS_COGNITION_BRIDGE_H
