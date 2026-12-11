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
// One thread owns the substrate: the tick. The tick publishes a finished field,
// and a request reads that snapshot. No request thread ever walks the live
// structures while the tick is writing them.
//
// After the reply, the effect is handed back and the tick applies it: the
// words enter working memory, the reply becomes a quale, feeling, goals, the
// world model, the self-model, the drives and the emotional state all move.
#ifndef IRIS_COGNITION_BRIDGE_H
#define IRIS_COGNITION_BRIDGE_H

#include <string>

#include "iris_language.h"

namespace iris {
namespace cognition {

// The tick thread only: apply the replies that came back since the last call,
// then read the substrate into one field and publish it. Thread-safe.
void publish();

// Any thread: the field the tick published last. Its channels are rescaled
// against their own recent range, so a channel that sits near its ceiling
// still carries information.
CognitiveField snapshot();

// Any thread: hand a reply's effect to the tick. The effect is applied by the
// next publish(), never by the request that made it.
void commit(const ReplyEffect& effect);

// One line that reports the field, for the screen and the API.
std::string report(const CognitiveField& field);

}  // namespace cognition
}  // namespace iris

#endif  // IRIS_COGNITION_BRIDGE_H
