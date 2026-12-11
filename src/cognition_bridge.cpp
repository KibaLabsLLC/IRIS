// cognition_bridge.cpp — publish the substrate, hand the reply back
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
#include "cognition_bridge.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <utility>
#include <vector>

#include "state.h"

// Defined in main.cpp by the HB-RXR1 engine.
namespace HB_RXR1 {
extern double aro_in;
}

namespace iris {
namespace cognition {
namespace {

std::mutex bridge_mutex;

// The field the tick built last, and the replies waiting for it.
CognitiveField g_snapshot;
bool g_have_snapshot = false;
std::vector<ReplyEffect> g_pending;

double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

double clampSigned(double v) { return v < -1.0 ? -1.0 : (v > 1.0 ? 1.0 : v); }

// Rescale one channel around the value it is meaningful at.
//
// Most channels of the substrate live in a narrow band near their ceiling:
// certainty moves between 0.968 and 0.985, integration stays at 0.99. A plain
// copy of the raw number puts every gain at the same place near 1, so the
// gains stop telling the language anything and every reply is chosen the same
// way. Each channel is therefore centred on the value it is meaningful at and
// stretched by the band it moves in, so 0.968 and 0.985 are as far apart as
// 0.3 and 0.7. The output keeps headroom at both ends, so a channel that moves
// a lot never pins a gain at 0 or 1.
double stretch(double raw, double centre, double width) {
    const double x = clamp01(raw);
    return clamp01(0.5 + 0.5 * std::tanh((x - centre) / std::max(0.005, width)));
}

// The strength of the experience the system is holding right now.
double qualiaStrength() {
    if (!consciousness.active_qualia.empty()) {
        double sum = 0.0;
        for (const Qualia& q : consciousness.active_qualia) sum += clamp01(q.intensity);
        return sum / (double)consciousness.active_qualia.size();
    }
    if (!WM.conscious_buffer.empty()) {
        double sum = 0.0;
        for (const Qualia& q : WM.conscious_buffer) sum += clamp01(q.intensity);
        return sum / (double)WM.conscious_buffer.size();
    }
    return 0.0;
}

// The strongest unfinished goal, as a pressure in [0, 1].
double goalPressure() {
    double best = 0.0;
    for (const auto& kv : goal_system) {
        const double p = clamp01(kv.second.priority) * (1.0 - clamp01(kv.second.progress));
        best = std::max(best, p);
    }
    for (const auto& kv : S.goal_hierarchy) {
        const double p = clamp01(kv.second.priority) * (1.0 - clamp01(kv.second.progress));
        best = std::max(best, p);
    }
    return best;
}

bool wordlike(const std::string& w) {
    if (w.size() < 2 || w.size() > 24) return false;
    for (char c : w)
        if (!std::isalpha((unsigned char)c)) return false;
    return true;
}

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// Read the live substrate into one field. The caller holds bridge_mutex.
void buildLocked(CognitiveField& f) {
    f = CognitiveField{};

    const double wm_load =
        WM.capacity > 0
            ? clamp01(((double)WM.active_tokens.size() + (double)WM.active_concepts.size()) /
                      (2.0 * (double)WM.capacity))
            : 0.0;

    const double raw_workspace =
        0.55 * clamp01(consciousness.global_workspace_capacity) + 0.45 * wm_load;
    const double raw_certainty =
        0.5 * clamp01(S.metacognition.confidence_calibration) +
        0.5 * (1.0 - clamp01(S.metacognition.uncertainty_estimation));
    const double raw_trust =
        0.5 * clamp01(S.metacognition.self_awareness_level) +
        0.5 * clamp01(S.metacognition.confidence_calibration);
    const double raw_memory =
        0.5 * wm_load + 0.5 * clamp01((double)S.episodic_memory.size() / 256.0);
    const double raw_error =
        clamp01(world_model.prediction_error + S.learning_signal.prediction_error);

    // Integration is one number pinned near its ceiling, so the field reads
    // the live binding as well: how much the workspace holds and how strong
    // the current experience is. Those do move, and they are what integration
    // means here.
    const double raw_phi = clamp01(0.45 * clamp01(consciousness.phi_value) +
                                   0.35 * wm_load + 0.20 * qualiaStrength());

    // Feeling keeps its sign; every other channel is rescaled around the value
    // it is meaningful at, by the band it actually moves in.
    f.valence = clampSigned(S.current_valence);
    f.arousal = stretch(HB_RXR1::aro_in, 0.10, 0.10);
    f.phi = stretch(raw_phi, 0.72, 0.10);
    f.attention = stretch(S.attention_focus, 0.95, 0.15);
    f.workspace = stretch(raw_workspace, 0.55, 0.15);
    f.qualia = stretch(qualiaStrength(), 0.85, 0.08);
    f.certainty = stretch(raw_certainty, 0.95, 0.04);
    f.goal = stretch(goalPressure(), 0.75, 0.07);
    f.trust = stretch(raw_trust, 0.95, 0.04);
    f.memory = stretch(raw_memory, 0.20, 0.15);
    f.prediction_error = stretch(raw_error, 0.12, 0.04);
    f.curiosity = stretch(S.learning_signal.curiosity_bonus, 0.45, 0.06);
    f.dominance = stretch(S.emotional_system.dominance, 0.95, 0.20);

    // What the workspace is holding is what the next sentence can lean on.
    std::vector<std::pair<double, std::string>> live;
    live.reserve(WM.active_tokens.size() + WM.active_concepts.size());
    for (const auto& t : WM.active_tokens)
        if (wordlike(t.first)) live.emplace_back(t.second, lower(t.first));
    for (const auto& c : WM.active_concepts)
        if (wordlike(c.first)) live.emplace_back(c.second, lower(c.first));
    std::sort(live.begin(), live.end(),
              [](const std::pair<double, std::string>& a,
                 const std::pair<double, std::string>& b) { return a.first > b.first; });
    for (const auto& e : live) {
        if (f.anchors.size() >= 8) break;
        if (std::find(f.anchors.begin(), f.anchors.end(), e.second) == f.anchors.end())
            f.anchors.push_back(e.second);
    }

    f.valid = true;
}

// Write one reply back into the substrate. The caller holds bridge_mutex.
void applyLocked(const ReplyEffect& e) {
    // 1. The words just said enter working memory. What was already there
    // fades a little, so the workspace reflects current thought and not the
    // whole hour.
    for (auto& t : WM.active_tokens) t.second *= 0.95;
    for (auto& c : WM.active_concepts) c.second *= 0.95;
    const double salience = clamp01(0.35 + 0.50 * e.quality);
    for (const std::string& w : e.words) {
        if (w.size() < 2) continue;
        WM.add_token(w, salience);
        if (std::find(S.working_memory_tokens.begin(), S.working_memory_tokens.end(), w) ==
            S.working_memory_tokens.end())
            S.working_memory_tokens.push_back(w);
    }
    while ((int)S.working_memory_tokens.size() > WM.capacity)
        S.working_memory_tokens.erase(S.working_memory_tokens.begin());

    // 2. The reply is an experience, so it becomes a quale.
    Qualia q;
    q.valence = clampSigned(S.current_valence + 0.25 * (e.quality - 0.5));
    q.arousal = clamp01(HB_RXR1::aro_in);
    q.intensity = clamp01(0.40 + 0.60 * e.quality);
    q.coherence = clamp01(e.flow);
    q.certainty = clamp01(e.coverage);
    q.persistence = 0.5;
    q.phenomenal_content = e.reply;
    q.emergence_gen = S.g;
    WM.add_qualia(q);
    if (consciousness.active_qualia.size() >= 32)
        consciousness.active_qualia.erase(consciousness.active_qualia.begin());
    consciousness.active_qualia.push_back(q);

    // 3. Feeling moves by how well the reply answered.
    const double reward = (e.quality - 0.5) * (0.5 + 0.5 * e.coverage);
    S.current_valence = clampSigned(S.current_valence + 0.12 * reward);
    S.valence_history.push_back(S.current_valence);
    if (S.valence_history.size() > 128) S.valence_history.erase(S.valence_history.begin());

    // 4. The world model learns which words carry this exchange, and its
    // prediction error falls when the reply flowed well.
    for (const std::string& w : e.prompt_words) {
        if (w.size() < 3) continue;
        double& state = world_model.entity_states[w];
        state = 0.90 * state + 0.10 * clamp01(e.coverage);
    }
    world_model.prediction_error =
        clamp01(0.85 * world_model.prediction_error + 0.15 * (1.0 - clamp01(e.flow)));
    world_model.updates++;

    // 5. An open goal that shares a word with the prompt moves forward.
    for (auto& kv : goal_system) {
        for (const std::string& w : e.prompt_words) {
            if (w.size() < 4) continue;
            if (kv.first.find(w) != std::string::npos) {
                kv.second.progress = clamp01(kv.second.progress + 0.05 * e.coverage);
                break;
            }
        }
    }
    for (auto& kv : S.goal_hierarchy) {
        for (const std::string& w : e.prompt_words) {
            if (w.size() < 4) continue;
            if (kv.first.find(w) != std::string::npos) {
                kv.second.progress = clamp01(kv.second.progress + 0.05 * e.coverage);
                break;
            }
        }
    }

    // 6. The self-model reads its own reply.
    S.metacognition.confidence_calibration =
        clamp01(0.90 * S.metacognition.confidence_calibration + 0.10 * e.quality);
    S.metacognition.cognitive_monitoring =
        clamp01(0.90 * S.metacognition.cognitive_monitoring + 0.10 * e.coverage);
    {
        std::ostringstream note;
        note << "reply: " << e.words.size() << " words, quality " << std::fixed
             << std::setprecision(2) << e.quality << ", coverage " << e.coverage
             << ", flow " << e.flow;
        S.metacognition.self_reflections.push_back(note.str());
        if (S.metacognition.self_reflections.size() > 20)
            S.metacognition.self_reflections.erase(
                S.metacognition.self_reflections.begin());
    }

    // 7. The learning signal and the drives move with it.
    S.learning_signal.reward = 0.90 * S.learning_signal.reward + 0.10 * reward;
    S.learning_signal.curiosity_bonus = clamp01(
        S.learning_signal.curiosity_bonus + 0.04 * (1.0 - clamp01(e.coverage)) - 0.02);
    S.motivational_system.intrinsic_motivation_level =
        clamp01(0.95 * S.motivational_system.intrinsic_motivation_level +
                0.05 * (0.5 + 0.5 * e.quality));
    S.emotional_system.valence =
        0.85 * S.emotional_system.valence + 0.15 * S.current_valence;
    S.emotional_system.arousal =
        0.85 * S.emotional_system.arousal + 0.15 * clamp01(HB_RXR1::aro_in);

    // 8. The cycle is counted, and the self-model's read of itself rises with
    // the quality of what it said.
    consciousness.conscious_cycles++;
    S.metacognitive_awareness =
        clamp01(0.95 * S.metacognitive_awareness + 0.05 * e.quality);
}

}  // namespace

void publish() {
    std::lock_guard<std::mutex> lock(bridge_mutex);

    // A reply made since the last tick changes the substrate now, on the
    // thread that owns it.
    for (const ReplyEffect& e : g_pending) applyLocked(e);
    g_pending.clear();

    buildLocked(g_snapshot);
    g_snapshot.valid = true;
    g_have_snapshot = true;
}

CognitiveField snapshot() {
    std::lock_guard<std::mutex> lock(bridge_mutex);
    if (!g_have_snapshot) return CognitiveField{};  // neutral until the first tick
    return g_snapshot;
}

void commit(const ReplyEffect& e) {
    if (!e.valid) return;
    std::lock_guard<std::mutex> lock(bridge_mutex);
    g_pending.push_back(e);
    if (g_pending.size() > 16) g_pending.erase(g_pending.begin());
}

std::string report(const CognitiveField& f) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << "phi " << f.phi << " valence "
        << f.valence << " arousal " << f.arousal << " attention " << f.attention
        << " workspace " << f.workspace << " qualia " << f.qualia << " goal " << f.goal
        << " trust " << f.trust << " memory " << f.memory << " certainty " << f.certainty;
    return oss.str();
}

}  // namespace cognition
}  // namespace iris
