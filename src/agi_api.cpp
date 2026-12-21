#include "agi_api.h"
#include "module_integration.h"
#include "introspection.h"
#include "hyperbrain.h"
#include "self_web.h"
#include "cognition_bridge.h"
#include "palm_bridge.h"
#include "headspace.h"
#include "headspace_ui.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <iomanip>

extern std::string generateResponse(const std::string& input);
extern void sv(const std::string& filename);
extern void ld(const std::string& filename);

AGI_API::AGI_API(int port) : server_(std::make_unique<WebServer>(port)) {
    server_->register_route("POST", "/api/chat", [this](const HttpRequest& req) { return handle_chat(req); });
    server_->register_route("POST", "/api/save", [this](const HttpRequest& req) { return handle_save(req); });
    server_->register_route("POST", "/api/load", [this](const HttpRequest& req) { return handle_load(req); });
    server_->register_route("GET", "/", [this](const HttpRequest& req) { return handle_ui(req); });
    server_->register_route("GET", "/api/headspace", [this](const HttpRequest& req) { return handle_headspace(req); });
    server_->register_route("POST", "/api/headspace", [this](const HttpRequest& req) { return handle_headspace(req); });
}

namespace {

std::string hJsonEscape(const std::string& str) {
    std::ostringstream oss;
    for (char c : str) {
        switch (c) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default: oss << c;
        }
    }
    return oss.str();
}

std::string hNum3(double v) {
    if (!std::isfinite(v)) v = 0.0;
    if (std::fabs(v) < 0.0005) v = 0.0;
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.3f", v);
    return buf;
}

std::string hTokenGroundJson(const std::vector<iris::headspace::TokenGround>& toks) {
    std::ostringstream o;
    o << "[";
    for (std::size_t i = 0; i < toks.size(); ++i) {
        const auto& t = toks[i];
        o << (i ? "," : "") << "{\"word\":\"" << hJsonEscape(t.word) << "\",\"x\":"
          << hNum3(t.x) << ",\"y\":" << hNum3(t.y) << ",\"z\":" << hNum3(t.z)
          << ",\"ground\":" << hNum3(t.ground) << ",\"noise\":" << hNum3(t.noise) << "}";
    }
    o << "]";
    return o.str();
}

// Full headspace state for the 3D client. `overrideTokens` replaces the trail
// with the tokens of the reply that just ran.
std::string hSnapshotJson(const std::vector<iris::headspace::TokenGround>* overrideTokens =
                              nullptr) {
    using namespace iris::headspace;
    const Snapshot s = World::get().snapshot();
    const auto& tokens =
        (overrideTokens && !overrideTokens->empty()) ? *overrideTokens : s.trail;
    std::ostringstream o;
    o << "{\"seed\":" << s.seed << ",\"size\":" << hNum3(s.size) << ",\"grid\":" << s.grid
      << ",\"min\":" << hNum3(s.min_height) << ",\"max\":" << hNum3(s.max_height)
      << ",\"heights\":[";
    for (std::size_t i = 0; i < s.heights.size(); ++i)
        o << (i ? "," : "") << hNum3((double)s.heights[i]);
    o << "],\"player\":{\"x\":" << hNum3(s.player_x) << ",\"z\":" << hNum3(s.player_z) << "}";
    o << ",\"edits\":[";
    for (std::size_t i = 0; i < s.edits.size(); ++i) {
        const auto& e = s.edits[i];
        o << (i ? "," : "") << "{\"x\":" << hNum3(e.x) << ",\"z\":" << hNum3(e.z)
          << ",\"radius\":" << hNum3(e.radius) << ",\"delta\":" << hNum3(e.delta) << "}";
    }
    o << "],\"pins\":[";
    for (std::size_t i = 0; i < s.pins.size(); ++i) {
        const auto& p = s.pins[i];
        o << (i ? "," : "") << "{\"word\":\"" << hJsonEscape(p.word) << "\",\"x\":" << hNum3(p.x)
          << ",\"z\":" << hNum3(p.z) << "}";
    }
    o << "],\"focus\":\"" << hJsonEscape(s.focus) << "\",\"nearby\":[";
    for (std::size_t i = 0; i < s.nearby.size(); ++i) {
        const auto& n = s.nearby[i];
        o << (i ? "," : "") << "{\"word\":\"" << hJsonEscape(n.word) << "\",\"x\":" << hNum3(n.x)
          << ",\"z\":" << hNum3(n.z) << ",\"distance\":" << hNum3(n.distance) << "}";
    }
    o << "],\"focus_words\":[";
    for (std::size_t i = 0; i < s.focus_words.size(); ++i) {
        const auto& f = s.focus_words[i];
        o << (i ? "," : "") << "{\"word\":\"" << hJsonEscape(f.word) << "\",\"weight\":"
          << hNum3(f.weight) << "}";
    }
    o << "],\"trail\":" << hTokenGroundJson(s.trail)
      << ",\"tokens\":" << hTokenGroundJson(tokens) << "}";
    return o.str();
}

std::string jsonStringField(const std::string& body, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    std::size_t p = body.find(pat);
    if (p == std::string::npos) return std::string();
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return std::string();
    ++p;
    while (p < body.size() && std::isspace((unsigned char)body[p])) ++p;
    if (p >= body.size() || body[p] != '"') return std::string();
    ++p;
    std::string out;
    while (p < body.size() && body[p] != '"') {
        if (body[p] == '\\' && p + 1 < body.size()) {
            ++p;
            if (body[p] == 'n') out.push_back('\n');
            else if (body[p] == 't') out.push_back('\t');
            else out.push_back(body[p]);
        } else {
            out.push_back(body[p]);
        }
        ++p;
    }
    return out;
}

double jsonNumberField(const std::string& body, const std::string& key, double def) {
    const std::string pat = "\"" + key + "\"";
    std::size_t p = body.find(pat);
    if (p == std::string::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < body.size() && std::isspace((unsigned char)body[p])) ++p;
    if (p >= body.size()) return def;
    char* end = nullptr;
    const double v = std::strtod(body.c_str() + p, &end);
    if (end == body.c_str() + p || !std::isfinite(v)) return def;
    return v;
}

}  // namespace

AGI_API::~AGI_API() { stop(); }
void AGI_API::start() { server_->start(); }
void AGI_API::stop() { server_->stop(); }

std::string AGI_API::json_escape(const std::string& str) {
    std::ostringstream oss;
    for (char c : str) {
        switch (c) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default: oss << c;
        }
    }
    return oss.str();
}

std::string AGI_API::sanitize_output(const std::string& raw) {
    std::string cleaned = raw;
    
    // Remove system markers
    size_t pos = 0;
    while ((pos = cleaned.find("[I.R.I.S]:", pos)) != std::string::npos) {
        cleaned.erase(pos, 8);
    }
    while ((pos = cleaned.find("[I.R.I.S]", pos)) != std::string::npos) {
        cleaned.erase(pos, 7);
    }
    
    // Remove sentiment markers
    const std::string markers[] = {"[positive]", "[negative]", "[neutral]",
                                   "[I.R.I.S]", "[I.R.I.S]:"};
    for (const auto& marker : markers) {
        pos = 0;
        while ((pos = cleaned.find(marker, pos)) != std::string::npos) {
            cleaned.erase(pos, marker.length());
        }
    }
    
    // Trim whitespace
    cleaned.erase(0, cleaned.find_first_not_of(" \t\n\r"));
    cleaned.erase(cleaned.find_last_not_of(" \t\n\r") + 1);
    
    // Fix common grammar issues
    if (!cleaned.empty()) {
        // Capitalize first letter
        cleaned[0] = std::toupper(cleaned[0]);
        
        // Add period if missing
        char last = cleaned.back();
        if (last != '.' && last != '!' && last != '?') {
            cleaned += '.';
        }
        
        // Fix double spaces
        pos = 0;
        while ((pos = cleaned.find("  ", pos)) != std::string::npos) {
            cleaned.replace(pos, 2, " ");
        }
        
        // Fix space before punctuation
        pos = 0;
        while ((pos = cleaned.find(" .", pos)) != std::string::npos) {
            cleaned.erase(pos, 1);
        }
        pos = 0;
        while ((pos = cleaned.find(" ,", pos)) != std::string::npos) {
            cleaned.erase(pos, 1);
        }
        pos = 0;
        while ((pos = cleaned.find(" !", pos)) != std::string::npos) {
            cleaned.erase(pos, 1);
        }
        pos = 0;
        while ((pos = cleaned.find(" ?", pos)) != std::string::npos) {
            cleaned.erase(pos, 1);
        }
    }
    
    return cleaned;
}

HttpResponse AGI_API::handle_chat(const HttpRequest& req) {
    HttpResponse resp;
    resp.status_code = 200;
    
    std::string message;
    size_t msg_pos = req.body.find("\"message\":");
    if (msg_pos != std::string::npos) {
        size_t start = req.body.find('"', msg_pos + 10) + 1;
        size_t end = req.body.find('"', start);
        message = req.body.substr(start, end - start);
    }
    
    try {
        std::string raw_response = generateResponse(message);
        std::string sanitized = sanitize_output(raw_response);
        
        const iris::BrainStats bs = iris::HyperBrain::get().stats();
        const iris::CognitiveField fld = iris::cognition::snapshot();
        const iris::ReplyEffect eff = iris::language().lastEffect();
        const iris::palmbridge::Stats ps = iris::palmbridge::stats();
        std::ostringstream thought;
        thought << "[";
        for (std::size_t i = 0; i < ps.last_thought.size(); ++i) {
            if (i) thought << ",";
            thought << "{\"step\":\"" << json_escape(ps.last_thought[i].step)
                    << "\",\"note\":\"" << json_escape(ps.last_thought[i].note) << "\"}";
        }
        thought << "]";
        std::ostringstream palm;
        palm << "{\"ready\":" << (ps.ready ? "true" : "false")
             << ",\"vocab\":" << ps.vocab
             << ",\"params\":" << ps.params
             << ",\"loss\":" << std::fixed << std::setprecision(3) << ps.loss
             << ",\"steps\":" << ps.steps
             << ",\"attempts\":" << ps.last_attempts
             << ",\"quality\":" << std::fixed << std::setprecision(3) << ps.last_quality
             << ",\"valid\":" << (ps.last_valid ? "true" : "false")
             << ",\"lp\":" << ps.last_lp
             << ",\"coverage\":" << ps.last_coverage
             << ",\"grounding\":" << ps.last_grounding
             << ",\"coherence\":" << ps.last_coherence
             << ",\"grammar\":" << ps.last_grammar
             << ",\"violations\":" << ps.last_violations
             << ",\"web_nodes\":" << ps.web_nodes
             << ",\"web_edges\":" << ps.web_edges
             << ",\"web_triples\":" << ps.web_triples
             << ",\"derived\":[";
        for (std::size_t i = 0; i < ps.last_derived.size(); ++i)
            palm << (i ? "," : "") << "\"" << json_escape(ps.last_derived[i]) << "\"";
        palm << "],\"relation_tokens\":[";
        for (std::size_t i = 0; i < ps.last_relation_tokens.size(); ++i)
            palm << (i ? "," : "") << "\"" << json_escape(ps.last_relation_tokens[i]) << "\"";
        palm << "],\"tree_search\":" << (ps.last_tree_search ? "true" : "false")
             << ",\"tree\":[";
        for (std::size_t i = 0; i < ps.last_tree.size(); ++i)
            palm << (i ? "," : "") << "\"" << json_escape(ps.last_tree[i]) << "\"";
        palm << "],\"preloaded\":" << ps.preloaded_tokens
             << ",\"scan\":" << ps.scan_tokens
             << ",\"scan_web_grounded\":" << ps.scan_web_grounded
             << ",\"scan_headspace_grounded\":" << ps.scan_headspace_grounded
             << ",\"thought\":" << thought.str()
             << ",\"trace\":\"" << json_escape(ps.last_trace) << "\"}";
        std::ostringstream oss;
        oss << "{\"status\":\"ok\",\"response\":\"" << json_escape(sanitized)
            << "\",\"self\":\"" << json_escape(iris::Observer::get().stateReport())
            << "\",\"thought\":" << thought.str()
            << ",\"reason\":\"" << json_escape(iris::language().lastReasoningSummary())
            << "\",\"plan\":\"" << json_escape(iris::language().lastPlan())
            << "\",\"field\":{\"valid\":" << (fld.valid ? "true" : "false")
            << ",\"valence\":" << fld.valence << ",\"arousal\":" << fld.arousal
            << ",\"phi\":" << fld.phi << ",\"attention\":" << fld.attention
            << ",\"workspace\":" << fld.workspace << ",\"qualia\":" << fld.qualia
            << ",\"certainty\":" << fld.certainty << ",\"goal\":" << fld.goal
            << ",\"trust\":" << fld.trust << ",\"memory\":" << fld.memory
            << ",\"prediction_error\":" << fld.prediction_error
            << ",\"curiosity\":" << fld.curiosity
            << ",\"dominance\":" << fld.dominance
            << ",\"anchors\":" << fld.anchors.size() << "}"
            << ",\"effect\":{\"quality\":" << eff.quality
            << ",\"coverage\":" << eff.coverage << ",\"flow\":" << eff.flow
            << ",\"temperature\":" << eff.temperature
            << ",\"attempts\":" << eff.attempts
            << ",\"words\":" << eff.words.size() << "}"
            << ",\"web\":{\"nodes\":" << iris::SelfWeb::get().nodeCount()
            << ",\"links\":" << iris::SelfWeb::get().linkCount()
            << ",\"self_gain\":" << iris::SelfWeb::get().selfGain()
            << ",\"self\":\"" << json_escape(iris::SelfWeb::get().report()) << "\"}"
            << ",\"brain\":{\"nodes\":" << bs.nodes
            << ",\"synapses\":" << bs.synapses
            << ",\"domains\":" << bs.domains
            << ",\"tokens\":" << bs.tokens
            << ",\"epochs\":" << bs.epochs
            << ",\"positions\":" << bs.positions
            << ",\"loss\":" << bs.loss
            << ",\"seconds\":" << bs.seconds
            << ",\"embed_dim\":" << iris::SEM_DIM
            << ",\"context_window\":" << iris::CONTEXT_WINDOW << "}"
            << ",\"palm\":" << palm.str()
            << ",\"headspace\":" << hSnapshotJson(&ps.last_grounded)
            << "}";
        resp.body = oss.str();
    } catch (const std::exception& e) {
        resp.body = "{\"status\":\"error\",\"message\":\"" + json_escape(e.what()) + "\"}";
        resp.status_code = 500;
    }
    return resp;
}

HttpResponse AGI_API::handle_save(const HttpRequest&) {
    HttpResponse resp;
    resp.status_code = 200;
    try {
        sv("state.dat");
        resp.body = "{\"status\":\"saved\"}";
    } catch (const std::exception& e) {
        resp.status_code = 500;
        resp.body = "{\"status\":\"error\",\"message\":\"" + json_escape(e.what()) + "\"}";
    }
    return resp;
}

HttpResponse AGI_API::handle_load(const HttpRequest&) {
    HttpResponse resp;
    resp.status_code = 200;
    try {
        ld("state.dat");
        resp.body = "{\"status\":\"loaded\"}";
    } catch (const std::exception& e) {
        resp.status_code = 500;
        resp.body = "{\"status\":\"error\",\"message\":\"" + json_escape(e.what()) + "\"}";
    }
    return resp;
}

HttpResponse AGI_API::handle_headspace(const HttpRequest& req) {
    HttpResponse resp;
    resp.status_code = 200;
    resp.headers["Content-Type"] = "application/json; charset=utf-8";
    try {
        if (req.method == "POST") {
            using namespace iris::headspace;
            World& w = World::get();
            const std::string action = jsonStringField(req.body, "action");
            if (action == "move") {
                w.moveTo(jsonNumberField(req.body, "x", 0.0), jsonNumberField(req.body, "z", 0.0));
            } else if (action == "terraform") {
                w.terraform(jsonNumberField(req.body, "x", 0.0), jsonNumberField(req.body, "z", 0.0),
                            jsonNumberField(req.body, "radius", 3.0),
                            jsonNumberField(req.body, "delta", 1.0));
            } else if (action == "pin") {
                const Snapshot before = w.snapshot();
                w.pin(jsonStringField(req.body, "word"), jsonNumberField(req.body, "x", before.player_x),
                      jsonNumberField(req.body, "z", before.player_z));
            } else if (action == "focus") {
                w.focus(jsonStringField(req.body, "word"));
            } else if (action == "reset") {
                w.reset();
            }
        }
        resp.body = hSnapshotJson();
    } catch (const std::exception& e) {
        resp.status_code = 500;
        resp.body = "{\"status\":\"error\",\"message\":\"" + json_escape(e.what()) + "\"}";
    }
    return resp;
}

HttpResponse AGI_API::handle_ui(const HttpRequest&) {
    HttpResponse resp;
    resp.status_code = 200;
    resp.headers["Content-Type"] = "text/html; charset=utf-8";
    resp.body = iris_ui::page();
    return resp;
}
