// headspace.cpp — the 3D Perlin-noise world that grounds every token
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
#include "headspace.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <utility>

namespace iris {
namespace headspace {
namespace {

// Ken Perlin's reference permutation table (256 entries; the classic table
// repeats it twice, which the & 255 masking below does for every lookup).
const int kPerm[256] = {
    151, 160, 137, 91,  90,  15,  131, 13,  201, 95,  96,  53,  194, 233, 7,   225,
    140, 36,  103, 30,  69,  142, 8,   99,  37,  240, 21,  10,  23,  190, 6,   148,
    247, 120, 234, 75,  0,   26,  197, 62,  94,  252, 219, 203, 117, 35,  11,  32,
    57,  177, 33,  88,  237, 149, 56,  87,  174, 20,  125, 136, 171, 168, 68,  175,
    74,  165, 71,  134, 139, 48,  27,  166, 77,  146, 158, 231, 83,  111, 229, 122,
    60,  211, 133, 230, 220, 105, 92,  41,  55,  46,  245, 40,  244, 102, 143, 54,
    65,  25,  63,  161, 1,   216, 80,  73,  209, 76,  132, 187, 208, 89,  18,  169,
    200, 196, 135, 130, 116, 188, 159, 86,  164, 100, 109, 198, 173, 186, 3,   64,
    52,  217, 226, 250, 124, 123, 5,   202, 38,  147, 118, 126, 255, 82,  85,  212,
    207, 206, 59,  227, 47,  16,  58,  17,  182, 189, 28,  42,  223, 183, 170, 213,
    119, 248, 152, 2,   44,  154, 163, 70,  221, 153, 101, 155, 167, 43,  172, 9,
    129, 22,  39,  253, 19,  98,  108, 110, 79,  113, 224, 232, 178, 185, 112, 104,
    218, 246, 97,  228, 251, 34,  242, 193, 238, 210, 144, 12,  191, 179, 162, 241,
    81,  51,  145, 235, 249, 14,  239, 107, 49,  192, 214, 31,  181, 199, 106, 157,
    184, 84,  204, 176, 115, 121, 50,  45,  127, 4,   150, 254, 138, 236, 205, 93,
    222, 114, 67,  29,  24,  72,  243, 141, 128, 195, 78,  66,  215, 61,  156, 180
};

inline int perm(int i) { return kPerm[(unsigned)i & 255u]; }

inline double fade(double t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
inline double lerp(double a, double b, double t) { return a + t * (b - a); }

inline double grad(int hash, double x, double y, double z) {
    const int h = hash & 15;
    const double u = h < 8 ? x : y;
    const double v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
    return ((h & 1) == 0 ? u : -u) + ((h & 2) == 0 ? v : -v);
}

inline double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= (std::uint64_t)c;
        h *= 1099511628211ULL;
    }
    return h;
}

}  // namespace

std::string normalizeWord(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '\'') out.push_back((char)std::tolower(c));
    }
    return out;
}

// ── Perlin noise ─────────────────────────────────────────────────────────

double World::perlin3(double x, double y, double z) {
    const double fx = std::floor(x);
    const double fy = std::floor(y);
    const double fz = std::floor(z);
    const int X = (int)fx & 255;
    const int Y = (int)fy & 255;
    const int Z = (int)fz & 255;
    x -= fx;
    y -= fy;
    z -= fz;
    const double u = fade(x);
    const double v = fade(y);
    const double w = fade(z);
    const int A = perm(X) + Y;
    const int AA = perm(A) + Z;
    const int AB = perm(A + 1) + Z;
    const int B = perm(X + 1) + Y;
    const int BA = perm(B) + Z;
    const int BB = perm(B + 1) + Z;
    const double r = lerp(
        lerp(lerp(grad(perm(AA), x, y, z), grad(perm(BA), x - 1.0, y, z), u),
             lerp(grad(perm(AB), x, y - 1.0, z), grad(perm(BB), x - 1.0, y - 1.0, z), u),
             v),
        lerp(lerp(grad(perm(AA + 1), x, y, z - 1.0),
                  grad(perm(BA + 1), x - 1.0, y, z - 1.0), u),
             lerp(grad(perm(AB + 1), x, y - 1.0, z - 1.0),
                  grad(perm(BB + 1), x - 1.0, y - 1.0, z - 1.0), u),
             v),
        w);
    return clampd(r, -1.0, 1.0);
}

double World::fbm(double x, double z, int octaves) {
    double sum = 0.0;
    double amp = 0.5;
    double freq = 1.0;
    double norm = 0.0;
    const int oct = std::max(1, std::min(octaves, 8));
    for (int o = 0; o < oct; ++o) {
        sum += amp * perlin3(x * freq, z * freq, 0.37 + 0.61 * (double)o);
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    return norm > 0.0 ? sum / norm : 0.0;
}

// ── the singleton ────────────────────────────────────────────────────────

World& World::get() {
    static World w;
    return w;
}

World::World() = default;

void World::setSeed(std::uint64_t seed) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    seed_ = seed;
    marks_dirty_ = true;
}

std::uint64_t World::seed() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return seed_;
}

double World::noiseLocked(double x, double z) const {
    // The seed shifts the island in Perlin space, so another seed is another
    // island of the same noise field.
    const double ox = (double)(seed_ % 100003ULL) * 0.017;
    const double oz = (double)((seed_ / 100003ULL) % 100003ULL) * 0.017;
    const double f = 0.042;
    return fbm((x + ox) * f, (z + oz) * f, 4);
}

double World::terrainNoise(double x, double z) const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return noiseLocked(x, z);
}

double World::heightLocked(double x, double z) const {
    // Island falloff: land is highest near the middle and sinks at the rim.
    const double half = kSize * 0.5;
    const double nx = clampd(x / half, -1.0, 1.0);
    const double nz = clampd(z / half, -1.0, 1.0);
    const double rim = 1.0 - 0.55 * std::pow(std::max(std::abs(nx), std::abs(nz)), 6.0);
    double h = noiseLocked(x, z) * 8.0 * rim;
    for (const auto& e : edits_) {
        const double dx = x - e.x;
        const double dz = z - e.z;
        const double sigma2 = 0.5 * e.radius * e.radius + 0.25;
        h += e.delta * std::exp(-(dx * dx + dz * dz) / (2.0 * sigma2));
    }
    return h;
}

double World::height(double x, double z) const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return heightLocked(x, z);
}

void World::refreshPreloadedLocked() const {
    if (!marks_dirty_) return;
    for (auto& kv : marks_) kv.second = groundRawLocked(kv.first);
    marks_dirty_ = false;
}

TokenGround World::groundRawLocked(const std::string& raw) const {
    const std::string word = normalizeWord(raw);
    const std::uint64_t h = fnv1a(word);
    const double a = (double)(h & 0xFFFFFFULL) / 16777216.0;           // 0..1
    const double b = (double)((h >> 24) & 0xFFFFFFULL) / 16777216.0;   // 0..1
    const double c = (double)((h >> 48) & 0xFFFFULL) / 65535.0;        // 0..1
    // Golden-angle spiral over a disc: the radius is even over the island and
    // the angle follows it, so landmarks spread without a pattern of rows.
    const double radius = 2.0 + 27.0 * std::sqrt(a);
    const double angle = 6.283185307179586 * b + radius * 0.12;
    const double lim = kSize * 0.5 - 1.5;
    TokenGround g;
    g.word = word;
    g.x = clampd(radius * std::cos(angle), -lim, lim);
    g.z = clampd(radius * std::sin(angle), -lim, lim);
    g.ground = heightLocked(g.x, g.z);
    g.noise = noiseLocked(g.x, g.z);
    g.y = g.ground + 0.9 + 1.1 * c;
    return g;
}

TokenGround World::groundLocked(const std::string& word) const {
    const std::string key = normalizeWord(word);
    if (marks_dirty_) refreshPreloadedLocked();
    auto it = marks_.find(key);
    if (it != marks_.end()) return it->second;
    return groundRawLocked(key);
}

TokenGround World::ground(const std::string& word) const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return groundLocked(word);
}

std::size_t World::preload(const std::vector<std::string>& words) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    if (marks_dirty_) refreshPreloadedLocked();
    for (const auto& raw : words) {
        const std::string w = normalizeWord(raw);
        if (w.empty() || marks_.find(w) != marks_.end()) continue;
        const TokenGround g = groundRawLocked(w);
        if (!g.word.empty()) marks_.emplace(w, g);
    }
    return marks_.size();
}

std::size_t World::preloadedCount() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return marks_.size();
}

void World::moveTo(double x, double z) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    const double lim = kSize * 0.5 - 1.0;
    px_ = clampd(x, -lim, lim);
    pz_ = clampd(z, -lim, lim);
}

bool World::terraform(double x, double z, double radius, double delta) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    if (!std::isfinite(x) || !std::isfinite(z) || !std::isfinite(radius) ||
        !std::isfinite(delta))
        return false;
    delta = clampd(delta, -3.0, 3.0);
    if (std::abs(delta) < 1e-4) return false;
    const double lim = kSize * 0.5 - 1.0;
    Edit e;
    e.x = clampd(x, -lim, lim);
    e.z = clampd(z, -lim, lim);
    e.radius = clampd(radius, 0.5, 10.0);
    e.delta = delta;
    if (edits_.size() >= 128) edits_.erase(edits_.begin());
    edits_.push_back(e);
    marks_dirty_ = true;
    return true;
}

bool World::pin(const std::string& raw, double x, double z) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    const std::string w = normalizeWord(raw);
    if (w.empty() || !std::isfinite(x) || !std::isfinite(z)) return false;
    const double lim = kSize * 0.5 - 1.0;
    const double cxp = clampd(x, -lim, lim);
    const double czp = clampd(z, -lim, lim);
    for (auto& p : pins_) {
        if (p.word == w) {
            p.x = cxp;
            p.z = czp;
            return true;
        }
    }
    if (pins_.size() >= 32) pins_.erase(pins_.begin());
    pins_.push_back(Pin{w, cxp, czp});
    if (std::find(visited_.begin(), visited_.end(), w) == visited_.end())
        visited_.push_back(w);
    return true;
}

void World::focus(const std::string& raw) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    focus_ = normalizeWord(raw);
}

void World::reset() {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    px_ = 0.0;
    pz_ = 0.0;
    focus_.clear();
    edits_.clear();
    pins_.clear();
    trail_.clear();
    trail_words_.clear();
    visited_.clear();
    marks_dirty_ = true;
}

void World::commitReply(const std::vector<std::string>& words) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    trail_.clear();
    trail_words_.clear();
    for (const auto& raw : words) {
        const std::string w = normalizeWord(raw);
        if (w.empty()) continue;
        TokenGround g = groundLocked(w);
        if (g.word.empty()) continue;
        trail_.push_back(std::move(g));
        trail_words_.push_back(w);
        if (std::find(visited_.begin(), visited_.end(), w) == visited_.end())
            visited_.push_back(w);
        if (trail_.size() >= 32) break;
    }
}

std::vector<TokenGround> World::trail() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return trail_;
}

std::vector<Nearby> World::nearby(double x, double z, double radius, int limit) const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    std::vector<Nearby> out;
    auto add = [&](const std::string& w, double wx, double wz) {
        if (w.empty()) return;
        const double dx = wx - x;
        const double dz = wz - z;
        const double d = std::sqrt(dx * dx + dz * dz);
        if (d > radius) return;
        for (auto& e : out) {
            if (e.word == w) {
                if (d < e.distance) {
                    e.x = wx;
                    e.z = wz;
                    e.distance = d;
                }
                return;
            }
        }
        out.push_back(Nearby{w, wx, wz, d});
    };
    for (const auto& p : pins_) add(p.word, p.x, p.z);
    if (!focus_.empty()) {
        bool found = false;
        for (const auto& p : pins_)
            if (p.word == focus_) found = true;
        if (!found) {
            const TokenGround g = groundLocked(focus_);
            if (!g.word.empty()) add(focus_, g.x, g.z);
        }
    }
    for (const auto& t : trail_) add(t.word, t.x, t.z);
    std::sort(out.begin(), out.end(), [](const Nearby& a, const Nearby& b) {
        if (a.distance != b.distance) return a.distance < b.distance;
        return a.word < b.word;
    });
    if ((int)out.size() > limit) out.resize((std::size_t)std::max(0, limit));
    return out;
}

std::vector<FocusWord> World::focusWordsLocked() const {
    std::vector<FocusWord> out;
    auto add = [&](const std::string& w, double weight) {
        if (w.empty()) return;
        for (auto& f : out) {
            if (f.word == w) {
                if (weight > f.weight) f.weight = weight;
                return;
            }
        }
        out.push_back(FocusWord{w, weight});
    };
    if (!focus_.empty()) add(focus_, 1.0);
    for (const auto& p : pins_) {
        const double dx = p.x - px_;
        const double dz = p.z - pz_;
        if (dx * dx + dz * dz <= 12.0 * 12.0) add(p.word, 0.75);
    }
    return out;
}

std::vector<FocusWord> World::focusWords() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return focusWordsLocked();
}

Snapshot World::snapshot() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    Snapshot s;
    s.seed = seed_;
    s.size = kSize;
    s.grid = kGrid;
    s.player_x = px_;
    s.player_z = pz_;
    s.edits = edits_;
    s.pins = pins_;
    s.focus = focus_;
    s.trail = trail_;
    s.focus_words = focusWordsLocked();
    s.nearby = nearby(px_, pz_, 14.0, 10);
    if (marks_dirty_) refreshPreloadedLocked();
    s.preloaded_tokens = marks_.size();
    s.heights.resize((std::size_t)kGrid * (std::size_t)kGrid);
    double lo = 1e9, hi = -1e9;
    for (int j = 0; j < kGrid; ++j) {
        const double z = ((double)j / (double)(kGrid - 1) - 0.5) * kSize;
        for (int i = 0; i < kGrid; ++i) {
            const double x = ((double)i / (double)(kGrid - 1) - 0.5) * kSize;
            const double h = heightLocked(x, z);
            s.heights[(std::size_t)j * (std::size_t)kGrid + (std::size_t)i] = (float)h;
            if (h < lo) lo = h;
            if (h > hi) hi = h;
        }
    }
    s.min_height = lo;
    s.max_height = hi;
    return s;
}

}  // namespace headspace
}  // namespace iris
