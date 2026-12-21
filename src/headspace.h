// headspace.h — the 3D Perlin-noise world that grounds every token
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// The headspace is a small island of terrain built from fractal Perlin noise.
// Every word has one home on the island: the word's hash picks a point on the
// terrain, its height comes from the terrain at that point, and its beacon
// floats a little above the ground. A reply grounds each of its tokens at that
// home, so the sentence is a walk over the island. The user can move, raise or
// lower the land, pin words and set a focus word; the words held near the
// player feed a light evidence bonus into the reply loop, so the headspace
// changes what I.R.I.S says.
#ifndef IRIS_HEADSPACE_H
#define IRIS_HEADSPACE_H

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace iris {
namespace headspace {

constexpr int kGrid = 65;        // heightmap samples per side
constexpr double kSize = 64.0;   // island width and depth in world units
constexpr std::uint64_t kDefaultSeed = 20261220ULL;

// One token, grounded in the world.
struct TokenGround {
    std::string word;
    double x = 0.0;
    double z = 0.0;
    double ground = 0.0;  // terrain height at (x, z)
    double y = 0.0;       // beacon height above the ground
    double noise = 0.0;   // terrain Perlin value at (x, z), before edits
};

// A user change to the terrain: a smooth bump or dip.
struct Edit {
    double x = 0.0;
    double z = 0.0;
    double radius = 3.0;
    double delta = 1.0;
};

// A word the user pinned at a place on the island.
struct Pin {
    std::string word;
    double x = 0.0;
    double z = 0.0;
};

// A word landmark and its flat distance from the player.
struct Nearby {
    std::string word;
    double x = 0.0;
    double z = 0.0;
    double distance = 0.0;
};

// A word the world offers to the reply loop, with a weight in (0, 1].
struct FocusWord {
    std::string word;
    double weight = 0.0;
};

// Everything the API and the 3D client need, copied under one lock.
struct Snapshot {
    std::uint64_t seed = 0;
    double size = kSize;
    int grid = kGrid;
    double min_height = 0.0;
    double max_height = 0.0;
    std::vector<float> heights;  // grid * grid, row-major: index = z * grid + x
    double player_x = 0.0;
    double player_z = 0.0;
    std::vector<Edit> edits;
    std::vector<Pin> pins;
    std::string focus;
    std::vector<Nearby> nearby;
    std::vector<FocusWord> focus_words;
    std::vector<TokenGround> trail;  // the last reply's tokens, in order
    std::size_t preloaded_tokens = 0;  // whole vocabulary with a home
};

class World {
public:
    static World& get();

    // Improved Perlin noise in three dimensions (Ken Perlin, 2002). Returns a
    // value in about [-1, 1]. Deterministic and thread-safe.
    static double perlin3(double x, double y, double z);

    // Fractal sum of Perlin octaves in the (x, z) plane, third axis per octave.
    static double fbm(double x, double z, int octaves = 4);

    void setSeed(std::uint64_t seed);
    std::uint64_t seed() const;

    // Terrain height at (x, z): fractal Perlin noise times the amplitude, plus
    // every user edit (a smooth Gaussian bump or dip).
    double height(double x, double z) const;

    // The Perlin value under a point, before edits and amplitude.
    double terrainNoise(double x, double z) const;

    // Place a word in the world. The home point is a deterministic function of
    // the word, so the same word always grounds at the same place.
    TokenGround ground(const std::string& word) const;

    // Preload a whole vocabulary: give every token its home on the island and
    // keep the table, so the reply loop can ground all tokens at once.
    // Returns the number of tokens that hold a home.
    std::size_t preload(const std::vector<std::string>& words);
    std::size_t preloadedCount() const;

    // Headspace interactions.
    void moveTo(double x, double z);
    bool terraform(double x, double z, double radius, double delta);
    bool pin(const std::string& word, double x, double z);
    void focus(const std::string& word);
    void reset();

    // A reply's tokens become the world's trail, each at its home on the
    // terrain.
    void commitReply(const std::vector<std::string>& words);
    std::vector<TokenGround> trail() const;

    // Word landmarks (pins, the trail and the focused word) near a point,
    // nearest first.
    std::vector<Nearby> nearby(double x, double z, double radius = 12.0,
                               int limit = 8) const;

    // Words the world offers to the reply loop: the focused word and the pins
    // within reach of the player.
    std::vector<FocusWord> focusWords() const;

    Snapshot snapshot() const;

private:
    World();
    World(const World&) = delete;
    World& operator=(const World&) = delete;

    TokenGround groundRawLocked(const std::string& word) const;
    TokenGround groundLocked(const std::string& word) const;
    void refreshPreloadedLocked() const;
    double heightLocked(double x, double z) const;
    double noiseLocked(double x, double z) const;
    std::vector<FocusWord> focusWordsLocked() const;

    mutable std::recursive_mutex mu_;
    std::uint64_t seed_ = kDefaultSeed;
    double px_ = 0.0;
    double pz_ = 0.0;
    std::string focus_;
    std::vector<Edit> edits_;
    std::vector<Pin> pins_;
    std::vector<TokenGround> trail_;
    std::vector<std::string> trail_words_;
    std::vector<std::string> visited_;
    mutable std::unordered_map<std::string, TokenGround> marks_;
    mutable bool marks_dirty_ = false;
};

// Lower-case a word and keep only letters, digits and apostrophes; used for
// pins, focus words and grounded tokens.
std::string normalizeWord(const std::string& raw);

}  // namespace headspace
}  // namespace iris

#endif  // IRIS_HEADSPACE_H
