// headspace_check.cpp — checks of the 3D Perlin world and token grounding
//
// Build (from the repo root, after make has built obj/):
//   g++ -std=c++23 -O3 -march=native -pthread -fopenmp -Isrc tools/headspace_check.cpp \
//       obj/headspace.o -lm -o /tmp/headspace_check
#include "headspace.h"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using iris::headspace::kGrid;
using iris::headspace::kSize;
using iris::headspace::Snapshot;
using iris::headspace::TokenGround;
using iris::headspace::World;

int main() {
    int fails = 0;
    auto check = [&](const std::string& name, bool ok) {
        if (!ok) ++fails;
        std::cout << (ok ? "PASS " : "FAIL ") << name << "\n";
    };

    World& w = World::get();

    // ── Perlin noise ─────────────────────────────────────────────────────
    const double p0 = World::perlin3(1.25, 2.5, 0.75);
    const double p1 = World::perlin3(1.25, 2.5, 0.75);
    check("perlin3 deterministic", p0 == p1);
    double lo = 1e9, hi = -1e9;
    bool varies = false;
    double prev = World::perlin3(0.0, 0.0, 0.0);
    for (int i = 0; i < 400; ++i) {
        const double v = World::perlin3(i * 0.173, i * 0.091, 0.37 + i * 0.013);
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        if (std::abs(v - prev) > 1e-6) varies = true;
        prev = v;
    }
    check("perlin3 varies", varies);
    check("perlin3 stays in [-1.2, 1.2]", lo >= -1.2 && hi <= 1.2);
    std::cout << "  perlin3 range: " << lo << " .. " << hi << "\n";
    const double a = World::perlin3(3.0, 4.0, 5.0);
    const double b = World::perlin3(3.001, 4.0, 5.0);
    check("perlin3 is continuous", std::abs(a - b) < 0.02);
    const double f0 = World::fbm(1.0, 2.0, 4);
    check("fbm deterministic", f0 == World::fbm(1.0, 2.0, 4));
    check("fbm differs from a flat field", std::abs(World::fbm(9.0, -4.0, 4) - World::fbm(-3.0, 7.0, 4)) > 1e-4);

    // ── terrain ──────────────────────────────────────────────────────────
    w.reset();
    w.setSeed(iris::headspace::kDefaultSeed);
    const double h0 = w.height(5.0, -6.0);
    check("terrain height is finite", std::isfinite(h0));
    check("terrain noise is a Perlin value in about [-1, 1]",
          std::abs(w.terrainNoise(5.0, -6.0)) <= 1.0);
    Snapshot s0 = w.snapshot();
    check("heightmap is grid x grid", s0.grid == kGrid &&
                                          s0.heights.size() == (std::size_t)kGrid * kGrid);
    bool hm_ok = true;
    for (int j = 0; j < kGrid; j += 8) {
        for (int i = 0; i < kGrid; i += 8) {
            const double x = ((double)i / (kGrid - 1) - 0.5) * kSize;
            const double z = ((double)j / (kGrid - 1) - 0.5) * kSize;
            const double h = w.height(x, z);
            if (std::abs(h - (double)s0.heights[(std::size_t)j * kGrid + i]) > 2e-3) hm_ok = false;
        }
    }
    check("heightmap samples match height(x, z)", hm_ok);
    check("snapshot min <= max", s0.min_height <= s0.max_height);
    check("island has relief", s0.max_height - s0.min_height > 1.0);
    std::cout << "  terrain: min " << s0.min_height << " max " << s0.max_height << "\n";

    // Another seed moves the island in Perlin space.
    w.setSeed(12345);
    const double hSeeded = w.height(5.0, -6.0);
    check("another seed gives another island", std::abs(hSeeded - h0) > 1e-4);
    w.setSeed(iris::headspace::kDefaultSeed);
    check("same seed restores the island", std::abs(w.height(5.0, -6.0) - h0) < 1e-9);

    // ── token grounding ──────────────────────────────────────────────────
    const TokenGround gCat = w.ground("cat");
    const TokenGround gCat2 = w.ground("cat");
    const TokenGround gDog = w.ground("dog");
    check("ground is deterministic", gCat.x == gCat2.x && gCat.y == gCat2.y && gCat.z == gCat2.z);
    check("different words ground at different places",
          gCat.x != gDog.x || gCat.z != gDog.z);
    check("ground sits on the terrain", std::abs(gCat.ground - w.height(gCat.x, gCat.z)) < 1e-9);
    check("beacon floats above the terrain", gCat.y > gCat.ground);
    check("ground noise matches terrain noise",
          std::abs(gCat.noise - w.terrainNoise(gCat.x, gCat.z)) < 1e-9);
    check("ground stays inside the island",
          std::abs(gCat.x) <= kSize * 0.5 && std::abs(gCat.z) <= kSize * 0.5);
    check("word is normalized", w.ground("  Cat! ").word == "cat");
    std::cout << "  cat: (" << gCat.x << ", " << gCat.y << ", " << gCat.z << ") ground "
              << gCat.ground << " noise " << gCat.noise << "\n";

    // ── interactions ─────────────────────────────────────────────────────
    w.moveTo(1000.0, -1000.0);
    s0 = w.snapshot();
    check("move clamps to the island",
          std::abs(s0.player_x) <= kSize * 0.5 && std::abs(s0.player_z) <= kSize * 0.5);
    check("move updates the player to the edge",
          std::abs(s0.player_x - (kSize * 0.5 - 1.0)) < 1e-9 &&
              std::abs(s0.player_z + (kSize * 0.5 - 1.0)) < 1e-9);
    w.moveTo(3.0, -2.0);
    s0 = w.snapshot();
    check("move updates the player", std::abs(s0.player_x - 3.0) < 1e-9 &&
                                         std::abs(s0.player_z + 2.0) < 1e-9);

    const double before = w.height(5.0, 5.0);
    const double farBefore = w.height(-20.0, -20.0);
    check("terraform returns true", w.terraform(5.0, 5.0, 3.0, 1.5));
    check("terraform raises the land", w.height(5.0, 5.0) > before + 1.4);
    check("terraform leaves far land alone", std::abs(w.height(-20.0, -20.0) - farBefore) < 0.02);
    s0 = w.snapshot();
    check("terraform edit is in the snapshot", s0.edits.size() == 1);
    check("terraform at zero delta changes nothing", !w.terraform(1.0, 1.0, 2.0, 0.0));
    w.terraform(5.0, 5.0, 3.0, -1.5);
    check("lowering the land undoes the raise", std::abs(w.height(5.0, 5.0) - before) < 1e-6);

    check("pin adds a word", w.pin("cat", 4.0, 1.0));
    w.moveTo(5.0, 1.0);
    s0 = w.snapshot();
    auto near = w.nearby(5.0, 1.0, 12.0, 8);
    bool nearCat = false;
    for (const auto& n : near)
        if (n.word == "cat" && std::abs(n.distance - 1.0) < 1e-9) nearCat = true;
    check("nearby finds a pin by distance", nearCat);
    w.focus("whale");
    auto fw = w.focusWords();
    bool hasFocus = false, hasPin = false;
    for (const auto& f : fw) {
        if (f.word == "whale" && f.weight == 1.0) hasFocus = true;
        if (f.word == "cat" && std::abs(f.weight - 0.75) < 1e-9) hasPin = true;
    }
    check("focus word leads the world words", hasFocus);
    check("a pin near the player joins the world words", hasPin);
    w.moveTo(-25.0, -25.0);
    fw = w.focusWords();
    bool pinFar = true;
    for (const auto& f : fw)
        if (f.word == "cat") pinFar = false;
    check("a pin out of reach leaves the world words", pinFar);

    // ── the reply trail ──────────────────────────────────────────────────
    w.reset();
    w.commitReply({"Cat", "is", "a", "pet", "."});
    auto trail = w.trail();
    check("trail grounds every word token", trail.size() == 4);
    check("trail skips punctuation", trail.size() == 4 && trail[3].word == "pet");
    bool trailHomes = true;
    for (const auto& t : trail) {
        const TokenGround g = w.ground(t.word);
        if (std::abs(t.x - g.x) > 1e-9 || std::abs(t.z - g.z) > 1e-9) trailHomes = false;
        if (std::abs(t.ground - w.height(t.x, t.z)) > 1e-9) trailHomes = false;
    }
    check("trail tokens sit at their homes on the terrain", trailHomes);
    s0 = w.snapshot();
    check("snapshot carries the trail", s0.trail.size() == 4 && s0.trail.front().word == "cat");

    w.reset();
    s0 = w.snapshot();
    check("reset clears edits, pins, focus and trail",
          s0.edits.empty() && s0.pins.empty() && s0.focus.empty() && s0.trail.empty());
    check("reset restores the terrain", std::abs(w.height(5.0, 5.0) - before) < 0.05);

    // ── vocabulary preload ───────────────────────────────────────────────
    {
        const TokenGround catBefore = w.ground("cat");
        const std::size_t loaded = w.preload({"cat", "dog", "whale", "computer"});
        check("preload gives every token a home", loaded == 4 && w.preloadedCount() == 4);
        const TokenGround catLoaded = w.ground("cat");
        check("preloaded home matches ground()",
              std::abs(catBefore.x - catLoaded.x) < 1e-9 &&
                  std::abs(catBefore.ground - catLoaded.ground) < 1e-9);
        s0 = w.snapshot();
        check("snapshot reports preloaded tokens", s0.preloaded_tokens == 4);
        w.terraform(catLoaded.x, catLoaded.z, 2.0, 2.0);
        const TokenGround catAfter = w.ground("cat");
        check("preloaded height follows terraform",
              std::abs(catAfter.ground - w.height(catAfter.x, catAfter.z)) < 1e-9 &&
                  catAfter.ground > catLoaded.ground + 0.1);
        w.reset();
        s0 = w.snapshot();
        check("preload stays after reset and returns to the base terrain",
              s0.preloaded_tokens == 4 &&
                  std::abs(w.ground("cat").ground - catBefore.ground) < 1e-9);
    }

    std::cout << (fails == 0 ? "all headspace checks passed" : "headspace checks FAILED") << " ("
              << fails << " failed)\n";
    return fails == 0 ? 0 : 1;
}
