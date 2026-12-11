#include "boot_animation.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32) || defined(WINDOWS_BUILD)
#include <windows.h>
#include <io.h>
#define IRIS_ISATTY _isatty
#define IRIS_FILENO _fileno
#else
#include <unistd.h>
#define IRIS_ISATTY isatty
#define IRIS_FILENO fileno
#endif

namespace iris {

namespace {

constexpr int AP_W = 41;
constexpr int AP_H = 19;

// The hexagon distance: 1.0 at the outer edge of a regular hexagon.
double hexDistance(double x, double y) {
    return std::max(std::fabs(x) * 0.8660254037844386 + std::fabs(y) * 0.5,
                    std::fabs(y));
}

// One frame of the aperture. `open` runs 0 (closed) to 1 (fully open).
// A blade is a wide part of the white ring; the dark centre grows as it opens.
std::vector<std::string> apertureFrame(double open, double phase) {
    std::vector<std::string> rows((std::size_t)AP_H,
                                  std::string((std::size_t)AP_W, ' '));
    const double hole = 0.14 + 0.44 * open;

    for (int r = 0; r < AP_H; ++r) {
        for (int c = 0; c < AP_W; ++c) {
            const double x = (double)(c - AP_W / 2) / (double)(AP_W / 2);
            const double y = (double)(r - AP_H / 2) / (double)(AP_H / 2) * 0.94;
            const double hd = hexDistance(x, y);
            const double angle = std::atan2(y, x);

            char ch = ' ';
            if (hd <= 1.0) {
                // Six blades: the white ring is widest where a blade points.
                const double blade = 0.5 + 0.5 * std::sin(3.0 * angle + phase);
                const double thick = 0.09 + 0.15 * blade;
                if (hd >= 1.0 - thick) {
                    ch = (hd > 0.985) ? '@' : '#';
                } else if (hd < hole) {
                    ch = ' ';
                } else if (hd < hole + 0.045) {
                    ch = '.';
                }
            }
            rows[(std::size_t)r][(std::size_t)c] = ch;
        }
    }
    return rows;
}

void clearScreen() {
    std::fputs("\033[2J\033[H", stdout);
}

void drawFrame(const std::vector<std::string>& rows, const std::string& letters,
               std::size_t visible_letters) {
    clearScreen();
    std::fputs("\033[1;36m", stdout);
    for (const std::string& row : rows) {
        // Trim the right side so the terminal does not wrap the frame.
        std::size_t end = row.find_last_not_of(' ');
        if (end == std::string::npos) {
            std::fputc('\n', stdout);
            continue;
        }
        std::fwrite(row.data(), 1, end + 1, stdout);
        std::fputc('\n', stdout);
    }
    std::fputs("\033[0m\n", stdout);

    std::fputs("\033[1;37m", stdout);
    std::fwrite(letters.data(), 1, visible_letters, stdout);
    std::fputs("\033[0m\n", stdout);
}

void printStatic() {
    std::fputs("\033[1;36m", stdout);
    std::fputs(
        "               .-----------------------.\n"
        "             /                         \\\n"
        "           /      .-------------.        \\\n"
        "          |      /               \\        |\n"
        "          |     |     I.R.I.S     |       |\n"
        "          |      \\               /        |\n"
        "           \\      '-------------'        /\n"
        "             \\                         /\n"
        "               '-----------------------'\n"
        "\033[0m\n", stdout);
    std::fputs("\033[1;37m         I   .   R   .   I   .   S   .\n\033[0m\n", stdout);
    std::fflush(stdout);
}

bool shouldAnimate(bool animate) {
    if (!animate) return false;
    if (std::getenv("IRIS_NO_ANIM")) return false;
    const char* term = std::getenv("TERM");
    if (term && std::string(term) == "dumb") return false;
    if (!IRIS_ISATTY(IRIS_FILENO(stdout))) return false;
    return true;
}

}  // namespace

void playBootAnimation(bool animate) {
    if (!shouldAnimate(animate)) {
        printStatic();
        return;
    }

#if defined(_WIN32) || defined(WINDOWS_BUILD)
    // Ask the Windows console to read the ANSI escape codes.
    HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (out != INVALID_HANDLE_VALUE && GetConsoleMode(out, &mode))
        SetConsoleMode(out, mode | 0x0004);
#endif

    const std::string letters = "   I   .   R   .   I   .   S   .";
    std::fputs("\033[?25l", stdout);  // hide the cursor

    // The aperture opens in eight steps. Each step also turns the blades a
    // little, so the ring looks like it is breathing.
    const int steps = 8;
    for (int i = 0; i <= steps; ++i) {
        const double open = (double)i / (double)steps;
        // Ease-out: the first half moves more than the second.
        const double eased = 1.0 - (1.0 - open) * (1.0 - open);
        const std::vector<std::string> rows =
            apertureFrame(eased, 0.10 * (double)i);
        drawFrame(rows, std::string(letters.size(), ' '), 0);
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::milliseconds(70));
    }

    // The hold: two small turns of the blades on the open iris.
    for (int i = 0; i < 2; ++i) {
        drawFrame(apertureFrame(1.0, 0.10 * (double)(steps + i + 1)),
                  std::string(letters.size(), ' '), 0);
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
    }

    // The letters type themselves under the iris.
    std::string shown;
    for (char c : letters) {
        shown += c;
        drawFrame(apertureFrame(1.0, 0.10 * (double)(steps + 2)), shown, shown.size());
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::milliseconds(c == ' ' ? 8 : 22));
    }

    std::fputs("\n\033[1;36m   Intelligent Reasoning Integration System\033[0m\n",
               stdout);
    std::fputs("\033[0;37m   Kiba Labs, LLC\033[0m\n", stdout);
    std::fputs("\033[?25h", stdout);  // show the cursor
    std::fflush(stdout);
    std::this_thread::sleep_for(std::chrono::milliseconds(180));
}

}  // namespace iris
