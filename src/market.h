// market.h — the stock predictor of I.R.I.S.
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// The web interface no longer holds a conversation. It predicts stocks. The
// engine runs the cross-sectional formula on daily bars, and three parts of
// the cognitive substrate sit inside it:
//
//   * the self web holds the stock graph: every stock is tied to its nearest
//     peers, and the self gain sets how much the system trusts its own model,
//   * the RNN brain reads the regime of each stock as a sequence of state
//     words. Its expected direction raises or lowers the confidence of the
//     formula, and the size of that effect is a gene: it survives only if it
//     earns money in the walk-forward test,
//   * the cognitive field sets the rate of self-evolution: curiosity opens the
//     mutation step and attention adds mutations.
//
// The engine evolves its own parameters while it runs. Each generation makes
// one mutant of the best genome, scores it on the walk-forward test window and
// keeps it only if the test Sharpe is better. pi is never part of the genome:
// it starts at 0.5/0.5 on every run and lives in memory only.
#ifndef IRIS_MARKET_H
#define IRIS_MARKET_H

#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace iris {
namespace market {

// The formula's fixed constants.
constexpr int MARKET_FACTORS = 12;   // loadings used as features
constexpr int MARKET_FEATURES = 14;  // 12 loadings + log SD(u) + 60-day return
constexpr double MARKET_COST = 0.0005;  // c: cost per side
constexpr double MARKET_PI_START = 0.5;

// One stock's read at the last bar.
struct StockRow {
    std::string symbol;
    std::string sector;
    double last = 0.0;     // last close
    double ret = 0.0;      // last daily return
    double beta = 0.0;     // sector sensitivity, lagged
    double resid = 0.0;    // e: PCA-adjusted residual today
    double drive = 0.0;    // combined signal
    double p = 0.0;        // probability the move has the right sign
    double expect = 0.0;   // expected convergence over H days
    double target = 0.0;   // dollar-neutral target, gross 1
    double held = 0.0;     // weight actually held after partial adjustment
    double gainX = 0.0, gainY = 0.0;
    double pX = 0.0, pY = 0.0;
    double xNow = 0.0, yNow = 0.0;
    double brainDir = 0.0;  // -1..1: the brain's expected direction
    int signal = 0;         // -1 short, 0 flat, +1 long
};

struct Peer {
    std::string symbol;
    double q = 0.0;   // neighbour weight
    double d = 0.0;   // distance
};

// The adjustable part of the predictor. Everything here is walked forward and
// evolved; the formula itself (u, e, X, Y, p, drive, target) is fixed.
struct Genes {
    double knn = 8.0;
    double hmult = 1.0;
    double k = 0.3;
    double eta = 0.3;
    double floor = 0.1;
    double cost = 2.0;
    double horizon = 5.0;
    double tilt = 0.15;
    std::array<double, MARKET_FEATURES> w{};
};

struct Evolve {
    std::uint64_t generation = 0;
    std::uint64_t trials = 0;
    std::uint64_t accepted = 0;
    double best = 0.0;
    double current = 0.0;
    double sigma = 0.15;
    std::array<double, 8> genes{};
    std::vector<std::string> log;
};

struct Snapshot {
    bool ok = false;
    std::string asof;
    std::string note;
    int days = 0;
    int universe = 0;
    double sharpe = 0.0;
    double select = 0.0;  // Sharpe on the window the evolution selects on
    double hit = 0.0;
    double totalReturn = 0.0;
    double turnover = 0.0;
    double gross = 0.0;
    double piX = 0.5, piY = 0.5;
    double selfGain = 1.0, curiosity = 0.0, phi = 0.0, attention = 0.0;
    double tilt = 0.0;
    std::string fetched;  // the state of the live data pull
    std::vector<StockRow> stocks;
    std::map<std::string, std::vector<Peer>> peers;
    std::vector<double> equity;
    std::vector<std::string> equityDates;
    Evolve evo;
};

// The engine owns the bars, the formula, the walk-forward test and the
// evolution thread.
class Engine {
public:
    static Engine& get();

    // Read the bars (symbol,date,close), build the cross-sectional states,
    // teach the brain the regime sequences and start the evolution thread.
    void boot(const std::string& path = "market/prices.csv");
    bool ready() const { return loaded_; }
    std::string brief() const;

    // One evolution generation. Safe to call from the HTTP thread.
    void step();

    // Pull fresh daily bars from the free chart endpoint (no key, no signup),
    // merge them into market/prices.csv and rebuild the cross-section. Keeps
    // the cached file when the network is not reachable.
    bool refresh();
    std::string lastFetch() const;

    // A fresh read of the best genome against the bars.
    Snapshot snapshot();

    // The snapshot as JSON, for the web UI.
    std::string json();

    void halt();

    // The genome the engine currently trusts.
    Genes genes() const;

private:
    Engine();
    ~Engine();

    void load(const std::string& path);
    void precompute();
    void learnRegimes();
    void evolveLoop();
    void fetchLoop();
    void touchWeb(const Snapshot& s);
    void saveGenome() const;
    bool loadGenome();

    Snapshot evaluate(const Genes& g, bool detail) const;

    mutable std::mutex mutex_;
    mutable std::mutex data_mutex_;  // the bars and everything derived from them
    std::vector<std::string> dates_;
    std::vector<std::string> symbols_;      // tradeable stocks
    std::vector<std::string> etfs_;         // sector ETFs and SPY
    std::vector<int> sector_of_;            // stock -> ETF index
    std::vector<std::vector<double>> close_;
    std::vector<std::vector<double>> ret_;

    // Cross-sectional intermediates that do not depend on the genome.
    struct DayState {
        bool has = false;
        std::vector<double> u, e, beta;
        std::vector<std::array<double, MARKET_FACTORS>> load;
        std::vector<std::array<double, MARKET_FEATURES>> z;
    };
    std::vector<DayState> days_;
    int first_day_ = 0;
    int test_day_ = 0;
    int hold_day_ = 0;

    // The brain's expected direction for each stock and each day, in -1..1.
    std::vector<std::vector<double>> brain_;

    Genes best_;
    double bestScore_ = -1e9;
    std::uint64_t generation_ = 0, trials_ = 0, accepted_ = 0;
    std::vector<std::string> log_;

    bool loaded_ = false;
    std::atomic<bool> running_{false};
    std::atomic<bool> fetching_{false};
    std::string fetch_note_ = "cached bars";
    std::thread worker_;
    std::thread fetcher_;
};

}  // namespace market
}  // namespace iris

#endif  // IRIS_MARKET_H
