// market.cpp — the cross-sectional stock predictor and its self-evolution
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// One day of the formula, in the order the engine runs it:
//
//   R(i,t)   daily return of stock i
//   S(i,t)   return of its sector ETF
//   u        R - Beta*S, with Beta from the 60 bars before t
//   e        u minus 12 principal components of the residual cross-section
//   f, z     the 14 features of the stock, grounded on their own cross-section
//   d, q     distance and gaussian neighbour weight, h = median distance^2
//   X, Y     60-day cumulative residual, plain and net of its learned peers
//   fit      OU fit of each path, b' = b + (1+3b)/60, valid if 0 < b' < 0.95
//   gain'    expected convergence, net of M*c per side
//   p        normal CDF of |gain'| / sd
//   drive    trust-weighted signal of the two experts
//   target   dollar-neutral allocation, gross exposure 1
//   weight   partial adjustment of the held book
//   pi       online trust in X and Y from each expert's realized profit
//
// The genome does not touch the formula. It holds the free choices around it:
// neighbour count, the scale of h, the adjustment speed, the learning rate,
// the cost multiplier, the horizon, the feature metric and the weight of the
// brain's own direction. Each generation tries one mutant and keeps it only
// when the walk-forward test Sharpe improves.
#include "market.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <set>
#include <sstream>

#include "cognition_bridge.h"
#include "hyperbrain.h"
#include "self_web.h"

namespace iris {
namespace market {

namespace {

constexpr int PCA_WINDOW = 120;

const std::map<std::string, std::string>& sectorTable() {
    static const std::map<std::string, std::string> t = {
        {"AAPL", "XLK"}, {"MSFT", "XLK"}, {"NVDA", "XLK"}, {"AMD", "XLK"},
        {"AMZN", "XLY"}, {"TSLA", "XLY"}, {"HD", "XLY"},
        {"PG", "XLP"},   {"KO", "XLP"},   {"WMT", "XLP"},
        {"JPM", "XLF"},  {"BAC", "XLF"},  {"GS", "XLF"},
        {"JNJ", "XLV"},  {"UNH", "XLV"},  {"PFE", "XLV"},
        {"XOM", "XLE"},  {"CVX", "XLE"},  {"COP", "XLE"},
        {"CAT", "XLI"},  {"GE", "XLI"},   {"HON", "XLI"},
    };
    return t;
}

double normCdf(double z) {
    return 0.5 * std::erfc(-z / std::sqrt(2.0));
}

// Cyclic Jacobi eigen-decomposition of a symmetric matrix. The output is
// sorted by eigenvalue, largest first, and each vector has a fixed sign.
void jacobiEigen(std::vector<double> a, int n,
                 std::vector<double>& eval,
                 std::vector<std::vector<double>>& evec) {
    std::vector<std::vector<double>> v(n, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) v[i][i] = 1.0;
    auto at = [&](int i, int j) -> double& { return a[(std::size_t)i * n + j]; };

    for (int sweep = 0; sweep < 40; ++sweep) {
        double off = 0.0, diag = 0.0;
        for (int i = 0; i < n; ++i) {
            diag += at(i, i) * at(i, i);
            for (int j = i + 1; j < n; ++j) off += at(i, j) * at(i, j);
        }
        if (off <= 1e-18 * std::max(1.0, diag)) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = at(p, q);
                if (std::fabs(apq) < 1e-15) continue;
                const double theta = (at(q, q) - at(p, p)) / (2.0 * apq);
                const double t = (theta >= 0 ? 1.0 : -1.0) /
                                 (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (int i = 0; i < n; ++i) {
                    const double aip = at(i, p), aiq = at(i, q);
                    at(i, p) = c * aip - s * aiq;
                    at(i, q) = s * aip + c * aiq;
                }
                for (int i = 0; i < n; ++i) {
                    const double api = at(p, i), aqi = at(q, i);
                    at(p, i) = c * api - s * aqi;
                    at(q, i) = s * api + c * aqi;
                }
                for (int i = 0; i < n; ++i) {
                    const double vip = v[i][p], viq = v[i][q];
                    v[i][p] = c * vip - s * viq;
                    v[i][q] = s * vip + c * viq;
                }
            }
        }
    }

    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](int x, int y) { return at(x, x) > at(y, y); });
    eval.assign(n, 0.0);
    evec.assign(n, std::vector<double>(n, 0.0));
    for (int k = 0; k < n; ++k) {
        eval[k] = at(order[k], order[k]);
        int big = 0;
        for (int i = 1; i < n; ++i)
            if (std::fabs(v[i][order[k]]) > std::fabs(v[big][order[k]])) big = i;
        const double sign = v[big][order[k]] < 0 ? -1.0 : 1.0;
        for (int i = 0; i < n; ++i) evec[k][i] = sign * v[i][order[k]];
    }
}

// The OU fit of one 60-point path. A fit that fails the validity test gives
// zero signal, as the formula says.
struct Fit {
    bool valid = false;
    double b2 = 0.0;
    double mu = 0.0;
    double gain = 0.0;  // gain'
    double var = 1.0;
    double p = 0.0;
};

Fit fitPath(const std::vector<double>& xs, double h, double costMult) {
    Fit f;
    const int n = (int)xs.size();
    if (n < 12) return f;
    const int m = n - 1;
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < m; ++i) { mx += xs[i]; my += xs[i + 1]; }
    mx /= m; my /= m;
    double sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < m; ++i) {
        const double dx = xs[i] - mx;
        sxx += dx * dx;
        sxy += dx * (xs[i + 1] - my);
    }
    if (sxx < 1e-14) return f;
    const double b = sxy / sxx;
    const double a = my - b * mx;
    const double b2 = b + (1.0 + 3.0 * b) / 60.0;
    if (!(b2 > 0.0 && b2 < 0.95)) return f;

    double ss = 0.0;
    for (int i = 0; i < m; ++i) {
        const double r = xs[i + 1] - (a + b * xs[i]);
        ss += r * r;
    }
    const double sd = std::sqrt(ss / std::max(1, m - 2));
    const double denom = std::sqrt(std::max(1e-12, 1.0 - b2 * b2));
    const double sigma = sd / denom;
    const double mu = a / (1.0 - b2);
    const double raw = (1.0 - std::pow(b2, h)) * (mu - xs.back());
    const double net = (raw > 0 ? 1.0 : -1.0) *
                       std::max(std::fabs(raw) - costMult * MARKET_COST, 0.0);
    double var = sigma * sigma * (1.0 - std::pow(b2, 2.0 * h));
    if (!std::isfinite(var) || var <= 0.0) var = 1e-8;
    f.valid = true;
    f.b2 = b2;
    f.mu = mu;
    f.gain = net;
    f.var = var;
    f.p = normCdf(std::fabs(net) / std::sqrt(var));
    return f;
}

// The target of one expert: demeaned signal, gross exposure 1.
void dollarNeutral(std::vector<double>& v) {
    if (v.empty()) return;
    double mean = 0.0;
    for (double x : v) mean += x;
    mean /= (double)v.size();
    double gross = 0.0;
    for (double& x : v) { x -= mean; gross += std::fabs(x); }
    if (gross < 1e-12) {
        for (double& x : v) x = 0.0;
        return;
    }
    for (double& x : v) x /= gross;
}

double clampd(double v, double lo, double hi) { return std::max(lo, std::min(hi, v)); }

void jnum(std::ostringstream& o, double v) {
    if (!std::isfinite(v)) v = 0.0;
    o << v;
}

// A small HTTPS GET through curl. The engine does not link a TLS stack, and
// curl is on every Linux host that runs this build. No key, no signup.
bool httpGet(const std::string& url, std::string& out) {
#ifdef _WIN32
    (void)url;
    (void)out;
    return false;
#else
    const std::string cmd =
        "curl -sS -m 20 -H \"User-Agent: Mozilla/5.0\" \"" + url + "\" 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return false;
    char buf[4096];
    std::size_t n = 0;
    out.clear();
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) out.append(buf, n);
    const int rc = pclose(pipe);
    return rc == 0 && !out.empty();
#endif
}

// Read a JSON array of numbers. "null" becomes NaN and is skipped later.
std::vector<double> jsonNumberArray(const std::string& body, const std::string& key) {
    std::vector<double> v;
    std::size_t p = body.find(key);
    if (p == std::string::npos) return v;
    p = body.find('[', p + key.size());
    if (p == std::string::npos) return v;
    ++p;
    while (p < body.size() && body[p] != ']') {
        const char c = body[p];
        if (c == ',' || c == ' ' || c == '\n' || c == '\r' || c == '\t') { ++p; continue; }
        if (body.compare(p, 4, "null") == 0) { v.push_back(std::nan("")); p += 4; continue; }
        char* end = nullptr;
        const double d = std::strtod(body.c_str() + p, &end);
        if (end == body.c_str() + p) { ++p; continue; }
        v.push_back(d);
        p = (std::size_t)(end - body.c_str());
    }
    return v;
}

std::string isoDate(double stamp) {
    const std::time_t t = (std::time_t)stamp;
    std::tm tmv{};
#ifdef _WIN32
    gmtime_s(&tmv, &t);
#else
    gmtime_r(&t, &tmv);
#endif
    char b[16];
    std::snprintf(b, sizeof(b), "%04d-%02d-%02d", tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday);
    return b;
}

bool readBars(const std::string& path,
              std::map<std::string, std::map<std::string, double>>& bars) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (line.size() < 8) continue;
        const std::size_t a = line.find(',');
        if (a == std::string::npos) continue;
        const std::size_t b = line.find(',', a + 1);
        if (b == std::string::npos) continue;
        std::string sym = line.substr(0, a);
        std::string date = line.substr(a + 1, b - a - 1);
        while (!sym.empty() && (sym.back() == '\r' || sym.back() == ' ')) sym.pop_back();
        while (!date.empty() && (date.back() == '\r' || date.back() == ' ')) date.pop_back();
        double px = 0.0;
        try { px = std::stod(line.substr(b + 1)); } catch (...) { continue; }
        if (px > 0.0) bars[sym][date] = px;
    }
    return !bars.empty();
}

std::string jstr(const std::string& s) {
    std::ostringstream o;
    o << '"';
    for (char c : s) {
        if (c == '"' || c == '\\') o << '\\' << c;
        else if (c == '\n' || c == '\r' || c == '\t') o << ' ';
        else o << c;
    }
    o << '"';
    return o.str();
}

}  // namespace

Engine& Engine::get() {
    static Engine engine;
    return engine;
}

Engine::Engine() = default;

Engine::~Engine() { halt(); }

void Engine::halt() {
    running_.store(false);
    if (worker_.joinable()) worker_.join();
    if (fetcher_.joinable()) fetcher_.join();
}

void Engine::load(const std::string& path) {
    std::ifstream in(path);
    if (!in) return;

    std::map<std::string, std::map<std::string, double>> bars;
    std::set<std::string> dates;
    std::string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
        if (line.size() < 6) continue;
        std::size_t a = line.find(',');
        if (a == std::string::npos) continue;
        std::size_t b = line.find(',', a + 1);
        if (b == std::string::npos) continue;
        std::string sym = line.substr(0, a);
        std::string date = line.substr(a + 1, b - a - 1);
        double px = 0.0;
        try { px = std::stod(line.substr(b + 1)); } catch (...) { continue; }
        if (px <= 0.0) continue;
        while (!sym.empty() && (sym.back() == '\r' || sym.back() == ' ')) sym.pop_back();
        while (!date.empty() && (date.back() == '\r' || date.back() == ' ')) date.pop_back();
        bars[sym][date] = px;
        dates.insert(date);
    }
    if (dates.size() < 150 || bars.size() < 8) return;

    dates_.assign(dates.begin(), dates.end());
    const int T = (int)dates_.size();

    symbols_.clear();
    etfs_.clear();
    for (const auto& [sym, series] : bars) {
        if (sectorTable().count(sym)) symbols_.push_back(sym);
        else etfs_.push_back(sym);
    }
    std::sort(symbols_.begin(), symbols_.end());
    std::sort(etfs_.begin(), etfs_.end());
    if (symbols_.empty()) return;

    std::map<std::string, int> etfIndex;
    for (int i = 0; i < (int)etfs_.size(); ++i) etfIndex[etfs_[i]] = i;

    close_.assign(symbols_.size() + etfs_.size(), std::vector<double>(T, 0.0));
    sector_of_.assign(symbols_.size(), 0);
    const int nStocks = (int)symbols_.size();

    auto fill = [&](const std::string& sym, std::vector<double>& out) {
        auto it = bars.find(sym);
        if (it == bars.end()) return false;
        double last = 0.0;
        bool seen = false;
        for (int t = 0; t < T; ++t) {
            auto p = it->second.find(dates_[t]);
            if (p != it->second.end()) { last = p->second; seen = true; }
            else if (!seen) {
                auto first = it->second.begin();
                if (first != it->second.end()) last = first->second;
            }
            out[t] = last;
        }
        return true;
    };

    for (int i = 0; i < nStocks; ++i) {
        if (!fill(symbols_[i], close_[(std::size_t)i])) return;
        auto s = sectorTable().find(symbols_[i]);
        const std::string sector = s == sectorTable().end() ? "SPY" : s->second;
        auto e = etfIndex.find(sector);
        sector_of_[i] = e == etfIndex.end() ? 0 : e->second;
    }
    for (int k = 0; k < (int)etfs_.size(); ++k)
        if (!fill(etfs_[k], close_[(std::size_t)nStocks + k])) return;

    ret_.assign(close_.size(), std::vector<double>(T, 0.0));
    for (std::size_t i = 0; i < close_.size(); ++i)
        for (int t = 1; t < T; ++t) {
            const double a = close_[i][t - 1], b = close_[i][t];
            ret_[i][t] = (a > 0.0 && b > 0.0) ? std::log(b / a) : 0.0;
        }

    days_.assign(T, DayState{});
    loaded_ = true;
}

void Engine::precompute() {
    if (!loaded_) return;
    const int T = (int)dates_.size();
    const int N = (int)symbols_.size();
    const int E = (int)etfs_.size();
    if (N < 6 || (int)ret_.size() < N + E) return;

    // Beta and the sector-neutral return for every bar.
    std::vector<std::vector<double>> beta(N, std::vector<double>(T, 0.0));
    std::vector<std::vector<double>> u(N, std::vector<double>(T, 0.0));
    for (int i = 0; i < N; ++i) {
        const int s = N + sector_of_[i];
        for (int t = 60; t < T; ++t) {
            double mx = 0.0, my = 0.0;
            for (int j = t - 60; j < t; ++j) {
                mx += ret_[(std::size_t)i][j];
                my += ret_[(std::size_t)s][j];
            }
            mx /= 60.0; my /= 60.0;
            double sxx = 0.0, sxy = 0.0;
            for (int j = t - 60; j < t; ++j) {
                const double dx = ret_[(std::size_t)i][j] - mx;
                sxx += dx * dx;
                sxy += dx * (ret_[(std::size_t)s][j] - my);
            }
            const double b = sxx > 1e-14 ? sxy / sxx : 1.0;
            beta[i][t] = clampd(b, -3.0, 3.0);
            u[i][t] = ret_[(std::size_t)i][t] - beta[i][t] * ret_[(std::size_t)s][t];
        }
    }

    const int pca_start = 60 + 120;  // beta window, then covariance window
    first_day_ = pca_start + 59;     // the X/Y path needs 60 grounded bars
    if (first_day_ >= T - 30) first_day_ = std::max(1, T - 30);
    test_day_ = first_day_ + (int)((T - first_day_) * 0.6);
    hold_day_ = first_day_ + (int)((T - first_day_) * 0.8);
    if (hold_day_ <= test_day_) hold_day_ = test_day_ + 20;

    // Rolling PCA of the residual cross-section and the feature grounding.
    std::vector<double> cov((std::size_t)N * N, 0.0);
    std::vector<double> mean(N, 0.0);
    for (int t = pca_start; t < T; ++t) {
        const int lo = std::max(0, t - PCA_WINDOW + 1);
        const int len = t - lo + 1;
        for (int i = 0; i < N; ++i) {
            double m = 0.0;
            for (int j = t; j >= lo; --j) m += u[i][j];
            m /= len;
            mean[i] = m;
        }
        for (int i = 0; i < N; ++i) {
            for (int k = i; k < N; ++k) {
                double c = 0.0;
                for (int j = t; j >= lo; --j)
                    c += (u[i][j] - mean[i]) * (u[k][j] - mean[k]);
                c /= std::max(1, len - 1);
                cov[(std::size_t)i * N + k] = c;
                cov[(std::size_t)k * N + i] = c;
            }
        }

        std::vector<double> eval;
        std::vector<std::vector<double>> evec;
        jacobiEigen(cov, N, eval, evec);

        DayState& ds = days_[t];
        ds.has = true;
        ds.beta.assign(N, 0.0);
        ds.u.assign(N, 0.0);
        ds.e.assign(N, 0.0);
        ds.load.assign(N, std::array<double, MARKET_FACTORS>{});
        ds.z.assign(N, std::array<double, MARKET_FEATURES>{});

        std::array<double, MARKET_FACTORS> fv{};
        for (int f = 0; f < MARKET_FACTORS; ++f) {
            double v = 0.0;
            for (int i = 0; i < N; ++i) v += evec[f][i] * u[i][t];
            fv[f] = v;
        }
        for (int i = 0; i < N; ++i) {
            ds.beta[i] = beta[i][t];
            ds.u[i] = u[i][t];
            double fit = 0.0;
            for (int f = 0; f < MARKET_FACTORS; ++f) {
                ds.load[i][f] = evec[f][i];
                fit += ds.load[i][f] * fv[f];
            }
            ds.e[i] = u[i][t] - fit;
        }

        // Features: the 12 loadings, log SD of u, and the 60-day return.
        std::array<std::array<double, MARKET_FEATURES>, 32> raw{};
        for (int i = 0; i < N && i < 32; ++i) {
            for (int f = 0; f < MARKET_FACTORS; ++f) raw[i][f] = ds.load[i][f];
            double m = 0.0, v = 0.0;
            for (int j = t - 59; j <= t; ++j) m += u[i][j];
            m /= 60.0;
            for (int j = t - 59; j <= t; ++j) { const double d = u[i][j] - m; v += d * d; }
            v /= 59.0;
            raw[i][MARKET_FACTORS] = std::log(std::sqrt(std::max(v, 1e-8)) + 1e-8);
            double mom = 0.0;
            for (int j = t - 59; j <= t; ++j) mom += ret_[(std::size_t)i][j];
            raw[i][MARKET_FACTORS + 1] = mom;
        }
        for (int f = 0; f < MARKET_FEATURES; ++f) {
            double m = 0.0, v = 0.0;
            for (int i = 0; i < N; ++i) m += raw[i][f];
            m /= N;
            for (int i = 0; i < N; ++i) { const double d = raw[i][f] - m; v += d * d; }
            const double sd = std::sqrt(v / std::max(1, N - 1));
            for (int i = 0; i < N; ++i)
                ds.z[i][f] = sd > 1e-12 ? (raw[i][f] - m) / sd : 0.0;
        }
    }
}

void Engine::learnRegimes() {
    if (!loaded_) return;
    const int T = (int)dates_.size();
    const int N = (int)symbols_.size();
    brain_.assign(N, std::vector<double>(T, 0.0));

    // The brain sees the market as a sequence of state words and learns the
    // order of the regimes. It trains on the part of the history before the
    // test window, so its opinion in the test is not a memory of it.
    auto word = [](double r) {
        if (r > 0.004) return std::string("up");
        if (r < -0.004) return std::string("down");
        return std::string("flat");
    };
    for (int i = 0; i < N; ++i) {
        std::vector<std::string> seq;
        seq.reserve(T);
        for (int t = 1; t < test_day_; ++t) seq.push_back(word(ret_[(std::size_t)i][t]));
        if (seq.size() > 4) HyperBrain::get().observe(seq);

        for (int t = std::max(2, first_day_); t < T; ++t) {
            std::deque<std::string> ctx;
            for (int j = t - 3; j < t; ++j) if (j >= 1) ctx.push_back(word(ret_[(std::size_t)i][j]));
            if (ctx.empty()) continue;
            const double su = HyperBrain::get().score(ctx, "up");
            const double sd = HyperBrain::get().score(ctx, "down");
            const double total = su + sd;
            brain_[i][t] = total > 1e-9 ? (su - sd) / total : 0.0;
        }
    }
}

Snapshot Engine::evaluate(const Genes& g, bool detail) const {
    std::lock_guard<std::mutex> dlock(data_mutex_);
    Snapshot s;
    if (!loaded_ || first_day_ >= (int)dates_.size()) return s;
    s.ok = true;
    s.days = (int)dates_.size();
    s.universe = (int)symbols_.size();
    s.asof = dates_.back();

    const int T = (int)dates_.size();
    const int N = (int)symbols_.size();
    const int knn = (int)clampd(std::round(g.knn), 3.0, 14.0);
    const double horizon = clampd(g.horizon, 1.0, 20.0);

    std::vector<double> held(N, 0.0), heldPrev(N, 0.0), turnPrev(N, 0.0);
    std::vector<std::vector<double>> histX(T), histY(T);
    double piX = MARKET_PI_START, piY = MARKET_PI_START;

    double sumRX = 0.0, sumRX2 = 0.0;
    int nRX = 0;
    double sumRY = 0.0, sumRY2 = 0.0;
    int nRY = 0;

    std::vector<double> pnl;
    std::vector<std::string> pnlDate;
    double eq = 1.0;
    double peak = 1.0;
    double maxDD = 0.0;

    for (int t = first_day_; t < T; ++t) {
        const DayState& d = days_[(std::size_t)t];
        if (!d.has) continue;

        // What the book decided yesterday earns today.
        if (t > first_day_) {
            double r = 0.0;
            for (int i = 0; i < N; ++i) r += heldPrev[(std::size_t)i] * ret_[(std::size_t)i][t];
            pnl.push_back(r);
            pnlDate.push_back(dates_[(std::size_t)t]);
            eq *= (1.0 + r);
            if (t >= test_day_) {
                peak = std::max(peak, eq);
                maxDD = std::max(maxDD, 1.0 - eq / std::max(peak, 1e-9));
            }
        }

        // Distances, nearest neighbours and their weights.
        std::vector<std::vector<std::pair<double, int>>> near(N);
        std::vector<std::vector<double>> qmat(N, std::vector<double>(N, 0.0));
        for (int i = 0; i < N; ++i) {
            std::vector<std::pair<double, int>> ds;
            for (int k = 0; k < N; ++k) {
                if (k == i) continue;
                double sum = 0.0;
                for (int f = 0; f < MARKET_FEATURES; ++f) {
                    const double dz = d.z[i][f] - d.z[k][f];
                    sum += g.w[f] * dz * dz;
                }
                ds.emplace_back(sum, k);
            }
            std::sort(ds.begin(), ds.end());
            near[i] = ds;
            const int kk = std::min(knn, (int)ds.size());
            if (kk < 1) continue;
            std::vector<double> med;
            for (int j = 0; j < kk; ++j) med.push_back(ds[j].first);
            std::sort(med.begin(), med.end());
            double h = med[med.size() / 2];
            h = std::max(h, 1e-6) * clampd(g.hmult, 0.15, 8.0);
            double total = 0.0;
            for (int j = 0; j < kk; ++j) total += std::exp(-ds[j].first / h);
            if (total <= 1e-12) continue;
            for (int j = 0; j < kk; ++j) {
                const double w = std::exp(-ds[j].first / h) / total;
                qmat[i][ds[j].second] = w;
            }
        }

        std::vector<double> drive(N, 0.0), driveX(N, 0.0), driveY(N, 0.0);
        std::vector<double> targetX(N, 0.0), targetY(N, 0.0);
        std::vector<Fit> fx(N), fy(N);
        std::vector<double> xNow(N, 0.0), yNow(N, 0.0);

        for (int i = 0; i < N; ++i) {
            std::vector<double> xs, ys;
            xs.reserve(60);
            ys.reserve(60);
            double cx = 0.0, cy = 0.0;
            for (int j = t - 59; j <= t; ++j) {
                const DayState& dj = days_[(std::size_t)j];
                if (!dj.has) continue;
                cx += dj.e[i];
                double peer = 0.0;
                for (int k = 0; k < N; ++k) if (qmat[i][k] > 0.0) peer += qmat[i][k] * dj.e[k];
                cy += dj.e[i] - peer;
                xs.push_back(cx);
                ys.push_back(cy);
            }
            if (xs.size() < 20) continue;
            xNow[i] = cx;
            yNow[i] = cy;
            fx[i] = fitPath(xs, horizon, clampd(g.cost, 0.2, 8.0));
            fy[i] = fitPath(ys, horizon, clampd(g.cost, 0.2, 8.0));

            // The brain's direction is a confidence term, not a signal of its
            // own. It can only move p, and the gene decides by how much.
            const double bd = clampd(brain_[i][t], -1.0, 1.0);
            const double signX = fx[i].gain > 0 ? 1.0 : (fx[i].gain < 0 ? -1.0 : 0.0);
            const double signY = fy[i].gain > 0 ? 1.0 : (fy[i].gain < 0 ? -1.0 : 0.0);
            const double tilt = clampd(g.tilt, 0.0, 1.0);
            const double px = clampd(fx[i].p * (1.0 + tilt * bd * signX), 0.0, 1.0);
            const double py = clampd(fy[i].p * (1.0 + tilt * bd * signY), 0.0, 1.0);

            driveX[i] = px * fx[i].gain / fx[i].var;
            driveY[i] = py * fy[i].gain / fy[i].var;
            drive[i] = piX * driveX[i] + piY * driveY[i];
        }

        if (detail && t == T - 1) {
            for (int i = 0; i < N; ++i) {
                StockRow r;
                r.symbol = symbols_[(std::size_t)i];
                auto sec = sectorTable().find(r.symbol);
                r.sector = sec == sectorTable().end() ? "" : sec->second;
                r.last = close_[(std::size_t)i][t];
                r.ret = ret_[(std::size_t)i][t];
                r.beta = d.beta[i];
                r.resid = d.e[i];
                r.drive = drive[i];
                r.expect = piX * fx[i].gain + piY * fy[i].gain;
                r.gainX = fx[i].gain;
                r.gainY = fy[i].gain;
                r.pX = fx[i].p;
                r.pY = fy[i].p;
                r.p = piX * fx[i].p + piY * fy[i].p;
                r.xNow = xNow[i];
                r.yNow = yNow[i];
                r.brainDir = brain_[i][t];
                r.target = 0.0;
                r.held = 0.0;
                s.stocks.push_back(r);
            }
        }

        targetX = driveX;
        targetY = driveY;
        dollarNeutral(targetX);
        dollarNeutral(targetY);
        std::vector<double> target = drive;
        dollarNeutral(target);

        histX[(std::size_t)t] = targetX;
        histY[(std::size_t)t] = targetY;

        turnPrev = held;
        for (int i = 0; i < N; ++i)
            held[i] = held[i] + clampd(g.k, 0.01, 0.95) * (target[i] - held[i]);

        // Realized profit of each expert's own portfolio over the last H bars.
        const int back = (int)horizon;
        if (t - back >= first_day_ &&
            (int)histX[(std::size_t)(t - back)].size() == N &&
            (int)histY[(std::size_t)(t - back)].size() == N) {
            double realX = 0.0, realY = 0.0;
            for (int i = 0; i < N; ++i) {
                double cum = 0.0;
                for (int j = t - back + 1; j <= t; ++j) cum += ret_[(std::size_t)i][j];
                realX += histX[(std::size_t)(t - back)][i] * cum;
                realY += histY[(std::size_t)(t - back)][i] * cum;
            }
            sumRX += realX; sumRX2 += realX * realX; ++nRX;
            sumRY += realY; sumRY2 += realY * realY; ++nRY;
            const double vx = std::max(1e-12, sumRX2 / nRX - (sumRX / nRX) * (sumRX / nRX));
            const double vy = std::max(1e-12, sumRY2 / nRY - (sumRY / nRY) * (sumRY / nRY));
            const double sx = std::sqrt(vx), sy = std::sqrt(vy);
            const double eta = clampd(g.eta, 0.01, 1.5);
            piX = std::max(piX * std::exp(eta * realX / sx), clampd(g.floor, 0.01, 0.45));
            piY = std::max(piY * std::exp(eta * realY / sy), clampd(g.floor, 0.01, 0.45));
            const double sum = piX + piY;
            if (sum > 1e-12) { piX /= sum; piY /= sum; }
        }

        heldPrev = held;

        if (detail) s.equityDates.push_back(dates_[(std::size_t)t]);
        if (detail) s.equity.push_back(eq);
    }

    // Two windows: the selection window the evolution hill-climbs on, and a
    // holdout it never sees. The KPI reports the holdout, so a rising number
    // is not just the genome learning the window it was scored on.
    auto windowStats = [&](const std::string& from, const std::string& to,
                           double& sharpe, double& hit, double& total) {
        double mean = 0.0, var = 0.0, sum = 0.0;
        int n = 0, wins = 0;
        for (std::size_t k = 0; k < pnl.size(); ++k) {
            if (pnlDate[k] < from || pnlDate[k] >= to) continue;
            mean += pnl[k];
            sum += pnl[k];
            ++n;
            if (pnl[k] > 0.0) ++wins;
        }
        total = sum;
        if (n < 2) { sharpe = 0.0; hit = 0.0; return; }
        mean /= n;
        for (std::size_t k = 0; k < pnl.size(); ++k) {
            if (pnlDate[k] < from || pnlDate[k] >= to) continue;
            const double d = pnl[k] - mean;
            var += d * d;
        }
        var /= (n - 1);
        sharpe = var > 1e-16 ? mean / std::sqrt(var) * std::sqrt(252.0) : 0.0;
        hit = (double)wins / (double)n;
    };
    const std::string holdFrom = dates_[(std::size_t)hold_day_];
    windowStats(holdFrom, "9999", s.sharpe, s.hit, s.totalReturn);

    // The evolution does not chase one lucky window. It is scored on four
    // contiguous folds of the selection period, and the score is the mean
    // Sharpe less half the spread. A gene must help more than one regime.
    {
        const int lo = first_day_, hi = hold_day_;
        const int fold = std::max(1, (hi - lo) / 4);
        std::vector<double> scores;
        for (int f = 0; f < 4; ++f) {
            const int a = lo + f * fold;
            const int b = (f == 3) ? hi : std::min(hi, a + fold);
            if (b - a < 10) continue;
            double sh = 0.0, hh = 0.0, tt = 0.0;
            windowStats(dates_[(std::size_t)a], dates_[(std::size_t)b], sh, hh, tt);
            scores.push_back(sh);
        }
        if (!scores.empty()) {
            double m = 0.0, v = 0.0;
            for (double x : scores) m += x;
            m /= (double)scores.size();
            for (double x : scores) v += (x - m) * (x - m);
            v /= (double)scores.size();
            s.select = m - 0.5 * std::sqrt(v);
        }
    }
    s.note = std::to_string(hold_day_ - first_day_) + " select days · " +
             std::to_string(T - hold_day_) + " holdout · drawdown " +
             std::to_string((int)std::round(100.0 * maxDD)) + "%";

    s.piX = piX;
    s.piY = piY;
    s.tilt = clampd(g.tilt, 0.0, 1.0);

    if (detail && !s.stocks.empty()) {
        for (auto& r : s.stocks) {
            r.target = 0.0;
            r.held = 0.0;
        }
        // Re-read the final targets from the last loop pass.
        std::vector<double> dv;
        for (auto& r : s.stocks) dv.push_back(r.drive);
        dollarNeutral(dv);
        for (std::size_t i = 0; i < s.stocks.size() && i < held.size(); ++i) {
            s.stocks[i].target = dv[i];
            s.stocks[i].held = held[i];
            s.stocks[i].signal = s.stocks[i].target > 0.005 ? 1
                                : (s.stocks[i].target < -0.005 ? -1 : 0);
        }
        double gross = 0.0, turn = 0.0;
        for (std::size_t i = 0; i < held.size(); ++i) {
            gross += std::fabs(held[i]);
            turn += std::fabs(held[i] - turnPrev[i]);
        }
        s.gross = gross;
        s.turnover = turn;

        // Neighbour table of the last bar, for the UI.
        const DayState& last = days_.back();
        std::vector<std::vector<std::pair<double, int>>> ds(N);
        for (int i = 0; i < N; ++i) {
            for (int k = 0; k < N; ++k) {
                if (k == i) continue;
                double sum = 0.0;
                for (int f = 0; f < MARKET_FEATURES; ++f) {
                    const double dz = last.z[i][f] - last.z[k][f];
                    sum += g.w[f] * dz * dz;
                }
                ds[i].emplace_back(sum, k);
            }
            std::sort(ds[i].begin(), ds[i].end());
            const int kk = std::min(knn, (int)ds[i].size());
            std::vector<double> med;
            for (int j = 0; j < kk; ++j) med.push_back(ds[i][j].first);
            std::sort(med.begin(), med.end());
            const double h = std::max(1e-6, med.empty() ? 1e-6 : med[med.size() / 2]) *
                             clampd(g.hmult, 0.15, 8.0);
            double total = 0.0;
            for (int j = 0; j < kk; ++j) total += std::exp(-ds[i][j].first / h);
            for (int j = 0; j < std::min(4, kk); ++j) {
                Peer p;
                p.symbol = symbols_[(std::size_t)ds[i][j].second];
                p.q = total > 1e-12 ? std::exp(-ds[i][j].first / h) / total : 0.0;
                p.d = std::sqrt(std::max(0.0, ds[i][j].first));
                s.peers[symbols_[(std::size_t)i]].push_back(p);
            }
        }

        std::sort(s.stocks.begin(), s.stocks.end(),
                  [](const StockRow& a, const StockRow& b) {
                      return std::fabs(a.drive) > std::fabs(b.drive);
                  });
    }

    if (detail) {
        const auto field = cognition::snapshot();
        s.curiosity = field.curiosity;
        s.phi = field.phi;
        s.attention = field.attention;
        s.selfGain = SelfWeb::get().selfGain();
    }
    return s;
}

void Engine::touchWeb(const Snapshot& s) {
    auto& web = SelfWeb::get();

    // The market outcome becomes the self model's own report. Trust follows
    // the holdout, and the self gain that comes back scales the brain tilt.
    SelfView view;
    view.trust = clampd(0.5 + s.sharpe / 4.0, 0.05, 0.95);
    view.valence = clampd(s.totalReturn * 6.0, -1.0, 1.0);
    view.arousal = clampd(s.turnover * 2.0, 0.0, 1.0);
    view.attention = clampd(s.attention, 0.0, 1.0);
    view.phi = clampd(s.phi, 0.0, 1.0);
    view.uncertainty = clampd(1.0 - s.hit, 0.0, 1.0);
    view.mood = s.totalReturn > 0.01 ? "bull" : (s.totalReturn < -0.01 ? "bear" : "flat");
    view.note = "market book holds " + std::to_string((int)std::round(100.0 * s.gross)) +
                " percent gross and the holdout sharpe is " +
                std::to_string((int)std::round(s.sharpe * 100)) + ".";
    web.readSelf(view, {}, {});

    for (const auto& [sym, peers] : s.peers)
        for (const auto& p : peers)
            web.link("m:" + sym, "m:" + p.symbol, p.q);
    if (!s.stocks.empty()) {
        web.link("self:market", "m:" + s.stocks.front().symbol,
                 std::fabs(s.stocks.front().held) + 0.01);
        web.link("self:market", "field:curiosity", s.curiosity);
        web.link("self:market", "self:trust", 0.5);
        for (const auto& st : s.stocks)
            web.link("self:market", "m:" + st.symbol, std::fabs(st.held) + 0.02);
    }
}

void Engine::boot(const std::string& path) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (loaded_) return;
    load(path);
    if (!loaded_) {
        log_.push_back("no bars at " + path + " — market engine idle");
        return;
    }
    precompute();
    learnRegimes();
    loadGenome();
    Snapshot s = evaluate(best_, true);
    bestScore_ = s.select;
    log_.push_back("online: " + std::to_string(s.universe) + " stocks, " +
                   std::to_string(s.days) + " bars, test Sharpe " + std::to_string(s.sharpe));
    loaded_ = true;
    touchWeb(s);
    running_.store(true);
    worker_ = std::thread(&Engine::evolveLoop, this);
    fetcher_ = std::thread(&Engine::fetchLoop, this);
}

std::string Engine::brief() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!loaded_) return "idle";
    std::ostringstream o;
    o << symbols_.size() << " stocks, " << dates_.size() << " bars, gen " << generation_
      << ", select Sharpe " << bestScore_;
    return o.str();
}

Genes Engine::genes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return best_;
}

void Engine::evolveLoop() {
    int idle = 0;
    while (running_.load()) {
        step();
        std::this_thread::sleep_for(std::chrono::milliseconds(220));
        if (++idle % 200 == 0) {
            // The web is shared with the language core. Refresh the market
            // part of it now and then, not on every generation.
            try {
                const Genes g = genes();
                Snapshot s = evaluate(g, true);
                touchWeb(s);
            } catch (...) {}
        }
    }
}

void Engine::step() {
    Genes child;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!loaded_) return;
        child = best_;
    }

    static thread_local std::mt19937_64 rng(std::random_device{}());
    std::normal_distribution<double> normal(0.0, 1.0);

    double curiosity = 0.0, attention = 0.0;
    try {
        const auto field = cognition::snapshot();
        curiosity = field.curiosity;
        attention = field.attention;
    } catch (...) {}

    const double sigma = 0.10 + 0.30 * clampd(curiosity, 0.0, 1.0);
    int mutations = 1 + (int)std::lround(clampd(attention, 0.0, 1.0) * 2.0);
    if (mutations < 1) mutations = 1;

    // Every so often, jump: a fresh genome keeps the search from settling in
    // the first valley it finds.
    bool restart = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        restart = generation_ > 0 && generation_ % 97 == 0;
    }

    auto mutate = [&](std::size_t idx) {
        const double step = sigma * normal(rng);
        if (restart) {
            static thread_local std::uniform_real_distribution<double> u(0.0, 1.0);
            switch (idx) {
                case 0: child.knn = std::round(4.0 + u(rng) * 8.0); return;
                case 1: child.hmult = 0.3 + u(rng) * 2.5; return;
                case 2: child.k = 0.05 + u(rng) * 0.7; return;
                case 3: child.eta = 0.05 + u(rng) * 1.0; return;
                case 4: child.floor = 0.02 + u(rng) * 0.35; return;
                case 5: child.cost = 0.5 + u(rng) * 4.0; return;
                case 6: child.horizon = std::round(2.0 + u(rng) * 12.0); return;
                case 7: child.tilt = u(rng) * 0.9; return;
                default: child.w[idx - 8] = 0.2 + u(rng) * 2.6; return;
            }
        }
        switch (idx) {
            case 0: child.knn = std::round(clampd(child.knn + step * 3.0, 3.0, 14.0)); break;
            case 1: child.hmult = clampd(child.hmult * (1.0 + step * 0.4), 0.15, 6.0); break;
            case 2: child.k = clampd(child.k + step * 0.12, 0.02, 0.9); break;
            case 3: child.eta = clampd(child.eta * (1.0 + step * 0.4), 0.02, 1.4); break;
            case 4: child.floor = clampd(child.floor * (1.0 + step * 0.4), 0.02, 0.45); break;
            case 5: child.cost = clampd(child.cost + step * 0.6, 0.3, 8.0); break;
            case 6: child.horizon = std::round(clampd(child.horizon + step * 3.0, 2.0, 18.0)); break;
            case 7: child.tilt = clampd(child.tilt + step * 0.2, 0.0, 0.9); break;
            default: child.w[idx - 8] = clampd(child.w[idx - 8] + step * 0.5, 0.1, 3.0); break;
        }
    };

    for (int m = 0; m < mutations; ++m)
        mutate((std::size_t)(rng() % (8 + MARKET_FEATURES)));

    for (auto& w : child.w) if (!std::isfinite(w) || w <= 0.0) w = 1.0;

    const Snapshot s = evaluate(child, false);
    double score = s.select;
    if (!std::isfinite(score)) score = -1e9;

    std::lock_guard<std::mutex> lock(mutex_);
    ++generation_;
    ++trials_;
    if (score > bestScore_ + 0.02) {
        bestScore_ = score;
        best_ = child;
        ++accepted_;
        std::ostringstream o;
        o << "g" << generation_ << " +" << std::fixed << std::setprecision(2) << score
          << " · knn " << (int)child.knn << " · h " << std::setprecision(2) << child.hmult
          << " · k " << child.k << " · η " << child.eta << " · M " << child.cost
          << " · H " << (int)child.horizon;
        log_.push_back(o.str());
        if (log_.size() > 40) log_.erase(log_.begin());
        if (generation_ % 3 == 0) saveGenome();
    }
    // The counter survives a restart too, so the page does not start at zero.
    if (generation_ % 20 == 0) saveGenome();
}

bool Engine::refresh() {
    bool expected = false;
    if (!fetching_.compare_exchange_strong(expected, true)) return false;
    if (!loaded_) { fetching_.store(false); return false; }

    // Every symbol the engine trades, plus the sector ETFs and SPY.
    std::vector<std::string> list;
    for (const auto& [sym, sector] : sectorTable()) {
        (void)sector;
        list.push_back(sym);
    }
    for (const char* etf : {"XLK", "XLY", "XLP", "XLF", "XLV", "XLE", "XLI", "SPY"})
        list.push_back(etf);

    std::map<std::string, std::map<std::string, double>> bars;
    readBars("market/prices.csv", bars);

    int got = 0, added = 0;
    for (const std::string& sym : list) {
        const std::string url = "https://query1.finance.yahoo.com/v8/finance/chart/" + sym +
                                "?range=2y&interval=1d";
        std::string body;
        if (!httpGet(url, body)) continue;
        const std::vector<double> stamps = jsonNumberArray(body, "\"timestamp\":");
        const std::vector<double> closes = jsonNumberArray(body, "\"close\":");
        if (stamps.size() != closes.size() || stamps.empty()) continue;
        bool any = false;
        for (std::size_t i = 0; i < closes.size(); ++i) {
            if (!std::isfinite(closes[i]) || closes[i] <= 0.0) continue;
            const std::string date = isoDate(stamps[i]);
            auto it = bars[sym].find(date);
            if (it == bars[sym].end()) ++added;
            bars[sym][date] = closes[i];
            any = true;
        }
        if (any) ++got;
    }

    if (got < 5) {
        std::lock_guard<std::mutex> lock(mutex_);
        fetch_note_ = "cached bars · fetch failed";
        fetching_.store(false);
        return false;
    }

    const std::string tmp = "market/prices.tmp.csv";
    {
        std::ofstream out(tmp);
        if (!out) {
            fetching_.store(false);
            return false;
        }
        out << "symbol,date,close\n";
        for (const auto& [sym, series] : bars) {
            for (const auto& [date, px] : series) {
                if (px <= 0.0) continue;
                out << sym << ',' << date << ',' << std::fixed << std::setprecision(4) << px << '\n';
            }
        }
    }

    bool ok = false;
    {
        std::lock_guard<std::mutex> dlock(data_mutex_);
        std::rename("market/prices.csv", "market/prices.prev.csv");
        std::rename(tmp.c_str(), "market/prices.csv");
        loaded_ = false;
        close_.clear();
        ret_.clear();
        days_.clear();
        symbols_.clear();
        etfs_.clear();
        sector_of_.clear();
        brain_.clear();
        load("market/prices.csv");
        if (loaded_) {
            precompute();
            learnRegimes();
            ok = true;
        } else {
            std::rename("market/prices.prev.csv", "market/prices.csv");
            load("market/prices.csv");
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::ostringstream o;
        o << (ok ? "live" : "cached bars · rebuild failed") << " · " << got << " symbols · "
          << added << " new bars";
        fetch_note_ = o.str();
    }
    fetching_.store(false);
    return ok;
}

std::string Engine::lastFetch() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return fetch_note_;
}

void Engine::fetchLoop() {
    // Let the boot finish, then pull once and again every six hours.
    for (int i = 0; i < 3 && running_.load(); ++i)
        std::this_thread::sleep_for(std::chrono::seconds(10));
    while (running_.load()) {
        try { refresh(); } catch (...) {}
        for (int i = 0; i < 4320 && running_.load(); ++i)
            std::this_thread::sleep_for(std::chrono::seconds(5));
    }
}

void Engine::saveGenome() const {
    // Called with mutex_ held.
    std::ofstream out("market/genome.txt");
    if (!out) return;
    out << "generation " << generation_ << "\n";
    out << "trials " << trials_ << "\n";
    out << "accepted " << accepted_ << "\n";
    out << "best " << bestScore_ << "\n";
    out << "knn " << best_.knn << "\n";
    out << "hmult " << best_.hmult << "\n";
    out << "k " << best_.k << "\n";
    out << "eta " << best_.eta << "\n";
    out << "floor " << best_.floor << "\n";
    out << "cost " << best_.cost << "\n";
    out << "horizon " << best_.horizon << "\n";
    out << "tilt " << best_.tilt << "\n";
    for (int f = 0; f < MARKET_FEATURES; ++f) out << "w" << f << " " << best_.w[f] << "\n";
}

bool Engine::loadGenome() {
    std::ifstream in("market/genome.txt");
    if (!in) {
        for (auto& w : best_.w) w = 1.0;
        return false;
    }
    std::string key;
    double value = 0.0;
    while (in >> key >> value) {
        if (key == "generation" && value >= 0) generation_ = (std::uint64_t)value;
        else if (key == "trials" && value >= 0) trials_ = (std::uint64_t)value;
        else if (key == "accepted" && value >= 0) accepted_ = (std::uint64_t)value;
        else if (key == "knn") best_.knn = value;
        else if (key == "hmult") best_.hmult = value;
        else if (key == "k") best_.k = value;
        else if (key == "eta") best_.eta = value;
        else if (key == "floor") best_.floor = value;
        else if (key == "cost") best_.cost = value;
        else if (key == "horizon") best_.horizon = value;
        else if (key == "tilt") best_.tilt = value;
        else if (key.size() > 1 && key[0] == 'w') {
            const int idx = std::atoi(key.c_str() + 1);
            if (idx >= 0 && idx < MARKET_FEATURES) best_.w[idx] = value;
        }
    }
    for (auto& w : best_.w) if (!std::isfinite(w) || w <= 0.0) w = 1.0;
    return true;
}

Snapshot Engine::snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    Snapshot s = evaluate(best_, true);
    s.evo.generation = generation_;
    s.evo.trials = trials_;
    s.evo.accepted = accepted_;
    s.evo.best = bestScore_;
    s.evo.current = s.sharpe;
    s.evo.sigma = 0.10 + 0.30 * clampd(s.curiosity, 0.0, 1.0);
    s.evo.genes = {best_.knn, best_.hmult, best_.k, best_.eta, best_.floor,
                   best_.cost, best_.horizon, best_.tilt};
    s.evo.log = log_;
    s.fetched = fetch_note_;
    return s;
}

std::string Engine::json() {
    Snapshot s = snapshot();

    std::ostringstream o;
    o << std::fixed << std::setprecision(6);
    o << "{\"ok\":" << (s.ok ? "true" : "false")
      << ",\"asof\":" << jstr(s.asof)
      << ",\"days\":" << s.days
      << ",\"universe\":" << s.universe
      << ",\"sharpe\":";
    jnum(o, s.sharpe);
    o << ",\"hit\":";
    jnum(o, s.hit);
    o << ",\"total_return\":";
    jnum(o, s.totalReturn);
    o << ",\"turnover\":";
    jnum(o, s.turnover);
    o << ",\"gross\":";
    jnum(o, s.gross);
    o << ",\"pi\":{\"x\":";
    jnum(o, s.piX);
    o << ",\"y\":";
    jnum(o, s.piY);
    o << "},\"self\":{\"gain\":";
    jnum(o, s.selfGain);
    o << ",\"curiosity\":";
    jnum(o, s.curiosity);
    o << ",\"phi\":";
    jnum(o, s.phi);
    o << ",\"attention\":";
    jnum(o, s.attention);
    o << ",\"tilt\":";
    jnum(o, s.tilt);
    o << "},\"evolution\":{\"generation\":" << s.evo.generation
      << ",\"trials\":" << s.evo.trials
      << ",\"accepted\":" << s.evo.accepted
      << ",\"best\":";
    jnum(o, s.evo.best);
    o << ",\"current\":";
    jnum(o, s.evo.current);
    o << ",\"sigma\":";
    jnum(o, s.evo.sigma);
    o << ",\"genes\":[";
    const char* gn[8] = {"knn", "h", "k", "eta", "floor", "cost", "H", "tilt"};
    for (int i = 0; i < 8; ++i) {
        if (i) o << ',';
        o << "{\"k\":" << jstr(gn[i]) << ",\"v\":";
        jnum(o, s.evo.genes[(std::size_t)i]);
        o << "}";
    }
    o << "],\"log\":[";
    for (std::size_t i = 0; i < s.evo.log.size(); ++i) {
        if (i) o << ',';
        o << jstr(s.evo.log[i]);
    }
    o << "]},\"equity\":{\"dates\":[";
    for (std::size_t i = 0; i < s.equityDates.size(); ++i) {
        if (i) o << ',';
        o << jstr(s.equityDates[i]);
    }
    o << "],\"values\":[";
    for (std::size_t i = 0; i < s.equity.size(); ++i) {
        if (i) o << ',';
        jnum(o, s.equity[i]);
    }
    o << "]},\"stocks\":[";
    for (std::size_t i = 0; i < s.stocks.size(); ++i) {
        const StockRow& r = s.stocks[i];
        if (i) o << ',';
        o << "{\"symbol\":" << jstr(r.symbol) << ",\"sector\":" << jstr(r.sector)
          << ",\"last\":";
        jnum(o, r.last);
        o << ",\"ret\":";
        jnum(o, r.ret);
        o << ",\"beta\":";
        jnum(o, r.beta);
        o << ",\"resid\":";
        jnum(o, r.resid);
        o << ",\"drive\":";
        jnum(o, r.drive);
        o << ",\"p\":";
        jnum(o, r.p);
        o << ",\"expect\":";
        jnum(o, r.expect);
        o << ",\"target\":";
        jnum(o, r.target);
        o << ",\"held\":";
        jnum(o, r.held);
        o << ",\"gx\":";
        jnum(o, r.gainX);
        o << ",\"gy\":";
        jnum(o, r.gainY);
        o << ",\"px\":";
        jnum(o, r.pX);
        o << ",\"py\":";
        jnum(o, r.pY);
        o << ",\"brain\":";
        jnum(o, r.brainDir);
        o << ",\"signal\":" << r.signal << "}";
    }
    o << "],\"peers\":{";
    bool firstSym = true;
    for (const auto& [sym, peers] : s.peers) {
        if (!firstSym) o << ',';
        firstSym = false;
        o << jstr(sym) << ":[";
        for (std::size_t j = 0; j < peers.size(); ++j) {
            if (j) o << ',';
            o << "{\"s\":" << jstr(peers[j].symbol) << ",\"q\":";
            jnum(o, peers[j].q);
            o << ",\"d\":";
            jnum(o, peers[j].d);
            o << "}";
        }
        o << "]";
    }
    o << "},\"source\":\"Yahoo chart · no key\""
      << ",\"fetched\":" << jstr(s.fetched)
      << ",\"note\":" << jstr(s.note) << "}";
    return o.str();
}

}  // namespace market
}  // namespace iris
