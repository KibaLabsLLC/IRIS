#include "agi_api.h"
#include "module_integration.h"
#include "market.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <map>
#include <sstream>

extern void sv(const std::string& filename);
extern void ld(const std::string& filename);

AGI_API::AGI_API(int port) : server_(std::make_unique<WebServer>(port)) {
    server_->register_route("GET", "/api/market", [this](const HttpRequest& req) { return handle_market(req); });
    server_->register_route("POST", "/api/market/refresh", [this](const HttpRequest& req) { return handle_sync(req); });
    server_->register_route("GET", "/sync", [this](const HttpRequest& req) { return handle_sync_get(req); });
    server_->register_route("POST", "/api/save", [this](const HttpRequest& req) { return handle_save(req); });
    server_->register_route("POST", "/api/load", [this](const HttpRequest& req) { return handle_load(req); });
    server_->register_route("GET", "/", [this](const HttpRequest& req) { return handle_ui(req); });
}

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
    size_t pos = 0;
    while ((pos = cleaned.find("[I.R.I.S]:", pos)) != std::string::npos) cleaned.erase(pos, 8);
    while ((pos = cleaned.find("[I.R.I.S]", pos)) != std::string::npos) cleaned.erase(pos, 7);
    const std::string markers[] = {"[positive]", "[negative]", "[neutral]"};
    for (const auto& marker : markers) {
        pos = 0;
        while ((pos = cleaned.find(marker, pos)) != std::string::npos)
            cleaned.erase(pos, marker.length());
    }
    if (!cleaned.empty()) {
        cleaned[0] = std::toupper(cleaned[0]);
        char last = cleaned.back();
        if (last != '.' && last != '!' && last != '?') cleaned += '.';
    }
    return cleaned;
}

HttpResponse AGI_API::handle_market(const HttpRequest&) {
    HttpResponse resp;
    resp.status_code = 200;
    resp.headers["Content-Type"] = "application/json; charset=utf-8";
    try {
        auto& engine = iris::market::Engine::get();
        if (!engine.ready()) engine.boot("market/prices.csv");
        resp.body = engine.json();
    } catch (const std::exception& e) {
        resp.status_code = 500;
        resp.body = "{\"ok\":false,\"error\":\"" + json_escape(e.what()) + "\"}";
    }
    return resp;
}

HttpResponse AGI_API::handle_sync(const HttpRequest&) {
    HttpResponse resp;
    resp.status_code = 200;
    resp.headers["Content-Type"] = "application/json; charset=utf-8";
    try {
        auto& engine = iris::market::Engine::get();
        if (!engine.ready()) engine.boot("market/prices.csv");
        const bool ok = engine.refresh();
        resp.body = std::string("{\"status\":\"") + (ok ? "refreshed" : "cached") +
                     "\",\"source\":\"Yahoo chart · no key\",\"note\":\"" +
                     json_escape(engine.lastFetch()) + "\"}";
    } catch (const std::exception& e) {
        resp.status_code = 500;
        resp.body = "{\"status\":\"error\",\"message\":\"" + json_escape(e.what()) + "\"}";
    }
    return resp;
}

HttpResponse AGI_API::handle_sync_get(const HttpRequest&) {
    HttpResponse resp;
    resp.status_code = 303;
    resp.headers["Location"] = "/";
    try {
        auto& engine = iris::market::Engine::get();
        if (!engine.ready()) engine.boot("market/prices.csv");
        engine.refresh();
    } catch (...) {}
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

HttpResponse AGI_API::handle_ui(const HttpRequest&) {
    HttpResponse resp;
    resp.status_code = 200;
    resp.headers["Content-Type"] = "text/html; charset=utf-8";

    // The first read travels inside the page. The page shows real numbers
    // even when its own fetch is slow or blocked, and the poll only updates
    // them. Without this it sits at GEN 0 until the first fetch succeeds.
    iris::market::Snapshot snap;
    try {
        auto& engine = iris::market::Engine::get();
        if (!engine.ready()) engine.boot("market/prices.csv");
        if (engine.ready()) snap = engine.snapshot();
    } catch (...) {}

    std::string page = R"html(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>I.R.I.S · Market</title>
<meta http-equiv="refresh" content="10">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:#fff;color:#000;min-height:100vh;display:flex;flex-direction:column}
header{display:flex;justify-content:space-between;align-items:center;padding:12px 18px;border-bottom:1px solid #e0e0e0;position:sticky;top:0;background:#fff;z-index:5}
.left{display:flex;align-items:center;gap:10px}
.logo{width:32px;height:32px;background:#000;border-radius:6px;display:flex;align-items:center;justify-content:center;font-weight:700;color:#fff;font-size:16px}
h1{font-size:16px;font-weight:650;letter-spacing:.01em}
.sub{font-size:10px;letter-spacing:.14em;text-transform:uppercase;color:#777}
.right{display:flex;align-items:center;gap:8px}
.pill{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;padding:4px 8px;border:1px solid #e0e0e0;border-radius:5px;color:#444}
.live{display:flex;align-items:center;gap:6px;font-size:10px;letter-spacing:.1em;text-transform:uppercase;color:#555;padding:0 4px}
.dot{width:6px;height:6px;border-radius:50%;background:#000;animation:blink 2.4s ease-in-out infinite}
@keyframes blink{0%,100%{opacity:.25}50%{opacity:1}}
.btn{padding:6px 12px;background:#000;color:#fff;border:1px solid #000;border-radius:5px;font-size:12px;font-weight:600;cursor:pointer}
.btn:hover{background:#1a1a1a}
.btn.ghost{background:#fff;color:#000}
.btn.ghost:hover{background:#f5f5f5}
.btn:disabled{opacity:.45;cursor:default}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);border-bottom:1px solid #e0e0e0}
.kpi{padding:12px 18px;border-right:1px solid #e0e0e0;display:flex;flex-direction:column;gap:2px}
.kpi:last-child{border-right:none}
.kpi span{font-size:10px;letter-spacing:.12em;text-transform:uppercase;color:#777}
.kpi strong{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:22px;font-weight:600;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.kpi em{font-style:normal;font-size:11px;color:#888}
main{display:grid;grid-template-columns:minmax(0,1fr) 344px;grid-template-areas:"preds aside" "eq aside";gap:14px;padding:14px 18px 18px;flex:1;align-items:start}
.panel{border:1px solid #e0e0e0;border-radius:8px;overflow:hidden;background:#fff}
.panel.preds{grid-area:preds}
.panel.eq{grid-area:eq}
aside{grid-area:aside;display:flex;flex-direction:column;gap:14px;min-width:0}
.ph{display:flex;justify-content:space-between;align-items:baseline;gap:8px;padding:9px 12px;border-bottom:1px solid #e0e0e0}
.ph h2{font-size:10px;letter-spacing:.14em;text-transform:uppercase;font-weight:650}
.muted{font-size:11px;color:#888;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.scroll{max-height:52vh;overflow-y:auto}
table{width:100%;border-collapse:collapse;font-size:12px}
thead th{position:sticky;top:0;background:#fafafa;text-align:left;font-size:9.5px;letter-spacing:.1em;text-transform:uppercase;color:#777;font-weight:600;padding:7px 10px;border-bottom:1px solid #e0e0e0;white-space:nowrap}
tbody td{padding:7px 10px;border-bottom:1px solid #f0f0f0;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums;white-space:nowrap}
tbody tr{cursor:pointer}
tbody tr:hover{background:#fafafa}
tbody tr.sel{background:#000;color:#fff}
tbody tr.sel td{border-bottom-color:#000}
tbody tr.sel .sig{color:#fff}
.sym{font-weight:700;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;letter-spacing:.02em}
.sec{color:#999;font-size:10px;letter-spacing:.06em}
tr.sel .sec{color:#bbb}
.r{text-align:right}
.sig{font-weight:700;font-size:11px;letter-spacing:.04em}
dl{display:grid;grid-template-columns:1fr auto;gap:6px 10px;padding:10px 12px;font-size:12px}
dt{color:#777}
dd{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;text-align:right;font-variant-numeric:tabular-nums}
.genes{display:flex;flex-wrap:wrap;gap:4px;padding:0 12px 10px}
.chip{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:10.5px;border:1px solid #e0e0e0;border-radius:4px;padding:2px 6px;color:#333}
.log{list-style:none;max-height:150px;overflow-y:auto;border-top:1px solid #f0f0f0;padding:6px 12px;display:flex;flex-direction:column-reverse;gap:3px}
.log li{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:10.5px;color:#444;line-height:1.35}
.peer{padding:7px 12px;border-bottom:1px solid #f0f0f0;display:grid;grid-template-columns:52px 1fr 46px;gap:8px;align-items:center;font-size:11.5px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.peer:last-child{border-bottom:none}
.peer b{font-weight:700}
.bar{height:3px;background:#f0f0f0;border-radius:2px;overflow:hidden}
.bar i{display:block;height:100%;background:#000}
.peer span{text-align:right;color:#777}
svg{display:block;width:100%;height:150px}
.empty{padding:16px 12px;font-size:12px;color:#888}
footer{border-top:1px solid #e0e0e0;padding:9px 18px;font-size:10px;color:#888;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}
@media(max-width:920px){
 main{grid-template-columns:minmax(0,1fr);grid-template-areas:"preds" "aside" "eq";padding:12px}
 .kpis{grid-template-columns:repeat(2,1fr)}
 .kpi:nth-child(2){border-right:none}
 .kpi:nth-child(1),.kpi:nth-child(2){border-bottom:1px solid #e0e0e0}
 .scroll{max-height:44vh}
}
@media(max-width:560px){.right .pill{display:none}.kpis{grid-template-columns:1fr}.kpi{border-right:none;border-bottom:1px solid #e0e0e0}}
::-webkit-scrollbar{width:8px;height:8px}
::-webkit-scrollbar-thumb{background:#e0e0e0;border-radius:4px}
</style>
</head>
<body>
<header>
  <div class="left">
    <div class="logo">I</div>
    <div><h1>I.R.I.S</h1><div class="sub">stock predictor · no chat</div></div>
  </div>
  <div class="right">
    <div class="pill" id="asof">{{ASOF}}</div>
    <div class="pill" id="gen">{{GEN}}</div>
    <div class="live"><span class="dot"></span><span id="status">{{STATUS}}</span></div>
    <a class="btn ghost" href="/sync" id="syncbtn">Sync data</a>
    <a class="btn" href="/">Refresh</a>
  </div>
</header>

<div class="kpis">
  <div class="kpi"><span>Holdout Sharpe</span><strong id="k1">{{K1}}</strong><em id="k1s">{{K1S}}</em></div>
  <div class="kpi"><span>Hit rate</span><strong id="k2">{{K2}}</strong><em id="k2s">days in profit</em></div>
  <div class="kpi"><span>Held book</span><strong id="k3">{{K3}}</strong><em id="k3s">{{K3S}}</em></div>
  <div class="kpi"><span>Expert trust π</span><strong id="k4">{{K4}}</strong><em id="k4s">X / Y</em></div>
</div>

<main>
  <section class="panel preds">
    <div class="ph"><h2>Predictions</h2><span class="muted" id="note">{{NOTE}}</span></div>
    <div class="scroll">
      <table>
        <thead><tr>
          <th>Symbol</th><th>Sector</th><th class="r">Last</th><th class="r">1D</th>
          <th class="r">Drive</th><th class="r">P</th><th class="r">Expect</th>
          <th class="r">Target</th><th class="r">Held</th><th class="r">Signal</th>
        </tr></thead>
        <tbody id="rows">{{ROWS}}</tbody>
      </table>
    </div>
  </section>

  <aside>
    <section class="panel">
      <div class="ph"><h2>Self</h2><span class="muted" id="selfnote">{{SELFNOTE}}</span></div>
      <dl id="self">{{SELF}}</dl>
    </section>

    <section class="panel">
      <div class="ph"><h2>Evolution</h2><span class="muted" id="evobadge">{{EVOBADGE}}</span></div>
      <div class="genes" id="genes">{{GENES}}</div>
      <ol class="log" id="log">{{LOG}}</ol>
    </section>

    <section class="panel">
      <div class="ph"><h2>Neighbours</h2><span class="muted" id="psym">{{PSYM}}</span></div>
      <div id="peers">{{PEERS}}</div>
    </section>
  </aside>

  <section class="panel eq">
    <div class="ph"><h2>Equity · select then holdout</h2><span class="muted" id="eqnote">{{EQNOTE}}</span></div>
    <svg id="chart" viewBox="0 0 600 150" preserveAspectRatio="none">{{CHART}}</svg>
  </section>
</main>

<footer>
  <span>u = R − βS · e = u − ΣλF · p = Φ(|g′|/√var) · target = drive demeaned, gross 1</span>
  <span>defaults H 5 · M 2 · k 0.3 · η 0.3 · floor 0.1 · KNN 8 · the genome evolves them · π resets every run</span>
  <span id="src">{{SRC}}</span>
</footer>

<!-- one renderer: the page is finished in C++ before it leaves the server -->
</body>
</html>)html";

    // One renderer. The table, the cards, the chart and the log are built here,
    // in C++, from the same snapshot the JSON route uses. The page carries no
    // second renderer, so the server and a script cannot disagree.
    auto f2 = [](double v, int n) {
        if (!std::isfinite(v)) return std::string("—");
        std::ostringstream o;
        o << std::fixed << std::setprecision(n) << v;
        return o.str();
    };
    auto pct = [&](double v, int n) {
        if (!std::isfinite(v)) return std::string("—");
        std::ostringstream o;
        o << std::fixed << std::setprecision(n) << (v * 100.0) << '%';
        return o.str();
    };

    std::map<std::string, std::string> frag;
    const auto& evo = snap.evo;
    frag["ASOF"] = snap.ok ? snap.asof : std::string("—");
    frag["GEN"] = "GEN " + std::to_string(evo.generation);
    frag["STATUS"] = !snap.ok ? "offline"
                    : (snap.fetched.rfind("live", 0) == 0 ? "live" : "cached");
    frag["K1"] = f2(snap.sharpe, 2);
    frag["K1S"] = (snap.note.empty() ? std::string("holdout") : snap.note) +
                  " · return " + pct(snap.totalReturn, 2);
    frag["K2"] = pct(snap.hit, 1);
    frag["K3"] = f2(snap.gross, 2);
    frag["K3S"] = "turnover " + pct(snap.turnover, 1) + " · dollar neutral";
    frag["K4"] = std::to_string((int)std::lround(snap.piX * 100)) + " / " +
                 std::to_string((int)std::lround(snap.piY * 100));
    frag["NOTE"] = std::to_string(snap.universe) + " stocks · " +
                   std::to_string(snap.days) + " bars";

    double maxDrive = 1e-9;
    for (const auto& r : snap.stocks) maxDrive = std::max(maxDrive, std::fabs(r.drive));
    std::ostringstream rows;
    for (std::size_t i = 0; i < snap.stocks.size(); ++i) {
        const auto& r = snap.stocks[i];
        rows << "<tr" << (i == 0 ? " class=\"sel\"" : "") << ">"
             << "<td class=\"sym\">" << r.symbol << "</td>"
             << "<td class=\"sec\">" << (r.sector.empty() ? "—" : r.sector) << "</td>"
             << "<td class=\"r\">" << f2(r.last, 2) << "</td>"
             << "<td class=\"r\">" << (r.ret >= 0.0 ? "▲ " : "▼ ") << pct(std::fabs(r.ret), 2)
             << "</td>"
             << "<td class=\"r\">" << f2(r.drive / maxDrive, 2) << "</td>"
             << "<td class=\"r\">" << f2(r.p, 2) << "</td>"
             << "<td class=\"r\">" << pct(r.expect, 2) << "</td>"
             << "<td class=\"r\">" << pct(r.target, 2) << "</td>"
             << "<td class=\"r\">" << pct(r.held, 2) << "</td>"
             << "<td class=\"r sig\">"
             << (r.signal > 0 ? "▲ LONG" : (r.signal < 0 ? "▼ SHORT" : "· FLAT"))
             << "</td></tr>";
    }
    frag["ROWS"] = rows.str();

    std::ostringstream self;
    auto dl = [&](const char* k, const std::string& v) {
        self << "<dt>" << k << "</dt><dd>" << v << "</dd>";
    };
    dl("self gain", f2(snap.selfGain, 2));
    dl("curiosity", f2(snap.curiosity, 2));
    dl("Φ integrated", f2(snap.phi, 2));
    dl("attention", f2(snap.attention, 2));
    dl("brain tilt", f2(snap.tilt, 2));
    dl("bars", std::to_string(snap.days) + " / " + std::to_string(snap.universe));
    frag["SELF"] = self.str();
    frag["SELFNOTE"] = "gain sets trust, curiosity sets mutation";

    const char* gname[8] = {"knn", "h", "k", "eta", "floor", "cost", "H", "tilt"};
    std::ostringstream genes;
    for (int i = 0; i < 8; ++i)
        genes << "<span class=\"chip\">" << gname[i] << ' '
              << f2(evo.genes[(std::size_t)i], evo.genes[(std::size_t)i] >= 10 ? 0 : 2)
              << "</span>";
    genes << "<span class=\"chip\">σ " << f2(evo.sigma, 2) << "</span>";
    frag["GENES"] = genes.str();
    frag["EVOBADGE"] = "select " + f2(evo.best, 2) + " · " + std::to_string(evo.accepted) +
                       "/" + std::to_string(evo.trials) + " kept";

    std::ostringstream log;
    int shown = 0;
    for (auto it = evo.log.rbegin(); it != evo.log.rend() && shown < 7; ++it, ++shown)
        log << "<li>" << *it << "</li>";
    frag["LOG"] = log.str();

    const std::string sel = snap.stocks.empty() ? std::string() : snap.stocks.front().symbol;
    frag["PSYM"] = sel.empty() ? std::string("—") : sel + " · nearest in z-space";
    std::ostringstream peers;
    const auto pit = snap.peers.find(sel);
    if (pit == snap.peers.end() || pit->second.empty()) {
        peers << "<div class=\"empty\">no neighbours</div>";
    } else {
        for (const auto& p : pit->second)
            peers << "<div class=\"peer\"><b>" << p.symbol
                  << "</b><span class=\"bar\"><i style=\"width:"
                  << std::max(2, (int)std::lround(p.q * 100.0))
                  << "%\"></i></span><span>q " << f2(p.q, 2) << "</span></div>";
    }
    frag["PEERS"] = peers.str();

    std::ostringstream chart;
    if (snap.equity.size() >= 2) {
        const std::size_t n = snap.equity.size();
        const std::size_t from = n > 130 ? n - 130 : 0;
        double lo = snap.equity[from], hi = lo;
        for (std::size_t i = from; i < n; ++i) {
            lo = std::min(lo, snap.equity[i]);
            hi = std::max(hi, snap.equity[i]);
        }
        if (hi - lo < 1e-9) { hi = lo + 0.01; lo -= 0.01; }
        const double W = 600.0, H = 150.0, pad = 10.0;
        auto X = [&](std::size_t i) {
            return pad + (double)(i - from) / (double)(n - from - 1) * (W - 2.0 * pad);
        };
        auto Y = [&](double y) { return H - pad - (y - lo) / (hi - lo) * (H - 2.0 * pad); };
        chart << std::fixed << std::setprecision(1);
        chart << "<line x1=\"" << pad << "\" y1=\"" << Y(1.0) << "\" x2=\"" << (W - pad)
              << "\" y2=\"" << Y(1.0) << "\" stroke=\"#e0e0e0\" stroke-width=\"1\"/>";
        chart << "<polyline points=\"";
        for (std::size_t i = from; i < n; ++i)
            chart << (i > from ? "," : "") << X(i) << "," << Y(snap.equity[i]);
        chart << "\" fill=\"none\" stroke=\"#000\" stroke-width=\"1.6\" vector-effect=\"non-scaling-stroke\"/>";
        chart << "<circle cx=\"" << X(n - 1) << "\" cy=\"" << Y(snap.equity[n - 1])
              << "\" r=\"2.6\" fill=\"#000\"/>";
        std::ostringstream eqn;
        const std::string d0 = snap.equityDates.size() > from
                                   ? snap.equityDates[from]
                                   : std::string();
        eqn << d0 << " → " << (snap.equityDates.empty() ? std::string() : snap.equityDates.back())
            << " · " << (snap.equity.back() >= 1.0 ? "+" : "") << std::fixed
            << std::setprecision(2) << (snap.equity.back() - 1.0) * 100.0 << '%';
        frag["EQNOTE"] = eqn.str();
    } else {
        frag["EQNOTE"] = "no test window yet";
    }
    frag["CHART"] = chart.str();
    frag["SRC"] = "Yahoo chart · no key · " +
                  (snap.fetched.empty() ? std::string("cached bars") : snap.fetched);

    for (const auto& [key, value] : frag) {
        const std::string tok = "{{" + key + "}}";
        std::size_t p = 0;
        while ((p = page.find(tok, p)) != std::string::npos) {
            page.replace(p, tok.size(), value);
            p += value.size();
        }
    }

    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate";
    resp.headers["Pragma"] = "no-cache";
    resp.body = page;
    return resp;
}
