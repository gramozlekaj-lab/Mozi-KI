"""
Mozi KI – M5-Labor (Kontext H1/H4, Einstieg M5)
===============================================
Daten: Dukascopy XAU/USD M1 (gratis, mehrere Jahre), geladen mit dukascopy-node.
Setups werden auf M5 erkannt, Trades Minute für Minute auf M1 verfolgt.

Gemessen wird so, wie der User handelt:
  • TREFFER = Kurs läuft nach dem Entry mindestens 40 Pips (4.00 $) ins Plus,
    bevor der Stop getroffen wird. Danach Stop auf Break-even.
  • Zusätzlich: Ergebnis in R für verschiedene Ausstiege (alle mit BE nach 40 Pips):
      40P = Gewinn bei +40 Pips mitnehmen · 1R / 2R / 3R = Ziel in Vielfachen des Risikos

Strategien (nur in den Killzones London 08–11, NY 13–17, NY PM 19:30–22 CH):
  • ICT  – Sweep + MSS + FVG (die Bot-Logik), Entry Limit in der FVG-Mitte
  • Engulfing M5 an Level (PDH/PDL, Asia, H1-Range), H1-Trendfilter
  • Pin-Bar M5 an Level, H1-Trendfilter

Ehrlichkeitsregeln: Entry erst nach Kerzenschluss (Markt: nächste Eröffnung), Stop vor Ziel
in derselben Kerze = Verlust, BE erst ab der Folgekerze, Kosten 0.30 $ pro Trade,
Auswahl auf den ersten 70 % (IS), Prüfung auf den letzten 30 % (OOS),
und ein MÜNZWURF-ZWILLING je Strategie: gleiche Anzahl Trades, gleiche Stop-Abstände,
aber zufällige Richtung und Zeit in den Killzones.
"""

import glob
import os
import shutil
import subprocess
from datetime import timedelta

import numpy as np
import pandas as pd

import gold_signal_bot as G

PIP40 = 4.0          # 40 Pips = 4.00 $ (1 Pip = 0.10 $)
COST = 0.30
MAX_HOLD = 1440      # max. 24 h im Trade (Verfolgung auf M1)
ENTRY_WAIT = 48      # Limit-Order max. 4 h gültig
IS_SHARE = 0.70
MODES = ["40P", "1R", "2R", "3R"]
START = "2021-01-01"


# ---------------------------------------------------------------- Daten
def download_dukascopy(start: str = START) -> pd.DataFrame:
    out_dir = "duka_data"
    os.makedirs(out_dir, exist_ok=True)
    to = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    cmd = ["npx", "--yes", "dukascopy-node@1.52.0", "-i", "xauusd", "-from", start, "-to", to,
           "-t", "m1", "-f", "csv", "-dir", out_dir, "-s", "-r", "3", "-bs", "10", "-bp", "300"]
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome:
        cmd += ["--chrome-path", chrome]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=2400)
    files = sorted(glob.glob(os.path.join(out_dir, "*.csv")), key=os.path.getmtime)
    if not files:
        msg = (p.stderr or "") + (p.stdout or "")
        raise RuntimeError("Dukascopy-Download fehlgeschlagen:\n" + msg[-700:])
    return parse_csv(files[-1])


def parse_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    tcol = df.columns[0]
    if np.issubdtype(df[tcol].dtype, np.number):
        v = float(df[tcol].iloc[0])
        unit = "us" if v > 1e14 else ("ms" if v > 1e11 else "s")
        t = pd.to_datetime(df[tcol], unit=unit, utc=True)
    else:
        t = pd.to_datetime(df[tcol], utc=True)
    out = pd.DataFrame({"Open": df[cols["open"]].to_numpy(), "High": df[cols["high"]].to_numpy(),
                        "Low": df[cols["low"]].to_numpy(), "Close": df[cols["close"]].to_numpy()},
                       index=t.dt.tz_convert(G.NY))
    out = out.dropna()
    return out[out["High"] > 0]


def to_h1(m5: pd.DataFrame) -> pd.DataFrame:
    return m5.resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()


def to_m5(m1: pd.DataFrame) -> pd.DataFrame:
    return m1.resample("5min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()


# ---------------------------------------------------------------- Kontext-Arrays
class Ctx:
    def __init__(self, m5: pd.DataFrame, h1: pd.DataFrame, m1: pd.DataFrame):
        # M1 für die Trade-Verfolgung
        self.o1, self.h1_, self.l1, self.c1 = (m1[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
        self.n1 = len(m1)
        t1 = m1.index.tz_convert("UTC").to_numpy()
        t5 = m5.index.tz_convert("UTC").to_numpy()
        self.m1_start = np.searchsorted(t1, t5)                       # erste M1-Kerze je M5-Kerze
        self.m1_end = np.r_[self.m1_start[1:], self.n1]
        self.idx = m5.index
        self.o, self.h = m5["Open"].to_numpy(), m5["High"].to_numpy()
        self.l, self.c = m5["Low"].to_numpy(), m5["Close"].to_numpy()
        self.n = len(m5)
        self.atr = G.atr(self.h, self.l, self.c)
        hour = (self.idx.hour + self.idx.minute / 60).to_numpy()
        self.kz = np.array([G.killzone(x) is not None for x in hour])
        self.td = np.array((self.idx + timedelta(hours=6)).date)

        # H1-Kontext, nur abgeschlossene H1-Kerzen
        hc = h1["Close"].to_numpy()
        e200 = pd.Series(hc).ewm(span=200, adjust=False).mean().to_numpy()
        hi20 = pd.Series(h1["High"].to_numpy()).rolling(20).max().to_numpy()
        lo20 = pd.Series(h1["Low"].to_numpy()).rolling(20).min().to_numpy()
        h1_close_t = (h1.index + timedelta(hours=1)).tz_convert("UTC").to_numpy()
        m5_start_t = self.idx.tz_convert("UTC").to_numpy()
        pos = np.searchsorted(h1_close_t, m5_start_t, side="right") - 1
        ok = pos >= 0
        pos = np.clip(pos, 0, None)
        self.trend = np.where(ok, np.sign(hc[pos] - e200[pos]), 0)
        self.trend[:0] = 0
        self.h1_hi = np.where(ok, hi20[pos], np.nan)
        self.h1_lo = np.where(ok, lo20[pos], np.nan)

        # Vortag & Asia (abgeschlossen)
        self.pdh = np.full(self.n, np.nan)
        self.pdl = np.full(self.n, np.nan)
        self.ah = np.full(self.n, np.nan)
        self.al = np.full(self.n, np.nan)
        _, inv = np.unique(self.td, return_inverse=True)
        groups = pd.Series(np.arange(self.n)).groupby(inv).apply(lambda s: s.to_numpy())
        prev = None
        for p in groups:
            if prev is not None and len(prev) > 100:
                self.pdh[p] = self.h[prev].max()
                self.pdl[p] = self.l[prev].min()
            hrs = hour[p]
            a = p[(hrs >= 20) & (hrs < 24)]
            if len(a):
                after = p[p > a[-1]]
                self.ah[after] = self.h[a].max()
                self.al[after] = self.l[a].min()
            prev = p

    def levels(self, i, d):
        if d == 1:
            return [x for x in (self.pdl[i], self.al[i], self.h1_lo[i]) if not np.isnan(x)]
        return [x for x in (self.pdh[i], self.ah[i], self.h1_hi[i]) if not np.isnan(x)]


# ---------------------------------------------------------------- Signale
# Rückgabe: Liste von (fill_index, entry, richtung, stop_abstand)
def market_entry(C, i, d, stop_price):
    """Einstieg zur Eröffnung der nächsten M5-Kerze. Rückgabe (k_m5, j_m1, entry, d, dist, limit)."""
    k = i + 1
    if k >= C.n or C.m1_start[k] >= C.n1:
        return None
    j = C.m1_start[k]
    e = C.o1[j]
    dist = (e - stop_price) * d
    return (k, j, e, d, dist, False) if dist > 0.5 else None


def sig_engulfing(C):
    out, busy = [], -1
    for i in range(1, C.n - 1):
        if not C.kz[i] or i <= busy:
            continue
        d = int(C.trend[i])
        if d == 0:
            continue
        o1, c1, o2, c2 = C.o[i - 1], C.c[i - 1], C.o[i], C.c[i]
        if abs(c2 - o2) < 0.6 * C.atr[i]:
            continue
        if d == 1 and c1 < o1 and c2 > o2 and c2 >= o1 and o2 <= c1:
            lo = min(C.l[i - 1], C.l[i])
            if any(lo <= lv + 0.3 * C.atr[i] and c2 > lv for lv in C.levels(i, 1)):
                t = market_entry(C, i, 1, lo - 0.2 * C.atr[i])
                if t:
                    out.append(t)
                    busy = i + 6
        elif d == -1 and c1 > o1 and c2 < o2 and c2 <= o1 and o2 >= c1:
            hi = max(C.h[i - 1], C.h[i])
            if any(hi >= lv - 0.3 * C.atr[i] and c2 < lv for lv in C.levels(i, -1)):
                t = market_entry(C, i, -1, hi + 0.2 * C.atr[i])
                if t:
                    out.append(t)
                    busy = i + 6
    return out


def sig_pinbar(C):
    out, busy = [], -1
    for i in range(1, C.n - 1):
        if not C.kz[i] or i <= busy:
            continue
        d = int(C.trend[i])
        rng = C.h[i] - C.l[i]
        if d == 0 or rng < 0.8 * C.atr[i]:
            continue
        body = abs(C.c[i] - C.o[i])
        lower = min(C.o[i], C.c[i]) - C.l[i]
        upper = C.h[i] - max(C.o[i], C.c[i])
        if d == 1 and lower >= 2 * body and lower >= 0.6 * rng:
            if any(C.l[i] <= lv + 0.3 * C.atr[i] and C.c[i] > lv for lv in C.levels(i, 1)):
                t = market_entry(C, i, 1, C.l[i] - 0.2 * C.atr[i])
                if t:
                    out.append(t)
                    busy = i + 6
        elif d == -1 and upper >= 2 * body and upper >= 0.6 * rng:
            if any(C.h[i] >= lv - 0.3 * C.atr[i] and C.c[i] < lv for lv in C.levels(i, -1)):
                t = market_entry(C, i, -1, C.h[i] + 0.2 * C.atr[i])
                if t:
                    out.append(t)
                    busy = i + 6
    return out


def sig_ict(C, m5, h1):
    mk = G.Market(m5, h1)
    setups = G.first_per_id(G.detect_all(mk, range(mk.n)), 0)
    out = []
    for st in setups:
        d, e, sl = st["sign"], st["entry"], st["sl"]
        i = st["i"]
        for k in range(i + 1, min(C.n, i + 1 + ENTRY_WAIT)):
            if (d == 1 and C.l[k] <= e) or (d == -1 and C.h[k] >= e):
                a, b = C.m1_start[k], C.m1_end[k]
                seg = C.l1[a:b] <= e if d == 1 else C.h1_[a:b] >= e
                if not seg.any():
                    continue
                j = a + int(np.argmax(seg))                      # Fill-Minute
                dist = (e - sl) * d
                if dist > 0.5:
                    out.append((k, j, e, d, dist, True))
                break
    return out


# ---------------------------------------------------------------- Trade-Verwaltung
def _first(mask, start=0):
    if start >= len(mask):
        return None
    w = mask[start:]
    return start + int(np.argmax(w)) if w.any() else None


def manage(C, j, e, d, dist, mode, limit=False):
    """Trade auf M1 ab Minute j. Gibt (R, treffer40) zurück.
    Stop vor Ziel in derselben Minute = Verlust. BE nach +40 Pips, aktiv ab der Folgeminute.
    limit=True: in der Fill-Minute zählt nur der Stop (Hoch/Tief könnte vor dem Fill liegen)."""
    end = min(C.n1, j + MAX_HOLD)
    hi, lo = C.h1_[j:end], C.l1[j:end]
    fav = (hi - e) if d == 1 else (e - lo)
    adv = (e - lo) if d == 1 else (hi - e)
    if limit and len(fav):
        fav = fav.copy()
        fav[0] = -np.inf
    tpd = PIP40 if mode == "40P" else dist * float(mode[:-1])
    big = 10 ** 9
    i_stop = _first(adv >= dist)
    i_tp = _first(fav >= tpd)
    i_be = _first(fav >= PIP40)
    s_, t_, b_ = (big if x is None else x for x in (i_stop, i_tp, i_be))
    cost = COST / dist
    if s_ <= min(t_, b_) and s_ < big:
        return -1.0 - cost, False
    if t_ <= b_ and t_ < big:
        return tpd / dist - cost, tpd >= PIP40
    if b_ < big:                                      # +40 Pips erreicht → BE ab nächster Minute
        i_bes = _first(adv >= 0, b_ + 1)
        i_tp2 = _first(fav >= tpd, b_ + 1) if t_ >= big else t_
        bs, tp2 = (big if x is None else x for x in (i_bes, i_tp2))
        if bs <= tp2 and bs < big:
            return 0.0 - cost, True
        if tp2 < big:
            return tpd / dist - cost, True
        return d * (C.c1[end - 1] - e) / dist - cost, True
    return d * (C.c1[end - 1] - e) / dist - cost, False


def coin_twin(C, trades, seed):
    """Gleiche Anzahl Trades, gleiche Stop-Abstände, zufällige Zeit (Killzone) und Richtung."""
    rng = np.random.default_rng(seed)
    kz_idx = np.flatnonzero(C.kz[:-1]) + 1
    kz_idx = kz_idx[C.m1_start[kz_idx] < C.n1]
    out = []
    for k, j, e, d, dist, lim in trades:
        kk = int(rng.choice(kz_idx))
        jj = C.m1_start[kk]
        out.append((kk, jj, C.o1[jj], 1 if rng.random() < 0.5 else -1, dist, False))
    return out


def evaluate(C, trades, split_k):
    res = {}
    for mode in MODES:
        rr = [(k,) + manage(C, j, e, d, dist, mode, lim) for k, j, e, d, dist, lim in trades]
        res[mode] = rr
    hits = [h for _, _, h in res["40P"]]
    out = {"n": len(trades), "hit": np.mean(hits) * 100 if hits else 0.0,
           "stop": np.mean([t[4] for t in trades]) if trades else 0.0, "modes": {},
           "raw40": res["40P"]}
    for mode, rr in res.items():
        ins = np.array([r for k, r, _ in rr if k < split_k])
        oos = np.array([r for k, r, _ in rr if k >= split_k])
        out["modes"][mode] = {"is": _st(ins), "oos": _st(oos)}
    return out


def _st(r):
    if len(r) < 3:
        return {"n": len(r), "exp": 0.0, "t": 0.0, "win": 0.0}
    sd = r.std(ddof=1)
    return {"n": len(r), "exp": r.mean(), "t": r.mean() / (sd / np.sqrt(len(r))) if sd > 0 else 0.0,
            "win": (r > 0).mean() * 100}


# ---------------------------------------------------------------- Labor
def run_m5_lab(m1: pd.DataFrame) -> dict:
    m5 = to_m5(m1)
    h1 = to_h1(m5)
    C = Ctx(m5, h1, m1)
    split_k = int(C.n * IS_SHARE)
    days = max(len({C.td[i] for i in np.flatnonzero(C.kz)}), 1)
    strategies = {
        "ICT (Sweep+MSS+FVG)": sig_ict(C, m5, h1),
        "Engulfing M5 an Level": sig_engulfing(C),
        "Pin-Bar M5 an Level": sig_pinbar(C),
    }
    results = {}
    for name, trades in strategies.items():
        ev = evaluate(C, trades, split_k)
        coins = [evaluate(C, coin_twin(C, trades, s), split_k) for s in range(3)]
        coin_hit = np.mean([c["hit"] for c in coins]) if trades else 0.0
        coin_exp = {m: np.mean([c["modes"][m]["oos"]["exp"] for c in coins]) for m in MODES} if trades else {}
        coin_exp_is = {m: np.mean([c["modes"][m]["is"]["exp"] for c in coins]) for m in MODES} if trades else {}
        ev["coin_hit"], ev["coin_exp"], ev["per_day"] = coin_hit, coin_exp, len(trades) / days
        ev["coin_exp_is"] = coin_exp_is
        # Jahres-Aufschlüsselung: Strategie vs. Münzwurf (40P)
        years = {}
        for src, key in [(ev["raw40"], "s")] + [(c["raw40"], "c") for c in coins]:
            for k, r, hit in src:
                y = C.idx[k].year
                d = years.setdefault(y, {"s": [], "c": []})
                d[key].append((r, hit))
        ev["years"] = {y: {"n": len(v["s"]),
                           "hit": np.mean([h for _, h in v["s"]]) * 100 if v["s"] else 0.0,
                           "chit": np.mean([h for _, h in v["c"]]) * 100 if v["c"] else 0.0,
                           "r": np.mean([r for r, _ in v["s"]]) if v["s"] else 0.0,
                           "cr": np.mean([r for r, _ in v["c"]]) if v["c"] else 0.0}
                       for y, v in sorted(years.items())}
        results[name] = ev
    return {"res": results, "start": C.idx[0], "split": C.idx[min(split_k, C.n - 1)],
            "end": C.idx[-1], "days": days}


def report(lab: dict) -> list[str]:
    f = lambda t: f"{t:%d.%m.%y}"
    msg = [
        "🔬 <b>M5-Labor Gold</b> (Kontext H1, Setup M5, Verfolgung M1, Dukascopy)",
        f"Daten {f(lab['start'])}–{f(lab['end'])} · IS bis {f(lab['split'])}, danach OOS",
        "Treffer = +40 Pips vor dem Stop · danach BE · Kosten 0.30 $",
        "",
    ]
    for name, ev in lab["res"].items():
        if not ev["n"]:
            msg += [f"<b>{name}</b>: keine Trades", ""]
            continue
        diff = ev["hit"] - ev["coin_hit"]
        best = max(MODES, key=lambda m: ev["modes"][m]["is"]["exp"])
        b = ev["modes"][best]
        ok = b["oos"]["exp"] > 0 and b["oos"]["t"] >= 2 and b["is"]["t"] >= 3 and b["oos"]["n"] >= 30
        verdict = "✅ belastbar" if ok else ("🟡 evtl. Zufall" if b["oos"]["exp"] > 0 else "❌ OOS negativ")
        msg += [
            f"<b>{name}</b> – {verdict}",
            f"{ev['n']} Trades · {ev['per_day']:.1f}/Tag · Stop Ø {ev['stop']:.1f} $",
            f"🎯 40-Pips-Treffer: <b>{ev['hit']:.0f} %</b> (Münzwurf gleicher Stop: {ev['coin_hit']:.0f} %, "
            f"{'+' if diff >= 0 else ''}{diff:.0f} Pkt.)",
            "R/Trade OOS: " + " · ".join(
                f"{m} {ev['modes'][m]['oos']['exp']:+.2f}" for m in MODES),
            "Münzwurf OOS: " + " · ".join(f"{m} {ev['coin_exp'][m]:+.2f}" for m in MODES),
            "R/Trade IS: " + " · ".join(f"{m} {ev['modes'][m]['is']['exp']:+.2f}" for m in MODES),
            "Münzwurf IS: " + " · ".join(f"{m} {ev['coin_exp_is'][m]:+.2f}" for m in MODES),
            "📅 Pro Jahr (40P): Treffer vs. Münzwurf · R/T vs. Münzwurf",
        ] + [
            f"  {y}: {v['n']} T · {v['hit']:.0f} % vs {v['chit']:.0f} % · {v['r']:+.2f} vs {v['cr']:+.2f}"
            f"{' ✅' if v['hit'] > v['chit'] and v['r'] > v['cr'] else ''}"
            for y, v in ev["years"].items()
        ] + [
            f"Bester Ausstieg (IS): {best} → IS {b['is']['exp']:+.2f} (t {b['is']['t']:.1f}) · "
            f"OOS {b['oos']['exp']:+.2f} (t {b['oos']['t']:.1f})",
            "",
        ]
    msg += ["<i>Eine Strategie hat nur dann einen Vorteil, wenn sie den Münzwurf mit gleichem Stop "
            "klar schlägt – bei der Trefferquote UND beim Ergebnis in R.</i>"]
    return msg
