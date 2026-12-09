"""
Mozi KI – Strategie-Labor
=========================
Testet mehrere bekannte Strategie-Familien auf ~2 Jahren H1-Golddaten (GC=F).

Ehrlichkeitsregeln:
  • Einstieg erst zur Eröffnung der NÄCHSTEN Kerze (kein Blick in die Zukunft)
  • Stop und Ziel in derselben Kerze → zählt als Verlust (vorsichtig)
  • Kosten pro Trade (Spread/Kommission) werden abgezogen
  • Nur ein offener Trade je Variante gleichzeitig
  • Auswahl NUR auf den ersten 70 % der Daten (In-Sample),
    Bewertung auf den letzten 30 % (Out-of-Sample), die bei der Auswahl unbekannt waren
"""

from datetime import timedelta

import numpy as np
import pandas as pd

COST = 0.30          # USD pro Unze und Trade (Spread + Kommission, grob)
IS_SHARE = 0.70      # Anteil In-Sample
MAX_HOLD = 48        # max. 48 H1-Kerzen im Trade
MIN_IS_TRADES = 30
BE_USD = 3.0         # Break-even nach +3 $ (= 30 Pips bei 1 Pip = 0.10 $)


# ---------------------------------------------------------------- Indikatoren
def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    g = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    lo = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    return 100 - 100 / (1 + g / np.maximum(lo, 1e-12))


def wilder_atr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


class Data:
    def __init__(self, h1: pd.DataFrame):
        self.idx = h1.index  # NY-Zeit
        self.o = h1["Open"].to_numpy()
        self.h = h1["High"].to_numpy()
        self.l = h1["Low"].to_numpy()
        self.c = h1["Close"].to_numpy()
        self.n = len(h1)
        c = self.c
        self.atr = wilder_atr(self.h, self.l, c)
        self.e5, self.e20, self.e50, self.e200 = ema(c, 5), ema(c, 20), ema(c, 50), ema(c, 200)
        self.rsi2 = rsi(c, 2)
        m = pd.Series(c).rolling(20).mean().to_numpy()
        sd = pd.Series(c).rolling(20).std().to_numpy()
        self.bb_up, self.bb_lo, self.bb_mid = m + 2 * sd, m - 2 * sd, m
        self.hour = self.idx.hour.to_numpy()
        td = np.array((self.idx + timedelta(hours=6)).date)
        self.td = td
        # Vortageshoch/-tief und Asia-Range (nur abgeschlossene Werte)
        self.pdh = np.full(self.n, np.nan)
        self.pdl = np.full(self.n, np.nan)
        self.asia_h = np.full(self.n, np.nan)
        self.asia_l = np.full(self.n, np.nan)
        days = list(dict.fromkeys(td))
        prev = None
        for d in days:
            p = np.flatnonzero(td == d)
            if prev is not None and len(prev) > 15:
                self.pdh[p] = self.h[prev].max()
                self.pdl[p] = self.l[prev].min()
            hrs = self.hour[p]
            a = p[(hrs >= 20) & (hrs <= 23)]
            if len(a):
                after = p[p > a[-1]]
                self.asia_h[after] = self.h[a].max()
                self.asia_l[after] = self.l[a].min()
            prev = p
        self.in_session = ((self.hour >= 2) & (self.hour < 11)) | ((self.hour >= 13) & (self.hour < 16))


# ---------------------------------------------------------------- Signale
# Jede Funktion liefert Liste von (i, richtung, stop_abstand) – Signal am SCHLUSS von Kerze i.
def sig_rsi2(D):
    out = []
    for i in range(200, D.n - 1):
        if D.c[i] > D.e200[i] and D.rsi2[i] < 10:
            out.append((i, 1, 2.0 * D.atr[i]))
        elif D.c[i] < D.e200[i] and D.rsi2[i] > 90:
            out.append((i, -1, 2.0 * D.atr[i]))
    return out


def sig_bollinger(D):
    out = []
    for i in range(200, D.n - 1):
        if D.c[i] > D.e200[i] and D.c[i] < D.bb_lo[i]:
            out.append((i, 1, 2.0 * D.atr[i]))
        elif D.c[i] < D.e200[i] and D.c[i] > D.bb_up[i]:
            out.append((i, -1, 2.0 * D.atr[i]))
    return out


def sig_sweep(D):
    """ICT-lite: Docht durch Vortages- oder Asia-Tief/-Hoch, Schluss wieder zurück."""
    out = []
    for i in range(200, D.n - 1):
        for lo in (D.pdl[i], D.asia_l[i]):
            if not np.isnan(lo) and D.l[i] < lo < D.c[i] and D.l[i - 1] >= lo:
                out.append((i, 1, D.c[i] - D.l[i] + 0.2 * D.atr[i]))
                break
        else:
            for hi in (D.pdh[i], D.asia_h[i]):
                if not np.isnan(hi) and D.h[i] > hi > D.c[i] and D.h[i - 1] <= hi:
                    out.append((i, -1, D.h[i] - D.c[i] + 0.2 * D.atr[i]))
                    break
    return out


def sig_pullback(D):
    """Trend-Pullback: EMA20 > EMA50 > EMA200, Tief berührt EMA20, bullische Kerze schliesst darüber."""
    out = []
    for i in range(200, D.n - 1):
        if D.e20[i] > D.e50[i] > D.e200[i] and D.l[i] <= D.e20[i] < D.c[i] and D.c[i] > D.o[i]:
            out.append((i, 1, 1.5 * D.atr[i]))
        elif D.e20[i] < D.e50[i] < D.e200[i] and D.h[i] >= D.e20[i] > D.c[i] and D.c[i] < D.o[i]:
            out.append((i, -1, 1.5 * D.atr[i]))
    return out


def sig_zones(D):
    """Supply & Demand: Basis-Kerze (Range < 0.8 ATR) + Abflug-Kerze (Körper ≥ 1.5 ATR).
    Erster Rücklauf in die Zone (frühestens 3 Kerzen später, max. 120 Kerzen) = Signal.
    Signal erst, wenn die Kerze innerhalb der Zone schliesst bzw. diese nicht durchbricht."""
    out = []
    zones = []  # [richtung, unten, oben, entstanden_bei, aktiv]
    for i in range(201, D.n - 1):
        # Zonen-Test auf dieser Kerze
        for z in zones:
            if not z[4] or i - z[3] < 3:
                continue
            if i - z[3] > 120:
                z[4] = False
                continue
            d, lo, hi = z[0], z[1], z[2]
            if d == 1 and D.l[i] <= hi:
                z[4] = False
                if D.c[i] > lo and D.c[i] > D.e200[i]:
                    out.append((i, 1, D.c[i] - lo + 0.3 * D.atr[i]))
            elif d == -1 and D.h[i] >= lo:
                z[4] = False
                if D.c[i] < hi and D.c[i] < D.e200[i]:
                    out.append((i, -1, hi - D.c[i] + 0.3 * D.atr[i]))
        # neue Zone, die mit Kerze i fertig ist
        b = i - 1
        body = D.c[i] - D.o[i]
        if D.h[b] - D.l[b] < 0.8 * D.atr[i]:
            if body >= 1.5 * D.atr[i]:
                zones.append([1, D.l[b], D.h[b], i, True])
            elif -body >= 1.5 * D.atr[i]:
                zones.append([-1, D.l[b], D.h[b], i, True])
        zones = [z for z in zones if z[4]]
    return out


# ---------------------------------------------------------------- Price Action
def _support(D, i, n=20):
    """Unterstützung/Widerstand: Tief/Hoch der letzten n Kerzen (ohne aktuelle) bzw. Vortageslevel."""
    sup = D.l[i - n:i].min()
    res = D.h[i - n:i].max()
    if not np.isnan(D.pdl[i]):
        sup = sup if abs(D.l[i] - sup) < abs(D.l[i] - D.pdl[i]) else D.pdl[i]
        res = res if abs(D.h[i] - res) < abs(D.h[i] - D.pdh[i]) else D.pdh[i]
    return sup, res


def sig_pinbar(D):
    """Pin-Bar an Support/Resistance im Trend: langer Docht ≥ 2× Körper und ≥ 60 % der Range,
    Docht testet das Level (±0.3 ATR), Schluss wieder auf der richtigen Seite."""
    out = []
    for i in range(200, D.n - 1):
        rng = D.h[i] - D.l[i]
        if rng < 0.5 * D.atr[i]:
            continue
        body = abs(D.c[i] - D.o[i])
        lower = min(D.o[i], D.c[i]) - D.l[i]
        upper = D.h[i] - max(D.o[i], D.c[i])
        sup, res = _support(D, i)
        if (D.c[i] > D.e200[i] and lower >= 2 * body and lower >= 0.6 * rng
                and D.l[i] <= sup + 0.3 * D.atr[i] and D.c[i] > sup):
            out.append((i, 1, D.c[i] - D.l[i] + 0.2 * D.atr[i]))
        elif (D.c[i] < D.e200[i] and upper >= 2 * body and upper >= 0.6 * rng
              and D.h[i] >= res - 0.3 * D.atr[i] and D.c[i] < res):
            out.append((i, -1, D.h[i] - D.c[i] + 0.2 * D.atr[i]))
    return out


def sig_engulfing(D):
    """Engulfing an Support/Resistance im Trend: Körper umschliesst den Gegenkörper der Vorkerze."""
    out = []
    for i in range(200, D.n - 1):
        o1, c1, o2, c2 = D.o[i - 1], D.c[i - 1], D.o[i], D.c[i]
        if abs(c2 - o2) < 0.5 * D.atr[i]:
            continue
        sup, res = _support(D, i - 1)
        lo = min(D.l[i - 1], D.l[i])
        hi = max(D.h[i - 1], D.h[i])
        if (D.c[i] > D.e200[i] and c1 < o1 and c2 > o2 and c2 >= o1 and o2 <= c1
                and lo <= sup + 0.5 * D.atr[i]):
            out.append((i, 1, c2 - lo + 0.2 * D.atr[i]))
        elif (D.c[i] < D.e200[i] and c1 > o1 and c2 < o2 and c2 <= o1 and o2 >= c1
              and hi >= res - 0.5 * D.atr[i]):
            out.append((i, -1, hi - c2 + 0.2 * D.atr[i]))
    return out


def sig_insidebar(D):
    """Inside-Bar-Ausbruch im Trend: Kerze i-1 liegt komplett in Mutterkerze i-2,
    Kerze i schliesst über (Long) bzw. unter (Short) der Mutterkerze."""
    out = []
    for i in range(201, D.n - 1):
        mh, ml = D.h[i - 2], D.l[i - 2]
        if not (D.h[i - 1] <= mh and D.l[i - 1] >= ml):
            continue
        if D.c[i] > mh and D.c[i] > D.e200[i] and D.e20[i] > D.e50[i]:
            out.append((i, 1, D.c[i] - D.l[i - 1] + 0.2 * D.atr[i]))
        elif D.c[i] < ml and D.c[i] < D.e200[i] and D.e20[i] < D.e50[i]:
            out.append((i, -1, D.h[i - 1] - D.c[i] + 0.2 * D.atr[i]))
    return out


def sig_coin(D):
    """Münzwurf: zufällige Richtung zu zufälligen Zeiten – zeigt, welche Trefferquote es 'gratis' gibt."""
    rng = np.random.default_rng(42)
    out = []
    for i in range(200, D.n - 1):
        if rng.random() < 0.05:
            out.append((i, 1 if rng.random() < 0.5 else -1, 1.5 * D.atr[i]))
    return out


STRATEGIES = {
    "RSI2-Trend": sig_rsi2,
    "Bollinger-Rev": sig_bollinger,
    "Liq-Sweep": sig_sweep,
    "EMA-Pullback": sig_pullback,
    "Supply/Demand": sig_zones,
    "PA Pin-Bar": sig_pinbar,
    "PA Engulfing": sig_engulfing,
    "PA Inside-Bar": sig_insidebar,
}

# Ausstiege: (Name, Ziel in R oder None = Indikator-Ausstieg)
EXITS = [("0.3R", 0.3), ("0.5R", 0.5), ("1R", 1.0), ("2R", 2.0), ("EMA5", None)]


# ---------------------------------------------------------------- Backtest
def run_trades(D, signals, tp_r, session_only, be_usd=None, stop_mult=1.0):
    """Gibt Liste (eintritts_index, R) zurück.
    be_usd: Stop auf Einstieg, sobald der Trade so viele $ im Plus war (ab der Folgekerze).
    stop_mult: Stop-Abstand vervielfachen ('High Risk': weiter Stop, Ziel in R bleibt gleich)."""
    trades = []
    busy_until = -1
    for i, d, dist in signals:
        if i <= busy_until or dist <= 0:
            continue
        if session_only and not D.in_session[i]:
            continue
        dist = dist * stop_mult
        k = i + 1
        e = D.o[k]
        sl = e - d * dist
        be_done = False
        tp = e + d * dist * tp_r if tp_r else None
        r = None
        for m in range(k, min(D.n, k + MAX_HOLD)):
            hi, lo, cl = D.h[m], D.l[m], D.c[m]
            if (d == 1 and lo <= sl) or (d == -1 and hi >= sl):
                r, exit_m = (0.0 if be_done else -1.0), m
                break
            if tp is not None and ((d == 1 and hi >= tp) or (d == -1 and lo <= tp)):
                r, exit_m = tp_r, m
                break
            if tp is None and ((d == 1 and cl > D.e5[m]) or (d == -1 and cl < D.e5[m])):
                r, exit_m = d * (cl - e) / dist, m
                break
            if be_usd and not be_done and ((d == 1 and hi - e >= be_usd) or (d == -1 and e - lo >= be_usd)):
                be_done, sl = True, e     # gilt ab der nächsten Kerze (vorsichtig)
        if r is None:
            exit_m = min(D.n, k + MAX_HOLD) - 1
            if exit_m < k + MAX_HOLD - 1:     # Daten zu Ende, Trade noch offen → ignorieren
                break
            r = d * (D.c[exit_m] - e) / dist
        r -= COST / dist
        trades.append((k, r))
        busy_until = exit_m
    return trades


def stats(trades):
    if not trades:
        return {"n": 0, "win": 0.0, "exp": 0.0, "pf": 0.0, "dd": 0.0, "tot": 0.0, "t": 0.0, "loss": 0.0}
    r = np.array([t[1] for t in trades])
    wins = r[r > 0].sum()
    losses = -r[r < 0].sum()
    eq = np.cumsum(r)
    dd = (np.maximum.accumulate(eq) - eq).max()
    t = r.mean() / (r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 2 and r.std() > 0 else 0.0
    return {"n": len(r), "win": (r > 0).mean() * 100, "exp": r.mean(),
            "pf": wins / losses if losses > 0 else float("inf"), "dd": dd, "tot": r.sum(), "t": t,
            "loss": (r < -0.5).mean() * 100}


def run_lab(h1: pd.DataFrame) -> dict:
    D = Data(h1)
    split = int(D.n * IS_SHARE)
    days = max(len(set(D.td)), 1)
    is_days = max(len(set(D.td[:split])), 1)
    oos_days = max(len(set(D.td[split:])), 1)
    rows = []
    for sname, fn in STRATEGIES.items():
        sigs = fn(D)
        for ename, tp_r in EXITS:
            if tp_r is None and sname not in ("RSI2-Trend", "Bollinger-Rev"):
                continue
            for sess in (False, True):
                for be in (None, BE_USD):
                    for sm in (1.0, 2.0):
                        tr = run_trades(D, sigs, tp_r, sess, be, sm)
                        ins = [t for t in tr if t[0] < split]
                        oos = [t for t in tr if t[0] >= split]
                        rows.append({
                            "name": f"{sname} · {ename}{' · KZ' if sess else ''}"
                                    f"{' · BE' if be else ''}{' · Stop×2' if sm > 1 else ''}",
                            "is": stats(ins), "oos": stats(oos),
                            "per_day": len(tr) / days,
                        })
    coin_sigs = sig_coin(D)
    coin = {ename: stats(run_trades(D, coin_sigs, tp_r, True))
            for ename, tp_r in EXITS if tp_r is not None}
    coin_be = {ename: stats(run_trades(D, coin_sigs, tp_r, True, BE_USD))
               for ename, tp_r in EXITS if tp_r is not None}
    coin_hr = {ename: stats(run_trades(D, coin_sigs, tp_r, True, None, 2.0))
               for ename, tp_r in EXITS if tp_r is not None}
    # Auswahl nur nach In-Sample
    ok = [r for r in rows if r["is"]["n"] >= MIN_IS_TRADES and r["is"]["exp"] > 0]
    best_win = max(ok, key=lambda r: r["is"]["win"], default=None)
    best_exp = max(ok, key=lambda r: r["is"]["exp"], default=None)
    return {"rows": rows, "best_win": best_win, "best_exp": best_exp, "coin": coin,
            "coin_be": coin_be, "coin_hr": coin_hr,
            "days": days, "is_days": is_days, "oos_days": oos_days,
            "start": D.idx[0], "split": D.idx[split], "end": D.idx[-1]}


def lab_report(res: dict, fmt_date=lambda t: f"{t:%d.%m.%y}") -> list[str]:
    def line(r):
        i, o = r["is"], r["oos"]
        verdict = "✅ belastbar" if o["exp"] > 0 and o["t"] >= 2 and i["t"] >= 3 and o["n"] >= 30 else \
                  ("🟡 positiv, aber evtl. Zufall" if o["exp"] > 0 else "❌ OOS negativ")
        return (f"<b>{r['name']}</b> – {verdict}\n"
                f"  IS: {i['n']} T · {i['win']:.0f} % · {i['exp']:+.2f} R/T · t {i['t']:.1f}\n"
                f"  OOS: {o['n']} T · <b>{o['win']:.0f} %</b> (Verlust {o['loss']:.0f} %) · "
                f"<b>{o['exp']:+.2f} R/T</b> · t {o['t']:.1f} · {r['per_day']:.1f}/Tag")

    rows = sorted(res["rows"], key=lambda r: -r["is"]["win"])
    pos = [r for r in rows if r["is"]["n"] >= MIN_IS_TRADES and r["is"]["exp"] > 0]
    msg = [
        "🧪 <b>Strategie-Labor Gold (H1)</b>",
        f"Daten: {fmt_date(res['start'])}–{fmt_date(res['end'])}",
        f"Auswahl auf {fmt_date(res['start'])}–{fmt_date(res['split'])} (IS),",
        f"Prüfung auf {fmt_date(res['split'])}–{fmt_date(res['end'])} (OOS, vorher unbekannt)",
        f"Kosten {COST:.2f} $/Trade abgezogen · T = Trades · ✅ = IS t ≥ 3, OOS t ≥ 2 und ≥ 30 OOS-Trades",
        "",
        "🪙 <b>Münzwurf-Vergleich</b> (zufällige Einstiege, Trefferquote · R/T):",
        " · ".join(f"{k}: {v['win']:.0f} % ({v['exp']:+.2f})" for k, v in res["coin"].items()),
        "mit BE: " + " · ".join(f"{k}: {v['win']:.0f} %/Verl. {v['loss']:.0f} % ({v['exp']:+.2f})"
                               for k, v in res["coin_be"].items()),
        "Stop×2: " + " · ".join(f"{k}: {v['win']:.0f} % ({v['exp']:+.2f})" for k, v in res["coin_hr"].items()),
        "",
    ]
    if res["best_win"]:
        msg += ["🏆 <b>Höchste Trefferquote (mit Gewinn im IS)</b>", line(res["best_win"]), ""]
    if res["best_exp"] and res["best_exp"] is not res["best_win"]:
        msg += ["💰 <b>Höchster Gewinn pro Trade (IS)</b>", line(res["best_exp"]), ""]
    msg += ["🕯 <b>Price Action</b> (je Muster die im IS beste Variante):"]
    for pa in ("PA Pin-Bar", "PA Engulfing", "PA Inside-Bar"):
        cand = [r for r in res["rows"] if r["name"].startswith(pa) and r["is"]["n"] >= MIN_IS_TRADES]
        if cand:
            msg.append(line(max(cand, key=lambda r: r["is"]["exp"])))
        else:
            msg.append(f"<b>{pa}</b>: zu wenige Trades")
    msg += [""]
    msg += [f"📋 <b>Alle profitablen IS-Varianten</b> ({len(pos)} von {len(rows)}), nach Trefferquote:"]
    for r in pos[:10]:
        msg.append(line(r))
    if not pos:
        msg.append("Keine Variante war im In-Sample profitabel.")
    msg += ["", "<i>Massgebend ist OOS. Eine Strategie taugt nur, wenn sie den Münzwurf "
            "bei gleichem Ziel klar schlägt UND belastbar (✅) ist.</i>"]
    return msg
