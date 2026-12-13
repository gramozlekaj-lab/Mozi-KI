"""
Mozi KI – Test des Indikators "IMPERATOR · SUPER PRO TREND RSI" (v19), Signal ⚡★★
================================================================================
Das ⚡★★-Signal wird 1:1 aus dem Pine-Code nachgebaut (Standard-Einstellungen:
Activity Ultra+++, Smoothing 3 → 1.5, Fenster 100, ICT Premium/Discount an,
★-Puffer 1.0 ATR, Gewinn-Move 0.5 ATR) und auf mehreren Jahren Gold getestet.

Gemessen wie im Indikator:
  WIN  = Kurs bewegt sich 0.5 ATR vom Schluss der Signal-Kerze weg, BEVOR eine Kerze
         durch die Zone handelt (Zonenkante = Hoch/Tief der 2 Kerzen + 1.0 ATR).
  LUCK = Abstand zur Zone / (Abstand + 0.5 ATR) – Zufallserwartung (wie im Indikator).
Zusätzlich: Münzwurf mit gleichem Abstand und gleichem Ziel zu zufälligen Zeiten
(gleiche erlaubte Stunden), Ergebnis in $ nach 0.30 $ Kosten, und die Variante des Users
(+40 Pips vor der Zone, danach BE).
Alle Trades werden Minute für Minute auf M1 verfolgt (Start in der Minute nach dem Signal).
"""

from datetime import timedelta

import numpy as np
import pandas as pd

import m5_lab as M

COST = 0.30
WIN_ATR = 0.5
STAR_BUF = 1.0
MAX_HOLD = 1440 * 3     # max. 3 Tage verfolgen
NY = "America/New_York"

LAST_STAGES = {}
TFS = {"M1": ("1min", 60), "M5": ("5min", 300), "M15": ("15min", 900), "M30": ("30min", 1800),
       "H1": ("1h", 3600)}


# ---------------------------------------------------------------- Pine-Bausteine
def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up, dn = rma(np.clip(d, 0, None), n), rma(np.clip(-d, 0, None), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100 - 100 / (1 + up / dn)
    return np.where(dn == 0, 100.0, np.where(up == 0, 0.0, r))


def atr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    return rma(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))), n)


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def mfi(h, l, c, v, n=14):
    tp = (h + l + c) / 3
    ch = np.diff(tp, prepend=tp[0])
    up = pd.Series(np.where(ch > 0, v * tp, 0.0)).rolling(n).sum().to_numpy()
    dn = pd.Series(np.where(ch < 0, v * tp, 0.0)).rolling(n).sum().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100 - 100 / (1 + up / dn)
    return r


def htf_value(chart_idx, htf_df, values):
    """request.security(htf, x[1], lookahead_on): Wert der letzten ABGESCHLOSSENEN HTF-Kerze."""
    starts = htf_df.index.tz_convert("UTC").to_numpy()
    k = np.searchsorted(starts, chart_idx.tz_convert("UTC").to_numpy(), side="right") - 1
    k1 = k - 1
    out = np.where(k1 >= 0, values[np.clip(k1, 0, None)], np.nan)
    return out


def htf_frame(m1, tf):
    if tf == "15":
        return M.resample(m1, "15min")
    if tf == "60":
        return M.resample(m1, "1h")
    if tf == "240":
        return M.resample(m1.tz_convert(NY), "4h", offset="2h")      # 4h-Kerzen ab 18:00 NY
    if tf == "D":   # Handelstag ab 18:00 NY
        x = m1.copy()
        x.index = x.index + timedelta(hours=6)
        d = M.resample(x, "1D")
        d.index = d.index - timedelta(hours=6)
        return d
    raise ValueError(tf)


# ---------------------------------------------------------------- ⚡★★-Signale
def signals(m1: pd.DataFrame, tf_name: str):
    rule, sec = TFS[tf_name]
    df = m1 if tf_name == "M1" else M.resample(m1, rule)
    return signals_core(df, sec, lambda tf: htf_frame(m1, tf))


def engine(df: pd.DataFrame, sec: int, get_htf) -> dict:
    """Alle Bausteine des Indikators auf dem Chart df (Kerzen-Startzeiten, NY)."""
    o, h, l, c = (df[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
    n = len(df)
    v = df["Volume"].to_numpy() if "Volume" in df.columns else None

    a = atr(h, l, c)
    r7, r14, r21 = rsi(c, 7), rsi(c, 14), rsi(c, 21)
    mf = mfi(h, l, c, v) if v is not None else np.full(n, np.nan)
    mf = np.where(np.isnan(mf), r14, mf)
    basis = ema(c, 21)
    zs = np.where(a > 0, (c - basis) / a, 0.0)
    strch = 50 + 50 * zs / (1.5 + np.abs(zs))
    ll14 = pd.Series(l).rolling(14).min().to_numpy()
    hh14 = pd.Series(h).rolling(14).max().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        stoch = 100 * (c - ll14) / (hh14 - ll14)
    stK = pd.Series(stoch).rolling(3).mean().to_numpy()
    comp = 0.20 * r7 + 0.30 * r14 + 0.10 * r21 + 0.10 * mf + 0.15 * strch + 0.15 * stK
    comp = pd.Series(comp).bfill().to_numpy()
    osc = pd.Series(comp).ewm(alpha=2.0 / (1.5 + 1.0), adjust=False).mean().to_numpy()

    hi100 = pd.Series(h).rolling(100).max().to_numpy()
    lo100 = pd.Series(l).rolling(100).min().to_numpy()
    pdpos = np.where(hi100 > lo100, (c - lo100) / (hi100 - lo100), 0.5)
    pdsh = np.where(pdpos > 0.5, -2.0, 2.0)
    so = pd.Series(osc)
    mid = so.rolling(100).quantile(0.5).to_numpy()
    up79 = so.rolling(100).quantile(0.79).to_numpy()
    lo21 = so.rolling(100).quantile(0.21).to_numpy()
    upL = np.maximum(mid + 6.0, up79) + pdsh
    loL = np.minimum(mid - 6.0, lo21) + pdsh

    rsT = rsi(c, 84)
    e200 = ema(c, 200)
    hrN = df.index.tz_convert(NY).hour.to_numpy()
    lowtf = sec <= 3600
    nynews = lowtf & (hrN >= 6) & (hrN < 10)

    htfS = "D" if sec >= 3600 else "240" if sec >= 900 else "60" if sec >= 300 else "15"
    htf2 = {"15": "60", "60": "240", "240": "D", "D": "W"}[htfS]
    hdf = get_htf(htfS)
    hRs = htf_value(df.index, hdf, rsi(hdf["Close"].to_numpy(), 14))
    h4 = get_htf("240")
    h4R = htf_value(df.index, h4, rsi(h4["Close"].to_numpy(), 14))
    if sec <= 60:
        h2 = get_htf(htf2)
        trR = htf_value(df.index, h2, rsi(h2["Close"].to_numpy(), 14))
    else:
        trR = h4R

    starS = ~nynews & (hRs < 50) & (rsT < 50)
    starB = ~nynews & (hRs > 50) & (rsT > 50)
    if sec <= 60:
        s2TS, s2TB = starS & (a > 0), starB & (a > 0)
    else:
        s2TS = starS & (a > 0) & (e200 - c >= 2.2 * a)
        s2TB = starB & (a > 0) & (c - e200 >= 2.2 * a)
    trend_ok_s = (sec >= 14400) | (trR < 50)
    trend_ok_b = (sec >= 14400) | (trR > 50)
    s2S = s2TS & (o - c >= 0.2 * a) & (hrN >= 4) & trend_ok_s
    s2B = s2TB & (c - o >= 0.2 * a) & (hrN >= 4) & trend_ok_b
    aS = starS & (a > 0) & (o - c >= 0.2 * a) & (hrN >= 4) & trend_ok_s      # ⚡★ (v19)
    aB = starB & (a > 0) & (c - o >= 0.2 * a) & (hrN >= 4) & trend_ok_b

    hhAg = _bars_since_extreme(h, 10, np.argmax)
    llAg = _bars_since_extreme(l, 10, np.argmin)
    osc1, upL1, loL1 = np.r_[np.nan, osc[:-1]], np.r_[np.nan, upL[:-1]], np.r_[np.nan, loL[:-1]]
    fS_base = (osc1 >= upL1) & (osc < osc1) & (c < o) & (hhAg <= 1)
    fB_base = (osc1 <= loL1) & (osc > osc1) & (c > o) & (llAg <= 1)
    warm = np.arange(n) >= 300
    return dict(o=o, h=h, l=l, c=c, a=a, osc=osc, upL=upL, loL=loL, hrN=hrN, nynews=nynews,
                starS=starS, starB=starB, s2TS=s2TS, s2TB=s2TB, s2S=s2S, s2B=s2B, aS=aS, aB=aB,
                hhAg=hhAg, llAg=llAg, fS_base=fS_base, fB_base=fB_base, warm=warm)


def signals_core(df: pd.DataFrame, sec: int, get_htf):
    """⚡★★ auf dem Chart df (Kerzen-Startzeiten, NY), höhere Timeframes über get_htf("15"/"60"/"240"/"D").
    Rückgabe: df, Signale [(i, richtung, entry, zonenkante, atr, zonen_innenkante)], erlaubte Kerzen,
    ATR, Schlusskurse, Schlusszeiten (UTC)."""
    E = engine(df, sec, get_htf)
    o, h, c, a, hrN = E["o"], E["h"], E["c"], E["a"], E["hrN"]
    l = E["l"]
    fS_base, fB_base, warm = E["fS_base"], E["fB_base"], E["warm"]
    starS, starB, s2TS, s2TB, s2S, s2B = (E[k] for k in ("starS", "starB", "s2TS", "s2TB", "s2S", "s2B"))
    hhAg, llAg, nynews = E["hhAg"], E["llAg"], E["nynews"]

    # Diagnose: wie viele Kerzen erreichen welche Stufe (beide Richtungen zusammen)
    global LAST_STAGES
    st1 = (fS_base & starS) | (fB_base & starB)
    st2 = (fS_base & s2TS) | (fB_base & s2TB)
    st3 = (fS_base & s2TS & (o - c >= 0.2 * a) & (hrN >= 4)) | (fB_base & s2TB & (c - o >= 0.2 * a) & (hrN >= 4))
    st4 = (fS_base & s2S) | (fB_base & s2B)
    LAST_STAGES = {"index": df.index, "warm": warm,
                   "1_wende": fS_base | fB_base, "2_trend": st1, "3_stark": st2, "4_koerper_zeit": st3,
                   "5_h4": st4}

    out = []
    fTopS = fTopB = -1
    h1_ = np.r_[h[0], h[:-1]]
    l1_ = np.r_[l[0], l[:-1]]
    for i in np.flatnonzero((fS_base | fB_base) & warm):
        if fS_base[i]:
            top = i - hhAg[i]
            if top != fTopS:
                fTopS = top
                if s2S[i]:
                    inner = max(max(o[i], c[i]), max(o[i - 1], c[i - 1])) - 0.10 * a[i]
                    out.append((i, -1, c[i], max(h[i], h1_[i]) + STAR_BUF * a[i], a[i], inner))
        if fB_base[i]:
            bot = i - llAg[i]
            if bot != fTopB:
                fTopB = bot
                if s2B[i]:
                    inner = min(min(o[i], c[i]), min(o[i - 1], c[i - 1])) + 0.10 * a[i]
                    out.append((i, 1, c[i], min(l[i], l1_[i]) - STAR_BUF * a[i], a[i], inner))
    # erlaubte Zeiten für den Münzwurf (gleiche Stundenregeln, beide Trendseiten egal)
    allowed = warm & (hrN >= 4) & ~nynews & (a > 0)
    close_time = (df.index + pd.Timedelta(seconds=sec)).tz_convert("UTC").to_numpy()
    return df, out, allowed, a, c, close_time


def _bars_since_extreme(x, n, fn):
    """-ta.highestbars / -ta.lowestbars: vor wie vielen Kerzen lag das Extrem der letzten n."""
    w = np.lib.stride_tricks.sliding_window_view(x, n)
    pos = fn(w[:, ::-1], axis=1)          # 0 = aktuelle Kerze (bei Gleichstand die jüngste)
    return np.r_[np.full(n - 1, 99), pos]


# ---------------------------------------------------------------- Verfolgung auf M1
class M1Track:
    def __init__(self, m1):
        self.h1_, self.l1, self.c1, self.o1 = (m1[x].to_numpy() for x in ("High", "Low", "Close", "Open"))
        self.n1 = len(m1)
        self.t = m1.index.tz_convert("UTC").to_numpy()

    def start(self, close_time):
        return int(np.searchsorted(self.t, close_time))       # erste Minute NACH dem Signal


def first(mask):
    return int(np.argmax(mask)) if mask.any() else None


def track_indicator(T, j, e, d, edge, win_move):
    """Indikator-Definition: +win_move vor dem Bruch der Zone. Rückgabe (win, $-Ergebnis)."""
    end = min(T.n1, j + MAX_HOLD)
    hi, lo = T.h1_[j:end], T.l1[j:end]
    brk = first(hi > edge) if d == -1 else first(lo < edge)
    won = first(lo <= e - win_move) if d == -1 else first(hi >= e + win_move)
    b = 10 ** 9 if brk is None else brk
    w = 10 ** 9 if won is None else won
    if w < b:                       # gleiche Minute: Bruch zuerst (vorsichtig)
        return True, win_move - COST
    if b < 10 ** 9:
        return False, -abs(edge - e) - COST
    return None, d * (T.c1[end - 1] - e) - COST


def track_user(T, j, e, d, edge):
    """User: +40 Pips (4 $) vor der Zone, danach BE, Ausstieg bei +4 $. Rückgabe (treffer, $)."""
    dist = abs(edge - e)
    end = min(T.n1, j + MAX_HOLD)
    hi, lo = T.h1_[j:end], T.l1[j:end]
    fav = (hi - e) if d == 1 else (e - lo)
    adv = (e - lo) if d == 1 else (hi - e)
    s, t = first(adv >= dist), first(fav >= M.PIP40)
    s = 10 ** 9 if s is None else s
    t = 10 ** 9 if t is None else t
    if t < s:
        return True, M.PIP40 - COST
    if s < 10 ** 9:
        return False, -dist - COST
    return False, d * (T.c1[end - 1] - e) - COST


# ---------------------------------------------------------------- Labor
def run_lab(m1: pd.DataFrame, tfs=("M15", "M30", "H1")) -> dict:
    T = M1Track(m1)
    res = {}
    rng = np.random.default_rng(7)
    for tf in tfs:
        df, sigs, allowed, a, c, ctime = signals(m1, tf)
        allowed_idx = np.flatnonzero(allowed)
        rows = []
        for i, d, e, edge, ai, _inner in sigs:
            j = T.start(ctime[i])
            if j >= T.n1 or ai <= 0:
                continue
            win, pnl = track_indicator(T, j, e, d, edge, WIN_ATR * ai)
            uh, upnl = track_user(T, j, e, d, edge)
            b = abs(edge - e) / ai
            luck = b / (b + WIN_ATR)
            # Münzwurf-Zwilling: zufällige erlaubte Kerze, zufällige Richtung, gleicher Abstand / Ziel in ATR
            coins = []
            for _ in range(3):
                k = int(rng.choice(allowed_idx))
                jj = T.start(ctime[k])
                if jj >= T.n1:
                    continue
                dd = 1 if rng.random() < 0.5 else -1
                ek = c[k]
                ed = ek - dd * b * a[k]
                cw, cp = track_indicator(T, jj, ek, dd, ed, WIN_ATR * a[k])
                coins.append((cw, cp))
            rows.append({"year": df.index[i].year, "win": win, "pnl": pnl, "luck": luck,
                         "uhit": uh, "upnl": upnl, "dist": abs(edge - e), "atr": ai,
                         "coin_win": np.mean([1.0 if w else 0.0 for w, _ in coins if w is not None])
                         if coins else np.nan,
                         "coin_pnl": np.mean([p for _, p in coins]) if coins else np.nan})
        days = df.index.tz_convert(NY).normalize().nunique()
        res[tf] = {"rows": pd.DataFrame(rows), "days": days}
    return {"tf": res, "start": m1.index[0], "end": m1.index[-1]}


def _t(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 3 or x.std() == 0:
        return 0.0
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def report(lab: dict) -> list[str]:
    f = lambda t: f"{t:%d.%m.%y}"
    msg = [
        "🧭 <b>Test IMPERATOR ⚡★★</b> (1:1 nachgebaut, Gold, Dukascopy)",
        f"Daten {f(lab['start'])}–{f(lab['end'])} · Verfolgung Minute für Minute (M1)",
        "Win = +0.5 ATR bevor die Zone bricht (Definition des Indikators)",
        "Luck = Zufallserwartung · Münzwurf = zufällige Einstiege, gleicher Abstand",
        "$ = Ergebnis pro Trade nach 0.30 $ Kosten (1 Unze)",
        "",
    ]
    for tf, v in lab["tf"].items():
        r = v["rows"]
        if r.empty:
            msg += [f"<b>{tf}</b>: keine Signale", ""]
            continue
        done = r[r["win"].notna()]
        win = done["win"].astype(float).mean() * 100
        luck = done["luck"].mean() * 100
        coin = r["coin_win"].mean() * 100
        t_pnl = _t(r["pnl"])
        ok = win > luck + 3 and r["pnl"].mean() > 0 and t_pnl >= 2
        msg += [
            f"<b>{tf}</b> – {'✅ Vorteil belegt' if ok else ('🟡 knapp / evtl. Zufall' if r['pnl'].mean() > 0 else '❌ kein Vorteil')}",
            f"{len(r)} Signale · {len(r) / max(v['days'], 1):.1f}/Tag · Zone Ø {r['dist'].mean():.1f} $ "
            f"({(r['dist'] / r['atr']).mean():.1f} ATR) · Ziel Ø {(WIN_ATR * r['atr']).mean():.1f} $",
            f"Win <b>{win:.0f} %</b> · Luck {luck:.0f} % · Münzwurf {coin:.0f} %",
            f"$ pro Trade <b>{r['pnl'].mean():+.2f}</b> (t {t_pnl:.1f}) · Münzwurf {r['coin_pnl'].mean():+.2f}",
            f"Deine Regel (+40 Pips, BE): Treffer {r['uhit'].mean() * 100:.0f} % · "
            f"$ pro Trade {r['upnl'].mean():+.2f}",
        ]
        for y, g in r.groupby("year"):
            gd = g[g["win"].notna()]
            if len(gd) < 5:
                continue
            w = gd["win"].astype(float).mean() * 100
            lk = gd["luck"].mean() * 100
            msg.append(f"  {y}: {len(g)} · Win {w:.0f} % vs Luck {lk:.0f} % · {g['pnl'].mean():+.2f} $"
                       f"{' ✅' if w > lk and g['pnl'].mean() > 0 else ''}")
        msg.append("")
    msg += ["<i>Ein echter Vorteil zeigt sich nur, wenn Win über Luck/Münzwurf liegt UND "
            "das Ergebnis in $ nach Kosten in den meisten Jahren positiv ist.</i>"]
    return msg
