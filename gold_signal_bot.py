"""
Mozi KI – Gold Signalbot (ICT / SMC) für Telegram
=================================================

Pflicht für jedes Signal:
  • Killzone       – London (02–05 NY = 08–11 CH), New York AM (07–11 NY = 13–17 CH)
                     oder New York PM (13:30–16 NY = 19:30–22 CH)
  • Liquidity Sweep – Docht durch Liquidität, Schluss wieder zurück (≤ 2 Kerzen)
  • MSS + Displacement – Bruch des letzten M5-Swings vor dem Sweep mit Impulskerze
  • FVG            – unberührte Fair Value Gap im Impuls (Entry = Mitte)
  • Draw on Liquidity – nächste offene Gegenseiten-Liquidität, R:R ≥ 1:2

Qualitätspunkte (je 1 Punkt):
  1. H4-Bias in Trade-Richtung
  2. HTF-Liquidität gesweept (PDH/PDL, Asia, London, H1-Swing) statt nur M5-Swing
  3. Starkes Displacement (Körper ≥ 1.2× ATR)
  4. FVG im Discount (Long) bzw. Premium (Short)
  → 4 Punkte = A+, 3 = A, 2 = B.  Gesendet wird ab MIN_SCORE.

Pro Richtung, Killzone und Tag maximal ein Signal.

Modi (MODE): live (Standard) · test (Status + Backtest + Diagnose an Telegram)
Benötigt: TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
"""

import json
import os
import sys
from datetime import timedelta

import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------- Einstellungen
SYMBOL = os.environ.get("SYMBOL", "GC=F")
TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
MODE = os.environ.get("MODE", "live")
STATE_FILE = "state.json"

NY = "America/New_York"
CH = "Europe/Zurich"
KILLZONES = {"London": (2, 5), "New York AM": (7, 11), "New York PM": (13.5, 16)}  # NY-Zeit

SWEEP_LOOKBACK = 36     # max. M5-Kerzen zwischen Sweep und MSS (3 h)
FRACTAL = 2             # Swing = Hoch/Tief mit je 2 tieferen/höheren Kerzen links und rechts
DISP_MIN_ATR = 0.8      # Pflicht-Displacement: Kerzenkörper ≥ 0.8× ATR(14, M5)
DISP_BODY_ATR = 1.2     # starkes Displacement (Qualitätspunkt): ≥ 1.2× ATR
DISP_BODY_RATIO = 0.6   # ... und Körper ≥ 60 % der Kerzenrange
FVG_MIN_ATR = 0.3       # FVG mindestens 0.3× ATR gross
SL_BUFFER_ATR = 0.25    # Stop 0.25× ATR hinter dem Sweep-Docht
MIN_RR = 2.0            # Mindest-Chance-Risiko
ENTRY_MODE = "mitte"     # Entry: "mitte" = FVG-Mitte, "kante" = FVG-Kante, "markt" = sofort bei MSS
TP_MODE = "liq"         # Ziel: "liq" = nächste Liquidität, "2R" = fix 2× Risiko
MIN_SCORE = 2           # gesendet ab: 4 = nur A+, 3 = A und A+, 2 = B, A und A+
TARGET_DAYS = 10        # H1-Swings der letzten 10 Tage als mögliche Ziele
H1_LIQ_DAYS = 5         # H1-Swing-Hochs/-Tiefs der letzten 5 Tage zählen als Liquidität
LIVE_MAX_AGE = timedelta(minutes=45)
ENTRY_WAIT = 48         # Backtest: max. 4 h warten bis Entry
TRADE_MAX = 288         # Backtest: max. 24 h im Trade


# ---------------------------------------------------------------- Hilfsfunktionen
def fmt(x: float) -> str:
    return f"{x:,.1f}".replace(",", "'")


def send(text: str, reply_to: int = None):
    data = {"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML", "disable_web_page_preview": "true"}
    if reply_to:
        data["reply_to_message_id"] = reply_to
        data["allow_sending_without_reply"] = "true"
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage", data=data, timeout=20)
    r.raise_for_status()
    try:
        return r.json()["result"]["message_id"]
    except (ValueError, KeyError):
        return None


def download(interval: str, period: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(SYMBOL, period=period, interval=interval, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = ["Open", "High", "Low", "Close"] + (["Volume"] if "Volume" in df.columns else [])
    df = df[cols].dropna(subset=["Open", "High", "Low", "Close"])
    df = df[df["High"] > 0]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(NY)
    return df


def atr(h, l, c, n=14):
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def swings(h, l, k=FRACTAL):
    n = len(h)
    sh = np.zeros(n, bool)
    sl = np.zeros(n, bool)
    for j in range(k, n - k):
        if h[j] > h[j - k:j].max() and h[j] > h[j + 1:j + k + 1].max():
            sh[j] = True
        if l[j] < l[j - k:j].min() and l[j] < l[j + 1:j + k + 1].min():
            sl[j] = True
    return sh, sl


def h4_bias(h1: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Gibt (Schlusszeiten der H4-Kerzen, Trend danach: +1 bull / -1 bear / 0) zurück."""
    h4 = h1.resample("4h", offset="2h").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    h, l, c = h4["High"].to_numpy(), h4["Low"].to_numpy(), h4["Close"].to_numpy()
    sh, sl = swings(h, l)
    trend, last_sh, last_sl = 0, None, None
    out = np.zeros(len(h4), int)
    for m in range(len(h4)):
        j = m - FRACTAL  # Swing bei j ist erst mit Kerze j+2 bestätigt
        if j >= 0 and sh[j]:
            last_sh = h[j]
        if j >= 0 and sl[j]:
            last_sl = l[j]
        if last_sh is not None and c[m] > last_sh:
            trend = 1
        elif last_sl is not None and c[m] < last_sl:
            trend = -1
        out[m] = trend
    closes = (h4.index + timedelta(hours=4)).tz_convert("UTC").to_numpy()
    return closes, out


# ---------------------------------------------------------------- Marktdaten aufbereiten
class Market:
    def __init__(self, m5: pd.DataFrame, h1: pd.DataFrame):
        self.idx = m5.index
        self.n = len(m5)
        self.o = m5["Open"].to_numpy()
        self.h = m5["High"].to_numpy()
        self.l = m5["Low"].to_numpy()
        self.c = m5["Close"].to_numpy()
        self.atr = atr(self.h, self.l, self.c)
        self.hour = (self.idx.hour + self.idx.minute / 60).to_numpy()
        self.td = np.array((self.idx + timedelta(hours=6)).date)  # CME-Handelstag ab 18:00 NY

        # H4-Bias je M5-Kerze
        closes, trend = h4_bias(h1)
        m5_close = (self.idx + timedelta(minutes=5)).tz_convert("UTC").to_numpy()
        pos = np.searchsorted(closes, m5_close, side="right") - 1
        self.bias = np.where(pos >= 0, trend[np.clip(pos, 0, None)], 0)

        # Tageslevels
        self.day = {}
        days = list(dict.fromkeys(self.td))
        prev = None
        for d in days:
            p = np.flatnonzero(self.td == d)
            info = {"start": p[0], "high": self.h[p].max(), "low": self.l[p].min(), "count": len(p)}
            hrs = self.hour[p]
            asia = p[(hrs >= 20) & (hrs < 24)]
            lon = p[(hrs >= 2) & (hrs < 5)]
            info["asia"] = (self.h[asia].max(), self.l[asia].min(), asia[-1] + 1) if len(asia) else None
            info["london"] = (self.h[lon].max(), self.l[lon].min(), lon[-1] + 1) if len(lon) else None
            info["prev"] = prev if prev and prev["count"] > 100 else None
            self.day[d] = info
            prev = info

        # H1-Swings (für Ziele)
        hh, hl = h1["High"].to_numpy(), h1["Low"].to_numpy()
        sh, sl = swings(hh, hl)
        confirm = (h1.index + timedelta(hours=1 + FRACTAL)).tz_convert("UTC").to_numpy()
        jh, jl = np.flatnonzero(sh), np.flatnonzero(sl)
        oh, ol = np.argsort(confirm[jh], kind="stable"), np.argsort(confirm[jl], kind="stable")
        self.h1_hi_lvl, self.h1_hi_conf = hh[jh][oh], confirm[jh][oh]
        self.h1_lo_lvl, self.h1_lo_conf = hl[jl][ol], confirm[jl][ol]
        self.m5_close_utc = m5_close

    def side(self, sign: int) -> dict:
        """Long = Originaldaten, Short = gespiegelte Daten (Preise * -1).
        So läuft dieselbe Long-Logik für beide Richtungen."""
        cache = self.__dict__.setdefault("_sides", {})
        if sign not in cache:
            cache[sign] = self._make_side(sign)
        return cache[sign]

    def _make_side(self, sign: int) -> dict:
        if sign == 1:
            o, h, l, c = self.o, self.h, self.l, self.c
        else:
            o, h, l, c = -self.o, -self.l, -self.h, -self.c
        sh, sl = swings(h, l)
        return {"sign": sign, "o": o, "h": h, "l": l, "c": c, "sh": sh, "sl": sl}

    def levels(self, d, sign):
        """Sell-side (Sweep-Kandidaten) und Buy-side (Ziele) im Seitenraum."""
        info = self.day[d]
        sweep, target = [], []
        lo_name = {1: ("PDL", "Asia-Tief", "London-Tief"), -1: ("PDH", "Asia-Hoch", "London-Hoch")}[sign]
        hi_name = {1: ("PDH", "Asia-Hoch", "London-Hoch"), -1: ("PDL", "Asia-Tief", "London-Tief")}[sign]
        if info["prev"]:
            hi, lo = info["prev"]["high"], info["prev"]["low"]
            s_lo, s_hi = (lo, hi) if sign == 1 else (-hi, -lo)
            sweep.append((lo_name[0], s_lo, info["start"]))
            target.append((hi_name[0], s_hi, info["start"]))
        for key, k in (("asia", 1), ("london", 2)):
            if info[key]:
                hi, lo, end = info[key]
                s_lo, s_hi = (lo, hi) if sign == 1 else (-hi, -lo)
                sweep.append((lo_name[k], s_lo, end))
                target.append((hi_name[k], s_hi, end))
        return sweep, target


def killzone(hour: float):
    for name, (a, b) in KILLZONES.items():
        if a <= hour < b:
            return name
    return None


# ---------------------------------------------------------------- Setup erkennen & bewerten
FUNNEL: dict[str, set] = {}   # Diagnose: welche Killzone-Sessions erreichen welche Stufe


def _stage(name, key):
    FUNNEL.setdefault(name, set()).add(key)


GRADES = {4: "A+", 3: "A", 2: "B", 1: "C", 0: "C"}


def detect(mk: Market, sd: dict, i: int):
    """Pflicht: Killzone, Sweep, MSS, Displacement, FVG, Ziel mit R:R ≥ MIN_RR.
    Qualitätspunkte (je 1): H4-Bias, HTF-Liquidität gesweept, starkes Displacement,
    FVG im Discount/Premium.  4 = A+, 3 = A, 2 = B."""
    sign = sd["sign"]
    o, h, l, c, sh, slw = sd["o"], sd["h"], sd["l"], sd["c"], sd["sh"], sd["sl"]

    kz = killzone(mk.hour[i])
    if kz is None:
        return None
    a = mk.atr[i]
    d = mk.td[i]
    key = (d, kz, sign)
    _stage("1_kz", key)
    info = mk.day[d]
    start = max(i - SWEEP_LOOKBACK, info["start"])
    if i - start < 4:
        return None

    s = start + int(np.argmin(l[start:i]))          # Extrem des Moves = Sweep-Kandidat
    if l[s] > l[s:i + 1].min():
        return None

    def rejected(lvl):
        return c[s] > lvl or (s + 1 <= i and c[s + 1] > lvl)

    # HTF-Liquidität: PDL/PDH, Asia, London, H1-Swings der letzten Tage
    sweep_levels, targets = mk.levels(d, sign)
    s_close = mk.m5_close_utc[s]
    p_lvl, p_conf = (mk.h1_lo_lvl, mk.h1_lo_conf) if sign == 1 else (mk.h1_hi_lvl, mk.h1_hi_conf)
    h1_name = "H1-Swing-Tief" if sign == 1 else "H1-Swing-Hoch"
    lo_t = max(s_close - np.timedelta64(H1_LIQ_DAYS, "D"), mk.m5_close_utc[0])
    a0, a1 = np.searchsorted(p_conf, lo_t), np.searchsorted(p_conf, s_close)
    for lvl, conf in zip(p_lvl[a0:a1], p_conf[a0:a1]):
        sweep_levels.append((h1_name, lvl * sign, int(np.searchsorted(mk.m5_close_utc, conf))))

    swept, htf = None, False
    for name, lvl, vfrom in sweep_levels:
        if vfrom > s or l[s] >= lvl:
            continue
        if vfrom < s and l[vfrom:s].min() < lvl:    # Level war schon vorher genommen
            continue
        if rejected(lvl):
            swept, htf = (name, lvl), True
            break
    if not swept:                                    # interne Liquidität: letztes M5-Swing-Tief
        for j in range(s - FRACTAL - 1, start - 1, -1):
            if slw[j] and l[s] < l[j] and (j + 1 >= s or l[j + 1:s].min() >= l[j]) and rejected(l[j]):
                swept = ("M5-Swing-" + ("Tief" if sign == 1 else "Hoch"), l[j])
                break
    if not swept:
        return None
    _stage("2_sweep", key)

    js = np.flatnonzero(sh[max(0, s - SWEEP_LOOKBACK):s])  # MSS: letzter Swing vor dem Sweep
    if not len(js):
        return None
    j = max(0, s - SWEEP_LOOKBACK) + js[-1]
    broke = np.flatnonzero(c[s:i + 1] > h[j])
    if not len(broke) or i - (s + broke[0]) > 2:    # MSS auf dieser oder den 2 Kerzen davor
        return None
    _stage("3_mss", key)

    body = c[s + 1:i + 1] - o[s + 1:i + 1]
    rng = np.maximum(h[s + 1:i + 1] - l[s + 1:i + 1], 1e-9)
    if not np.any((body >= DISP_MIN_ATR * a) & (body / rng >= 0.5)):
        return None
    strong = bool(np.any((body >= DISP_BODY_ATR * a) & (body / rng >= DISP_BODY_RATIO)))
    _stage("4_disp", key)

    leg_high = h[s:i + 1].max()
    eq = (l[s] + leg_high) / 2
    best = None                                      # FVG im Impuls, unberührt
    for k in range(s + 2, i + 1):
        bottom, top = h[k - 2], l[k]
        if top - bottom < FVG_MIN_ATR * a:
            continue
        if k < i and l[k + 1:i + 1].min() <= top:
            continue
        if best is None or (bottom + top) / 2 < (best[0] + best[1]) / 2:
            best = (bottom, top)
    if not best:
        return None
    _stage("5_fvg", key)
    bottom, top = best
    discount = bottom < eq
    entry = (bottom + top) / 2
    sl = l[s] - SL_BUFFER_ATR * a
    risk = entry - sl
    if risk <= 0:
        return None

    cands = []                                       # Draw on Liquidity
    for name, lvl, vfrom in targets:
        if vfrom <= i and lvl > leg_high and h[vfrom:i + 1].max() < lvl:
            cands.append((lvl, name))
    t_close = mk.m5_close_utc[i]
    p_lvl, p_conf = (mk.h1_hi_lvl, mk.h1_hi_conf) if sign == 1 else (mk.h1_lo_lvl, mk.h1_lo_conf)
    lo_t = max(t_close - np.timedelta64(TARGET_DAYS, "D"), mk.m5_close_utc[0])
    b0, b1 = np.searchsorted(p_conf, lo_t), np.searchsorted(p_conf, t_close, side="right")
    for lvl, conf in zip(p_lvl[b0:b1], p_conf[b0:b1]):
        lvl = lvl * sign
        if lvl <= leg_high:
            continue
        p0 = np.searchsorted(mk.m5_close_utc, conf)
        if p0 <= i and h[p0:i + 1].max() < lvl:
            cands.append((lvl, "H1-Swing"))
    if not cands:
        return None
    _stage("6_target", key)
    tp, tp_name = min(cands, key=lambda x: (round(x[0], 1), x[1] == "H1-Swing"))
    rr = (tp - entry) / risk
    if rr < MIN_RR:
        return None
    _stage("7_rr", key)

    factors = {"bias": bool(mk.bias[i] == sign), "htf": htf, "disp": strong, "discount": bool(discount)}
    score = sum(factors.values())
    _stage("grade_" + GRADES[score], key)

    return {
        "id": f"{'L' if sign == 1 else 'S'}-{d}-{kz}",
        "sign": sign, "i": i, "s": s, "kz": kz,
        "score": score, "grade": GRADES[score], "factors": factors,
        "sweep_name": swept[0], "sweep_lvl": swept[1] * sign, "sweep_wick": l[s] * sign,
        "mss": h[j] * sign,
        "zone": sorted([bottom * sign, top * sign]),
        "entry": entry * sign, "sl": sl * sign, "tp": tp * sign, "tp_name": tp_name,
        "rr": rr,
        "_entry": entry, "_sl": sl, "_tp": tp, "_top": top, "_bottom": bottom, "_close": c[i],
    }


def detect_all(mk: Market, indices) -> list[dict]:
    sides = {1: mk.side(1), -1: mk.side(-1)}
    out = []
    for i in indices:
        for sign in (1, -1):
            st = detect(mk, sides[sign], i)
            if st:
                out.append(st)
    return out


def first_per_id(setups: list[dict], min_score: int) -> list[dict]:
    found, seen = [], set()
    for st in setups:
        if st["score"] >= min_score and st["id"] not in seen:
            seen.add(st["id"])
            found.append(st)
    return found


def scan(mk: Market, indices, min_score: int = None) -> list[dict]:
    return first_per_id(detect_all(mk, indices), MIN_SCORE if min_score is None else min_score)


def plan(st: dict, entry_mode: str = None, tp_mode: str = None):
    """Entry, Stop, Ziel im Seitenraum (Long-Logik) für die gewählte Variante."""
    entry_mode = entry_mode or ENTRY_MODE
    tp_mode = tp_mode or TP_MODE
    e = {"mitte": st["_entry"], "kante": st["_top"], "markt": st["_close"]}[entry_mode]
    sl = st["_sl"]
    tp = st["_tp"] if tp_mode == "liq" else e + 2 * (e - sl)
    return e, sl, tp


def simulate(mk: Market, st: dict, entry_mode: str = None, tp_mode: str = None):
    """Ergebnis ('win', 'loss', 'missed', 'open', 'pending') und bestes Zwischenhoch in R."""
    sd = mk.side(st["sign"])
    h, l = sd["h"], sd["l"]
    e, sl, tp = plan(st, entry_mode, tp_mode)
    risk = e - sl
    if risk <= 0:
        return "missed", 0.0
    i = st["i"]
    k = i if (entry_mode or ENTRY_MODE) == "markt" else None
    if k is None:
        for kk in range(i + 1, min(mk.n, i + 1 + ENTRY_WAIT)):
            if l[kk] <= e:
                k = kk
                break
            if h[kk] >= tp:
                return "missed", 0.0
        if k is None:
            return ("missed" if i + ENTRY_WAIT < mk.n else "pending"), 0.0
        if l[k] <= sl:
            return "loss", 0.0
    mfe = 0.0
    for m in range(k + 1, min(mk.n, k + 1 + TRADE_MAX)):
        if l[m] <= sl:
            return "loss", mfe
        if h[m] >= tp:
            return "win", (tp - e) / risk
        mfe = max(mfe, (h[m] - e) / risk)
    return "open", mfe


# ---------------------------------------------------------------- Nachrichten
ENTRY_LABEL = {"mitte": "FVG-Mitte", "kante": "FVG-Kante", "markt": "sofort/Markt"}

def signal_text(mk: Market, st: dict) -> str:
    long = st["sign"] == 1
    t = (mk.idx[st["i"]] + timedelta(minutes=5)).tz_convert(CH)
    z0, z1 = st["zone"]
    f = st["factors"]
    ok = lambda b: "✅" if b else "➖"
    e, sl, tp = plan(st)
    return "\n".join([
        f"{'🟢' if long else '🔴'} <b>{st['grade']} {'LONG' if long else 'SHORT'} – Gold</b> ({st['score']}/4)",
        f"⏰ {t:%d.%m. %H:%M} Uhr · {st['kz']}",
        "",
        f"Sweep: {st['sweep_name']} {fmt(st['sweep_lvl'])} (Docht {fmt(st['sweep_wick'])})",
        f"MSS {'über' if long else 'unter'} {fmt(st['mss'])} · FVG {fmt(z0)} – {fmt(z1)}",
        "",
        f"{ok(f['bias'])} H4-Bias {'bullish' if long else 'bearish'}",
        f"{ok(f['htf'])} HTF-Liquidität gesweept",
        f"{ok(f['disp'])} Starkes Displacement",
        f"{ok(f['discount'])} FVG im {'Discount' if long else 'Premium'}",
        "",
        f"🎯 Entry ({ENTRY_LABEL[ENTRY_MODE]}): <b>{fmt(e * st['sign'])}</b>",
        f"🛑 Stop: {fmt(sl * st['sign'])}",
        f"💰 Ziel: {fmt(tp * st['sign'])} ({st['tp_name'] if TP_MODE == 'liq' else 'fix 2R'})"
        f" → R:R 1:{(tp - e) / (e - sl):.1f}",
        "",
        "<i>Kurs = COMEX-Future GC=F (meist etwas über Spot/XAUUSD). "
        "Kein Anlagerat – Entry selbst prüfen.</i>",
    ])


def load_state() -> dict:
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"sent": []}


def save_state(state: dict) -> None:
    state["sent"] = state["sent"][-300:]
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=1)


def drop_running(df: pd.DataFrame, minutes: int, now: pd.Timestamp) -> pd.DataFrame:
    if len(df) and df.index[-1] + timedelta(minutes=minutes) > now:
        return df.iloc[:-1]
    return df


# ---------------------------------------------------------------- Modi
def run_live() -> None:
    now = pd.Timestamp.now(tz="UTC")
    m5 = drop_running(download("5m", "7d"), 5, now)
    h1 = drop_running(download("1h", "120d"), 60, now)
    mk = Market(m5, h1)
    recent = [i for i in range(mk.n)
              if now - (mk.idx[i] + timedelta(minutes=5)) <= LIVE_MAX_AGE]
    state = load_state()
    for st in scan(mk, recent):
        if st["id"] in state["sent"]:
            continue
        # Nur senden, wenn Entry noch nicht erreicht und Ziel/Stop nicht getroffen
        sd = mk.side(st["sign"])
        e, sl, tp = plan(st)
        after = slice(st["i"] + 1, mk.n)
        if len(sd["l"][after]):
            if sd["h"][after].max() >= tp or sd["l"][after].min() <= sl:
                continue
            if ENTRY_MODE != "markt" and sd["l"][after].min() <= e:
                continue
        send(signal_text(mk, st))
        state["sent"].append(st["id"])
        print("Signal gesendet:", st["id"])
    save_state(state)
    print(f"{now:%Y-%m-%d %H:%M} UTC – {len(recent)} Kerzen geprüft")


def run_test() -> None:
    now = pd.Timestamp.now(tz="UTC")
    m5 = drop_running(download("5m", "59d"), 5, now)
    h1 = drop_running(download("1h", "180d"), 60, now)
    mk = Market(m5, h1)
    FUNNEL.clear()
    raw = detect_all(mk, range(mk.n))
    f = {k: len(v) for k, v in FUNNEL.items()}
    kz_days = {mk.td[i] for i in range(mk.n) if killzone(mk.hour[i])}
    n_days = max(len(kz_days), 1)

    def per_day(ms):
        return len(first_per_id(raw, ms)) / n_days

    setups = first_per_id(raw, MIN_SCORE)
    sims = [simulate(mk, st) for st in setups]
    res = [r for r, _ in sims]
    losers_1r = sum(1 for r, m in sims if r == "loss" and m >= 1)
    win, loss = res.count("win"), res.count("loss")
    r_total = sum(m for r, m in sims if r == "win") - loss
    min_grade = GRADES[MIN_SCORE]
    lines = [
        "✅ <b>Mozi KI läuft</b> – ICT/SMC",
        f"Gold zuletzt: {fmt(mk.c[-1])} · H4-Bias: "
        f"{ {1: 'bullish', -1: 'bearish', 0: 'neutral'}[int(mk.bias[-1])] }",
        f"Einstellung: sende ab <b>{min_grade}</b> · R:R ≥ 1:{MIN_RR:g}",
        "",
        f"📈 <b>Signale pro Handelstag</b> ({n_days} Tage)",
        f"nur A+: {per_day(4):.1f} · ab A: {per_day(3):.1f} · ab B: {per_day(2):.1f} · alle: {per_day(0):.1f}",
        "",
        f"📊 <b>Backtest ab {min_grade}</b>",
        f"Signale: {len(setups)} · Entry erreicht: {win + loss + res.count('open')}",
        f"Gewinner: {win} · Verlierer: {loss} · Entry nie erreicht: {res.count('missed')}",
        (f"Trefferquote: {win / (win + loss) * 100:.0f} % · Ergebnis: {r_total:+.1f} R"
         if win + loss else "Ergebnis: –"),
        f"Verlierer, die vorher ≥ +1R im Plus waren: {losers_1r} von {loss}",
        "",
        f"🧪 <b>Varianten-Vergleich</b> (alle Noten, {len(first_per_id(raw, 0))} Setups)",
    ]
    every = first_per_id(raw, 0)
    for em in ("mitte", "kante", "markt"):
        for tm in ("liq", "2R"):
            rr_ = [simulate(mk, st, em, tm) for st in every]
            w = sum(1 for r, _ in rr_ if r == "win")
            lo = sum(1 for r, _ in rr_ if r == "loss")
            tot = sum(m for r, m in rr_ if r == "win") - lo
            mark = " ◀ aktiv" if (em, tm) == (ENTRY_MODE, TP_MODE) else ""
            lines.append(f"{ENTRY_LABEL[em]} · Ziel {'Liq.' if tm == 'liq' else '2R'}: "
                         f"{w}/{w + lo} Treffer · {tot:+.1f} R{mark}")
    lines += [
        "",
        "🔎 <b>Filter-Diagnose</b> (Killzone-Sessions je Richtung)",
        f"Killzones: {f.get('1_kz', 0)} → Sweep: {f.get('2_sweep', 0)} → MSS: {f.get('3_mss', 0)}",
        f"→ Displacement: {f.get('4_disp', 0)} → FVG: {f.get('5_fvg', 0)} → Ziel: {f.get('6_target', 0)}",
        f"→ R:R ≥ {MIN_RR:g}: {f.get('7_rr', 0)}  (A+: {f.get('grade_A+', 0)} · A: {f.get('grade_A', 0)}"
        f" · B: {f.get('grade_B', 0)} · C: {f.get('grade_C', 0)})",
    ]
    if setups:
        lines += ["", "Letzte Signale:"]
        for st, r in list(zip(setups, res))[-5:]:
            t = (mk.idx[st["i"]] + timedelta(minutes=5)).tz_convert(CH)
            icon = {"win": "✅", "loss": "❌", "missed": "⏭", "open": "⏳", "pending": "⏳"}[r]
            lines.append(f"{icon} {t:%d.%m. %H:%M} {st['grade']} {'Long' if st['sign'] == 1 else 'Short'} "
                         f"@ {fmt(st['entry'])} (R:R 1:{st['rr']:.1f})")
    lines += ["", "<i>Backtest über wenige Wochen ist kein Beweis für künftige Ergebnisse.</i>"]
    send("\n".join(lines))
    print("\n".join(lines))

    # ---- Test des IMPERATOR-Indikators (⚡★★) auf Dukascopy-Daten als zweite Nachricht
    try:
        import m5_lab
        import imperator_lab
        report = imperator_lab.report(imperator_lab.run_lab(m5_lab.download_dukascopy()))
    except Exception as exc:  # Fehler melden statt still abbrechen
        report = ["⚠️ <b>M5-Labor konnte nicht laufen</b>", "",
                  str(exc).replace("<", "‹").replace(">", "›")[-1500:]]
    chunk = []
    for ln in report:
        if sum(len(x) + 1 for x in chunk) + len(ln) > 3800:
            send("\n".join(chunk))
            chunk = []
        chunk.append(ln)
    if chunk:
        send("\n".join(chunk))
    print("\n".join(report))


def main() -> None:
    if not TOKEN or not CHAT_ID:
        sys.exit("TELEGRAM_TOKEN und TELEGRAM_CHAT_ID fehlen.")
    import imperator_live
    if MODE != "test":
        imperator_live.run_live()
        return
    imperator_live.run_test()
    if os.environ.get("LAB") != "1":       # 6-Jahres-Test nur auf Wunsch (dauert 20–30 Min.)
        return
    # 6-Jahres-Test des Indikators (Dukascopy) als zweite Nachricht
    try:
        import m5_lab
        import imperator_lab
        report = imperator_lab.report(imperator_lab.run_lab(m5_lab.download_dukascopy()))
    except Exception as exc:
        report = ["⚠️ <b>Backtest konnte nicht laufen</b>", "",
                  str(exc).replace("<", "‹").replace(">", "›")[-1500:]]
    chunk = []
    for ln in report:
        if sum(len(x) + 1 for x in chunk) + len(ln) > 3800:
            send("\n".join(chunk))
            chunk = []
        chunk.append(ln)
    if chunk:
        send("\n".join(chunk))


if __name__ == "__main__":
    main()
