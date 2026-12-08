"""
Mozi KI – Gold A+ Signalbot (ICT / SMC) für Telegram
====================================================

Ein Signal wird NUR gesendet, wenn ALLE Bedingungen erfüllt sind (A+ Setup):

  1. Killzone      – MSS-Kerze schliesst in der London- (02–05 NY = 08–11 CH)
                     oder New-York-AM-Killzone (07–10 NY = 13–16 CH)
  2. H4-Bias       – H4-Marktstruktur in Trade-Richtung (letzter Break of Structure)
  3. Liquidity Sweep – erster Sweep von PDL/PDH, Asia-Tief/-Hoch oder London-Tief/-Hoch
                     (Docht durch das Level, Schluss wieder zurück innerhalb von 2 Kerzen)
  4. MSS + Displacement – Schluss über/unter dem letzten M5-Swing vor dem Sweep,
                     mit mindestens einer starken Impulskerze (Körper ≥ 1.2× ATR)
  5. FVG im Discount/Premium – unberührte Fair Value Gap im Impuls,
                     unterhalb (Long) bzw. oberhalb (Short) von 50 % des Impulses
  6. Draw on Liquidity – nächste unberührte Gegenseiten-Liquidität (PDH/PDL,
                     Asia/London-Level, H1-Swings) als Ziel
  7. Chance-Risiko ≥ 1:3 (Entry = Mitte der FVG, Stop hinter dem Sweep)

Pro Richtung, Killzone und Tag maximal ein Signal.

Modi (Umgebungsvariable MODE):
  live      – stündlich/viertelstündlich: neue A+ Setups senden (Standard)
  test      – Statusmeldung + Backtest der letzten ~59 Tage an Telegram senden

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
KILLZONES = {"London": (2, 5), "New York AM": (7, 10)}  # NY-Zeit, [Start, Ende)

SWEEP_LOOKBACK = 36     # max. M5-Kerzen zwischen Sweep und MSS (3 h)
FRACTAL = 2             # Swing = Hoch/Tief mit je 2 tieferen/höheren Kerzen links und rechts
DISP_BODY_ATR = 1.2     # Displacement: Kerzenkörper ≥ 1.2× ATR(14, M5)
DISP_BODY_RATIO = 0.6   # ... und Körper ≥ 60 % der Kerzenrange
FVG_MIN_ATR = 0.3       # FVG mindestens 0.3× ATR gross
SL_BUFFER_ATR = 0.25    # Stop 0.25× ATR hinter dem Sweep-Docht
MIN_RR = 3.0            # Mindest-Chance-Risiko
LIVE_MAX_AGE = timedelta(minutes=45)
ENTRY_WAIT = 48         # Backtest: max. 4 h warten bis Entry
TRADE_MAX = 288         # Backtest: max. 24 h im Trade


# ---------------------------------------------------------------- Hilfsfunktionen
def fmt(x: float) -> str:
    return f"{x:,.1f}".replace(",", "'")


def send(text: str) -> None:
    r = requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        data={"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML",
              "disable_web_page_preview": "true"},
        timeout=20,
    )
    r.raise_for_status()


def download(interval: str, period: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(SYMBOL, period=period, interval=interval, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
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
        self.h1_highs = [(hh[j], confirm[j]) for j in np.flatnonzero(sh)]
        self.h1_lows = [(hl[j], confirm[j]) for j in np.flatnonzero(sl)]
        self.m5_close_utc = m5_close

    def side(self, sign: int) -> dict:
        """Long = Originaldaten, Short = gespiegelte Daten (Preise * -1).
        So läuft dieselbe Long-Logik für beide Richtungen."""
        if sign == 1:
            o, h, l, c = self.o, self.h, self.l, self.c
        else:
            o, h, l, c = -self.o, -self.l, -self.h, -self.c
        sh, _ = swings(h, l)
        return {"sign": sign, "o": o, "h": h, "l": l, "c": c, "sh": sh}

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


# ---------------------------------------------------------------- A+ Setup erkennen
FUNNEL: dict[str, set] = {}   # Diagnose: welche Killzone-Sessions erreichen welche Stufe


def _stage(name, key):
    FUNNEL.setdefault(name, set()).add(key)


def detect(mk: Market, sd: dict, i: int):
    sign = sd["sign"]
    o, h, l, c, sh = sd["o"], sd["h"], sd["l"], sd["c"], sd["sh"]

    kz = killzone(mk.hour[i])                       # 1. Killzone
    if kz is None or mk.bias[i] != sign:            # 2. H4-Bias
        return None
    a = mk.atr[i]
    d = mk.td[i]
    key = (d, kz, sign)
    _stage("1_bias", key)
    info = mk.day[d]
    start = max(i - SWEEP_LOOKBACK, info["start"])
    if i - start < 4:
        return None

    s = start + int(np.argmin(l[start:i]))          # Extrem des Moves = Sweep-Kandidat
    if l[s] > l[s:i + 1].min():
        return None
    sweep_levels, targets = mk.levels(d, sign)

    swept = None                                    # 3. Liquidity Sweep (erster Kontakt)
    for name, lvl, vfrom in sweep_levels:
        if vfrom > s or l[s] >= lvl:
            continue
        if vfrom < s and l[vfrom:s].min() < lvl:    # Level war schon vorher genommen
            continue
        if c[s] > lvl or (s + 1 <= i and c[s + 1] > lvl):
            swept = (name, lvl)
            break
    if not swept:
        return None
    _stage("2_sweep", key)

    js = np.flatnonzero(sh[max(0, s - SWEEP_LOOKBACK):s])  # 4. MSS: letzter Swing vor dem Sweep
    if not len(js):
        return None
    j = max(0, s - SWEEP_LOOKBACK) + js[-1]
    broke = np.flatnonzero(c[s:i + 1] > h[j])
    if not len(broke) or i - (s + broke[0]) > 2:    # MSS auf dieser oder den 2 Kerzen davor
        return None
    _stage("3_mss", key)
    body = c[s + 1:i + 1] - o[s + 1:i + 1]
    rng = np.maximum(h[s + 1:i + 1] - l[s + 1:i + 1], 1e-9)
    if not np.any((body >= DISP_BODY_ATR * a) & (body / rng >= DISP_BODY_RATIO)):
        return None
    _stage("4_disp", key)

    leg_high = h[s:i + 1].max()
    eq = (l[s] + leg_high) / 2
    best = None                                      # 5. FVG im Discount, unberührt
    for k in range(s + 2, i + 1):
        bottom, top = h[k - 2], l[k]
        if top - bottom < FVG_MIN_ATR * a or bottom >= eq:
            continue
        if k < i and l[k + 1:i + 1].min() <= top:
            continue
        if best is None or (bottom + top) / 2 < (best[0] + best[1]) / 2:
            best = (bottom, top)
    if not best:
        return None
    _stage("5_fvg", key)
    bottom, top = best
    entry = (bottom + top) / 2
    sl = l[s] - SL_BUFFER_ATR * a
    risk = entry - sl
    if risk <= 0:
        return None

    cands = []                                       # 6. Draw on Liquidity
    for name, lvl, vfrom in targets:
        if vfrom <= i and lvl > leg_high and h[vfrom:i + 1].max() < lvl:
            cands.append((lvl, name))
    t_close = mk.m5_close_utc[i]
    pool = mk.h1_highs if sign == 1 else mk.h1_lows
    for lvl, conf in pool:
        lvl = lvl * sign
        if conf > t_close or lvl <= leg_high or conf < mk.m5_close_utc[0]:
            continue
        p0 = np.searchsorted(mk.m5_close_utc, conf)
        if p0 <= i and h[p0:i + 1].max() < lvl:
            cands.append((lvl, "H1-Swing"))
    if not cands:
        return None
    _stage("6_target", key)
    tp, tp_name = min(cands, key=lambda x: (round(x[0], 1), x[1] == "H1-Swing"))
    rr = (tp - entry) / risk
    if rr >= 2:
        _stage("7_rr2", key)
    if rr < MIN_RR:                                  # 7. Chance-Risiko
        return None

    return {
        "id": f"{'L' if sign == 1 else 'S'}-{d}-{kz}",
        "sign": sign, "i": i, "s": s, "kz": kz,
        "sweep_name": swept[0], "sweep_lvl": swept[1] * sign, "sweep_wick": l[s] * sign,
        "mss": h[j] * sign,
        "zone": sorted([bottom * sign, top * sign]),
        "entry": entry * sign, "sl": sl * sign, "tp": tp * sign, "tp_name": tp_name,
        "rr": rr,
        # Werte im Seitenraum für den Backtest
        "_entry": entry, "_sl": sl, "_tp": tp,
    }


def scan(mk: Market, indices) -> list[dict]:
    sides = {1: mk.side(1), -1: mk.side(-1)}
    found, seen = [], set()
    for i in indices:
        for sign in (1, -1):
            st = detect(mk, sides[sign], i)
            if st and st["id"] not in seen:
                seen.add(st["id"])
                found.append(st)
    return found


def simulate(mk: Market, st: dict) -> str:
    sd = mk.side(st["sign"])
    h, l = sd["h"], sd["l"]
    e, sl, tp = st["_entry"], st["_sl"], st["_tp"]
    i = st["i"]
    for k in range(i + 1, min(mk.n, i + 1 + ENTRY_WAIT)):
        if l[k] <= e:
            if l[k] <= sl:
                return "loss"
            for m in range(k + 1, min(mk.n, k + 1 + TRADE_MAX)):
                if l[m] <= sl:
                    return "loss"
                if h[m] >= tp:
                    return "win"
            return "open"
        if h[k] >= tp:
            return "missed"
    return "missed" if i + ENTRY_WAIT < mk.n else "pending"


# ---------------------------------------------------------------- Nachrichten
def signal_text(mk: Market, st: dict) -> str:
    long = st["sign"] == 1
    t = (mk.idx[st["i"]] + timedelta(minutes=5)).tz_convert(CH)
    z0, z1 = st["zone"]
    return "\n".join([
        f"{'🟢' if long else '🔴'} <b>A+ {'LONG' if long else 'SHORT'} – Gold</b>",
        f"⏰ {t:%d.%m. %H:%M} Uhr · {st['kz']}-Killzone",
        "",
        f"✅ H4-Bias: {'bullish' if long else 'bearish'}",
        f"✅ Sweep: {st['sweep_name']} {fmt(st['sweep_lvl'])} (Docht {fmt(st['sweep_wick'])})",
        f"✅ MSS mit Displacement {'über' if long else 'unter'} {fmt(st['mss'])}",
        f"✅ FVG im {'Discount' if long else 'Premium'}: {fmt(z0)} – {fmt(z1)}",
        "",
        f"🎯 Entry (FVG-Mitte): <b>{fmt(st['entry'])}</b>",
        f"🛑 Stop: {fmt(st['sl'])}",
        f"💰 Ziel: {fmt(st['tp'])} ({st['tp_name']}) → R:R 1:{st['rr']:.1f}",
        "",
        "<i>Kurs = COMEX-Future GC=F (liegt meist etwas über Spot/XAUUSD). "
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
        after = slice(st["i"] + 1, mk.n)
        if len(sd["l"][after]) and (sd["l"][after].min() <= st["_entry"]
                                     or sd["h"][after].max() >= st["_tp"]):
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
    setups = scan(mk, range(mk.n))
    res = [simulate(mk, st) for st in setups]
    f = {k: len(v) for k, v in FUNNEL.items()}
    win, loss = res.count("win"), res.count("loss")
    r_total = sum(st["rr"] for st, r in zip(setups, res) if r == "win") - loss
    days = (mk.idx[-1] - mk.idx[0]).days
    lines = [
        "✅ <b>Mozi KI läuft</b> – ICT/SMC A+ Modus",
        f"Gold zuletzt: {fmt(mk.c[-1])} · H4-Bias: "
        f"{ {1: 'bullish', -1: 'bearish', 0: 'neutral'}[int(mk.bias[-1])] }",
        "",
        f"📊 <b>Backtest letzte {days} Tage</b>",
        f"A+ Setups: {len(setups)}",
        f"Entry erreicht: {win + loss + res.count('open')} · Gewinner: {win} · Verlierer: {loss}",
        f"Entry nie erreicht: {res.count('missed')} · noch offen: {res.count('open') + res.count('pending')}",
        f"Ergebnis: {r_total:+.1f} R" if win + loss else "Ergebnis: –",
        "",
        "🔎 <b>Filter-Diagnose</b> (Killzone-Sessions je Richtung)",
        f"mit passendem H4-Bias: {f.get('1_bias', 0)}",
        f"→ Liquidity Sweep: {f.get('2_sweep', 0)}",
        f"→ MSS: {f.get('3_mss', 0)}",
        f"→ Displacement: {f.get('4_disp', 0)}",
        f"→ FVG im Discount/Premium: {f.get('5_fvg', 0)}",
        f"→ Ziel vorhanden: {f.get('6_target', 0)}",
        f"→ R:R ≥ 2: {f.get('7_rr2', 0)} · R:R ≥ {MIN_RR:g}: {len(setups)}",
    ]
    if setups:
        lines += ["", "Letzte Setups:"]
        for st, r in list(zip(setups, res))[-5:]:
            t = (mk.idx[st["i"]] + timedelta(minutes=5)).tz_convert(CH)
            icon = {"win": "✅", "loss": "❌", "missed": "⏭", "open": "⏳", "pending": "⏳"}[r]
            lines.append(f"{icon} {t:%d.%m. %H:%M} {'Long' if st['sign'] == 1 else 'Short'} "
                         f"@ {fmt(st['entry'])} (R:R 1:{st['rr']:.1f})")
    lines += ["", "<i>Backtest über wenige Wochen ist kein Beweis für künftige Ergebnisse.</i>"]
    send("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    if not TOKEN or not CHAT_ID:
        sys.exit("TELEGRAM_TOKEN und TELEGRAM_CHAT_ID fehlen.")
    run_test() if MODE == "test" else run_live()


if __name__ == "__main__":
    main()
