"""
Mozi KI – Live-Signale mit dem IMPERATOR ⚡★★ (M15 + M30 + H1)
=======================================================
Datenquelle: Yahoo Finance GC=F (Gold-Future, mit Volumen), M15 = 60 Tage, H1 = 2 Jahre.
Höhere Timeframes (H4, D) werden aus den H1-Kerzen gebaut – wie im Indikator
immer die letzte ABGESCHLOSSENE Kerze.

Meldung im Kanal-Format: Einstiegsbereich · TP1–TP5 · SL
  Einstieg = Schluss der Signal-Kerze bis Innenkante der Zone
  SL       = Zonenkante (Docht + 1 ATR, wie im Indikator)
  TP1–TP5  = 0.5 / 1 / 1.5 / 2 / 3 ATR vom Schluss (TP1 = Gewinn-Definition des Indikators)
Danach: Antwort „TPx ✅“ für jedes erreichte Ziel bzw. „SL ❌“ (geprüft auf M15-Kerzen;
SL und TP in derselben Kerze → SL zählt, vorsichtig).

Live:  neue Signale senden (nur wenn SL und TP1 noch nicht erreicht) + offene Signale verfolgen.
Test:  Status + alle Signale der letzten 14 Tage mit erreichten TPs.
"""

from datetime import timedelta

import numpy as np
import pandas as pd

import gold_signal_bot as G
import imperator_lab as I
import m5_lab as M

TIMEFRAMES = {"M15": ("15m", "60d", 900), "M30": ("30m", "60d", 1800), "H1": ("1h", "730d", 3600)}
MAX_AGE = {"M15": timedelta(minutes=50), "M30": timedelta(minutes=65), "H1": timedelta(minutes=80)}
TP_ATR = [0.5, 1.0, 1.5, 2.0, 3.0]
TRACK_DAYS = 3
BACKTEST = {"M15": "Win 80 % · Münzwurf 79 %", "M30": "Test läuft", "H1": "Win 85 % · Münzwurf 80 %"}


def htf_from_h1(h1: pd.DataFrame):
    def get(tf):
        if tf == "60":
            return h1
        if tf == "240":
            return M.resample(h1, "4h", offset="2h")
        if tf == "D":
            x = h1.copy()
            x.index = x.index + timedelta(hours=6)
            d = M.resample(x, "1D")
            d.index = d.index - timedelta(hours=6)
            return d
        raise ValueError(tf)
    return get


def load(now):
    h1 = G.drop_running(G.download("1h", "730d"), 60, now)
    m15 = G.drop_running(G.download("15m", "60d"), 15, now)
    m30 = G.drop_running(G.download("30m", "60d"), 30, now)
    return {"H1": h1, "M30": m30, "M15": m15}


def scan(data):
    get = htf_from_h1(data["H1"])
    found = []
    for tf, (_, _, sec) in TIMEFRAMES.items():
        df = data[tf]
        if len(df) < 400:
            continue
        df, sigs, _, _, c, _ = I.signals_core(df, sec, get)
        for i, d, e, edge, a, inner in sigs:
            found.append({
                "id": f"IMP-{tf}-{df.index[i]:%Y%m%d%H%M}-{d}", "tf": tf, "d": d,
                "time": (df.index[i] + timedelta(seconds=sec)).tz_convert("UTC").isoformat(),
                "entry": float(e), "inner": float(inner), "sl": float(edge),
                "tps": [float(e + d * k * a) for k in TP_ATR], "now": float(c[-1]),
            })
    return sorted(found, key=lambda x: x["time"])


def progress(sig, m15: pd.DataFrame):
    """Wie viele TPs wurden seit dem Signal erreicht, SL getroffen? (M15-Kerzen, SL zuerst)."""
    t0 = pd.Timestamp(sig["time"])
    end = t0 + timedelta(days=TRACK_DAYS)
    bars = m15[(m15.index.tz_convert("UTC") >= t0) & (m15.index.tz_convert("UTC") < end)]
    d, sl, tps = sig["d"], sig["sl"], sig["tps"]
    hit, stopped = 0, False
    for hi, lo in zip(bars["High"].to_numpy(), bars["Low"].to_numpy()):
        if (d == -1 and hi >= sl) or (d == 1 and lo <= sl):
            stopped = True
            break
        best = lo if d == -1 else hi
        while hit < len(tps) and ((d == -1 and best <= tps[hit]) or (d == 1 and best >= tps[hit])):
            hit += 1
        if hit == len(tps):
            break
    expired = pd.Timestamp.now(tz="UTC") > end
    return hit, stopped, expired


def text(s) -> str:
    buy = s["d"] == 1
    t = pd.Timestamp(s["time"]).tz_convert(G.CH)
    lo, hi = sorted([s["entry"], s["inner"]])
    lines = [
        f"{'🟢' if buy else '🔴'} <b>{G.fmt(lo)}–{G.fmt(hi)} {'BUY' if buy else 'SELL'}</b> · Gold {s['tf']} ⚡★★",
        "",
    ]
    lines += [f"TP{k + 1} {G.fmt(tp)}" for k, tp in enumerate(s["tps"])]
    lines += [
        "",
        f"SL {G.fmt(s['sl'])}",
        f"BE nach +40 Pips: {G.fmt(s['entry'] + s['d'] * M.PIP40)}",
        "",
        f"⏰ Kerzenschluss {t:%d.%m. %H:%M} · Kurs jetzt {G.fmt(s['now'])}",
        f"<i>GC=F (Future, meist etwas über XAUUSD) – die Abstände gelten. "
        f"Backtest 2021–26 {s['tf']}: {BACKTEST[s['tf']]} (TP1), kein belegter Vorteil – nur Demo.</i>",
    ]
    return "\n".join(lines)


def run_live():
    now = pd.Timestamp.now(tz="UTC")
    data = load(now)
    m15 = data["M15"]
    state = G.load_state()
    state.setdefault("open", [])

    # 1) offene Signale weiterverfolgen → TP-/SL-Antworten
    still = []
    for sig in state["open"]:
        hit, stopped, expired = progress(sig, m15)
        for k in range(sig.get("hit", 0), hit):
            G.send(f"TP{k + 1} ✅ · {G.fmt(sig['tps'][k])}", reply_to=sig.get("msg"))
        sig["hit"] = max(sig.get("hit", 0), hit)
        if stopped:
            G.send(f"SL ❌ · {G.fmt(sig['sl'])}" + (f" (nach TP{sig['hit']})" if sig["hit"] else ""),
                   reply_to=sig.get("msg"))
        if not stopped and not expired and sig["hit"] < len(sig["tps"]):
            still.append(sig)
    state["open"] = still

    # 2) neue Signale
    for s in scan(data):
        if s["id"] in state["sent"]:
            continue
        age = now - pd.Timestamp(s["time"])
        if age > MAX_AGE[s["tf"]] or age < timedelta(0):
            continue
        state["sent"].append(s["id"])
        hit, stopped, _ = progress(s, m15)
        if hit or stopped:              # schon vorbei – keine verspätete Meldung
            continue
        s["msg"], s["hit"] = G.send(text(s)), 0
        state["open"].append(s)
        print("Signal gesendet:", s["id"])
    G.save_state(state)
    print(f"{now:%Y-%m-%d %H:%M} UTC – Prüfung fertig, {len(state['open'])} offen")


def run_test():
    now = pd.Timestamp.now(tz="UTC")
    data = load(now)
    sigs = scan(data)
    recent = [s for s in sigs if now - pd.Timestamp(s["time"]) <= timedelta(days=14)]
    lines = [
        "✅ <b>Mozi KI läuft</b> – IMPERATOR ⚡★★ (M15 + M30 + H1)",
        f"Gold (GC=F) zuletzt: {G.fmt(sigs[-1]['now']) if sigs else '-'}",
        "Format: Einstieg · TP1–TP5 · SL, danach TP ✅ / SL ❌ als Antwort.",
        "Prüfung alle 15 Min., Mo–Fr ca. 09–12 und 15–24 Uhr (CH).",
        "",
        f"📋 <b>Signale der letzten 14 Tage</b> ({len(recent)})",
    ]
    reach = np.zeros(len(TP_ATR) + 1)
    for s in recent:
        hit, stopped, _ = progress(s, data["M15"])
        reach[hit] += 1
        t = pd.Timestamp(s["time"]).tz_convert(G.CH)
        res = (f"TP{hit} ✅" if hit else "") + (" · SL ❌" if stopped else ("" if hit == len(TP_ATR) else " · offen/abgelaufen"))
        lines.append(f"{s['tf']} {t:%d.%m. %H:%M} {'BUY' if s['d'] == 1 else 'SELL'} @ {G.fmt(s['entry'])} · {res.strip(' ·') or '–'}")
    if recent:
        n = len(recent)
        cum = [reach[k:].sum() / n * 100 for k in range(1, len(TP_ATR) + 1)]
        lines += ["", "Erreicht: " + " · ".join(f"TP{k + 1} {v:.0f} %" for k, v in enumerate(cum))]
    else:
        lines.append("keine – im Backtest ca. 0.8 Signale pro Handelstag")
    lines += ["", "<i>Backtest 2021–26: TP1-Quote M15 80 % (Münzwurf 79 %), H1 85 % (Münzwurf 80 %). "
                  "Kein belegter Vorteil – nur Demo.</i>"]
    G.send("\n".join(lines))
    print("\n".join(lines))
