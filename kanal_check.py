"""
Mozi KI – Kanal-Check «Imperator»
=================================
Prüft die Signale aus den Screenshots des Imperator-Kanals gegen echte Gold-Kurse
(Dukascopy XAU/USD, 1-Minuten-Kerzen) und schickt das Ergebnis per Telegram.

Regeln (wie ein Abonnent, der die Nachricht sieht):
  • Zeit im Kanal = Schweizer Zeit. Einstieg frühestens in der Minute NACH dem Post.
  • Kauf: ausgelöst, sobald der Kurs die Zone erreicht (Preis = Eröffnung oder Zonen-Oberkante).
    Verkauf spiegelbildlich. Wartezeit max. 4 Stunden.
  • In der Einstiegsminute zählt nur der Stop. Stop und Ziel in derselben Minute = Stop.
  • Verfolgung max. 48 Stunden. Kosten 0.30 $ (3 Pips) pro Trade.
  • Münzwurf-Zwilling: gleiche Abstände zu TPs und SL, aber zufällige Richtung und Zeit
    (50 Würfe je Signal, Mo–Fr, gleicher Zeitraum).
"""

import os
import sys

import numpy as np
import pandas as pd

import gold_signal_bot as G
import m5_lab

CH = "Europe/Zurich"
WAIT = 240          # Minuten, bis die Zone erreicht sein muss
HOLD = 2880         # Minuten Verfolgung (48 h)
COST = 0.30
PIP40 = 4.0
TWINS = 50
UNDATED = ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06",
           "2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12"]

# (Datum oder None, Zeit CH, Richtung, Zone unten, Zone oben, [TPs], SL, im Kanal gemeldeter TP, Notiz)
SIGNALS = [
    ("2026-11-09", "10:08", "BUY", 4094, 4097, [4102, 4106, 4110, 4115], 4088, 4, ""),
    ("2026-11-10", "15:48", "BUY", 4033, 4038, [4045, 4070], 4025, 1, "mittlere TPs unleserlich"),
    (None, "14:58", "SELL", 4125, 4130, [4120, 4115, 4110, 4105], 4144, 2, ""),
    (None, "21:43", "SELL", 4032, 4035, [4028, 4025, 4022, 4018, 4015], 4040, 1, ""),
    (None, "21:23", "BUY", 4055, 4060, [4065, 4100], 4040, 0, "mittlere TPs unleserlich"),
    (None, "21:09", "BUY", 3914, 3919, [3930], 3910, 1, ""),
    (None, "11:17", "SELL", 3948, 3954, [3940, 3930, 3920], 3970, 3, ""),
    ("2026-11-13", "10:54", "SELL", 3898, 3903, [3893, 3885, 3880], 3913, 2, ""),
    ("2026-11-13", "18:27", "BUY", 3880, 3880, [3890], 3877, 1, "ohne Zone (aus 100/−30 Pips)"),
    ("2026-11-16", "08:18", "SELL", 3865, 3870, [3855, 3845], 3885, 1, "später «close all»"),
    ("2026-11-16", "14:54", "SELL", 3885, 3885, [3880, 3875, 3870, 3865, 3860, 3855, 3850, 3845, 3840], 3897, 1, ""),
    ("2026-11-16", "20:20", "SELL", 3860, 3865, [3850, 3840], 3880, 1, ""),
    ("2026-11-17", "06:39", "SELL", 3882, 3885, [3855], 3896, 0, "«180 pips, BE»"),
    ("2026-11-17", "13:50", "SELL", 3885, 3890, [3880, 3875, 3870], 3900, 2, ""),
    ("2026-11-18", "09:32", "SELL", 3775, 3780, [3770, 3760], 3794, 2, ""),
    ("2026-11-19", "07:28", "SELL", 3734, 3738, [3728, 3724, 3718], 3748, 3, ""),
    ("2026-11-20", "07:57", "SELL", 3560, 3565, [3555, 3550, 3545, 3540], 3576, 2, ""),
    ("2026-11-23", "07:02", "SELL", 3622, 3628, [3618, 3614, 3608, 3604, 3600], 3640, 2, ""),
    ("2026-11-23", "16:33", "SELL", 3680, 3685, [3675, 3670, 3665, 3660], 3697, 0, ""),
    ("2026-11-25", "08:48", "SELL", 3530, 3535, [3520, 3510, 3500, 3490], 3555, 2, ""),
    ("2026-11-25", "16:07", "SELL", 3470, 3475, [3465, 3460, 3455], 3485, 3, ""),
    ("2026-11-25", "16:21", "BUY", 3430, 3430, [3450], 3425, 1, "im Kanal «4430» (Tippfehler?)"),
    ("2026-11-25", "20:16", "SELL", 3550, 3555, [3535], 3562, 1, ""),
    ("2026-11-30", "06:43", "BUY", 3645, 3647, [3657, 3667, 3677], 3640, 2, ""),
    ("2026-12-01", "08:53", "SELL", 3646, 3650, [3642, 3638, 3633], 3655, 1, ""),
    ("2026-12-01", "10:11", "SELL", 3655, 3658, [3650, 3645, 3640, 3635, 3630], 3670, 2, ""),
    ("2026-12-02", "18:05", "BUY", 3635, 3640, [3645, 3650, 3655, 3660, 3665, 3670], 3620, 1, ""),
    ("2026-12-03", "09:01", "BUY", 3650, 3660, [3665, 3670, 3675, 3680, 3685], 3630, 2, ""),
    ("2026-12-03", "14:22", "SELL", 3763, 3766, [3760, 3757, 3753, 3750, 3747], 3777, 2, "im Kanal «37666»"),
    ("2026-12-04", "08:03", "BUY", 3628, 3633, [3636, 3640, 3643, 3646, 3650], 3618, 2, ""),
    ("2026-12-07", "10:30", "SELL", 3792, 3800, [3790, 3785, 3780, 3775, 3770], 3812, 5, ""),
    ("2026-12-07", "13:04", "BUY", 3750, 3755, [3760, 3765, 3770, 3775], 3745, 2, ""),
    ("2026-12-08", "08:47", "BUY", 3770, 3775, [3780, 3785, 3790], 3760, 3, ""),
    ("2026-12-08", "14:41", "BUY", 3765, 3765, [3770, 3775, 3780], 3755, 3, ""),
    ("2026-12-08", "16:20", "BUY", 3773, 3777, [3780, 3785, 3790, 3795, 3800], 3768, 1, "Scalping"),
    ("2026-12-09", "06:47", "BUY", 3749, 3756, [3760, 3765, 3770, 3775], 3740, 3, "im Kanal SL «4740»"),
    ("2026-12-09", "14:37", "SELL", 3783, 3787, [3780, 3777, 3774, 3770], 3797, 2, ""),
    ("2026-12-10", "07:26", "BUY", 3770, 3775, [3777, 3780, 3783, 3785, 3790], 3760, 3, ""),
    ("2026-12-10", "09:15", "BUY", 3744, 3747, [3750, 3755, 3760, 3765, 3770, 3775, 3780, 3785, 3790, 3795], 3730, 0, ""),
    ("2026-12-10", "13:28", "SELL", 3790, 3795, [3787, 3783, 3780, 3777, 3773], 3805, 2, ""),
]


# ---------------------------------------------------------------- Kurse
class Px:
    def __init__(self, m1: pd.DataFrame):
        m1 = m1.tz_convert("UTC").sort_index()
        self.t = m1.index
        self.o = m1["Open"].to_numpy(float)
        self.h = m1["High"].to_numpy(float)
        self.l = m1["Low"].to_numpy(float)
        self.c = m1["Close"].to_numpy(float)

    def after(self, ts) -> int:
        return int(self.t.searchsorted(ts, side="left"))

    def price_at(self, ts) -> float:
        i = int(self.t.searchsorted(ts, side="right")) - 1
        return float(self.c[i]) if i >= 0 and (ts - self.t[i]) < pd.Timedelta(hours=3) else np.nan


def first(mask: np.ndarray, start: int = 0) -> int:
    """Erster Index ≥ start mit True, sonst sehr gross."""
    if start >= len(mask):
        return 10 ** 9
    m = mask[start:]
    k = int(np.argmax(m))
    return start + k if m[k] else 10 ** 9


def simulate(px: Px, i: int, d: int, entry: float, tps: list, sl: float) -> dict:
    """Trade ab Einstiegsminute i. d=+1 Kauf, −1 Verkauf. Preise in $."""
    j = min(len(px.c), i + HOLD)
    h, l = px.h[i:j], px.l[i:j]
    fav = h if d > 0 else -l            # günstige Richtung (für Ziele)
    adv = l if d > 0 else -h            # ungünstige Richtung (für Stops)
    E, S = d * entry, d * sl
    i_sl = first(adv <= S, 0)                               # Stop auch in der Einstiegsminute
    i_tp = [first(fav >= d * tp, 1) for tp in tps]          # Ziele erst ab der Folgeminute
    i_40 = first(fav >= E + PIP40, 1)
    last = d * (px.c[j - 1] - entry)
    n = len(tps)

    # A) alles bei TP1
    a = (d * (tps[0] - entry) if i_tp[0] < i_sl else (d * (sl - entry) if i_sl < 10 ** 9 else last))
    # B) gleich aufgeteilt, Stop bleibt
    b = 0.0
    for k in range(n):
        b += d * (tps[k] - entry) if i_tp[k] < i_sl else (d * (sl - entry) if i_sl < 10 ** 9 else last)
    b /= n
    # C) aufgeteilt, nach TP1 Stop auf Einstieg (ab Folgeminute)
    if i_sl <= i_tp[0]:
        c = d * (sl - entry) if i_sl < 10 ** 9 else last
    else:
        i_be = first(adv <= E, i_tp[0] + 1)
        c = d * (tps[0] - entry)
        for k in range(1, n):
            c += d * (tps[k] - entry) if i_tp[k] < i_be else (0.0 if i_be < 10 ** 9 else last)
        c /= n
    k_max = sum(1 for k in range(n) if i_tp[k] < i_sl and i_tp[k] < 10 ** 9)
    return {"a": a - COST, "b": b - COST, "c": c - COST, "tp1": i_tp[0] < i_sl,
            "sl_first": i_sl < 10 ** 9 and i_sl <= i_tp[0], "p40": i_40 < i_sl,
            "kmax": k_max, "min_tp1": i_tp[0] if i_tp[0] < 10 ** 9 else None,
            "sl_any": i_sl < 10 ** 9, "open": i_tp[0] >= 10 ** 9 and i_sl >= 10 ** 9}


def fill(px: Px, t0, d: int, lo: float, hi: float, sl: float):
    """Einstieg ab der Minute nach dem Post. Gibt (Index, Preis) oder (None, Grund)."""
    i0 = px.after(t0 + pd.Timedelta(minutes=1))
    if i0 >= len(px.c) or px.t[i0] - t0 > pd.Timedelta(hours=3):
        return None, "keine Kursdaten"
    for i in range(i0, min(len(px.c), i0 + WAIT)):
        if d > 0 and px.l[i] <= hi:
            p = min(px.o[i], hi)
            return (i, p) if p > sl else (None, "Kurs schon unter SL")
        if d < 0 and px.h[i] >= lo:
            p = max(px.o[i], lo)
            return (i, p) if p < sl else (None, "Kurs schon über SL")
    return None, "Zone nicht erreicht"


def resolve_date(px: Px, date, hm: str, lo: float, hi: float):
    if date:
        return pd.Timestamp(f"{date} {hm}", tz=CH).tz_convert("UTC"), False
    best, best_d = None, 1e9
    for dd in UNDATED:
        ts = pd.Timestamp(f"{dd} {hm}", tz=CH).tz_convert("UTC")
        p = px.price_at(ts)
        if np.isnan(p):
            continue
        dist = 0.0 if lo <= p <= hi else min(abs(p - lo), abs(p - hi))
        if dist < best_d:
            best, best_d = ts, dist
    return (best, True) if best is not None and best_d <= 8 else (None, True)


def twin(px: Px, rng, entry: float, tps: list, sl: float, d: int, t_lo, t_hi) -> list:
    dist_tp = [abs(tp - entry) for tp in tps]
    dist_sl = abs(sl - entry)
    i_lo, i_hi = px.after(t_lo), max(px.after(t_hi) - HOLD // 4, px.after(t_lo) + 1)
    out = []
    tries = 0
    while len(out) < TWINS and tries < TWINS * 20:
        tries += 1
        i = int(rng.integers(i_lo, i_hi))
        if px.t[i].weekday() >= 5:
            continue
        dd = int(rng.choice([-1, 1]))
        e = px.o[i]
        out.append(simulate(px, i, dd, e, [e + dd * x for x in dist_tp], e - dd * dist_sl))
    return out


# ---------------------------------------------------------------- Auswertung
def run(px: Px):
    rng = np.random.default_rng(7)
    rows, sims, twins = [], [], []
    t_lo = pd.Timestamp("2026-11-02", tz="UTC")
    t_hi = px.t[-1]
    for (date, hm, side, lo, hi, tps, sl, rep, note) in SIGNALS:
        d = 1 if side == "BUY" else -1
        t0, guessed = resolve_date(px, date, hm, lo, hi)
        lab = f"{side} {lo:g}" + (f"–{hi:g}" if hi != lo else "")
        if t0 is None:
            rows.append(f"?? {hm} {lab}: Datum nicht bestimmbar")
            continue
        p0 = px.price_at(t0)
        when = t0.tz_convert(CH).strftime("%d.%m %H:%M") + ("*" if guessed else "")
        late = (d > 0 and p0 >= tps[0]) or (d < 0 and p0 <= tps[0])
        i, e = fill(px, t0, d, lo, hi, sl)
        if i is None:
            rows.append(f"{when} {lab} | Kurs {p0:.1f} | {e}")
            continue
        r = simulate(px, i, d, e, tps, sl)
        r.update(rep=rep, late=late)
        sims.append(r)
        twins += twin(px, rng, e, tps, sl, d, t_lo, t_hi)
        if r["sl_first"]:
            res = "❌ SL vor TP1"
        elif r["open"]:
            res = "⏳ noch offen"
        else:
            res = f"✅ TP{r['kmax']}" + (" dann SL" if r["sl_any"] else "")
        flag = []
        if late:
            flag.append("TP1 lag schon vor dem Post")
        if rep > r["kmax"]:
            flag.append(f"gemeldet TP{rep}")
        if note:
            flag.append(note)
        rows.append(f"{when} {lab} | Kurs {p0:.1f} | Einstieg {e:.1f} | {res}"
                    + (f" | {', '.join(flag)}" if flag else ""))

    def pct(xs, key):
        return 100 * np.mean([x[key] for x in xs]) if xs else float("nan")

    def avg(xs, key):
        return 10 * np.mean([x[key] for x in xs]) if xs else float("nan")    # in Pips

    n = len(sims)
    over = sum(1 for s in sims if s["rep"] > s["kmax"])
    late = sum(1 for s in sims if s["late"])
    summ = [
        "<b>🔎 Kanal-Check Imperator</b>",
        f"Signale aus den Screenshots: {len(SIGNALS)} · ausgelöst: {n}",
        "Kurse: Dukascopy XAU/USD, 1-Minuten-Kerzen. * = Datum aus dem Kurs geschätzt.",
        "",
        "<b>Kanal  vs.  Münzwurf (gleiche Abstände, zufällige Richtung)</b>",
        f"TP1 vor SL:        {pct(sims, 'tp1'):.0f} %  vs.  {pct(twins, 'tp1'):.0f} %",
        f"+40 Pips vor SL:   {pct(sims, 'p40'):.0f} %  vs.  {pct(twins, 'p40'):.0f} %",
        f"SL vor TP1:        {pct(sims, 'sl_first'):.0f} %  vs.  {pct(twins, 'sl_first'):.0f} %",
        "",
        "<b>Ø Ergebnis pro Signal in Pips (nach 3 Pips Kosten)</b>",
        f"Alles bei TP1:            {avg(sims, 'a'):+.0f}  vs.  {avg(twins, 'a'):+.0f}",
        f"Auf alle TPs verteilt:    {avg(sims, 'b'):+.0f}  vs.  {avg(twins, 'b'):+.0f}",
        f"Verteilt + BE nach TP1:   {avg(sims, 'c'):+.0f}  vs.  {avg(twins, 'c'):+.0f}",
        "",
        f"Kanal meldete mehr TPs als die Kurse zeigen: {over} von {n}",
        f"TP1 war beim Posten schon erreicht: {late} von {n}",
        "",
        "Kurse beim Broker des Kanals können 0.2–0.5 $ abweichen.",
    ]
    return summ, rows


def chunks(lines, limit=3800):
    buf = ""
    for ln in lines:
        ln = ln.replace("&", "+").replace("<b>", "\x00").replace("</b>", "\x01") \
               .replace("<", "‹").replace(">", "›").replace("\x00", "<b>").replace("\x01", "</b>")
        if len(buf) + len(ln) + 1 > limit:
            yield buf
            buf = ""
        buf += ln + "\n"
    if buf:
        yield buf


def main():
    try:
        m1 = m5_lab.download_dukascopy("2026-11-02")
        summ, rows = run(Px(m1))
        out = summ + ["", "<b>Einzelne Signale</b>"] + rows
    except Exception as ex:                                   # noqa: BLE001
        out = [f"⚠️ Kanal-Check fehlgeschlagen: {type(ex).__name__}: {str(ex)[:600]}"]
    for part in chunks(out):
        print(part)
        if G.TOKEN and G.CHAT_ID:
            G.send(part)


if __name__ == "__main__":
    sys.exit(main())
