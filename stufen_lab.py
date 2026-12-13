"""
Mozi KI – Stufen-Test des IMPERATOR-Indikators
==============================================
Testet ALLE Zonen des Indikators, getrennt nach Stärke-Stufe, auf M1 / M5 / M15 / M30 / H1:

  ⚡★★  schnelle Zone an der Wendekerze, starker Trend (das bisherige Bot-Signal)
  ⚡★   schnelle Zone mit dem Trend (H4/höherer Timeframe + RSI 84), Körper ≥ 0.2 ATR
  ⚡    schnelle Zone ohne Trendfilter
  ★    graue Zone (RSI verlässt seine Zone) mit dem Trend, ausserhalb der NY-News-Zeit
  Grau  graue Zone ohne Filter (das, was auf dem 1-Minuten-Chart am häufigsten erscheint)

Gemessen wie im Indikator (Win = +0.5 ATR bevor eine Kerze durch die Zone handelt),
Luck = Zufallserwartung, Münzwurf = zufällige Zeit und Richtung mit gleichem Abstand,
$ nach 0.30 $ Kosten, dazu deine Regel (+40 Pips vor der Zone). Verfolgung Minute für Minute.
"""

import os
import sys

import numpy as np
import pandas as pd

import gold_signal_bot as G
import imperator_lab as L
import m5_lab as M

TIERS = ["⚡★★", "⚡★", "⚡", "★", "Grau"]
BUF = 0.3            # normaler Puffer hinter dem Docht
TFS = ("M1", "M5", "M15", "M30", "H1")
COINS = 2


def zones(m1: pd.DataFrame, tf: str):
    rule, sec = L.TFS[tf]
    df = m1 if tf == "M1" else M.resample(m1, rule)
    E = L.engine(df, sec, lambda x: L.htf_frame(m1, x))
    o, h, l, c, a, osc = E["o"], E["h"], E["l"], E["c"], E["a"], E["osc"]
    warm = E["warm"]
    out = []                                            # (i, richtung, entry, kante, atr, stufe)

    # ⚡-Zonen (Wendekerze), eine pro Top / Boden
    h1_, l1_ = np.r_[h[0], h[:-1]], np.r_[l[0], l[:-1]]
    fTopS = fTopB = -1
    for i in np.flatnonzero((E["fS_base"] | E["fB_base"]) & warm & (a > 0)):
        if E["fS_base"][i]:
            top = i - E["hhAg"][i]
            if top != fTopS:
                fTopS = top
                t = "⚡★★" if E["s2S"][i] else "⚡★" if E["aS"][i] else "⚡"
                buf = L.STAR_BUF if E["starS"][i] else BUF
                out.append((i, -1, c[i], max(h[i], h1_[i]) + buf * a[i], a[i], t))
        if E["fB_base"][i]:
            bot = i - E["llAg"][i]
            if bot != fTopB:
                fTopB = bot
                t = "⚡★★" if E["s2B"][i] else "⚡★" if E["aB"][i] else "⚡"
                buf = L.STAR_BUF if E["starB"][i] else BUF
                out.append((i, 1, c[i], min(l[i], l1_[i]) - buf * a[i], a[i], t))

    # graue Zonen: der RSI verlässt seine SELL- / BUY-Zone, Zone über dem Hoch der Episode
    for side, inside, star in ((-1, osc >= E["upL"], E["starS"]), (1, osc <= E["loL"], E["starB"])):
        inside = np.nan_to_num(inside, nan=0).astype(bool)
        prev = np.r_[False, inside[:-1]]
        starts = np.flatnonzero(inside & ~prev)
        exits = np.flatnonzero(~inside & prev)
        k = 0
        for s in starts:
            while k < len(exits) and exits[k] <= s:
                k += 1
            if k >= len(exits):
                break
            e = exits[k]
            if not warm[e] or a[e] <= 0:
                continue
            buf = L.STAR_BUF if star[e] else BUF
            if side == -1:
                edge = h[s:e + 1].max() + buf * a[e]
            else:
                edge = l[s:e + 1].min() - buf * a[e]
            out.append((e, side, c[e], edge, a[e], "★" if star[e] else "Grau"))

    allowed_star = warm & (E["hrN"] >= 4) & ~E["nynews"] & (a > 0)
    allowed_all = warm & (a > 0)
    close_time = (df.index + pd.Timedelta(seconds=sec)).tz_convert("UTC").to_numpy()
    return df, out, allowed_star, allowed_all, a, c, close_time


def run(m1: pd.DataFrame, tfs=TFS) -> dict:
    T = L.M1Track(m1)
    rng = np.random.default_rng(11)
    res = {}
    for tf in tfs:
        df, zs, al_s, al_a, a, c, ctime = zones(m1, tf)
        idx_s, idx_a = np.flatnonzero(al_s), np.flatnonzero(al_a)
        rows = []
        for i, d, e, edge, ai, tier in zs:
            j = T.start(ctime[i])
            if j >= T.n1:
                continue
            win, pnl = L.track_indicator(T, j, e, d, edge, L.WIN_ATR * ai)
            uh, upnl = L.track_user(T, j, e, d, edge)
            b = abs(edge - e) / ai
            cw, cp = [], []
            pool = idx_s if tier in ("⚡★★", "⚡★", "★") else idx_a
            for _ in range(COINS):
                k = int(pool[rng.integers(len(pool))])
                jj = T.start(ctime[k])
                if jj >= T.n1:
                    continue
                dd = 1 if rng.random() < 0.5 else -1
                w2, p2 = L.track_indicator(T, jj, c[k], dd, c[k] - dd * b * a[k], L.WIN_ATR * a[k])
                if w2 is not None:
                    cw.append(1.0 if w2 else 0.0)
                cp.append(p2)
            rows.append((tier, df.index[i].year, win, pnl, b / (b + L.WIN_ATR), uh, upnl,
                         np.mean(cw) if cw else np.nan, np.mean(cp) if cp else np.nan, abs(edge - e)))
        r = pd.DataFrame(rows, columns=["tier", "year", "win", "pnl", "luck", "uhit", "upnl",
                                        "coin_win", "coin_pnl", "dist"])
        res[tf] = {"rows": r, "days": df.index.tz_convert(L.NY).normalize().nunique()}
    return {"tf": res, "start": m1.index[0], "end": m1.index[-1]}


def verdict(g: pd.DataFrame) -> tuple[str, str]:
    done = g[g["win"].notna()]
    win = done["win"].astype(float).mean() * 100
    luck = done["luck"].mean() * 100
    edge_pnl = g["pnl"] - g["coin_pnl"]
    t = L._t(g["pnl"])
    t_edge = L._t(edge_pnl)
    yrs = g.groupby("year")["pnl"].mean()
    yrs = yrs[g.groupby("year").size() >= 10]
    pos = int((yrs > 0).sum())
    if len(g) >= 30 and win > luck + 3 and g["pnl"].mean() > 0 and t >= 2 and t_edge >= 2 \
            and pos >= max(1, round(0.7 * len(yrs))):
        return "🟢 STARK", f"{pos}/{len(yrs)} Jahre im Plus"
    if g["pnl"].mean() > 0 and win > luck:
        return "🟡 SCHWACH", f"{pos}/{len(yrs)} Jahre im Plus"
    return "🔴 KEIN VORTEIL", f"{pos}/{len(yrs)} Jahre im Plus"


def report(lab: dict) -> list[str]:
    f = lambda t: f"{t:%d.%m.%y}"
    msg = [
        "🧪 <b>Stufen-Test IMPERATOR</b> (Gold, Dukascopy)",
        f"Daten {f(lab['start'])}–{f(lab['end'])} · Verfolgung Minute für Minute",
        "Win = +0.5 ATR bevor die Zone bricht · Luck/Münzwurf = Zufall mit gleichem Abstand",
        "$ = pro Trade nach 0.30 $ Kosten (1 Unze) · 40P = deine Regel (+40 Pips vor der Zone)",
        "🟢 STARK nur wenn: Win über Luck, $ positiv, statistisch belegt (t ≥ 2) und in den meisten Jahren im Plus.",
        "",
    ]
    for tf, v in lab["tf"].items():
        r = v["rows"]
        msg.append(f"<b>━━ {tf} ━━</b>")
        if r.empty:
            msg += ["keine Zonen", ""]
            continue
        for tier in TIERS:
            g = r[r["tier"] == tier]
            if g.empty:
                msg.append(f"{tier}: keine")
                continue
            done = g[g["win"].notna()]
            win = done["win"].astype(float).mean() * 100
            luck = done["luck"].mean() * 100
            lab_v, yrs = verdict(g)
            msg += [
                f"<b>{tier}</b> {lab_v} · {len(g) / max(v['days'], 1):.1f}/Tag · Zone Ø {g['dist'].mean():.1f} $",
                f"  Win {win:.0f} % · Luck {luck:.0f} % · Münzwurf {g['coin_win'].mean() * 100:.0f} %",
                f"  $ {g['pnl'].mean():+.2f} (t {L._t(g['pnl']):.1f}) · Münzwurf {g['coin_pnl'].mean():+.2f}"
                f" · 40P {g['uhit'].mean() * 100:.0f} % / {g['upnl'].mean():+.2f} $ · {yrs}",
            ]
        msg.append("")
    return msg


def chunks(lines, limit=3800):
    buf = ""
    for ln in lines:
        if len(buf) + len(ln) + 1 > limit:
            yield buf
            buf = ""
        buf += ln + "\n"
    if buf:
        yield buf


def main():
    try:
        m1 = M.download_dukascopy()
        out = report(run(m1))
    except Exception as ex:                                          # noqa: BLE001
        out = [f"⚠️ Stufen-Test fehlgeschlagen: {type(ex).__name__}: {str(ex)[:600]}"]
    for part in chunks(out):
        print(part)
        if G.TOKEN and G.CHAT_ID:
            G.send(part)


if __name__ == "__main__":
    sys.exit(main())
