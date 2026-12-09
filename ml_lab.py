"""
Mozi KI – KI-Labor (Machine Learning, Walk-Forward)
===================================================
Frage: Kann ein lernendes Modell aus dem Chart vorhersagen, welche Trades
+40 Pips (4 $) vor dem Stop erreichen – und damit den Zufall schlagen?

Aufbau:
  • Kandidaten: alle 15 Minuten in den Killzones je ein Long- und ein Short-Trade,
    Einstieg zur nächsten M5-Eröffnung, Stop = 1.5 × ATR(M5) (2–15 $).
  • Ergebnis jedes Kandidaten wird auf M1 verfolgt (40 Pips → BE, Ausstieg bei +40 Pips).
  • ~30 Merkmale, ausschliesslich aus Daten bis zum Schluss der Signal-Kerze.
  • Walk-Forward: Für jedes Testjahr wird NUR auf den Jahren davor trainiert.
  • Das Modell wählt die Kandidaten mit der höchsten Wahrscheinlichkeit
    (Schwelle so, dass im Training ~1–2 Trades pro Tag entstehen, mind. 1 h Abstand).
  • Vergleich: Basis = alle Kandidaten (= Münzwurf mit gleichem Stop).
"""

import subprocess
import sys
from datetime import timedelta

import numpy as np
import pandas as pd

import gold_signal_bot as G
import m5_lab as M

STEP = 3              # alle 3 M5-Kerzen = 15 Minuten
STOP_ATR = 1.5
TRADES_PER_DAY = 1.5
MIN_GAP = 12          # mind. 12 M5-Kerzen (1 h) zwischen gewählten Trades
FIRST_TEST_YEAR = 2023


def _sklearn():
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier  # noqa
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn"], check=True)
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    return HistGradientBoostingClassifier, HistGradientBoostingRegressor


def _rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    g = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    lo = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    return 100 - 100 / (1 + g / np.maximum(lo, 1e-12))


def build_dataset(m1: pd.DataFrame):
    m5 = M.to_m5(m1)
    h1 = M.to_h1(m5)
    C = M.Ctx(m5, h1, m1)
    n = C.n
    c, h, l, o, a = C.c, C.h, C.l, C.o, np.maximum(C.atr, 1e-6)

    # H1-Merkmale (nur abgeschlossene H1-Kerzen)
    hc = h1["Close"].to_numpy()
    h1_atr = G.atr(h1["High"].to_numpy(), h1["Low"].to_numpy(), hc)
    e50 = pd.Series(hc).ewm(span=50, adjust=False).mean().to_numpy()
    e200 = pd.Series(hc).ewm(span=200, adjust=False).mean().to_numpy()
    r14h = _rsi(hc)
    h4_close_t, h4_tr = G.h4_bias(h1)
    t5 = m5.index.tz_convert("UTC").to_numpy()
    h1_close_t = (h1.index + timedelta(hours=1)).tz_convert("UTC").to_numpy()
    p = np.clip(np.searchsorted(h1_close_t, t5, side="right") - 1, 0, None)
    p4 = np.searchsorted(h4_close_t, t5, side="right") - 1
    h4 = np.where(p4 >= 0, h4_tr[np.clip(p4, 0, None)], 0)
    r14 = _rsi(c)

    # Tagesbezug
    day_open = pd.Series(o).groupby(C.td).transform("first").to_numpy()
    run_hi = pd.Series(h).groupby(C.td).cummax().to_numpy()
    run_lo = pd.Series(l).groupby(C.td).cummin().to_numpy()

    def ret(k):
        out = np.zeros(n)
        out[k:] = (c[k:] - c[:-k]) / a[k:]
        return out

    hour = (C.idx.hour + C.idx.minute / 60).to_numpy()
    kz_id = np.select([(hour >= 2) & (hour < 5), (hour >= 7) & (hour < 11), (hour >= 13.5) & (hour < 16)],
                      [1, 2, 3], 0)
    rng = np.maximum(h - l, 1e-6)

    def dist(x):
        return np.where(np.isnan(x), 0.0, (c - x) / a)

    # Richtungsneutrale Merkmale
    neutral = {
        "atr_rel": a / c * 1e4, "atr_ratio": a / np.maximum(h1_atr[p], 1e-6),
        "hour": hour, "dow": C.idx.dayofweek.to_numpy(), "kz": kz_id,
        "body_ratio": np.abs(c - o) / rng,
        "day_range_atr": (run_hi - run_lo) / a,
    }
    # Richtungsabhängige Merkmale (werden für Short mit -1 multipliziert)
    directional = {
        "r1": ret(1), "r3": ret(3), "r6": ret(6), "r12": ret(12), "r24": ret(24), "r48": ret(48),
        "rsi5": r14 - 50, "rsi_h1": r14h[p] - 50,
        "d_e50": (c - e50[p]) / a, "d_e200": (c - e200[p]) / a,
        "h1_trend": C.trend.astype(float), "h4_trend": h4.astype(float),
        "d_pdh": dist(C.pdh), "d_pdl": dist(C.pdl), "d_ah": dist(C.ah), "d_al": dist(C.al),
        "d_h1hi": dist(C.h1_hi), "d_h1lo": dist(C.h1_lo),
        "d_dayopen": (c - day_open) / a,
        "pos_day": (c - run_lo) / np.maximum(run_hi - run_lo, 1e-6) - 0.5,
        "upper_wick": (h - np.maximum(o, c)) / rng, "lower_wick": (np.minimum(o, c) - l) / rng,
        "swept_pdl": np.where(np.isnan(C.pdl), 0, run_lo < C.pdl).astype(float),
        "swept_pdh": np.where(np.isnan(C.pdh), 0, run_hi > C.pdh).astype(float),
    }

    cand = np.flatnonzero(C.kz[:-1])
    cand = cand[cand % STEP == 0]
    cand = cand[C.m1_start[cand + 1] < C.n1]
    rows, meta = [], []
    for d in (1, -1):
        X = {k: v[cand] for k, v in neutral.items()}
        for k, v in directional.items():
            vv = v[cand] * d
            if k in ("upper_wick", "lower_wick") and d == -1:
                vv = -vv
            X[k] = vv
        if d == -1:   # Docht-/Sweep-Merkmale tauschen, damit sie für beide Richtungen dasselbe bedeuten
            X["upper_wick"], X["lower_wick"] = directional["lower_wick"][cand], directional["upper_wick"][cand]
            X["swept_pdl"], X["swept_pdh"] = directional["swept_pdh"][cand], directional["swept_pdl"][cand]
            X["d_pdh"], X["d_pdl"] = -directional["d_pdl"][cand], -directional["d_pdh"][cand]
            X["d_ah"], X["d_al"] = -directional["d_al"][cand], -directional["d_ah"][cand]
            X["d_h1hi"], X["d_h1lo"] = -directional["d_h1lo"][cand], -directional["d_h1hi"][cand]
        X["dir"] = np.full(len(cand), d, float)
        df = pd.DataFrame(X)
        dist_ = np.clip(STOP_ATR * a[cand], 2.0, 15.0)
        labels = []
        for i, dd in zip(cand, dist_):
            j = C.m1_start[i + 1]
            e = C.o1[j]
            r, hit = M.manage(C, j, e, d, dd, "40P")
            labels.append((r, hit))
        df["R"] = [x[0] for x in labels]
        df["hit"] = [x[1] for x in labels]
        df["i"] = cand
        df["year"] = C.idx[cand].year
        df["day"] = C.td[cand]
        df["stop"] = dist_
        rows.append(df)
    data = pd.concat(rows, ignore_index=True)
    feats = [k for k in data.columns if k not in ("R", "hit", "i", "year", "day", "stop")]
    return data, feats, C


def select(df_test: pd.DataFrame, prob: np.ndarray, thr: float) -> pd.DataFrame:
    d = df_test.assign(p=prob)
    d = d[d["p"] >= thr].sort_values("i")
    keep, last = [], -10 ** 9
    for idx, i in zip(d.index, d["i"]):
        if i - last >= MIN_GAP:
            keep.append(idx)
            last = i
    return d.loc[keep]


def _t(r):
    r = np.asarray(r)
    if len(r) < 3 or r.std() == 0:
        return 0.0
    return r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))


def run_ml(m1: pd.DataFrame) -> dict:
    HGB, HGBR = _sklearn()
    data, feats, C = build_dataset(m1)
    years = sorted(data["year"].unique())
    out = {"n_cand": len(data), "stop": data["stop"].mean(),
           "models": {"hit": {"years": {}, "all": [], "hits": []},
                      "r": {"years": {}, "all": [], "hits": []}},
           "base_all": [], "base_hits": []}
    for y in [yy for yy in years if yy >= FIRST_TEST_YEAR]:
        tr = data[data["year"] < y]
        te = data[data["year"] == y]
        if len(tr) < 5000 or len(te) < 100:
            continue
        last_day = sorted(tr["day"].unique())[-2:]       # 2 Tage Abstand (Labels schauen 24 h voraus)
        tr = tr[~tr["day"].isin(last_day)]
        days_tr, days_te = tr["day"].nunique(), te["day"].nunique()
        q = 1 - min(0.9, TRADES_PER_DAY * days_tr / len(tr) * 1.5)
        out["base_all"] += list(te["R"])
        out["base_hits"] += list(te["hit"])
        for key in ("hit", "r"):
            if key == "hit":
                model = HGB(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300,
                            l2_regularization=1.0, random_state=0)
                model.fit(tr[feats], tr["hit"].astype(int))
                p_tr = model.predict_proba(tr[feats])[:, 1]
                p_te = model.predict_proba(te[feats])[:, 1]
            else:
                model = HGBR(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300,
                             l2_regularization=1.0, random_state=0)
                model.fit(tr[feats], tr["R"].clip(-1.5, 3.0))
                p_tr = model.predict(tr[feats])
                p_te = model.predict(te[feats])
            thr = float(np.quantile(p_tr, q))
            sel = select(te, p_te, thr)
            res = out["models"][key]
            res["years"][y] = {
                "n": len(sel), "per_day": len(sel) / max(days_te, 1),
                "hit": sel["hit"].mean() * 100 if len(sel) else 0.0,
                "base_hit": te["hit"].mean() * 100,
                "r": sel["R"].mean() if len(sel) else 0.0, "base_r": te["R"].mean(),
                "t": _t(sel["R"]),
                "auc": _auc(te["hit"].to_numpy(), p_te) if key == "hit" else _auc(te["R"].to_numpy() > 0, p_te),
            }
            res["all"] += list(sel["R"])
            res["hits"] += list(sel["hit"])
    return out


def _auc(y, p):
    """Trennschärfe 0.5 = Zufall, 1.0 = perfekt (Mann-Whitney)."""
    y = np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return 0.5
    ranks = pd.Series(p).rank().to_numpy()
    n1 = y.sum()
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (~y).sum())


def report(res: dict) -> list[str]:
    msg = [
        "🤖 <b>KI-Labor Gold</b> (Machine Learning, Walk-Forward)",
        f"{res['n_cand']:,}".replace(",", "'") + " Kandidaten (alle 15 Min in den Killzones, Long & Short)",
        f"Stop 1.5×ATR (Ø {res['stop']:.1f} $) · Treffer = +40 Pips vor Stop · Ausstieg bei +40 Pips",
        "Das Modell kennt pro Testjahr NUR die Jahre davor · AUC 0.50 = Zufall, 0.60+ = deutlich",
    ]
    names = {"hit": "🎯 <b>Modell A – lernt Treffer</b> (+40 Pips)",
             "r": "💰 <b>Modell B – lernt Gewinn in R</b>"}
    for key in ("hit", "r"):
        m = res["models"][key]
        msg += ["", names[key]]
        for y, v in m["years"].items():
            better = v["hit"] > v["base_hit"] and v["r"] > v["base_r"]
            msg.append(f"<b>{y}</b>: {v['n']} T ({v['per_day']:.1f}/Tag) · AUC {v['auc']:.2f}"
                       f"{' ✅' if better else ''}")
            msg.append(f"  Treffer {v['hit']:.0f} % vs {v['base_hit']:.0f} % · "
                       f"R/T {v['r']:+.2f} vs {v['base_r']:+.2f} · t {v['t']:.1f}")
        if m["all"]:
            r = np.array(m["all"])
            b = np.array(res["base_all"])
            hit, bhit = np.mean(m["hits"]) * 100, np.mean(res["base_hits"]) * 100
            t = _t(r)
            ok = r.mean() > 0 and t >= 2
            msg += [f"Gesamt: {len(r)} T · Treffer <b>{hit:.0f} %</b> vs {bhit:.0f} % · "
                    f"R/T <b>{r.mean():+.2f}</b> vs {b.mean():+.2f} · t {t:.1f}",
                    "Urteil: " + ("✅ schlägt den Zufall – Kandidat für Live-Test" if ok
                                  else "❌ kein belastbarer Vorteil")]
    return msg
