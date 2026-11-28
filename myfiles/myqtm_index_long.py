"""Indice concentré « plus grosses valeurs » sans modèle, sur un historique long (2000 → aujourd'hui).

Les 20 / 30 plus grosses valeurs américaines (NYSE + NASDAQ), rotation mensuelle, parts égales ou inverse de la
volatilité 63 j, sans et avec limitation de l'exposition (plafond de vol, risk-off, risk-off + garde-fous macro —
myqtm_index_vol_overlay.py), contre l'univers équipondéré des 500 premières. Frais 0,05 % par sens.

Limite des données : EODHD n'a pas le nombre d'actions de la plupart des titres radiés avant ~2009 (Enron, Lehman,
Wachovia, Fannie Mae, Compaq, Gillette…). Deux classements de taille, pour encadrer ce biais :
- « capitalisation » : nombre d'actions × cours, seulement les titres dont le nombre d'actions est connu
  → biais du survivant avant ~2010 (les grosses valeurs disparues manquent) ;
- « volume en dollars » : médiane 250 j du volume échangé en dollars, tous les titres, radiés inclus
  → pas de biais du survivant, mais ce n'est pas la capitalisation (favorise les titres très échangés), et les
  sociétés étrangères sans fiche fondamentale ne peuvent pas être écartées.
Univers de référence de chaque classement : ses 500 premiers titres, parts égales, rotation mensuelle.

    PYTHONPATH=.:myfiles python myfiles/myqtm_index_long.py [--build]
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import myqtm_index_sharpe as IS
import myqtm_index_vol_overlay as VO
from src.portefolio_strategy import config as PC
from src.portefolio_strategy import eod
from src.portefolio_strategy import sp500 as SP

DIR = PC.DATA / "myqtm_sp"
MONTHLY, OPENS = DIR / "long_monthly.parquet", DIR / "long_opens.parquet"
START, EVAL_START = "1998-01-01", "2000-01-01"
MIN_DV = 2e6
PERIODS = {"2000-09": ("2000-01-01", "2010-01-01"), "2010-18": ("2010-01-01", "2019-01-01"),
           "2019-26": ("2019-01-01", "2030-01-01"), "2000-26": ("2000-01-01", "2030-01-01")}
LIMITS = ("sans limitation", "plafond de vol 15% (10 j)", "risk-off (formule complète)", "risk-off + garde-fous macro")
RANKINGS = {"capitalisation": "cap"}
# capitalisations aberrantes repérées à la main parmi les titres passés dans le top 40 (regroupements d'actions mal
# ajustés, sociétés restructurées) + doublon GPS / GAP
EXCLUDE = {"QMCO", "CHRD", "OAS", "HTZ_old", "WLL", "PTI", "BLUE", "DPW", "SPCE", "KDP", "GPS"}


def _one(code):
    px = eod.load_eod(code, start=START)
    if px is None or len(px) < 120:
        return None
    fund = eod.load_fund(code)
    us = None if fund is None else bool(SP.us_company(fund.get("General") or {}))
    if us is False:
        return None
    # nettoyage : EODHD contient des blocs de cours corrompus (999999,99 ; cours × 8 ; anciens cours non ajustés).
    # Un saut quotidien < −80 % ou > +400 % est traité comme une rupture de niveau : rendement mis à 0 et tout
    # l'historique antérieur recalé sur le niveau récent (cours, capitalisation, volume en dollars).
    c = px["c"]
    r = c.pct_change().fillna(0)
    lp = np.log1p(r.where((r > -0.8) & (r < 4), 0)).cumsum()
    k = c.iloc[-1] * np.exp(lp - lp.iloc[-1]) / c
    c, sc = c * k, px["split_close"] * k
    # volume EODHD : ajusté des splits pour la plupart des titres, mais pas tous (regroupements d'actions) → on
    # prend le plus petit des deux calculs, l'autre étant gonflé du facteur de split
    dv = (np.minimum(sc, px["close"] * k) * px["volume"]).rolling(250, min_periods=60).median()
    dvx = (np.maximum(sc, px["close"] * k) * px["volume"]).rolling(250, min_periods=60).median()
    if not (dv.max() >= MIN_DV):
        return None
    sh = eod.shares_series(fund) if fund else None
    cap = np.nan
    if sh is not None and len(sh):
        cap = sc * sh.reindex(px.index.union(sh.index)).ffill().reindex(px.index)
    r = c.pct_change()
    d = pd.DataFrame({"cap": cap, "dv": dv, "dvx": dvx, "vol63_d": r.rolling(63, min_periods=40).std(),
                      "moves": (r.abs() > 1e-9).rolling(63, min_periods=40).sum(), "last": px.index}, index=px.index)
    m = d.groupby(px.index.to_period("M")).last()
    m = m[(m["dv"] >= MIN_DV) & (m["moves"] >= 40) & (m["vol63_d"] > 0.003)]      # cours figés écartés
    if m.empty:
        return None
    m = m.assign(month=m.index.astype(str), symbol=code, us_known=us is True).reset_index(drop=True)
    o = px["o"] * k
    o = o.where((o / c - 1).abs() < 0.5, c).astype("float32").rename(code)
    return m, o


def build():
    fr = []
    for name in ("symbols_active", "symbols_delisted"):
        d = pd.read_parquet(PC.EODHD / f"{name}.parquet")
        fr.append(d[(d["Type"] == "Common Stock") & d["Exchange"].isin(["NYSE", "NASDAQ"])][["Code"]])
    codes = [c for c in pd.concat(fr)["Code"].drop_duplicates() if (PC.EODHD / "eod" / f"{c}.parquet").exists()]
    print(f"candidats NYSE + NASDAQ avec cours : {len(codes)}", flush=True)
    with ProcessPoolExecutor(PC.WORKERS) as ex:
        parts = [p for p in ex.map(_one, codes, chunksize=64) if p is not None]
    m = pd.concat([p[0] for p in parts], ignore_index=True)
    opens = pd.concat([p[1] for p in parts], axis=1).sort_index()
    opens = opens[opens.notna().sum(axis=1) >= 500]          # séances réelles
    m.to_parquet(MONTHLY, index=False)
    opens.to_parquet(OPENS)
    print(f"{m['symbol'].nunique()} titres retenus, {len(opens)} séances {opens.index[0]:%Y-%m-%d} → {opens.index[-1]:%Y-%m-%d}", flush=True)


def decisions(m, days, col, size=500, min_n=400):
    """Chaque fin de mois : les `size` premiers titres cotés selon `col` → lignes (date, entry, exit, symbol, …)."""
    last = pd.Series(days, index=days).groupby(days.to_period("M")).last()
    me = {str(k): v for k, v in last.iloc[:-1].items()}
    pos = {d: i for i, d in enumerate(days)}
    months = sorted(me)
    rows = []
    for i, mo in enumerate(months[:-1]):
        d, nxt = me[mo], me[months[i + 1]]
        if pos[nxt] + 1 >= len(days):
            break
        g = m[(m["month"] == mo) & m[col].notna()]
        g = g[(d - g["last"]).dt.days <= 7]
        if col == "cap":                                    # rotation minimale : écarte les capitalisations aberrantes
            g = g[g["us_known"] & (g["dvx"] * 252 / g["cap"] >= PC.UNIVERSE_MIN_TURNOVER) & ~g["symbol"].isin(EXCLUDE)]
        g = g.nlargest(size, col)
        if len(g) < min_n:
            continue
        rows.append(g.assign(date=d, entry=days[pos[d] + 1], exit=days[pos[nxt] + 1]))
    return pd.concat(rows, ignore_index=True)


def stats(v):
    r = v.pct_change().dropna()
    out = {}
    for name, (a, b) in PERIODS.items():
        x = r[(r.index >= a) & (r.index < b)]
        out[f"sharpe_{name}"] = x.mean() / x.std() * np.sqrt(252)
    x = v[v.index >= EVAL_START]
    years = (x.index[-1] - x.index[0]).days / 365.25
    out.update(rendement_an_pct=100 * ((x.iloc[-1] / x.iloc[0]) ** (1 / years) - 1), max_dd_pct=100 * (x / x.cummax() - 1).min(),
               volatilité_pct=100 * r[r.index >= EVAL_START].std() * np.sqrt(252))
    return out


def main():
    if "--build" in sys.argv or not MONTHLY.exists():
        build()
    m, opens = pd.read_parquet(MONTHLY), pd.read_parquet(OPENS).ffill()
    days = opens.index
    rows = []
    for rk, col in RANKINGS.items():
        p = decisions(m, days, col)
        periods, groups = IS.prepare(p, opens)
        n_sym = opens.shape[1]
        uni, _ = IS.simulate(periods, [(g["j"].to_numpy(), np.full(len(g), 1 / len(g))) for g in groups], n_sym)
        sig = VO.signals(uni.pct_change().shift(-1))
        for lim in LIMITS:
            rows.append(dict(classement=rk, portefeuille="univers 500 équipondéré", limitation=lim, **stats(VO.overlay(uni, sig[lim])[0])))
        for n in (20, 30):
            for scheme in ("égal", "inverse volatilité"):
                picks = []
                for g in groups:
                    t = g.nlargest(n, col)
                    picks.append((t["j"].to_numpy(), IS.weights(t, scheme)))
                v, turn = IS.simulate(periods, picks, n_sym)
                for lim in LIMITS:
                    ov, expo = VO.overlay(v, sig[lim])
                    rows.append(dict(classement=rk, portefeuille=f"top {n}, {scheme}", limitation=lim, rotation_an_x=12 * turn,
                                     exposition_moy_pct=100 * expo, **stats(ov)))
        print(f"{rk} : {p['date'].nunique()} décisions, {p['date'].min():%Y-%m} → {p['date'].max():%Y-%m}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv("myfiles/myqtm_index_long.csv", index=False)
    pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format, "display.max_rows", 400)
    cols = ["portefeuille", "limitation"] + [f"sharpe_{k}" for k in PERIODS] + ["rendement_an_pct", "max_dd_pct", "volatilité_pct"]
    for rk in RANKINGS:
        print(f"\n=== classement par {rk}")
        print(out[out["classement"] == rk][cols].to_string(index=False))


if __name__ == "__main__":
    main()
