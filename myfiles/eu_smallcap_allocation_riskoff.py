"""Portefeuille 4 poches (Nasdaq + Énergie transport + Bourses/courtage + Banques small caps UE/EEE) avec la
stratégie risk-off + macro de src/risk_off_strategy — quelles façons de brancher le signal ? (08/2000 -> 10/2026)

Chaque poche = un sous-compte (25 % au départ, rééquilibrage annuel entre poches, frais sur le montant déplacé),
exposée à x1 selon un signal d'allocation dans [0, 1], exécuté le lendemain avec la bande asymétrique de la
stratégie (achat si écart >= 0.25, vente si >= 0.50 ; coupure immédiate si le signal tombe à 0).
Le reste de la poche est en liquidités à 0 %. Frais : 0.5 % (Nasdaq via PUST), 0.8 % (small caps : + spread).

Signaux comparés (st.compute_allocation = MA250 + vol + garde-fous NFCI > 0.5 / IPC US > 7 %) :
  A. aucun (poids égaux, toujours investi)
  B. macro seul : 0 si NFCI > 0.5 ou IPC US > 7 %, sinon 1, pour toutes les poches
  C. signal Nasdaq global : l'allocation live (calculée sur le Nasdaq-100, OHLC + macro) pilote les 4 poches
  D. Nasdaq piloté par son signal, poches européennes par le signal d'un indice large small caps UE/EEE
  E. chaque poche pilotée par son propre signal (calculé sur son propre indice)

Prérequis : python -m myfiles.eu_smallcap_sectors --years 27 --panel-only --backfill-mcap

    python -m myfiles.eu_smallcap_allocation_riskoff
"""
import gzip
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import myfiles.eu_smallcap_sectors as sec  # noqa: E402
from myfiles.eu_smallcap_sectors import INK, INK2, OUT, R, SURF, panel_path, style  # noqa: E402
from myfiles.eu_smallcap_subsectors import CLUSTERS  # noqa: E402
from src.risk_off_strategy import data as rdata  # noqa: E402
from src.risk_off_strategy import strategy as st  # noqa: E402

TARGETS = {"Transport, stockage, raffinage, charbon": "Énergie transport",
           "Bourses, courtage, banque d'affaires": "Bourses courtage", "Banques": "Banques"}
T_EVAL = pd.Timestamp("2000-08-31")
COST_EU, COST_NDX = 0.008, st.SELL_FEE


def cur_sub(code):
    g = json.load(gzip.open(R / "fundamentals" / f"{code}.json.gz"))["General"]
    return code, g.get("CurrencyCode"), g.get("GicSubIndustry") or g.get("Industry")


def daily_ret(args):
    code, fx = args
    p = pd.read_parquet(R / "eod" / f"{code}.parquet", columns=["date", "adjusted_close"])
    s = p.assign(date=pd.to_datetime(p["date"])).set_index("date")["adjusted_close"]
    s = s[s.index >= "1999-09-01"]
    return code, (s * fx.reindex(s.index, method="ffill")).pct_change().clip(-0.5, 1.0)


def eu_indices():
    """Indices journaliers équipondérés (composition mensuelle du panel 27 ans) : 3 poches + indice large."""
    df = pd.read_parquet(panel_path(27))
    e = df[df.elig]
    meta = pd.DataFrame([cur_sub(c) for c in e.code.unique()], columns=["code", "cur", "sub"]).set_index("code")
    e = e.join(meta, on="code")
    e["cl"] = [CLUSTERS.get(s, {}).get(x, "Autres") for s, x in zip(e.sector, e["sub"])]
    sec.START = pd.Timestamp("1999-10-01")
    fx = sec.fx_table()
    with ProcessPoolExecutor(16) as ex:
        rets = dict(ex.map(daily_ret, [(c, fx[meta.at[c, "cur"]]) for c in meta.index], chunksize=20))
    Rd = pd.DataFrame(rets).sort_index()
    days = Rd.index[(Rd.index > e.t.min()) & (Rd.index <= e.t.max() + pd.offsets.MonthEnd(1))]
    groups = {"Small caps UE/EEE (indice large)": e} | {v: e[e.cl == k] for k, v in TARGETS.items()}
    out = {}
    for name, x in groups.items():
        mem = x.groupby("t").code.apply(list)
        r = pd.Series(np.nan, index=days)
        for t, lst in mem.items():
            d = days[(days > t) & (days <= t + pd.offsets.MonthEnd(1))]
            r.loc[d] = Rd.loc[d, lst].mean(axis=1)
        out[name] = r.fillna(0)
    return pd.DataFrame(out)


def nasdaq(days):
    """Rendements QQQ en EUR + allocation live calculée sur le Nasdaq-100 (OHLC Yang-Zhang + macro)."""
    ndx = pd.read_parquet("data/^NDX.parquet")
    nfci, cpi = rdata.load_macro(ndx.index)
    a = pd.Series(st.compute_allocation(ndx["close"].values, nfci, cpi, high=ndx["high"].values,
                                        low=ndx["low"].values, open_=ndx["open"].values), index=ndx.index)
    q = pd.read_parquet("data/QQQ.parquet")["close"]
    fx = sec.fx_table()["USD"]
    q_eur = q * fx.reindex(q.index, method="ffill")
    # signal à la clôture US du jour t -> connu à l'ouverture européenne de t+1 (le shift est fait dans simulate)
    return q_eur.pct_change().reindex(days).fillna(0), a.reindex(days, method="ffill").fillna(0)


def simulate(ret, alloc, cost):
    tgt = alloc.shift(1).fillna(0).values
    r = ret.values
    w, eq, out = 0.0, 1.0, np.empty(len(r))
    for i in range(len(r)):
        g = tgt[i] - w
        if g >= st.BUY_THR_ALLOC or -g >= st.SELL_THR_ALLOC or (tgt[i] == 0 and w > 0):
            if abs(g) > 1e-9:
                eq *= 1 - cost * abs(g)
                w = tgt[i]
        eq *= 1 + w * r[i]
        w = w * (1 + r[i]) / (1 + w * r[i]) if w > 0 else 0.0
        out[i] = eq
    return pd.Series(out, index=ret.index)


def combine(sub, costs):
    """Sous-comptes à 25 %, rééquilibrés chaque fin d'année (frais sur le montant déplacé)."""
    r = sub.pct_change().fillna(0)
    n = sub.shape[1]
    v = np.full(n, 1.0 / n)
    out, last_year = [], r.index[0].year
    for d, row in r.iterrows():
        if d.year != last_year:
            tot = v.sum()
            move = np.abs(v - tot / n)
            v = np.full(n, (tot - (move * costs).sum()) / n)
            last_year = d.year
        v = v * (1 + row.values)
        out.append(v.sum())
    return pd.Series(out, index=r.index)


def metrics(eq):
    r = eq.pct_change().fillna(0)
    yrs = len(r) / 252
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    dd = (eq / eq.cummax() - 1).min()
    return dict(CAGR=cagr, vol=r.std() * np.sqrt(252), Sharpe=r.mean() / r.std() * np.sqrt(252), maxDD=dd,
                Calmar=cagr / -dd)


def main():
    eu = eu_indices()
    days = eu.index
    q_ret, a_ndx = nasdaq(days)
    nfci, cpi = rdata.load_macro(days)
    macro = pd.Series(np.where((np.nan_to_num(nfci, nan=-9) > st.NFCI_OFF) | (np.nan_to_num(cpi, nan=0) > st.CPI_OFF),
                               0.0, 1.0), index=days)

    def own(ret):
        return pd.Series(st.compute_allocation((1 + ret).cumprod().values, nfci, cpi), index=days)

    a_eu = own(eu["Small caps UE/EEE (indice large)"])
    sleeves = ["Nasdaq"] + list(TARGETS.values())
    rets = pd.concat([q_ret.rename("Nasdaq"), eu[list(TARGETS.values())]], axis=1)
    costs = np.array([COST_NDX] + [COST_EU] * 3)
    one = pd.Series(1.0, index=days)
    signals = {
        "A. Sans risk-off (25 % chacun)": {s: one for s in sleeves},
        "B. Macro seul (NFCI / IPC) sur tout": {s: macro for s in sleeves},
        "C. Signal Nasdaq live sur tout": {s: a_ndx for s in sleeves},
        "D. Nasdaq : son signal, Europe : signal indice large UE": {"Nasdaq": a_ndx} | {s: a_eu for s in sleeves[1:]},
        "E. Chaque poche : son propre signal": {"Nasdaq": a_ndx} | {s: own(rets[s]) for s in sleeves[1:]},
    }
    live = days >= T_EVAL
    rows, curves = [], {}
    for name, sig in signals.items():
        sub = pd.DataFrame({s: simulate(rets[s][live], sig[s][live], c) for s, c in zip(sleeves, costs)})
        eq = combine(sub, costs)
        curves[name] = eq
        expo = np.mean([sig[s][live].mean() for s in sleeves])
        rows.append(dict(regle=name, **metrics(eq), expo_moy=expo))
    tab = pd.DataFrame(rows)
    f = tab.copy()
    for c in ["CAGR", "vol", "maxDD"]:
        f[c] = (f[c] * 100).round(1)
    f[["Sharpe", "Calmar", "expo_moy"]] = f[["Sharpe", "Calmar", "expo_moy"]].round(2)
    pd.set_option("display.width", 200)
    print(f.to_string(index=False))
    # plus fortes baisses par épisode
    for name, eq in curves.items():
        dd = eq / eq.cummax() - 1
        ep = {k: f"{dd.loc[a:b].min():.0%}" for k, (a, b) in
              {"2000-03": ("2000-08", "2003-12"), "2007-09": ("2007-06", "2009-12"), "2011-12": ("2011-01", "2012-12"),
               "2020": ("2020-01", "2020-12"), "2022": ("2022-01", "2022-12")}.items()}
        print(f"  {name:55s} {ep}")
    tab.to_csv(OUT / "allocation_riskoff.csv", index=False)

    cols = ["#8a8984", "#eda100", "#2a78d6", "#eb6834", "#1baf7a"]
    fig, ax = plt.subplots(figsize=(13, 6.5), facecolor=SURF)
    style(ax)
    ax.set_yscale("log")
    for (name, eq), c in zip(curves.items(), cols):
        m = tab[tab.regle == name].iloc[0]
        ax.plot(eq.index, eq * 100, color=c, lw=2 if not name.startswith("A") else 1.5,
                label=f"{name} : {m.CAGR:+.1%}/an, Sharpe {m.Sharpe:.2f}, maxDD {m.maxDD:.0%}")
    ax.axhline(100, color=INK2, lw=0.8)
    yt = [50, 100, 200, 500, 1000, 2000]
    ax.set_yticks(yt, [str(v) for v in yt])
    ax.minorticks_off()
    ax.legend(fontsize=9, frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title("Portefeuille 4 poches (Nasdaq, Énergie transport, Bourses/courtage, Banques) × stratégie risk-off + macro\n"
                 "25 % par poche, rééquilibrage annuel, net de frais, liquidités à 0 %, EUR, base 100 (log), 08/2000 → 10/2026",
                 fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "allocation_riskoff.png", dpi=130, facecolor=SURF)


if __name__ == "__main__":
    main()
