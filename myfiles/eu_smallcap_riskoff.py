"""Risk-off (MA250 + vol, formule de src/risk_off_strategy) appliqué à 3 sous-secteurs small caps UE/EEE (10 ans).

Indices journaliers équipondérés en EUR : composition fixée chaque fin de mois (titres éligibles de
outputs/eu_smallcaps/returns_monthly_10y.parquet, cf. myfiles.eu_smallcap_sectors --years 10 --panel-only),
rendements quotidiens adjusted_close × change pendant le mois suivant.

Allocation = strategy.compute_allocation (close seul -> vol close-to-close, bras « au-dessus » = 1), exécutée
le lendemain (exec_lag=1), avec ou sans les garde-fous macro US (NFCI / CPI). Bande asymétrique de la stratégie
(achat si écart >= 0.25, vente si >= 0.50) ou suivi quotidien ; frais = 0.5 % courtage + 0.3 % de spread
(small caps) sur chaque montant échangé ; cash rémunéré à 0.

    python -m myfiles.eu_smallcap_riskoff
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
from myfiles.eu_smallcap_sectors import INK, INK2, OUT, R, SURF, fx_table, style  # noqa: E402
from myfiles.eu_smallcap_subsectors import CLUSTERS  # noqa: E402
from src.risk_off_strategy import data as rdata  # noqa: E402
from src.risk_off_strategy import strategy as st  # noqa: E402

TARGETS = ["Transport, stockage, raffinage, charbon", "Bourses, courtage, banque d'affaires", "Banques"]
COST = st.SELL_FEE + 0.003            # courtage 0.5 % + demi-spread small caps 0.3 %
WARMUP_START = pd.Timestamp("2015-06-01")   # 250 séances de chauffe pour la MA avant 10/2016


def meta(code):
    g = json.load(gzip.open(R / "fundamentals" / f"{code}.json.gz"))["General"]
    return code, g.get("GicSubIndustry") or g.get("Industry"), g.get("CurrencyCode")


def daily_ret(args):
    code, cur, fx = args
    p = pd.read_parquet(R / "eod" / f"{code}.parquet", columns=["date", "adjusted_close"])
    p["date"] = pd.to_datetime(p["date"])
    s = p.set_index("date")["adjusted_close"]
    s = s[s.index >= WARMUP_START - pd.Timedelta(days=10)]
    eur = s * fx.reindex(s.index, method="ffill")
    return code, eur.pct_change().clip(-0.5, 1.0)


def build_indices():
    df = pd.read_parquet(OUT / "returns_monthly_10y.parquet")
    e = df[df.elig & df.sector.isin(CLUSTERS)]
    m = pd.DataFrame([meta(c) for c in e.code.unique()], columns=["code", "sub", "cur"]).set_index("code")
    e = e.join(m, on="code")
    e["cl"] = [CLUSTERS[s].get(x, "Autres") for s, x in zip(e.sector, e["sub"])]
    e = e[e.cl.isin(TARGETS)]
    sec.START = WARMUP_START                  # fx_table télécharge depuis START - 400 j
    fx = fx_table()
    assert fx.index[0] < WARMUP_START, "historique de change trop court"
    codes = e.code.unique()
    with ProcessPoolExecutor(16) as ex:
        rets = dict(ex.map(daily_ret, [(c, m.at[c, "cur"], fx[m.at[c, "cur"]]) for c in codes]))
    R_ = pd.DataFrame(rets).sort_index()
    days = R_.index[(R_.index > e.t.min()) & (R_.index <= e.t.max() + pd.offsets.MonthEnd(1))]
    out = {}
    for cl in TARGETS:
        mem = e[e.cl == cl].groupby("t").code.apply(list)
        r = pd.Series(np.nan, index=days)
        for t, lst in mem.items():
            d = days[(days > t) & (days <= t + pd.offsets.MonthEnd(1))]
            r.loc[d] = R_.loc[d, lst].mean(axis=1)
        out[cl] = r.fillna(0)
    # chauffe de la MA : avant 10/2016, membres du premier mois sur les 250 séances précédentes
    warm = R_.index[(R_.index >= WARMUP_START) & (R_.index <= e.t.min())]
    for cl in TARGETS:
        first = e[(e.cl == cl) & (e.t == e.t.min())].code.tolist()
        out[cl] = pd.concat([R_.loc[warm, first].mean(axis=1).fillna(0), out[cl]])
    return pd.DataFrame(out), e.t.min()


def simulate(ret, alloc, band=True):
    """Position exécutée le lendemain ; bande asymétrique optionnelle ; coût COST par montant échangé."""
    tgt = pd.Series(alloc, index=ret.index).shift(1).fillna(0).values
    r = ret.values
    w, eq, out, turn = 0.0, 1.0, np.empty(len(r)), 0.0
    for i in range(len(r)):
        g = tgt[i] - w
        if (not band) or g >= st.BUY_THR_ALLOC or -g >= st.SELL_THR_ALLOC or (tgt[i] == 0 and w > 0):
            if abs(g) > 1e-9:
                eq *= 1 - COST * abs(g)
                turn += abs(g)
                w = tgt[i]
        eq *= 1 + w * r[i]
        w = w * (1 + r[i]) / (1 + w * r[i]) if w > 0 else 0.0   # dérive du poids
        out[i] = eq
    return pd.Series(out, index=ret.index), turn


def metrics(eq, turn=0.0):
    r = eq.pct_change().fillna(0)
    yrs = len(r) / 252
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    dd = (eq / eq.cummax() - 1).min()
    return dict(CAGR=cagr, vol=vol, Sharpe=r.mean() / r.std() * np.sqrt(252), maxDD=dd, Calmar=cagr / -dd,
                rotation_an=turn / yrs)


def main():
    idx, t0 = build_indices()
    macro = rdata.load_macro(idx.index)
    nfci, cpi = (macro if macro is not None else (None, None))
    rows, curves = [], {}
    for cl in TARGETS:
        ret = idx[cl]
        price = (1 + ret).cumprod()
        a_tech = st.compute_allocation(price.values)
        a_macro = st.compute_allocation(price.values, nfci=nfci, cpi=cpi)
        live = ret.index > t0
        res = {"Achat-conservation": ((1 + ret[live]).cumprod(), 0.0)}
        for name, a, band in [("Risk-off MA+vol", a_tech, True), ("Risk-off MA+vol + macro US", a_macro, True),
                              ("Risk-off sans bande", a_tech, False)]:
            eq, turn = simulate(ret[live], pd.Series(a, index=ret.index)[live].values, band)
            res[name] = (eq, turn)
        for name, (eq, turn) in res.items():
            rows.append(dict(sous_secteur=cl, strategie=name, **metrics(eq, turn),
                             expo_moy=np.nan if name == "Achat-conservation" else
                             pd.Series(a_tech if "macro" not in name else a_macro, index=ret.index)[live].mean()))
        curves[cl] = {k: v[0] for k, v in res.items()}
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    f = tab.copy()
    for c in ["CAGR", "vol", "maxDD"]:
        f[c] = (f[c] * 100).round(1)
    f[["Sharpe", "Calmar", "rotation_an", "expo_moy"]] = f[["Sharpe", "Calmar", "rotation_an", "expo_moy"]].round(2)
    print(f.to_string(index=False))
    tab.to_csv(OUT / "riskoff_subsectors_10y.csv", index=False)

    cols = {"Achat-conservation": INK2, "Risk-off MA+vol": "#2a78d6", "Risk-off MA+vol + macro US": "#eb6834"}
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=SURF)
    for ax, cl in zip(axes, TARGETS):
        style(ax)
        ax.set_yscale("log")
        for k, c in cols.items():
            eq = curves[cl][k] * 100
            m_ = tab[(tab.sous_secteur == cl) & (tab.strategie == k)].iloc[0]
            ax.plot(eq.index, eq, color=c, lw=1.4 if k == "Achat-conservation" else 2,
                    label=f"{k} : {m_.CAGR:+.1%}/an, Sharpe {m_.Sharpe:.2f}, maxDD {m_.maxDD:.0%}")
        ax.axhline(100, color=INK2, lw=0.8)
        ax.legend(fontsize=8, frameon=False, loc="upper left", labelcolor=INK)
        ax.set_title(cl, fontsize=11, color=INK, loc="left")
        yt = [30, 50, 100, 200, 500, 1000]
        ax.set_yticks(yt, [str(v) for v in yt])
        ax.minorticks_off()
    fig.suptitle("Risk-off MA250 + vol sur 3 sous-secteurs small caps UE/EEE éligibles PEA — 10 ans, équipondéré, EUR, "
                 "base 100 (log), net de frais (0,8 % par montant échangé), cash à 0 %",
                 fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "riskoff_subsectors_10y.png", dpi=130, facecolor=SURF)


if __name__ == "__main__":
    main()
