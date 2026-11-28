"""Répartition entre 4 poches : Nasdaq-100 (QQQ en EUR), Énergie transport/stockage, Finance bourses/courtage,
Banques (small caps UE/EEE). Mensuel 08/2000 -> 10/2026, rebalancement mensuel, 0,8 % de frais par montant échangé.

Règles comparées : poids égaux, inverse de la volatilité (36 mois), momentum 12 mois (2 meilleures poches),
Nasdaq seul, et noyau Nasdaq 50 % + 3 poches small caps à poids égaux.

    python -m myfiles.eu_smallcap_allocation
"""
import numpy as np
import pandas as pd

import myfiles.eu_smallcap_sectors as sec
from myfiles.eu_smallcap_macro_panel import TARGETS, load_panel, local, subsector_curves
from myfiles.eu_smallcap_sectors import panel_path

COST = 0.008


def sleeves():
    first = pd.read_parquet(panel_path(27), columns=["t"]).t.min()
    t0 = max(first, pd.Timestamp("2000-08-31"))
    curves = subsector_curves(load_panel(27, t0))
    sec.START = t0
    fx = sec.fx_table()
    qqq = local("QQQ", "close")
    q = (qqq * fx["USD"].reindex(qqq.index, method="ffill")).resample("ME").last()
    lv = pd.DataFrame({"Nasdaq": q, "Énergie transport": curves[TARGETS[0]], "Bourses courtage": curves[TARGETS[1]],
                       "Banques": curves[TARGETS[2]]}).loc[t0:]
    return lv.pct_change().dropna()


def backtest(R, weights_fn):
    w_prev = pd.Series(0.0, index=R.columns)
    eq, out = 1.0, []
    for i in range(len(R)):
        w = weights_fn(R.iloc[:i])
        eq *= 1 - COST * (w - w_prev).abs().sum()
        r = (w * R.iloc[i]).sum()
        eq *= 1 + r
        w_prev = w * (1 + R.iloc[i]) / (1 + r)
        out.append(eq)
    return pd.Series(out, index=R.index)


def stats(eq):
    r = eq.pct_change().fillna(eq.iloc[0] - 1)
    yrs = len(r) / 12
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    dd = (eq / eq.cummax() - 1).min()
    return dict(CAGR=f"{cagr:+.1%}", vol=f"{r.std() * np.sqrt(12):.1%}", Sharpe=round(r.mean() / r.std() * np.sqrt(12), 2),
                maxDD=f"{dd:.0%}", Calmar=round(cagr / -dd, 2))


def main():
    R = sleeves()
    n = R.shape[1]
    pd.set_option("display.width", 200)
    print("Corrélations mensuelles :\n", R.corr().round(2).to_string())
    print("\nPoches seules :")
    for c in R:
        print(f"  {c:20s}", stats((1 + R[c]).cumprod()))
    eq_w = pd.Series(1 / n, index=R.columns)

    def invvol(h):
        if len(h) < 36:
            return eq_w
        iv = 1 / h.iloc[-36:].std()
        return iv / iv.sum()

    def mom(h):
        if len(h) < 12:
            return eq_w
        top = (1 + h.iloc[-12:]).prod().nlargest(2).index
        return pd.Series(np.where(R.columns.isin(top), 0.5, 0.0), index=R.columns)

    core = pd.Series([0.5] + [0.5 / (n - 1)] * (n - 1), index=R.columns)
    rules = {"Nasdaq seul": lambda h: pd.Series([1.0] + [0.0] * (n - 1), index=R.columns),
             "Poids égaux (25 % chacun)": lambda h: eq_w,
             "Noyau Nasdaq 50 % + 3 × 16,7 %": lambda h: core,
             "Inverse de la volatilité (36 mois)": invvol,
             "Momentum 12 mois, 2 meilleures": mom}
    print("\nRègles de répartition (rebalancement mensuel, frais 0,8 %) :")
    for k, f in rules.items():
        print(f"  {k:36s}", stats(backtest(R, f)))
    print("\nPoids inverse-vol actuels :", invvol(R).round(2).to_dict())


if __name__ == "__main__":
    main()
