"""Quels facteurs exogènes expliquent la performance des secteurs small caps UE/EEE ? (mensuel, 09/2000 -> 10/2026)

1. Régression mensuelle, par secteur :
     r_secteur = a + b_marché · r_small_caps_UE + Σ b_k · facteur_k + e
   facteurs (variations du mois, standardisées = effet d'un mouvement « typique » de 1 écart-type) :
     pétrole WTI (EUR), Bund 10 ans (Δ), écart Italie − Allemagne 10 ans (Δ), écart crédit US BAA − 10 ans (Δ),
     euro/dollar, or (EUR), inflation zone euro sur 1 an (Δ).
   Le marché est en contrôle : les b_k mesurent ce que le facteur explique AU-DELÀ du marché.
   Écarts-types de Newey-West (3 retards).
2. Régimes : surperformance annualisée du secteur vs toutes small caps selon l'état de l'environnement.

Prérequis : python -m myfiles.eu_smallcap_sectors --years 27 --panel-only --backfill-mcap

    python -m myfiles.eu_smallcap_macro_drivers
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import myfiles.eu_smallcap_sectors as sec  # noqa: E402
from myfiles.eu_smallcap_macro_panel import EU_FRED, fred, local  # noqa: E402
from myfiles.eu_smallcap_sectors import DIV, FR, INK, INK2, OUT, SURF, panel_path  # noqa: E402

T0 = pd.Timestamp("2000-08-31")


def returns():
    df = pd.read_parquet(panel_path(27))
    e = df[df.elig & (df.t >= T0)]
    r = e.groupby(["t", "sector"])["ret"].mean().unstack()
    r["Banks"] = e[e.group == "Banks"].groupby("t")["ret"].mean()
    mkt = e.groupby("t")["ret"].mean()
    idx = r.index + pd.offsets.MonthEnd(1)          # rendement du mois suivant la date de composition
    r.index, mkt.index = idx, idx
    return r, mkt


def factors(idx):
    sec.START = T0 - pd.DateOffset(years=2)
    fx = sec.fx_table()
    me = lambda s: s.resample("ME").last()           # noqa: E731
    usd_eur = me(fx["USD"])                          # EUR pour 1 USD
    oil = me(fred("DCOILWTICO", "oil_wti_full", "lin")) * usd_eur
    gold = me(local("GC=F", "close")) * usd_eur
    de10 = me(fred("IRLTLT01DEM156N", *EU_FRED["IRLTLT01DEM156N"]))
    it10 = me(fred("IRLTLT01ITM156N", *EU_FRED["IRLTLT01ITM156N"]))
    baa = me(local("fred_baa10y_spread", "baa10y_spread"))
    hicp = me(fred("CP0000EZ19M086NEST", *EU_FRED["CP0000EZ19M086NEST"]))
    ecb = me(fred("ECBDFR", *EU_FRED["ECBDFR"]))
    F = pd.DataFrame({"Pétrole": oil.pct_change(), "Bund 10 ans (Δ)": de10.diff(),
                      "Écart Italie−Allemagne (Δ)": (it10 - de10).diff(), "Crédit US BAA (Δ)": baa.diff(),
                      "Euro / dollar": (1 / usd_eur).pct_change(), "Or": gold.pct_change(),
                      "Inflation zone euro (Δ)": hicp.diff()})
    L = pd.DataFrame({"de10": de10, "spread": it10 - de10, "oil": oil, "hicp": hicp, "ecb": ecb})
    return F.reindex(idx), L.reindex(idx)


def ols_nw(y, X, lags=3):
    X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * u[:, None]).T @ (X * u[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * u[L:, None]).T @ (X[:-L] * u[:-L, None])
        S += w * (G + G.T)
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    r2 = 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))
    return beta, beta / se, r2


def main():
    r, mkt = returns()
    F, L = factors(r.index)
    ok = F.notna().all(axis=1) & mkt.notna()
    Fz = (F[ok] - F[ok].mean()) / F[ok].std()
    names = {**FR, "Banks": "dont banques"}
    rows_b, rows_t, r2s = {}, {}, {}
    for s in r.columns:
        m = ok & r[s].notna()
        X = np.column_stack([mkt[m].values, Fz.loc[m].values])
        b, t, r2 = ols_nw(r[s][m].values, X)
        rows_b[names.get(s, s)] = pd.Series(b[2:] * 100, index=F.columns)       # % de rendement / mois par 1 écart-type
        rows_t[names.get(s, s)] = pd.Series(t[2:], index=F.columns)
        r2s[names.get(s, s)] = (r2, b[1])
    B, T = pd.DataFrame(rows_b).T, pd.DataFrame(rows_t).T
    pd.set_option("display.width", 220)
    print("Effet d'un mouvement de 1 écart-type du facteur sur le rendement mensuel du secteur, au-delà du marché "
          "(points de %, * = |t| > 2) :")
    show = B.round(2).astype(str) + np.where(T.abs() > 2, "*", " ")
    show["bêta marché"] = [f"{r2s[k][1]:.2f}" for k in show.index]
    show["R²"] = [f"{r2s[k][0]:.2f}" for k in show.index]
    print(show.to_string())

    # --- régimes : surperformance annualisée vs toutes small caps
    rel = r.sub(mkt, axis=0)
    reg = {
        "BCE dépôt ≤ 0 %": L.ecb <= 0, "BCE dépôt > 0 %": L.ecb > 0,
        "Bund en hausse sur 12 mois": L.de10.diff(12) > 0, "Bund en baisse sur 12 mois": L.de10.diff(12) <= 0,
        "Pétrole en hausse sur 12 mois": L.oil.pct_change(12) > 0, "Pétrole en baisse sur 12 mois": L.oil.pct_change(12) <= 0,
        "Inflation zone euro > 3 %": L.hicp > 3, "Inflation zone euro ≤ 3 %": L.hicp <= 3,
        "Écart Italie−Allemagne en hausse 12 m": L.spread.diff(12) > 0,
        "Écart Italie−Allemagne en baisse 12 m": L.spread.diff(12) <= 0,
    }
    # état connu à la fin du mois précédent (pas de regard vers le futur)
    G = pd.DataFrame({k: (((1 + rel[v.shift(1).fillna(False).astype(bool)]).prod()
                           ** (12 / max(v.shift(1).fillna(False).sum(), 1))) - 1) * 100 for k, v in reg.items()})
    G.index = [names.get(i, i) for i in G.index]
    n_months = {k: int(v.shift(1).fillna(False).sum()) for k, v in reg.items()}
    print("\nSurperformance annualisée vs toutes small caps selon le régime (points de %/an) — mois :", n_months)
    print(G.round(1).to_string())

    # --- figure : carte des sensibilités (t-stat) + régimes
    fig, axes = plt.subplots(1, 2, figsize=(19, 7.5), facecolor=SURF, gridspec_kw={"width_ratios": [1, 1.25]})
    for ax, M, title, lim, fmt in [
        (axes[0], B, "Sensibilité au-delà du marché : points de % de rendement mensuel\npour un mouvement de 1 écart-type "
                     "du facteur (gras = significatif, |t| > 2)", 1.5, "{:+.2f}"),
        (axes[1], G, "Surperformance annualisée vs toutes small caps selon le régime (points de %/an)\n"
                     "régime observé à la fin du mois précédent", 15, "{:+.0f}")]:
        ax.set_facecolor(SURF)
        ax.imshow(M.values.clip(-lim, lim), cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iat[i, j]
                bold = M is B and abs(T.iat[i, j]) > 2
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5, color=INK,
                        fontweight="bold" if bold else "normal")
        ax.set_xticks(range(M.shape[1]), M.columns, rotation=35, ha="left", fontsize=8.5, color=INK2)
        ax.set_yticks(range(M.shape[0]), M.index, fontsize=9, color=INK)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.set_title(title, fontsize=10, color=INK, loc="left", pad=95)
    fig.suptitle("Small caps UE/EEE éligibles PEA — facteurs exogènes et secteurs, mensuel 09/2000 → 10/2026 "
                 "(rouge = défavorable, bleu = favorable)", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "macro_drivers.png", dpi=125, facecolor=SURF)


if __name__ == "__main__":
    main()
