"""Sous-secteurs de l'énergie et de la finance (small caps UE/EEE éligibles PEA), 5 ans, équipondéré, EUR.

Lit outputs/eu_smallcaps/returns_monthly.parquet (produit par myfiles.eu_smallcap_sectors) et la sous-industrie
GICS des fondamentaux EODHD. Les sous-industries trop petites sont regroupées (souvent < 3 titres par mois).

    python -m myfiles.eu_smallcap_subsectors
    python -m myfiles.eu_smallcap_subsectors --years 10   # après eu_smallcap_sectors --years 10 --panel-only
"""
import argparse
import gzip
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from myfiles.eu_smallcap_sectors import INK, INK2, OUT, R, SURF, panel_path, style  # noqa: E402

CLUSTERS = {
    "Energy": {
        "Oil & Gas Equipment & Services": "Équipements et services pétroliers",
        "Oil & Gas Drilling": "Équipements et services pétroliers",
        "Oil & Gas Exploration & Production": "Exploration-production",
        "Integrated Oil & Gas": "Exploration-production",
        "Oil & Gas Storage & Transportation": "Transport, stockage, raffinage, charbon",
        "Oil & Gas Refining & Marketing": "Transport, stockage, raffinage, charbon",
        "Coal & Consumable Fuels": "Transport, stockage, raffinage, charbon",
    },
    "Financials": {
        "Regional Banks": "Banques", "Diversified Banks": "Banques", "Banks - Regional": "Banques",
        "Banks - Diversified": "Banques",
        "Asset Management & Custody Banks": "Gestion d'actifs et holdings",
        "Multi-Sector Holdings": "Gestion d'actifs et holdings", "Financial Conglomerates": "Gestion d'actifs et holdings",
        "Financial Exchanges & Data": "Bourses, courtage, banque d'affaires",
        "Investment Banking & Brokerage": "Bourses, courtage, banque d'affaires",
        "Consumer Finance": "Crédit (conso, hypothécaire)", "Thrifts & Mortgage Finance": "Crédit (conso, hypothécaire)",
        "Mortgage Finance": "Crédit (conso, hypothécaire)",
        "Insurance Brokers": "Assurance", "Life & Health Insurance": "Assurance", "Multi-line Insurance": "Assurance",
        "Property & Casualty Insurance": "Assurance",
    },
}
SECT_FR = {"Energy": "Énergie", "Financials": "Finance"}
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def meta(code):
    g = json.load(gzip.open(R / "fundamentals" / f"{code}.json.gz"))["General"]
    return code, g.get("GicSubIndustry") or g.get("Industry"), g.get("Name")


def cum(s):
    c = (1 + s.fillna(0)).cumprod() * 100
    c.index = c.index + pd.offsets.MonthEnd(1)
    c.loc[s.index[0]] = 100
    return c.sort_index()


def ann(c):
    """Rendement annualisé d'une courbe base 100 mensuelle."""
    return (c.iloc[-1] / c.iloc[0]) ** (12 / (len(c) - 1)) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=5)
    years = ap.parse_args().years
    df = pd.read_parquet(panel_path(years))
    e = df[df.elig]
    bench = e.groupby("t")["ret"].mean()
    sub = e[e.sector.isin(CLUSTERS)]
    m = pd.DataFrame([meta(c) for c in sub.code.unique()], columns=["code", "sub", "name"]).set_index("code")
    sub = sub.join(m, on="code")
    sub["cluster"] = [CLUSTERS[s].get(x, "Autres") for s, x in zip(sub.sector, sub["sub"])]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=SURF, sharey=True)
    for ax, sect in zip(axes, CLUSTERS):
        style(ax)
        ax.set_yscale("log")
        x = sub[sub.sector == sect]
        r = x.groupby(["t", "cluster"])["ret"].mean().unstack()
        n = x.groupby(["t", "cluster"])["ret"].size().unstack()
        parent = x.groupby("t")["ret"].mean()
        curves = {c: cum(r[c]) for c in r.columns if n[c].mean() >= 1.5}
        order = sorted(curves, key=lambda c: -curves[c].iloc[-1])
        ends = []
        for c, col in zip(order, PAL):
            ax.plot(curves[c].index, curves[c], color=col, lw=2)
            ends.append((curves[c].iloc[-1], f"{c}  {ann(curves[c]):+.1%}/an  (n≈{n[c].mean():.0f})", col))
        cp, cb = cum(parent), cum(bench)
        ax.plot(cp.index, cp, color=INK, lw=2.6)
        ends.append((cp.iloc[-1], f"{SECT_FR[sect]} (tout)  {ann(cp):+.1%}/an", INK))
        ax.plot(cb.index, cb, color=INK2, lw=1.6, ls="--")
        ends.append((cb.iloc[-1], f"Toutes small caps  {ann(cb):+.1%}/an", INK2))
        ax.axhline(100, color=INK2, lw=0.8)
        ends.sort(key=lambda t: t[0])
        ly = np.log([t[0] for t in ends])
        allc = pd.concat(list(curves.values()) + [cp, cb])
        gap = 0.04 * np.log(allc.max() / allc.min())          # écart mini entre étiquettes, ~4 % de la hauteur
        for i in range(1, len(ly)):
            ly[i] = max(ly[i], ly[i - 1] + gap)
        xe = cp.index[-1]
        for (v, txt, col), y in zip(ends, np.exp(ly)):
            ax.plot([xe, xe + pd.Timedelta(days=25)], [v, y], color=col, lw=0.8)
            ax.plot(xe, v, "o", ms=4, color=col)
            ax.text(xe + pd.Timedelta(days=30), y, txt, fontsize=8.5, color=INK, va="center")
        ax.set_xlim(cp.index[0], xe + pd.Timedelta(days=620))
        yt = [v for v in [20, 30, 50, 70, 100, 150, 200, 300, 500, 1000, 2000] if allc.min() * 0.9 <= v <= allc.max() * 1.1]
        ax.set_yticks(yt, [str(v) for v in yt])
        ax.minorticks_off()
        ax.set_title(f"{SECT_FR[sect]} — sous-secteurs (trait noir = {SECT_FR[sect].lower()} entier)",
                     fontsize=11, color=INK, loc="left")
        # composition du dernier mois
        last = x[x.t == x.t.max()].sort_values(["cluster", "mcap"], ascending=[True, False])
        print(f"\n== {SECT_FR[sect]} : titres du dernier mois ==")
        for c, g in last.groupby("cluster"):
            print(f"  {c} ({len(g)}) : " + ", ".join(f"{nm} [{cd}]" for nm, cd in zip(g.name, g.code)))
        print(f"  rendement annualisé {years} ans :", {c: f"{ann(curves[c]):+.1%}" for c in order},
              f"{SECT_FR[sect]} {ann(cp):+.1%}", f"toutes {ann(cb):+.1%}")
    fig.suptitle("Small caps UE/EEE éligibles PEA — énergie et finance par sous-secteur, équipondéré, EUR, "
                 f"base 100 (échelle log), rendements annualisés, {cp.index[0]:%m/%Y} → {cp.index[-1]:%m/%Y}", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    sfx = "" if years == 5 else f"_{years}y"
    fig.savefig(OUT / f"energy_finance_subsectors{sfx}.png", dpi=130, facecolor=SURF)


if __name__ == "__main__":
    main()
