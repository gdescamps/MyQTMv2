"""3 sous-secteurs small caps UE/EEE en parallèle du Nasdaq-100, de l'or, des groupes « champions », de
l'inflation, des taux directeurs et du risque crédit (US et zone euro).

Panneaux (axe des x commun, une seule échelle par panneau) :
  1. Transport/stockage, Bourses/courtage, Banques + Nasdaq-100 (QQQ) + or (GC=F) + pétrole WTI, EUR, base 100 log
  2. Groupes d'industries GICS classés 1er ou 2e sur une tranche de 5 ans (« champions »), base 100 log
  3. Inflation : IPC US sur 1 an (variable du coupe-circuit macro de la stratégie risk-off, seuil CPI_OFF)
  4. Taux directeurs : Fed funds (DFF) / BCE taux de dépôt (ECBDFR)
  5. Risque crédit : NFCI (variable du coupe-circuit macro de la stratégie risk-off, seuil NFCI_OFF)

Début = max(début du panel, premier cours de l'or 08/2000). Séries FRED européennes mises en cache dans
data/fred_extra/eu_*.parquet (clé FRED de .env).

    python -m myfiles.eu_smallcap_sectors --years 27 --panel-only --backfill-mcap   # historique max (1999 →)
    python -m myfiles.eu_smallcap_macro_panel --years 27
    python -m myfiles.eu_smallcap_macro_panel --years 20                             # version 20 ans
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import requests

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import myfiles.eu_smallcap_sectors as sec  # noqa: E402
from myfiles.eu_smallcap_sectors import GRID, INK, INK2, OUT, SURF, fx_table, panel_path, style  # noqa: E402
from myfiles.eu_smallcap_subsectors import CLUSTERS, cum, meta  # noqa: E402
from src.download_macro_data import FRED_BASE, FRED_KEY  # noqa: E402
from src.risk_off_strategy import strategy as st  # noqa: E402

TARGETS = ["Transport, stockage, raffinage, charbon", "Bourses, courtage, banque d'affaires", "Banques"]
SHORT = {TARGETS[0]: "Énergie : transport, stockage…", TARGETS[1]: "Finance : bourses, courtage",
         TARGETS[2]: "Finance : banques"}
EU_FRED = {"CP0000EZ19M086NEST": ("eu_hicp_yoy", "pc1"), "ECBDFR": ("eu_ecb_dfr", "lin"),
           "IRLTLT01ITM156N": ("eu_it10y", "lin"), "IRLTLT01DEM156N": ("eu_de10y", "lin")}
CACHE = Path("data/fred_extra")
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100"


def fred(series_id, label, units):
    f = CACHE / f"{label}.parquet"
    if not f.exists():
        r = requests.get(FRED_BASE, params={"series_id": series_id, "api_key": FRED_KEY, "file_type": "json",
                                            "observation_start": "1999-01-01", "units": units}, timeout=30)
        r.raise_for_status()
        d = pd.DataFrame(r.json()["observations"])[["date", "value"]]
        d["date"] = pd.to_datetime(d["date"])
        d[label] = pd.to_numeric(d["value"], errors="coerce")
        d.set_index("date")[[label]].dropna().to_parquet(f)
    return pd.read_parquet(f)[label]


def local(name, col):
    return pd.read_parquet(f"data/{name}.parquet")[col]


GROUP_FR = {"Energy": "Énergie (tout)", "Transportation": "Transport", "Banks": "Banques (groupe)",
            "Semiconductors & Semiconductor Equipment": "Semi-conducteurs",
            "Commercial & Professional Services": "Services aux entreprises",
            "Pharmaceuticals, Biotechnology & Life Sciences": "Pharma et biotech",
            "Media & Entertainment": "Médias et divertissement", "Software & Services": "Logiciels et services",
            "Technology Hardware & Equipment": "Matériel technologique", "Materials": "Matériaux",
            "Health Care Equipment & Services": "Équipements de santé", "Capital Goods": "Biens d'équipement"}
CHAMP_PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def load_panel(years, t0):
    df = pd.read_parquet(panel_path(years))
    return df[df.elig & (df.t >= t0)]


def champions(e, t1, block_years=5, top=2, min_n=5, exclude=("Banks",)):
    """Groupes GICS classés dans le top `top` d'au moins une tranche de `block_years` ans."""
    r = e.groupby(["t", "group"])["ret"].mean().unstack()
    n = e.groupby(["t", "group"])["ret"].size().unstack()
    edges = list(pd.date_range(r.index[0], t1, freq=f"{12 * block_years}ME"))
    if edges[-1] < r.index[-1] - pd.DateOffset(months=24):
        edges.append(r.index[-1] + pd.offsets.MonthEnd(1))
    else:
        edges[-1] = r.index[-1] + pd.offsets.MonthEnd(1)
    blocks, picked = [], {}
    for a, b in zip(edges[:-1], edges[1:]):
        w = r[(r.index >= a) & (r.index < b)]
        ok = n.loc[w.index].mean() >= min_n
        an = ((1 + w.fillna(0)).prod() ** (12 / len(w)) - 1)[ok].sort_values(ascending=False)
        blocks.append((a, b, an.index[0], an.iloc[0]))
        for k in an.index[:top]:
            if k not in exclude:
                picked.setdefault(k, []).append(f"{a + pd.offsets.MonthEnd(1):%y}–{b:%y}")
    return {k: (cum(r[k]), v) for k, v in picked.items()}, blocks


def subsector_curves(e):
    x = e[e.sector.isin(CLUSTERS)]
    m = pd.DataFrame([meta(c) for c in x.code.unique()], columns=["code", "sub", "name"]).set_index("code")
    x = x.join(m, on="code")
    x["cl"] = [CLUSTERS[s].get(v, "Autres") for s, v in zip(x.sector, x["sub"])]
    r = x[x.cl.isin(TARGETS)].groupby(["t", "cl"])["ret"].mean().unstack()
    return {c: cum(r[c]) for c in TARGETS}


def ann(c):
    return (c.iloc[-1] / c.iloc[0]) ** (12 / (len(c) - 1)) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=20)
    years = ap.parse_args().years
    gold = local("GC=F", "close")
    first = pd.read_parquet(panel_path(years), columns=["t"]).t.min()
    t0 = max(first, gold.index[0] + pd.offsets.MonthEnd(0))      # l'or (GC=F) commence en 08/2000
    e = load_panel(years, t0)
    curves = subsector_curves(e)
    t1 = curves[TARGETS[2]].index[-1]
    sec.START = t0
    fx = fx_table()

    def eur(px):   # actif coté en USD -> EUR, mensuel, base 100 en t0
        x = (px * fx["USD"].reindex(px.index, method="ffill")).resample("ME").last().loc[t0:t1]
        return x / x.iloc[0] * 100
    q = eur(local("QQQ", "close"))     # Nasdaq-100 (clôture ajustée yfinance, dividendes compris)
    g = eur(gold)                      # or, contrat à terme continu (proxy du métal)
    o = eur(fred("DCOILWTICO", "oil_wti_full", "lin"))   # pétrole WTI comptant (FRED), USD/baril
    champs, blocks = champions(e, t1)

    fig, axes = plt.subplots(5, 1, figsize=(14, 20), sharex=True, facecolor=SURF,
                             gridspec_kw={"height_ratios": [2.2, 2.2, 1, 1, 1]})
    ax = axes[0]
    style(ax)
    ax.set_yscale("log")
    series = [(SHORT[TARGETS[0]], curves[TARGETS[0]], C1, "-"), (SHORT[TARGETS[1]], curves[TARGETS[1]], C2, "-"),
              (SHORT[TARGETS[2]], curves[TARGETS[2]], C3, "-"), ("Nasdaq-100 (QQQ, en EUR)", q, C4, "-"),
              ("Or (en EUR)", g, C5, "-"), ("Pétrole WTI (en EUR)", o, "#e34948", "-")]
    for lab, s, c, ls in series:
        ax.plot(s.index, s, color=c, lw=2, ls=ls, label=f"{lab}  {ann(s):+.1%}/an")
    ax.axhline(100, color=INK2, lw=0.8)
    def log_ticks(ax, ss):
        lo, hi = min(x.min() for x in ss), max(x.max() for x in ss)
        yt = [v for v in [10, 20, 30, 50, 100, 200, 500, 1000, 2000, 5000] if lo * 0.8 <= v <= hi * 1.2]
        ax.set_yticks(yt, [str(v) for v in yt])
        ax.minorticks_off()
    log_ticks(ax, [x for _, x, *_ in series])
    ax.legend(fontsize=9, frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title(f"Sous-secteurs small caps, Nasdaq-100, or et pétrole — EUR, base 100 (log), {t0:%m/%Y} → {t1:%m/%Y}",
                 fontsize=10.5, color=INK, loc="left")

    ax = axes[1]
    style(ax)
    ax.set_yscale("log")
    for i, (a, b, best, v) in enumerate(blocks):
        if i % 2 == 0:
            ax.axvspan(a, b, color="#f0efec", zorder=0)
        ax.text(a + (b - a) / 2, 1.0, f"n°1 : {GROUP_FR.get(best, best)}\n{v:+.0%}/an", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8, color=INK2)
    order = sorted(champs, key=lambda k: -champs[k][0].iloc[-1])
    for k, col in zip(order, CHAMP_PAL):
        c, when = champs[k]
        ax.plot(c.index, c, color=col, lw=2, label=f"{GROUP_FR.get(k, k)}  {ann(c):+.1%}/an — top 2 en {', '.join(when)}")
    ax.axhline(100, color=INK2, lw=0.8)
    log_ticks(ax, [champs[k][0] for k in order])
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title("Groupes d'industries small caps classés 1er ou 2e sur une tranche de 5 ans (équipondéré, EUR, base 100 log)",
                 fontsize=10.5, color=INK, loc="left", pad=30)

    def line_panel(ax, title, items, unit="%", zero=True, thr=None, loc="upper left", pct=True):
        style(ax)
        for lab, s, c in items:
            s = s.loc[t0 - pd.Timedelta(days=31):t1]
            ax.plot(s.index, s, color=c, lw=1.8, label=f"{lab} (dernier {s.iloc[-1]:.2f}{(' ' + unit) if unit else ''})")
        if zero:
            ax.axhline(0, color=INK2, lw=0.8)
        if thr is not None:
            ax.axhline(thr[0], color=INK2, lw=0.8, ls=":")
            right = len(thr) > 2 and thr[2] == "right"
            ax.text(t1 if right else t0, thr[0], f" {thr[1]} ", fontsize=8, color=INK2, va="bottom",
                    ha="right" if right else "left")
        ax.legend(fontsize=9, frameon=False, loc=loc, labelcolor=INK)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        if pct:
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f} %"))

    ecb = fred("ECBDFR", *EU_FRED["ECBDFR"])
    line_panel(axes[2], "Inflation — variable de la stratégie risk-off : IPC États-Unis sur 1 an",
               [("IPC États-Unis (CPIAUCSL, sur 1 an)", local("fred_cpi", "cpi"), C2)],
               thr=(st.CPI_OFF, f"seuil coupe-circuit de la stratégie (IPC > {st.CPI_OFF:.0f} %) : passage en liquidités"))
    cpi = local("fred_cpi", "cpi").loc[t0 - pd.Timedelta(days=31):t1]
    axes[2].fill_between(cpi.index, st.CPI_OFF, cpi, where=cpi > st.CPI_OFF, color=C2, alpha=0.25, lw=0)
    line_panel(axes[3], "Taux directeurs", [("Fed funds (États-Unis)", local("fred_dff", "dff"), C2),
                                            ("BCE, taux de dépôt", ecb, C1)], loc="upper center")
    line_panel(axes[4], "Risque crédit — variable de la stratégie risk-off : NFCI (conditions financières, Fed de Chicago)",
               [("NFCI", local("fred_nfci", "nfci"), C2)], unit="", pct=False, loc="upper right",
               thr=(st.NFCI_OFF, f"seuil coupe-circuit de la stratégie (NFCI > {st.NFCI_OFF}) : passage en liquidités", "right"))
    nf = local("fred_nfci", "nfci").loc[t0:t1]
    axes[4].fill_between(nf.index, st.NFCI_OFF, nf, where=nf > st.NFCI_OFF, color=C2, alpha=0.25, lw=0)
    for a in axes:
        a.xaxis.set_major_locator(mdates.YearLocator(2))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        for y in ("2001-09-11", "2008-09-15", "2011-08-01", "2020-03-15", "2022-06-15"):   # repères de crise
            a.axvline(pd.Timestamp(y), color=GRID, lw=6, zorder=0)
    axes[-1].set_xlim(t0, t1)
    fig.suptitle("Small caps UE/EEE éligibles PEA face au Nasdaq, à l'or, au pétrole, à l'inflation, aux taux et au crédit\n"
                 "traits gris = 11-Septembre 2001, Lehman 2008, crise de la dette euro 2011, Covid 2020, remontée des taux 2022",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    name = "subsectors_macro_max.png" if years > 20 else f"subsectors_macro_{years}y.png"
    fig.savefig(OUT / name, dpi=115, facecolor=SURF)
    print(name, {lab: f"{ann(x):+.1%}" for lab, x, *_ in series})
    print({GROUP_FR.get(k, k): (f"{ann(c):+.1%}", w) for k, (c, w) in champs.items()})
    print([(f"{a:%Y-%m}", f"{b:%Y-%m}", bst, round(v, 3)) for a, b, bst, v in blocks])


if __name__ == "__main__":
    main()
