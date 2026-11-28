"""Small caps européennes éligibles PEA : indices sectoriels équipondérés sur 5 ans (en EUR).

Univers recalculé chaque fin de mois, sans regarder le futur (sociétés radiées incluses) :
  - siège UE/EEE (préfixe ISIN), données EODHD data/eodhd/eu/ ;
  - capitalisation reconstituée = actions en circulation (dernier trimestre connu) × cours, 150 M€ – 2 Md€ ;
  - liquidité : volume médian en € sur 60 séances >= 200 k€/jour.
Rendement mensuel de chaque titre en EUR (adjusted_close × change), titre radié = sortie au dernier cours.
Secteur = GICS (GicSector / GicGroup), à défaut la classification Morningstar ramenée au secteur GICS
(classification actuelle, pas d'historique).

Sorties : outputs/eu_smallcaps/{sectors,groups}_{lines,heatmap}.png + returns_monthly.parquet

    python -m myfiles.eu_smallcap_sectors
    python -m myfiles.eu_smallcap_sectors --years 10 --panel-only   # parquet returns_monthly_10y seul
    python -m myfiles.eu_smallcap_sectors --years 20 --panel-only --backfill-mcap
"""
import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yfinance as yf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

R = Path("data/eodhd/eu")
OUT = Path("outputs/eu_smallcaps")
START, END = pd.Timestamp("2021-10-29"), pd.Timestamp("2026-11-13")
MCAP_MIN, MCAP_MAX, TURN_MIN = 150e6, 2e9, 200e3
BACKFILL = False   # --backfill-mcap : comble le nombre d'actions avant 2009 (approximation, pour --years 20)
EU_EEE = {"FR", "DE", "NL", "BE", "LU", "IT", "ES", "PT", "IE", "AT", "FI", "SE", "DK", "PL", "GR", "CZ", "HU", "SK",
          "SI", "HR", "RO", "BG", "EE", "LV", "LT", "CY", "MT", "NO", "IS", "LI"}
FX_TICK = ["SEK", "NOK", "DKK", "PLN", "CHF", "GBP", "USD", "ISK", "CZK", "HUF"]
MS2GICS = {"Technology": "Information Technology", "Healthcare": "Health Care", "Financial Services": "Financials",
           "Consumer Cyclical": "Consumer Discretionary", "Consumer Defensive": "Consumer Staples",
           "Basic Materials": "Materials", "Industrials": "Industrials", "Real Estate": "Real Estate",
           "Energy": "Energy", "Utilities": "Utilities", "Communication Services": "Communication Services"}
FR = {"Industrials": "Industrie", "Information Technology": "Technologie", "Consumer Discretionary": "Conso. discrétionnaire",
      "Health Care": "Santé", "Real Estate": "Immobilier", "Materials": "Matériaux", "Financials": "Finance",
      "Communication Services": "Communication", "Energy": "Énergie", "Consumer Staples": "Conso. de base",
      "Utilities": "Services aux collectivités",
      # groupes d'industries GICS
      "Banks": "Banques", "Transportation": "Transport", "Technology Hardware & Equipment": "Matériel technologique",
      "Food, Beverage & Tobacco": "Alimentation, boissons, tabac", "Consumer Services": "Services aux consommateurs",
      "Capital Goods": "Biens d'équipement", "Equity Real Estate Investment Trusts (REITs)": "Foncières (REIT/SIIC)",
      "Financial Services": "Services financiers", "Software & Services": "Logiciels et services",
      "Commercial & Professional Services": "Services aux entreprises", "Media & Entertainment": "Médias et divertissement",
      "Consumer Durables & Apparel": "Biens durables et habillement",
      "Pharmaceuticals, Biotechnology & Life Sciences": "Pharma et biotech",
      "Consumer Discretionary Distribution & Retail": "Distribution",
      "Health Care Equipment & Services": "Équipements et services de santé",
      "Real Estate Management & Development": "Promotion et gestion immobilière",
      "Semiconductors & Semiconductor Equipment": "Semi-conducteurs", "Insurance": "Assurance",
      "Automobiles & Components": "Automobile", "Telecommunication Services": "Télécoms",
      "Household & Personal Products": "Produits ménagers et d'hygiène",
      "Consumer Staples Distribution & Retail": "Distribution alimentaire"}
# palette de référence (skill dataviz) : surface, encres, diverging bleu <-> rouge
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, GREY = "#2a78d6", "#8a8984"
DIV = LinearSegmentedColormap.from_list("div", ["#d03b3b", "#f0efec", "#2a78d6"])


def fred_daily(series_id):
    """Série FRED brute, mise en cache dans data/fred_extra/fx_<id>.parquet."""
    f = Path("data/fred_extra") / f"fx_{series_id}.parquet"
    if not f.exists():
        import requests
        from src.download_macro_data import FRED_BASE, FRED_KEY
        r = requests.get(FRED_BASE, params={"series_id": series_id, "api_key": FRED_KEY, "file_type": "json",
                                            "observation_start": "1999-01-01"}, timeout=30)
        r.raise_for_status()
        x = pd.DataFrame(r.json()["observations"])[["date", "value"]]
        x["date"] = pd.to_datetime(x["date"])
        x["v"] = pd.to_numeric(x["value"], errors="coerce")
        x.set_index("date")[["v"]].dropna().to_parquet(f)
    return pd.read_parquet(f)["v"]


def fx_table():
    d = yf.download([f"EUR{c}=X" for c in FX_TICK], start=(START - pd.Timedelta(days=400)).strftime("%Y-%m-%d"), progress=False, auto_adjust=False)["Close"]
    d.columns = [c[3:6] for c in d.columns]
    if START < pd.Timestamp("2004-01-01"):   # yfinance : EURUSD/CHF/DKK/... seulement depuis 2003 -> FRED avant
        d = d.reindex(d.index.union(pd.bdate_range("1999-01-04", d.index[0])))
        usd = fred_daily("DEXUSEU")                          # USD pour 1 EUR
        chf = fred_daily("DEXSZUS") * usd                    # CHF pour 1 EUR
        d["USD"] = d["USD"].fillna(usd.reindex(d.index, method="ffill"))
        d["CHF"] = d["CHF"].fillna(chf.reindex(d.index, method="ffill"))
        d = d.bfill()                                        # DKK (ancré), PLN, NOK… : premier cours connu
    d = 1 / d.ffill()                                   # 1 unité de devise = x EUR
    d["EUR"] = 1.0
    d["GBX"] = d["GBP"] / 100
    return d


def load_one(code):
    """Série mensuelle (fin de mois) : prix ajusté local, cours, volume € 60j, actions + métadonnées."""
    try:
        d = json.load(gzip.open(R / "fundamentals" / f"{code}.json.gz"))
    except Exception:
        return None
    g = d.get("General") or {}
    isin = g.get("ISIN") or ""
    if isin[:2] not in EU_EEE:
        return None
    e = R / "eod" / f"{code}.parquet"
    if not e.exists():
        return None
    p = pd.read_parquet(e)
    p["date"] = pd.to_datetime(p["date"])
    p = p[p["date"] >= START - pd.Timedelta(days=120)].set_index("date")
    if len(p) < 30:
        return None
    sh = pd.Series({pd.Timestamp(v["dateFormatted"]): float(v["shares"])
                    for v in ((d.get("outstandingShares") or {}).get("quarterly") or {}).values() if v.get("shares")})
    if BACKFILL:   # + nombre d'actions des bilans (souvent plus ancien), sans écraser outstandingShares
        bs = ((d.get("Financials") or {}).get("Balance_Sheet") or {})
        extra = {}
        for k, v in {**(bs.get("yearly") or {}), **(bs.get("quarterly") or {})}.items():
            try:
                extra[pd.Timestamp(k)] = float(v.get("commonStockSharesOutstanding"))
            except (TypeError, ValueError):
                pass
        extra = pd.Series(extra, dtype=float)
        extra = extra[(extra > 0) & ~extra.index.isin(sh.index)]
        sh = pd.concat([sh, extra]) if len(extra) else sh
    if sh.empty:
        return None
    sh = sh.sort_index()
    turn = (p["close"] * p["volume"]).rolling(60, min_periods=20).median()
    m = pd.DataFrame({"adj": p["adjusted_close"], "close": p["close"], "turn": turn}).resample("ME").last()
    m["shares"] = sh.reindex(m.index.union(sh.index)).ffill().reindex(m.index)
    m["mcap_local"] = m["shares"] * m["close"]
    if BACKFILL:   # avant le 1er nombre d'actions connu : capitalisation remontée au prorata du cours ajusté
        k = m["mcap_local"].first_valid_index()
        if k is not None:
            pre = m.index < k
            m.loc[pre, "mcap_local"] = m.at[k, "mcap_local"] * m.loc[pre, "adj"] / m.at[k, "adj"]
    m["last_date"] = p.index[-1]
    sector = g.get("GicSector") or MS2GICS.get(g.get("Sector"))
    group = g.get("GicGroup") or None
    return dict(code=code, cur=g.get("CurrencyCode"), sector=sector, group=group, name=g.get("Name"), m=m)


def build_panel():
    codes = [f.name[:-8] for f in (R / "fundamentals").glob("*.json.gz")]
    with ProcessPoolExecutor(16) as ex:
        items = [x for x in ex.map(load_one, codes, chunksize=50) if x]
    fx = fx_table().resample("ME").last()
    months = pd.date_range(START, END, freq="ME")
    rows = []
    for it in items:
        if it["cur"] not in fx.columns or not it["sector"]:
            continue
        m = it["m"].reindex(months.union(it["m"].index)).reindex(months)
        f = fx[it["cur"]].reindex(months, method="ffill")
        adj_eur = m["adj"] * f
        nxt = adj_eur.shift(-1)
        # radiation : le mois de sortie, on prend le dernier cours connu
        last = it["m"]["last_date"].iloc[-1]
        ret = nxt / adj_eur - 1
        ret[(ret.isna()) & (months < last) & adj_eur.notna()] = np.nan
        out = pd.DataFrame({"t": months, "code": it["code"], "sector": it["sector"], "group": it["group"],
                            "mcap": m["mcap_local"] * f, "turn": m["turn"] * f, "ret": ret})
        if last < END:                                   # titre radié : dernier mois = rendement jusqu'au dernier cours
            k = months.searchsorted(last) - 1
            if 0 <= k < len(months):
                full = it["m"]["adj"]
                out.loc[out.index[k], "ret"] = full.dropna().iloc[-1] * fx[it["cur"]].asof(last) / adj_eur.iloc[k] - 1
        rows.append(out)
    df = pd.concat(rows, ignore_index=True)
    df["elig"] = df.mcap.between(MCAP_MIN, MCAP_MAX) & (df.turn >= TURN_MIN) & df.ret.notna()
    df["ret"] = df["ret"].clip(-0.95, 3.0)              # garde-fou contre les erreurs de cours
    return df[df.t < months[-1]]


def indices(df, key, min_n):
    e = df[df.elig]
    r = e.groupby(["t", key])["ret"].mean().unstack()
    n = e.groupby(["t", key])["ret"].size().unstack()
    keep = n.mean()[n.mean() >= min_n].index
    r = r[keep].where(n[keep] >= 3)
    bench = e.groupby("t")["ret"].mean()
    r.index = r.index + pd.offsets.MonthEnd(1)          # rendement du mois t -> daté fin du mois suivant
    bench.index = bench.index + pd.offsets.MonthEnd(1)
    return r, bench, n[keep].mean()


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)


def plot_lines(r, bench, nmean, label, path, ncols):
    cum = (1 + r.fillna(0)).cumprod() * 100
    cb = (1 + bench).cumprod() * 100
    t0 = cum.index[0] - pd.offsets.MonthEnd(1)
    cum.loc[t0] = 100; cb.loc[t0] = 100
    cum, cb = cum.sort_index(), cb.sort_index()
    yrs = len(r) / 12
    order = cum.iloc[-1].sort_values(ascending=False).index
    nrows = int(np.ceil(len(order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.5 * nrows), sharex=True, sharey=True, facecolor=SURF)
    axes = axes.ravel()
    for ax, k in zip(axes, order):
        style(ax)
        ax.plot(cb.index, cb, color=GREY, lw=1.2, ls="--")
        ax.plot(cum.index, cum[k], color=BLUE, lw=2)
        tot = cum[k].iloc[-1] / 100 - 1
        cagr = (1 + tot) ** (1 / yrs) - 1
        dd = (cum[k] / cum[k].cummax() - 1).min()
        ax.set_title(f"{FR.get(k, k)}\n{tot:+.0%} sur 5 ans · {cagr:+.1%}/an · maxDD {dd:.0%} · n≈{nmean[k]:.0f}",
                     fontsize=8.5, color=INK, loc="left")
        ax.axhline(100, color=INK2, lw=0.6)
    for ax in axes[len(order):]:
        ax.axis("off")
    btot = cb.iloc[-1] / 100 - 1
    fig.suptitle(f"Small caps UE/EEE éligibles PEA (150 M€–2 Md€, liquides) — {label}, équipondéré, en EUR, base 100\n"
                 f"bleu = le secteur / groupe, tirets gris = toutes small caps ({btot:+.0%}, "
                 f"{(1 + btot) ** (1 / yrs) - 1:+.1%}/an) · {cum.index[0]:%m/%Y} → {cum.index[-1]:%m/%Y}",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130, facecolor=SURF)
    plt.close(fig)


def plot_overlay(r, bench, label, path):
    """Toutes les courbes sur un seul graphique (échelle log, base 100), étiquetées en bout de ligne."""
    cum = (1 + r.fillna(0)).cumprod() * 100
    cb = (1 + bench).cumprod() * 100
    t0 = cum.index[0] - pd.offsets.MonthEnd(1)
    cum.loc[t0] = 100; cb.loc[t0] = 100
    cum, cb = cum.sort_index(), cb.sort_index()
    order = cum.iloc[-1].sort_values(ascending=False).index
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    styles = [(c, "-") for c in pal] + [("#8a8984", "-"), ("#8a8984", "--"), ("#8a8984", ":")]
    fig, ax = plt.subplots(figsize=(13, 7.5), facecolor=SURF)
    style(ax)
    ax.set_yscale("log")
    ends = []
    for k, (c, ls) in zip(order, styles):
        ax.plot(cum.index, cum[k], color=c, lw=2, ls=ls)
        ends.append([cum[k].iloc[-1], f"{FR.get(k, k)}  {cum[k].iloc[-1] / 100 - 1:+.0%}", c])
    ax.plot(cb.index, cb, color=INK, lw=2.4, ls="--")
    ends.append([cb.iloc[-1], f"Toutes small caps  {cb.iloc[-1] / 100 - 1:+.0%}", INK])
    ax.axhline(100, color=INK2, lw=0.8)
    # étiquettes en bout de ligne, écartées pour ne pas se chevaucher (espace log)
    ends.sort(key=lambda e: e[0])
    ly = np.log([e[0] for e in ends])
    gap = 0.045
    for i in range(1, len(ly)):
        ly[i] = max(ly[i], ly[i - 1] + gap)
    x_end = cum.index[-1]
    for (v, txt, c), y in zip(ends, np.exp(ly)):
        ax.plot([x_end, x_end + pd.Timedelta(days=25)], [v, y], color=c, lw=0.8)
        ax.text(x_end + pd.Timedelta(days=30), y, txt, color=INK, fontsize=9, va="center")
        ax.plot(x_end, v, "o", ms=4, color=c)
    ax.set_xlim(cum.index[0], x_end + pd.Timedelta(days=330))
    yt = [50, 70, 100, 150, 200, 300]
    ax.set_yticks(yt, [str(y) for y in yt])
    ax.minorticks_off()
    ax.set_title(f"Small caps UE/EEE éligibles PEA — {label}, équipondéré, en EUR, base 100 (échelle log)\n"
                 f"{cum.index[0]:%m/%Y} → {x_end:%m/%Y} · tirets noirs = toutes small caps",
                 fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURF)
    plt.close(fig)


def plot_heatmap(r, bench, label, path):
    # périodes glissantes de 12 mois finissant au dernier mois disponible
    end = r.index[-1]
    edges = [end - pd.offsets.MonthEnd(12 * i) for i in range(5, -1, -1)]
    cols, data = [], {}
    full = pd.concat([r, bench.rename("Toutes small caps")], axis=1)
    for a, b in zip(edges[:-1], edges[1:]):
        w = full[(full.index > a) & (full.index <= b)]
        cols.append(f"{(a + pd.offsets.MonthEnd(1)):%m/%y}–{b:%m/%y}")
        data[cols[-1]] = (1 + w).prod(min_count=1) - 1
    h = pd.DataFrame(data)
    yrs = len(full) / 12
    h["Annualisé 5 ans"] = (1 + full).prod() ** (1 / yrs) - 1
    h = h.sort_values("Annualisé 5 ans", ascending=False)
    h = pd.concat([h.drop("Toutes small caps"), h.loc[["Toutes small caps"]]])
    lim = 0.6
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(h) + 1.6), facecolor=SURF)
    ax.set_facecolor(SURF)
    ax.imshow(h.values.clip(-lim, lim), cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = h.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:+.0%}" if j < h.shape[1] - 1 else f"{v:+.1%}", ha="center", va="center",
                        fontsize=8.5, color=INK, fontweight="bold" if j == h.shape[1] - 1 else "normal")
    ax.set_xticks(range(h.shape[1]), h.columns, fontsize=8.5, color=INK2)
    ax.set_yticks(range(h.shape[0]), [FR.get(k, k) for k in h.index], fontsize=8.5, color=INK)
    ax.xaxis.tick_top()
    ax.axhline(len(h) - 1.5, color=INK, lw=1)
    ax.axvline(h.shape[1] - 1.5, color=INK, lw=1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"Rendements par période de 12 mois — {label}\n"
                 "small caps UE/EEE éligibles PEA, équipondéré, EUR · rouge = baisse, bleu = hausse (saturé à ±60 %)",
                 fontsize=10, color=INK, loc="right", pad=28)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURF)
    plt.close(fig)
    return h


def panel_path(years):
    return OUT / ("returns_monthly.parquet" if years == 5 else f"returns_monthly_{years}y.parquet")


def main():
    global START, BACKFILL
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=5, help="profondeur d'historique (5 par défaut)")
    ap.add_argument("--panel-only", action="store_true", help="écrit seulement le parquet mensuel, sans graphiques")
    ap.add_argument("--backfill-mcap", action="store_true",
                    help="avant le 1er nombre d'actions connu, capitalisation remontée via le cours ajusté (20 ans)")
    a = ap.parse_args()
    BACKFILL = a.backfill_mcap
    START = (END - pd.DateOffset(years=a.years) - pd.offsets.MonthEnd(1)).normalize()
    OUT.mkdir(parents=True, exist_ok=True)
    df = build_panel()
    df.to_parquet(panel_path(a.years))
    if a.panel_only:
        print(f"{panel_path(a.years)} : {df.t.min():%m/%Y} → {df.t.max():%m/%Y}")
        return
    e = df[df.elig]
    print(f"titres-mois éligibles {len(e)}, titres distincts {e.code.nunique()}, "
          f"par mois {e.groupby('t').size().min()}–{e.groupby('t').size().max()}")
    pd.set_option("display.width", 200)
    for key, label, min_n, ncols, name in [("sector", "Secteurs GICS", 5, 4, "sectors"),
                                           ("group", "Groupes d'industries GICS", 12, 5, "groups")]:
        r, bench, nmean = indices(df, key, min_n)
        plot_lines(r, bench, nmean, label, OUT / f"{name}_lines.png", ncols)
        if key == "sector":
            plot_overlay(r, bench, label, OUT / f"{name}_overlay.png")
        h = plot_heatmap(r, bench, label, OUT / f"{name}_heatmap.png")
        print(f"\n== {label} ({r.shape[1]}) ==")
        print((h * 100).round(1).assign(n=nmean.round(0)).to_string())


if __name__ == "__main__":
    main()
