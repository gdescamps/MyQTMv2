"""Webapp Nasdaq 20 leaders : cours (base 100) vs Nasdaq, valorisation FCF/capi et CA/capi, macro US, news
par catégorie sur la timeline, unité de temps heure / jour / semaine / mois.

Données : myfiles/nasdaq20/prepare_data.py (-> myfiles/nasdaq20/data/) ; résumés Haiku facultatifs :
myfiles/nasdaq20/summarize_news.py (-> myfiles/nasdaq20/haiku/<TICKER>.jsonl : news filtrées,
fusionnées, traduites en français, catégorisées, avec une note de sentiment).

    PYTHONPATH=. python myfiles/nasdaq20/webapp.py          # http://127.0.0.1:8090
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from nicegui import ui

D = Path("myfiles/nasdaq20/data")
HAIKU = Path("myfiles/nasdaq20/haiku")
NY = "America/New_York"
LEADERS = pd.read_csv("myfiles/nasdaq20/leaders.csv", index_col=0)
TICK = LEADERS.index.tolist()
DAILY = pd.read_parquet(D / "daily.parquet")
HOURLY = pd.read_parquet(D / "hourly.parquet")
HOURLY.index = HOURLY.index.tz_convert(NY).tz_localize(None)          # heure de New York, naïve
VAL = pd.read_parquet(D / "valuation.parquet")
MACRO = pd.read_parquet(D / "macro.parquet")
MACRO_NAMES = list(dict.fromkeys(MACRO.series))
MACRO_THR = {"NFCI": 0.5, "Inflation IPC 1 an": 7.0, "Règle de Sahm": 0.5, "Pente 10 ans − 2 ans": 0.0,
             "Pente 2 ans − 3 mois": 0.0}
INDEX = {"QQQ": "Nasdaq-100 (QQQ)", "IXIC": "Nasdaq Composite"}
HOURLY_START = HOURLY.index[0]
# périodes proposées (fin = dernière séance) et unité de temps choisie automatiquement pour chacune
PERIODS = {"1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3), "6M": pd.DateOffset(months=6),
           "1Y": pd.DateOffset(years=1), "2Y": pd.DateOffset(years=2), "5Y": pd.DateOffset(years=5),
           "10Y": pd.DateOffset(years=10)}
AUTO_UNIT = {"1M": "Heure", "3M": "Jour", "6M": "Jour", "1Y": "Jour", "2Y": "Semaine", "5Y": "Semaine", "10Y": "Mois"}
UNITS = {"Heure": None, "Jour": None, "Semaine": "W-FRI", "Mois": "ME"}
CATS = ["Résultats", "Guidance", "Analystes", "Produits / techno", "IA", "Réglementation / justice",
        "M&A / partenariats", "Management / gouvernance", "Macro / marché", "Rachats / dividendes",
        "Supply chain / production", "Autre"]
CAT_COLOR = dict(zip(CATS, ["#2a7de1", "#9467bd", "#e08a2c", "#1b9e77", "#d62f9b", "#d1495b", "#17becf",
                            "#8c564b", "#7f7f7f", "#bcbd22", "#ff7f0e", "#b0b0b0"]))
PALETTE = ["#2a7de1", "#e08a2c", "#1b9e77", "#d1495b", "#9467bd", "#8c564b", "#d62f9b", "#17becf"]
INK, GRID = "#222", "#e6e6e6"


def haiku_items(ticker, n):
    """News traitées par Haiku (myfiles/nasdaq20/summarize_news.py) : pour chaque jour traité, les news d'origine
    envoyées sont remplacées par les news retenues et fusionnées (titre et résumé en français, catégorie, sentiment).
    Renvoie (jours NY traités, DataFrame des news fusionnées au format de news_of)."""
    f = HAIKU / f"{ticker}.jsonl"
    if not f.exists():
        return set(), None
    days, items = set(), []
    for row in map(json.loads, f.read_text().splitlines()):
        days.add(row["day"])
        for it in row["items"]:
            items.append(dict(it, ticker=row["ticker"]))
    if not items:
        return days, None
    orig = n.set_index("link")
    rows = []
    for it in items:
        links = [x for x in it["links"] if x in orig.index]
        if not links:
            continue
        src = orig.loc[links]
        rows.append({"ticker": ticker, "date": src["date"].min(), "title": it["titre"], "content": it.get("resume", ""),
                     "link": links[0], "category": it["cat"], "score": float(it["sentiment"]),
                     "n_sources": int(src["n_sources"].sum()), "n_merged": len(links), "relevant": True,
                     "is_head": True, "haiku": True, "n_symbols": int(src["n_symbols"].min()), "tags": ""})
    return days, pd.DataFrame(rows)


@lru_cache(maxsize=24)
def news_of(ticker):
    """News d'un titre. Jours traités par Haiku : seules les news retenues, fusionnées et traduites (score =
    sentiment -3..+3, effet attendu sur le cours) ; autres jours : news brutes EODHD (catégorie par mots-clés).
    impact = |score|, sens = signe. reaction = rendement du titre − rendement de QQQ sur la séance où la news peut
    jouer (publiée après 16:00 ou hors jour ouvré -> séance suivante), en %."""
    n = pd.read_parquet(D / "news.parquet", filters=[("ticker", "==", ticker)])
    n["score"], n["haiku"], n["n_merged"] = np.nan, False, 1
    days, items = haiku_items(ticker, n)
    if days:   # jour traité par Haiku : on ne garde que ses news filtrées et fusionnées (y c. au-delà de MAX_NEWS)
        n = n[~n["date"].dt.tz_convert(NY).dt.strftime("%Y-%m-%d").isin(days)]
    if items is not None and len(items):
        n = pd.concat([n, items], ignore_index=True)
    n["ts"] = n["date"].dt.tz_convert(NY).dt.tz_localize(None)
    n["impact"], n["sens"] = n["score"].abs(), np.sign(n["score"])
    # séance de réaction : clôture du jour si publiée avant 16:00 un jour de bourse, sinon séance suivante
    sess = DAILY.index
    when = n["ts"] - pd.Timedelta(hours=16)                 # avant 16:00 -> même jour, après -> jour suivant
    pos = np.searchsorted(sess.values, (when.dt.normalize() + pd.Timedelta(days=1)).values - np.timedelta64(1, "ns"))
    pos = np.clip(pos, 1, len(sess) - 1)
    rel = DAILY[ticker].ffill().values
    q = DAILY["QQQ"].ffill().values
    r = (rel[pos] / rel[pos - 1] - 1) - (q[pos] / q[pos - 1] - 1)
    n["reaction"] = np.where(n["ts"] < sess[-1] + pd.Timedelta(hours=16), r * 100, np.nan)
    n["session"] = sess[pos]
    return n.sort_values("ts")


def visible_news(n, st):
    n = n[n.category.isin(st["cats"])]
    if st["only_relevant"]:
        n = n[n.relevant]
    if st["hide_dups"]:
        n = n[n.is_head]
    if st["only_haiku"]:
        n = n[n.haiku]
    if st["min_impact"] > 0:
        n = n[n.impact >= st["min_impact"]]
    return n


def bucket(ts, unit):
    """Début de l'intervalle d'agrégation d'un horodatage (New York)."""
    if unit == "Heure":
        return ts.dt.floor("h")
    if unit == "Jour":
        return ts.dt.normalize()
    if unit == "Semaine":
        return (ts.dt.normalize() + pd.to_timedelta((4 - ts.dt.weekday) % 7, unit="D"))   # vendredi de la semaine
    return ts.dt.to_period("M").dt.to_timestamp("M")                                      # fin de mois


def direction_color(v):
    """Bleu = haussier, rouge = baissier, gris = neutre ou pas encore noté par Haiku."""
    return "#2a7de1" if v == v and v > 0 else "#d1495b" if v == v and v < 0 else "#a0a0a0"


def snap(ts, unit, idx):
    """Barre de cours (index idx, trié) sur laquelle une news peut jouer : horaire = barre en cours ou ouverture
    suivante si hors séance ; jour = séance du jour si publiée avant 16:00, sinon séance suivante ;
    semaine / mois = période qui la contient."""
    if unit == "Heure":
        key = ts - pd.Timedelta(hours=1)                 # barres horodatées à leur début (09:30 = 09:30-10:30)
    elif unit == "Jour":
        key = (ts - pd.Timedelta(hours=16)).dt.normalize() + pd.Timedelta(days=1)
    else:
        key = bucket(ts, unit)
    pos = np.clip(np.searchsorted(idx.values, key.values), 0, len(idx) - 1)
    return pd.DatetimeIndex(idx[pos])


def bar_index(unit):
    if unit == "Heure":
        return HOURLY.index
    return DAILY.index if unit == "Jour" else DAILY.resample(UNITS[unit]).last().index


def prices(cols, start, end, unit):
    if unit == "Heure":
        p = HOURLY[[c for c in cols if c in HOURLY]].loc[start:end + pd.Timedelta(days=1)]
    else:
        p = DAILY[cols].loc[start:end]
        if UNITS[unit]:
            p = p.resample(UNITS[unit]).last()
    p = p.dropna(how="all").ffill()
    return p / p.bfill().iloc[0] * 100


def resample_daily(s, unit):
    if unit == "Heure":            # série quotidienne posée à la clôture (16:00), sinon masquée par la coupure de nuit
        return s.set_axis(s.index + pd.Timedelta(hours=16))
    return s.resample(UNITS[unit]).last() if UNITS.get(unit) else s


METRIC_COLORS = ["#6a1b9a", "#2e8b57", "#6a5acd", "#a0522d", "#c71585", "#008b8b", "#808000", "#696969",
                 "#cd5c5c", "#4b0082", "#d2691e"]   # distinctes de PALETTE (réservée aux cours)
DEFAULT_VISIBLE = {"FCF / capi", "Résultat net / capi"}
# ratios avec une échelle graduée visible, à gauche ; les séries macro gardent une échelle invisible (valeur au
# survol) ; l'axe des cours (base 100) est gradué à droite en progression depuis le début de la période
AXIS_STEP = 0.058                     # largeur (fraction du graphique) réservée à chaque échelle affichée à gauche
# unité des échelles de gauche (les autres séries macro sont sans unité : NFCI, règle de Sahm)
METRIC_UNIT = {"FCF / capi": " %", "Résultat net / capi": " %", "Pente 10 ans − 2 ans": " pt", "Pente 2 ans − 3 mois": " pt",
               "Taux 10 ans nominal": " %", "Taux 10 ans réel": " %", "Spread crédit BAA − 10 ans": " pt",
               "Inflation IPC 1 an": " %", "Inflation sous-jacente 1 an": " %"}
PERF_TICKS = [-90, -75, -50, -40, -30, -20, -10, -5, 0, 5, 10, 20, 30, 40, 50, 75, 100, 150, 200, 300, 400, 500,
              750, 1000, 1500, 2000, 3000, 5000, 10000]


def fr_pct(v, fmt="+.1f"):
    return format(v, fmt).replace(".", ",") + " %"


def perf_axis(p, log):
    """Graduations de l'axe des cours (base 100) exprimées en progression depuis le début de la période : valeurs
    rondes de PERF_TICKS, 0 % d'abord, puis les plus proches de 0, en gardant un écart minimal (≈ 8 graduations)."""
    lo, hi = float(p.min().min()), float(p.max().max())
    pos = (lambda v: np.log10(100 + v)) if log else (lambda v: 100 + v)
    gap = (pos(hi - 100) - pos(lo - 100)) / 8
    vals = []
    for v in sorted((t for t in PERF_TICKS if lo - 100 <= t <= hi - 100), key=abs):
        if all(abs(pos(v) - pos(w)) >= gap for w in vals):
            vals.append(v)
    vals = sorted(vals) or [0]
    return [100 + v for v in vals], ["0 %" if v == 0 else fr_pct(v, "+.0f") for v in vals]


def perf_labels(fig, p, series, log):
    """Étiquette à droite du bout de chaque courbe : performance sur la période et rendement annualisé."""
    rng = np.log10(float(p.max().max()) / float(p.min().min())) or 1.0
    ends = []
    for col, name, color in series:
        y = p[col].dropna()
        if len(y) < 2:
            continue
        total = y.iloc[-1] / y.iloc[0] - 1
        days = (y.index[-1] - y.index[0]).total_seconds() / 86400
        cagr = (1 + total) ** (365.25 / days) - 1 if days > 0 and total > -1 else np.nan
        ends.append([y.iloc[-1], name, color, total, cagr, days])
    ends.sort(key=lambda e: e[0])
    for k, (last, name, color, total, cagr, days) in enumerate(ends):
        shift = 0
        if len(ends) == 2 and abs(np.log10(ends[1][0] / ends[0][0])) < 0.08 * rng:   # étiquettes trop proches
            shift = -16 if k == 0 else 16
        an = "" if cagr != cagr else f"{fr_pct(cagr * 100)}/an" + (" annualisé" if days < 360 else "")
        fig.add_annotation(xref="paper", x=1, xanchor="left", xshift=50, yref="y", yshift=shift, showarrow=False,
                           y=np.log10(last) if log else last, align="left", font=dict(size=12, color=color),
                           text=f"<b>{name} {fr_pct(total * 100)}</b><br><span style='font-size:11px'>{an}</span>")


def build_figure(st):
    """Un seul graphique : cours (axe principal, base 100, log au choix), chaque autre métrique sur sa propre
    échelle verticale invisible (valeur au survol), pastilles de news sur une bande en bas. La légende rend
    chaque métrique visible / invisible ; uirevision conserve ce choix d'un rafraîchissement à l'autre."""
    sel, unit, start, end = st["tickers"], st["unit"], st["start"], st["end"]
    idx = st["index"] if not (unit == "Heure" and st["index"] == "IXIC") else "QQQ"     # "none" = pas d'indice
    fig = go.Figure()
    # cours en base 100 ; l'échelle de droite les affiche en progression depuis le début de la période (0 %)
    layout = dict(yaxis=dict(domain=[0.1, 1], side="right", showgrid=True, gridcolor=GRID, zeroline=False))
    shown = st.get("vis", {})            # visibilité choisie dans la légende (nom de trace -> bool)

    def is_vis(name, default=True):
        return shown.get(name, default)
    p = prices(sel + ([idx] if idx in INDEX else []), start, end, unit)
    series = []
    for k, t in enumerate(sel):
        if t in p:
            fig.add_trace(go.Scatter(x=p.index, y=p[t], name=t, uid=t, mode="lines", line=dict(width=1.8, color=PALETTE[k % 8]),
                                     visible=True if is_vis(t) else "legendonly",
                                     legendgroup="cours", legendgrouptitle_text="Cours", customdata=p[t] - 100,
                                     hovertemplate=f"{t} %{{customdata:+.1f}} %<extra></extra>"))
            series.append((t, t, PALETTE[k % 8]))
    if idx in p:
        fig.add_trace(go.Scatter(x=p.index, y=p[idx], name=INDEX[idx], uid="index", mode="lines", legendgroup="cours",
                                 visible=True if is_vis(INDEX[idx]) else "legendonly",
                                 line=dict(width=2.4, color=INK, dash="dot"), customdata=p[idx] - 100,
                                 hovertemplate=f"{INDEX[idx]} %{{customdata:+.1f}} %<extra></extra>"))
        series.append((idx, "QQQ" if idx == "QQQ" else "Composite", INK))
    if len(p):
        tv, tt = perf_axis(p, st["log"])
        layout["yaxis"].update(tickvals=tv, ticktext=tt, type="log" if st["log"] else "linear")
        fig.add_shape(type="line", xref="x domain", x0=0, x1=1, yref="y", y0=100, y1=100,
                      line=dict(color="#888", width=1.2, dash="dash"))
        perf_labels(fig, p, series, st["log"])

    # métriques superposées : une échelle propre (invisible) par métrique, partagée entre les titres sélectionnés
    metrics = []
    for col, name in (("fcf_yield", "FCF / capi"), ("earnings_yield", "Résultat net / capi")):
        for t in sel:
            v = VAL[VAL.ticker == t].set_index("date")[col].loc[start:end] * 100
            metrics.append((name, f"{name} {t}" if len(sel) > 1 else name, resample_daily(v, unit), "%", "valorisation", None))
    for m in MACRO_NAMES:
        s = MACRO[MACRO.series == m].set_index("date")["value"].loc[pd.Timestamp(start) - pd.Timedelta(days=40):end]
        metrics.append((m, m, resample_daily(s, unit) if unit == "Heure" else s, "", "macro US", MACRO_THR.get(m)))
    # chaque métrique a sa propre échelle ; celles des métriques affichées sont graduées à gauche, côte à côte
    axes, vis_axes = {}, []
    for key, label, s, u, group, thr in metrics:
        if key not in axes:
            axes[key] = f"y{len(axes) + 3}"
        ya = axes[key]
        color = METRIC_COLORS[list(axes).index(key) % len(METRIC_COLORS)]
        on = is_vis(label, key in DEFAULT_VISIBLE)
        if on and key not in vis_axes:
            vis_axes.append(key)
        vis = True if on else "legendonly"
        dash = None if label == key or label.endswith(sel[0]) else "dot"
        fig.add_trace(go.Scatter(x=s.index, y=s, name=label, uid=label, yaxis=ya, mode="lines", visible=vis,
                                 line=dict(width=1.3, color=color, shape="hv", dash=dash), legendgroup=label,
                                 legendgrouptitle_text=None, hovertemplate=f"{label} %{{y:.2f}}{u}<extra></extra>"))
        if thr is not None and len(s):               # seuil, dans le même groupe de légende (masqué avec la série)
            fig.add_trace(go.Scatter(x=[s.index[0], pd.Timestamp(end) + pd.Timedelta(days=1)], y=[thr, thr], yaxis=ya,
                                     mode="lines", visible=vis, legendgroup=label, showlegend=False, uid=f"{label} seuil",
                                     line=dict(width=1, color=color, dash="dash"), hoverinfo="skip"))
    x0 = AXIS_STEP * len(vis_axes)
    layout["xaxis"] = dict(domain=[x0, 1])
    for key, ya in axes.items():
        ax = dict(overlaying="y", side="left", visible=False, autorange=True)
        if key in vis_axes:
            color = METRIC_COLORS[list(axes).index(key) % len(METRIC_COLORS)]
            ax.update(visible=True, anchor="free", position=x0 - AXIS_STEP * vis_axes.index(key),
                      ticksuffix=METRIC_UNIT.get(key, ""), tickformat=".2~f", zeroline=False, showgrid=False,
                      tickfont=dict(color=color, size=10), title=dict(text=key, font=dict(size=10, color=color), standoff=2))
        layout["yaxis" + ya[1:]] = ax

    # bande des news (bas du graphique) + pression des news (barres, échelle propre)
    if st["show_news"] and sel:
        layout["yaxis2"] = dict(domain=[0, 0.07], visible=False, range=[-1, 1.8], fixedrange=True)
        t0 = sel[0]
        n = news_of(t0)
        n = n[(n.ts >= pd.Timestamp(start)) & (n.ts < pd.Timestamp(end) + pd.Timedelta(days=1))]
        n = visible_news(n, st)
        bars = p[t0].dropna().index if t0 in p else p.index
        if len(n) and len(bars):
            # une pastille par barre de cours : la news est rattachée à la 1re barre où le cours peut réagir (hors séance
            # -> ouverture suivante) ; couleur = sens du score net Haiku (ou catégorie) ; taille = somme des |scores|
            n = n.assign(b=snap(n.ts, unit, bars), w=n.impact.fillna(1).clip(lower=0.25),
                         label=[(("▲" if sc > 0 else "▼") * int(abs(sc)) if sc == sc and sc != 0 else "") + f" {t[:90]}"
                                for sc, t in zip(n.score, n.title)])
            n = n.sort_values(["impact", "n_sources"], na_position="first")
            agg = n.groupby("b").agg(
                nb=("title", "size"), w=("w", "sum"), net=("score", "sum"), cat=("category", lambda c: c.value_counts().index[0]),
                titles=("label", lambda s: "<br>".join(s.tail(3))))
            fig.add_trace(go.Scatter(
                x=agg.index, y=[0] * len(agg), yaxis="y2", mode="markers", name=f"News {t0}", uid="news",
                legendgroup="news", legendgrouptitle_text="News",
                marker=dict(size=(4 + agg.w.clip(upper=100) ** 0.5 * 1.6),
                            color=(agg["cat"].map(CAT_COLOR).fillna("#999") if st["color_by"] == "cat" else agg["net"].map(direction_color)),
                            opacity=0.8, line=dict(width=0.6, color="white")),
                customdata=agg[["nb", "titles", "net"]].values,
                hovertemplate="<b>%{customdata[0]} news</b>, sentiment %{customdata[2]:+.0f}<br>%{customdata[1]}<extra></extra>"))
            layout[f"yaxis{len(axes) + 3}"] = dict(overlaying="y", visible=False, autorange=True)
            fig.add_trace(go.Bar(x=agg.index, y=agg.net, yaxis=f"y{len(axes) + 3}", name="Pression des news (Σ sentiments)",
                                 uid="pression", visible="legendonly", legendgroup="news", opacity=0.35,
                                 marker_color=agg.net.map(direction_color), hovertemplate="score net %{y:+.0f}<extra></extra>"))
    else:
        layout["yaxis"]["domain"] = [0, 1]

    breaks = [dict(bounds=["sat", "mon"])]
    if unit == "Heure":
        breaks.append(dict(bounds=[16.5, 9], pattern="hour"))
    fig.update_layout(**layout)
    fig.update_xaxes(rangebreaks=breaks if unit in ("Heure", "Jour") else None, gridcolor=GRID, showspikes=True,
                     spikemode="across", spikethickness=1, spikecolor="#999",
                     range=[pd.Timestamp(start), pd.Timestamp(end) + (pd.Timedelta(hours=23) if unit == "Heure" else pd.Timedelta(0))])
    # uirevision : la légende (métriques visibles) est conservée ; le zoom a son propre jeton, renouvelé par le
    # bouton « Réinitialiser le zoom » et à chaque changement de période / unité / titres
    zoom = f"zoom-{st['period']}-{unit}-{','.join(sel)}-{st['zoom_rev']}"
    fig.update_xaxes(uirevision=zoom)
    fig.update_yaxes(uirevision=zoom)
    fig.update_layout(height=720, margin=dict(l=40, r=200, t=10, b=30), plot_bgcolor="white", paper_bgcolor="white",
                      hovermode="x unified", uirevision="metrics", hoverlabel=dict(namelength=-1),
                      legend=dict(orientation="h", y=-0.06, x=0, yanchor="top", font=dict(size=11), groupclick="toggleitem"),
                      font=dict(family="Inter, system-ui, sans-serif", size=12, color=INK))
    return fig


def news_table(st, focus=None):
    """News du 1er titre (ou de tous les titres sélectionnés) dans la fenêtre ou l'intervalle cliqué."""
    frames = [news_of(t).assign(ticker=t) for t in st["tickers"][:1 if st["news_first_only"] else None]]
    if not frames:
        return pd.DataFrame()
    n = pd.concat(frames)
    if focus is not None:
        bars = snap(n.ts, st["unit"], bar_index(st["unit"]))
        n = n[bars == pd.Timestamp(focus)]
    else:
        n = n[(n.ts >= pd.Timestamp(st["start"])) & (n.ts < pd.Timestamp(st["end"]) + pd.Timedelta(days=1))]
    n = visible_news(n, st)
    return n.sort_values(["impact", "ts"] if st["sort_impact"] else "ts", ascending=False, na_position="last")


@ui.page("/")
def index_page(tickers: str = "NVDA", period: str = "1Y", unit: str = None, index: str = "QQQ"):
    """Paramètres d'URL facultatifs : /?tickers=NVDA,AAPL&period=1M (unité automatique, ou &unit=Jour pour forcer)"""
    period = period if period in PERIODS else "1Y"
    last = max(DAILY.index[-1], HOURLY.index[-1].normalize())
    st = {"tickers": [t for t in tickers.split(",") if t in TICK][:1] or ["NVDA"],
          "index": index if index in INDEX or index == "none" else "QQQ",
          "period": period, "unit": unit if unit in UNITS else AUTO_UNIT[period],
          "start": (last - PERIODS[period]).date(), "end": last.date(),
          "cats": list(CATS), "show_news": True, "only_haiku": False, "min_impact": 0, "news_first_only": True,
          "only_relevant": True, "hide_dups": True, "sort_impact": False, "color_by": "dir",
          "log": True, "zoom_rev": 0, "vis": {}, "names": []}
    ui.add_head_html("<style>body{background:#fafafa} .q-chip{font-size:11px}</style>")

    with ui.header().classes("bg-white text-black shadow-sm items-center"):
        ui.label("Nasdaq 20 leaders").classes("text-lg font-semibold")
        ui.label("cours · valorisation · macro · news").classes("text-sm text-gray-500")

    with ui.left_drawer(value=True).classes("bg-white").props("width=320 bordered"):
        ui.label("Titre").classes("font-semibold")
        tsel = ui.select({t: f"{t} — {LEADERS.loc[t, 'name']}" for t in TICK}, value=st["tickers"][0]) \
            .props("dense outlined").classes("w-full")
        isel = ui.select({"none": "Aucun", **INDEX}, value=st["index"], label="Nasdaq en parallèle") \
            .props("dense outlined").classes("w-full")
        ui.separator()
        ui.label("Période").classes("font-semibold")
        psel = ui.toggle(list(PERIODS), value=st["period"]).props("dense spread no-caps").classes("w-full")
        ui.label("Unité de temps").classes("font-semibold")
        usel = ui.toggle(list(UNITS), value=st["unit"]).props("dense spread no-caps").classes("w-full")
        uinfo = ui.label("Ajustée automatiquement à la période, modifiable.").classes("text-xs text-gray-500")
        ui.separator()
        ui.label("Panneaux").classes("font-semibold")
        lsw = ui.switch("Cours en échelle log", value=st["log"])
        ui.label("Toutes les métriques sont sur le graphique : cliquer sur la légende pour les afficher ou les "
                 "masquer (double-clic = isoler).").classes("text-xs text-gray-500")
        ui.separator()
        ui.label("News").classes("font-semibold")
        nsw = ui.switch("Bande des news sous les cours", value=st["show_news"])
        csel = ui.select(CATS, multiple=True, value=st["cats"], label="Catégories (couleur des bulles)") \
            .props("use-chips dense outlined").classes("w-full")
        with ui.row().classes("gap-1"):
            for c in CATS:
                ui.label(c).classes("text-xs px-2 rounded text-white").style(f"background:{CAT_COLOR[c]}")
        rsw = ui.switch("Seulement les news qui nomment la société", value=st["only_relevant"])
        dsw = ui.switch("Masquer les doublons (reprises)", value=st["hide_dups"])
        hsw = ui.switch("Seulement les news traitées par Haiku", value=st["only_haiku"])
        isl = ui.select({0: "tous", 1: "≥ 1 (< 1 %)", 2: "≥ 2 (1 à 3 %)", 3: "3 (> 3 %)"}, value=0,
                        label="Sentiment : force minimale |note| (Haiku)").props("dense outlined").classes("w-full")
        csw = ui.toggle({"dir": "Couleur : haussier / baissier", "cat": "catégorie"}, value=st["color_by"]) \
            .props("dense no-caps size=sm")
        osw = ui.switch("Trier la table par force du sentiment", value=st["sort_impact"])
        ui.label("Jours traités par Haiku : news filtrées, similaires fusionnées, traduites en français, sentiment de "
                 "−3 (▼▼▼ très négatif) à +3 (▲▲▲ très positif) ; |note| 1 < 1 % · 2 de 1 à 3 % · 3 > 3 % d'effet "
                 "attendu. Autres jours : news brutes en anglais, catégories par mots-clés. Réaction = titre − QQQ sur "
                 "la séance qui suit la news.").classes("text-xs text-gray-500")

    with ui.row().classes("w-full items-center"):
        ui.label("Glisser sur le graphique pour zoomer sur une plage.").classes("text-xs text-gray-500")
        ui.space()
        ui.button("Réinitialiser le zoom", icon="zoom_out_map", on_click=lambda: reset_zoom()) \
            .props("outline dense no-caps size=sm")
    plot = ui.plotly({"data": [], "layout": {}}).classes("w-full")
    with ui.card().classes("w-full"):
        with ui.row().classes("items-center w-full"):
            ntitle = ui.label().classes("font-semibold")
            ui.space()
            reset = ui.button("Toute la période", on_click=lambda: refresh_news(None)).props("flat dense no-caps size=sm")
        cols = [{"name": "ts", "label": "Date (NY)", "field": "ts", "align": "left", "sortable": True, "style": "white-space:nowrap"},
                {"name": "ticker", "label": "", "field": "ticker", "align": "left"},
                {"name": "category", "label": "Catégorie", "field": "category", "align": "left", "sortable": True},
                {"name": "impact", "label": "Sentiment", "field": "score", "align": "left", "sortable": True},
                {"name": "src", "label": "Sources", "field": "src", "align": "right", "sortable": True},
                {"name": "reaction", "label": "Réaction vs QQQ", "field": "reaction", "align": "right", "sortable": True},
                {"name": "title", "label": "Titre", "field": "title", "align": "left"}]
        table = ui.table(columns=cols, rows=[], row_key="link", pagination=25).classes("w-full").props("dense flat wrap-cells")
        table.add_slot("body-cell-title", r'''
            <q-td :props="props"><a :href="props.row.link" target="_blank" class="text-blue-800">{{ props.row.title }}</a>
            <div class="text-xs text-gray-500" style="white-space:normal">{{ props.row.excerpt }}</div></q-td>''')
        table.add_slot("body-cell-impact", r'''
            <q-td :props="props"><span :style="{color: props.row.sens > 0 ? '#2a7de1' : props.row.sens < 0 ? '#d1495b' : '#555'}"
            style="letter-spacing:2px">{{ props.row.impact_txt }}</span></q-td>''')
        table.add_slot("body-cell-reaction", r'''
            <q-td :props="props"><span :style="{color: props.row.reaction > 0 ? '#2a7de1' : props.row.reaction < 0 ? '#d1495b' : '#555'}">
            {{ props.row.reaction_txt }}</span></q-td>''')
        table.add_slot("body-cell-category", r'''
            <q-td :props="props"><q-badge :style="{background: props.row.color}">{{ props.row.category }}</q-badge></q-td>''')

    def read_controls():
        st.update(tickers=[tsel.value] if tsel.value else [], index=isel.value, unit=usel.value,
                  show_news=nsw.value, only_haiku=hsw.value, cats=list(csel.value or []),
                  min_impact=isl.value, only_relevant=rsw.value, hide_dups=dsw.value, sort_impact=osw.value,
                  color_by=csw.value, log=lsw.value)
        st["period"] = psel.value
        st["start"] = (pd.Timestamp(st["end"]) - PERIODS[st["period"]]).date()
        msg = "Ajustée automatiquement à la période, modifiable."
        if st["unit"] == "Heure":
            if pd.Timestamp(st["end"]) - pd.Timestamp(st["start"]) > pd.Timedelta(days=92):
                st["start"] = (pd.Timestamp(st["end"]) - pd.Timedelta(days=92)).date()
                msg = "Vue horaire limitée aux 3 derniers mois."
            if st["index"] == "IXIC":
                msg += " Composite non disponible en horaire : QQQ."
        uinfo.text = msg

    def refresh_news(focus):
        n = news_table(st, focus)
        what = f"{st['tickers'][0]}" if st["tickers"] else "—"
        where = (pd.Timestamp(focus).strftime("%d/%m/%Y %H:%M" if st["unit"] == "Heure" else "%d/%m/%Y")
                 if focus is not None else f"{pd.Timestamp(st['start']):%d/%m/%Y} → {pd.Timestamp(st['end']):%d/%m/%Y}")
        ntitle.text = f"News {what} · {where} · {len(n)} articles"
        reset.visible = focus is not None
        rows = [{"ts": r.ts.strftime("%Y-%m-%d %H:%M"), "ticker": r.ticker, "category": r.category,
                 "color": CAT_COLOR.get(r.category, "#999"), "title": r.title, "link": r.link,
                 "impact": None if r.impact != r.impact else int(r.impact), "sens": 0 if r.sens != r.sens else int(r.sens),
                 "score": None if r.score != r.score else int(r.score),
                 "impact_txt": "—" if r.score != r.score else ("·" if r.score == 0 else ("▲" if r.score > 0 else "▼") * int(abs(r.score))),
                 "src": int(r.n_sources) if r.n_merged == 1 else f"{int(r.n_sources)} ({int(r.n_merged)} fusionnées)", "reaction": None if r.reaction != r.reaction else round(float(r.reaction), 2),
                 "reaction_txt": "" if r.reaction != r.reaction else f"{r.reaction:+.1f} %",
                 "excerpt": (r.content or "")[:260]} for r in n.head(500).itertuples()]
        table.rows = rows
        table.update()

    def refresh(*_):
        read_controls()
        if not st["tickers"]:
            return
        redraw()
        refresh_news(None)

    def redraw():
        fig = build_figure(st)
        st["names"] = [t.name if t.showlegend is not False else None for t in fig.data]
        plot.figure = json.loads(fig.to_json())   # Timestamp -> ISO (orjson de NiceGUI)
        plot.update()

    def on_restyle(e):
        """Clic (ou double-clic) dans la légende : mémorise les courbes affichées et redessine pour que les échelles
        de gauche suivent les métriques visibles. args = [{"visible": valeur ou liste}, [index des courbes]]."""
        args = e.args if isinstance(e.args, list) else []
        if len(args) < 2 or not isinstance(args[0], dict) or "visible" not in args[0]:
            return
        vis, idxs = args[0]["visible"], args[1]
        idxs = idxs if isinstance(idxs, list) else [idxs]
        vals = vis if isinstance(vis, list) else [vis] * len(idxs)
        for i, v in zip(idxs, vals):
            if isinstance(i, int) and i < len(st["names"]) and st["names"][i]:
                st["vis"][st["names"][i]] = v is True
        redraw()

    def on_period(e):
        unit = AUTO_UNIT[e.value]
        if usel.value != unit:
            usel.value = unit                # déclenche refresh via usel
        else:
            refresh()

    def reset_zoom():
        """Revient à la période entière (zoom par sélection annulé), garde les métriques affichées."""
        st["zoom_rev"] += 1
        refresh()

    def on_click(e):
        pts = (e.args or {}).get("points") or []
        if pts:
            refresh_news(pts[0].get("x"))

    plot.on("plotly_click", on_click)
    plot.on("plotly_restyle", on_restyle)
    for w in (tsel, isel, usel, nsw, hsw, csel, isl, rsw, dsw, osw, csw, lsw):
        w.on_value_change(refresh)
    psel.on_value_change(on_period)
    refresh()


if __name__ in {"__main__", "__mp_main__"}:
    import os
    ui.run(host=os.getenv("NASDAQ20_HOST", "127.0.0.1"), port=int(os.getenv("NASDAQ20_PORT", "8090")),
           title="Nasdaq 20", reload=False, show=False)
