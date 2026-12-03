"""Prépare les données de la webapp Nasdaq 20 -> myfiles/nasdaq20/data/

  daily.parquet      cours quotidiens (adjusted_close EODHD) des 20 leaders + QQQ (Nasdaq-100) + IXIC (Composite)
  hourly.parquet     barres 1 h (clôture, ajustée des splits) des 20 + QQQ, depuis 2020-10 (début EODHD), index UTC
  valuation.parquet  par titre et par jour : capitalisation, FCF TTM / capi, résultat net TTM / capi (inverse du PER),
                     CA TTM / capi
                     (TTM = somme des 4 derniers trimestres, rendus disponibles 45 jours après la clôture du trimestre
                     pour ne pas utiliser un chiffre pas encore publié ; ASML convertie EUR -> USD au taux FRED)
  macro.parquet      séries macro du tableau myfiles/yield_curve_vs_nasdaq.py (format long : series, date, value)
  news.parquet       news EODHD des 20 (extrait 1 200 caractères), catégorie provisoire par mots-clés
                     (remplacée par celle de Haiku quand myfiles/nasdaq20/summaries/ existe) ;
                     relevant = la société (nom ou ticker) figure dans le titre ou les 1 000 premiers caractères ;
                     is_head / head_link / n_sources = regroupement des reprises du même fait (myfiles/nasdaq20/dedup.py)

    python myfiles/nasdaq20/prepare_data.py              # reconstruit à partir des fichiers locaux
    python myfiles/nasdaq20/prepare_data.py --download   # rafraîchit d'abord cours quotidiens + 1 h des 20 et de QQQ
                                                         # chez EODHD (~130 appels) -> myfiles/nasdaq20/data/raw/
"""
import gzip
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from dedup import NAMES, add_clusters  # noqa: E402

E = Path("data/eodhd")
D = Path("myfiles/nasdaq20/data")
TICK = pd.read_csv("myfiles/nasdaq20/leaders.csv", index_col=0).index.tolist()
START = "2016-01-01"
PUB_LAG = pd.Timedelta(days=45)

CATEGORIES = {   # ordre = priorité de la règle par mots-clés
    "Résultats": r"\bearnings\b|quarter(ly)? results|\beps\b|revenue (beat|miss)|beats? estimates|misses estimates|q[1-4] results",
    "Guidance": r"guidance|outlook|forecast|expects? (revenue|sales)",
    "Analystes": r"price target|upgrade|downgrade|\brating\b|analyst|overweight|underweight|outperform",
    "Réglementation / justice": r"antitrust|lawsuit|\bsues?\b|\bsued\b|regulator|\bftc\b|\bdoj\b|\bsec\b|european commission|\bfine[ds]?\b|court|probe|class action",
    "M&A / partenariats": r"acquisition|acquire|merger|\bdeal\b|partnership|stake|takeover",
    "IA": r"\bai\b|artificial intelligence|\bllm\b|chatgpt|openai|gemini|copilot|data ?center|\bgpu",
    "Produits / techno": r"launch|unveil|iphone|chip|product|release|update|feature|cloud|software",
    "Management / gouvernance": r"\bceo\b|\bcfo\b|executive|board|resign|appoint|layoff|job cuts",
    "Rachats / dividendes": r"buyback|repurchase|dividend",
    "Supply chain / production": r"supply|tariff|shortage|factory|production|export",
    "Macro / marché": r"\bfed\b|inflation|rates?\b|stocks? (fall|rise|rally|slide)|market|nasdaq|s&p 500|dow",
}
CAT_RE = {k: re.compile(v, re.I) for k, v in CATEGORIES.items()}


RAW = D / "raw"


def download():
    """Cours quotidiens + barres 1 h fraîches des 20 leaders et de QQQ (clé EODHD_API_KEY, jamais affichée)."""
    import requests
    from dotenv import load_dotenv
    load_dotenv(".env")
    key = os.getenv("EODHD_API_KEY")
    RAW.mkdir(parents=True, exist_ok=True)
    t0 = int(pd.Timestamp("2020-10-01", tz="UTC").timestamp())
    for t in TICK + ["QQQ"]:
        for kind, url, params in (("eod", f"eod/{t}.US", {"from": "2015-01-01"}),
                                  ("1h", f"intraday/{t}.US", {"interval": "1h", "from": t0, "to": int(time.time())})):
            r = requests.get(f"https://eodhd.com/api/{url}", params={"api_token": key, "fmt": "json", **params}, timeout=120)
            r.raise_for_status()
            pd.DataFrame(r.json()).to_parquet(RAW / f"{t}_{kind}.parquet")
        print("téléchargé", t, flush=True)


def raw_or(path_local, t, kind):
    f = RAW / f"{t}_{kind}.parquet"
    return f if f.exists() else path_local


def split_factor(code, index):
    """Facteur à appliquer aux cours bruts pour les ajuster des splits postérieurs."""
    f = pd.Series(1.0, index=index)
    sp = E / "splits" / f"{code}.parquet"
    if sp.exists():
        for _, r in pd.read_parquet(sp).iterrows():
            a, b = (float(x) for x in r["split"].split("/"))
            when = pd.Timestamp(r["date"], tz=index.tz) if index.tz is not None else pd.Timestamp(r["date"])
            f[index < when] /= a / b
    return f


def eod(code):
    p = pd.read_parquet(raw_or(E / "eod" / f"{code}.parquet", code, "eod"))
    p.index = pd.to_datetime(p["date"])
    return p.sort_index()


def daily():
    out = {t: eod(t)["adjusted_close"] for t in TICK}
    q = pd.read_parquet(raw_or(D / "QQQ_eod_raw.parquet", "QQQ", "eod"))   # ETF hors univers actions EODHD
    out["QQQ"] = pd.Series(q["adjusted_close"].values, index=pd.to_datetime(q["date"]))
    ix = pd.read_parquet("myfiles/index_long/IXIC.parquet")["close"]
    ix.index = pd.to_datetime(ix.index).tz_localize(None)
    out["IXIC"] = ix
    df = pd.DataFrame(out).loc[START:].dropna(how="all")
    df.index.name = "date"
    return df


def hourly():
    out = {}
    for t in TICK + ["QQQ"]:
        fp = D / "QQQ_1h_raw.parquet" if t == "QQQ" else E / "intraday_1h" / f"{t}.parquet"
        h = pd.read_parquet(raw_or(fp, t, "1h"))
        idx = pd.to_datetime(h["timestamp"], unit="s", utc=True)
        s = pd.Series(h["close"].values, index=idx).dropna()
        s = s[~s.index.duplicated()]
        out[t] = s * split_factor(t, s.index).values
    df = pd.DataFrame(out).sort_index()
    df.index.name = "ts"
    return df


def valuation(px_daily):
    eurusd = pd.read_parquet("data/fred_extra/fx_DEXUSEU.parquet").iloc[:, 0]
    eurusd.index = pd.to_datetime(eurusd.index)
    rows = []
    for t in TICK:
        d = json.load(gzip.open(E / "fundamentals" / f"{t}.json.gz"))
        fin = d["Financials"]
        cf = pd.DataFrame(fin["Cash_Flow"]["quarterly"]).T
        inc = pd.DataFrame(fin["Income_Statement"]["quarterly"]).T
        q = pd.DataFrame({
            "fcf": pd.to_numeric(cf.get("freeCashFlow"), errors="coerce"),
            "ocf": pd.to_numeric(cf.get("totalCashFromOperatingActivities"), errors="coerce"),
            "capex": pd.to_numeric(cf.get("capitalExpenditures"), errors="coerce"),
            "rev": pd.to_numeric(inc.get("totalRevenue"), errors="coerce"),
            "ni": pd.to_numeric(inc.get("netIncome"), errors="coerce"),          # résultat net (toutes charges déduites)
            "cur": inc.get("currency_symbol"),
        })
        q.index = pd.to_datetime(q.index)
        q = q.sort_index().loc["2013":]
        q["fcf"] = q["fcf"].fillna(q["ocf"] - q["capex"].abs())
        if (q["cur"] == "EUR").any():
            fx = eurusd.reindex(q.index, method="ffill")
            for c in ("fcf", "rev", "ni"):
                q[c] = np.where(q["cur"] == "EUR", q[c] * fx, q[c])
        ttm = q[["fcf", "rev", "ni"]].rolling(4, min_periods=4).sum()
        ttm.index = ttm.index + PUB_LAG
        sh = pd.Series({pd.Timestamp(v["dateFormatted"]): float(v["shares"])
                        for v in d["outstandingShares"]["quarterly"].values()}).sort_index()
        sh.index = sh.index + PUB_LAG
        p = eod(t)
        close = p["close"] * split_factor(t, p.index)          # cours ajusté des splits (actions rétro-ajustées)
        idx = close.loc[START:].index
        cap = close.loc[START:] * sh.reindex(idx.union(sh.index)).ffill().reindex(idx)
        tt = ttm.reindex(idx.union(ttm.index)).ffill().reindex(idx)
        rows.append(pd.DataFrame({"ticker": t, "date": idx, "market_cap": cap.values,
                                  "fcf_yield": (tt["fcf"] / cap).values, "sales_yield": (tt["rev"] / cap).values,
                                  "earnings_yield": (tt["ni"] / cap).values, "ni_ttm": tt["ni"].values,
                                  "fcf_ttm": tt["fcf"].values, "rev_ttm": tt["rev"].values}))
    return pd.concat(rows, ignore_index=True)


def macro():
    def s(n):
        x = pd.read_parquet(f"data/fred_extra/{n}.parquet").iloc[:, 0]
        x.index = pd.to_datetime(x.index)
        return x.dropna()
    y10, y2, y3m = s("y10"), s("y2"), s("y3m")
    ser = {"Pente 10 ans − 2 ans": (y10 - y2).dropna(), "Pente 2 ans − 3 mois": (y2 - y3m).dropna(),
           "Taux 10 ans nominal": y10, "Taux 10 ans réel": s("real10"),
           "Spread crédit BAA − 10 ans": s("baa10y_spread"), "NFCI": s("nfci"),
           "Inflation IPC 1 an": (s("cpi_index").pct_change(12) * 100).dropna(),
           "Inflation sous-jacente 1 an": (s("cpi_core_index").pct_change(12) * 100).dropna(),
           "Règle de Sahm": s("sahm")}
    return pd.concat([pd.DataFrame({"series": k, "date": v.index, "value": v.values})
                      for k, v in ser.items()], ignore_index=True).query("date >= '2015-01-01'")


def classify(title, tags):
    """Titre d'abord (les tags EODHD, ex. EARNINGS, sont posés sur presque tout), tags en secours."""
    for text in (title or "", " ".join(tags or [])):
        for k, rx in CAT_RE.items():
            if rx.search(text):
                return k
    return "Autre"


def news():
    df = pd.read_parquet("myfiles/nasdaq20/news/all.parquet",
                         columns=["date", "title", "content", "link", "tickers", "n_symbols", "tags", "sentiment"])
    df["content"] = df["content"].fillna("").str.slice(0, 1200)
    df["polarity"] = df["sentiment"].map(lambda s: (json.loads(s) or {}).get("polarity") if s else None)
    df["category"] = [classify(t, list(g) if g is not None else []) for t, g in zip(df.title, df.tags)]
    df["tags"] = df["tags"].map(lambda g: ", ".join(list(g)[:8]) if g is not None else "")
    df = df.drop(columns="sentiment").explode("tickers").rename(columns={"tickers": "ticker"}).reset_index(drop=True)
    rel = []
    for t, g in df.groupby("ticker"):
        rx = re.compile("|".join([re.escape(w) for w in NAMES[t].split() if len(w) > 3] + [rf"\b{t}\b"]), re.I)
        rel.append(pd.Series([bool(rx.search(a or "") or rx.search((b or "")[:1000])) for a, b in zip(g.title, g.content)],
                             index=g.index))
    df["relevant"] = pd.concat(rel).reindex(df.index)
    cl = add_clusters(df[df.relevant])[["head_link", "n_sources", "is_head"]]
    df = df.join(cl)
    df["head_link"] = df["head_link"].fillna(df["link"])
    df["n_sources"] = df["n_sources"].fillna(1).astype(int)
    df["is_head"] = df["is_head"].fillna(True).astype(bool)
    return df

if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True)
    if "--download" in sys.argv:
        download()
    dd = daily()
    dd.to_parquet(D / "daily.parquet")
    print("daily", dd.shape, dd.index[[0, -1]].tolist())
    hh = hourly()
    hh.to_parquet(D / "hourly.parquet")
    print("hourly", hh.shape, hh.index[[0, -1]].tolist())
    v = valuation(dd)
    v.to_parquet(D / "valuation.parquet")
    print(v.groupby("ticker")[["fcf_yield", "earnings_yield", "sales_yield"]].last().round(3).to_string())
    m = macro()
    m.to_parquet(D / "macro.parquet")
    print("macro", m.groupby("series").date.max().to_dict())
    n = news()
    n.to_parquet(D / "news.parquet")
    print("news", len(n), "pertinentes", int(n.relevant.sum()), "uniques pertinentes", int((n.relevant & n.is_head).sum()))
    print(n.category.value_counts().to_dict())
