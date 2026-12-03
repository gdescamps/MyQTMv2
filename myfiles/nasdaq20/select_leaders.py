"""Sélection des 20 leaders du Nasdaq sur 10 ans : capitalisation = cours EODHD × actions en circulation
(trimestrielles, fondamentaux EODHD), titres cotés au NASDAQ ; classement à chaque fin d'année 2016 → 2026,
score = rang moyen (absent du classement = rang 200). Sortie : myfiles/nasdaq20/leaders.csv"""
import gzip
import json
from pathlib import Path

import pandas as pd

E = Path("data/eodhd")
sym = pd.read_parquet(E / "symbols_active.parquet")
# GOOG = doublon de GOOGL ; WMT (fin 2025) et LIN (2023) ne sont passés au Nasdaq que récemment
EXCLUDE = {"GOOG", "WMT", "LIN"}
codes = [c for c in sym[(sym.Exchange == "NASDAQ") & (sym.Type == "Common Stock")].Code if c not in EXCLUDE]
ends = pd.to_datetime([f"{y}-12-31" for y in range(2016, 2026)] + ["2026-11-30"])
caps = {}
for c in codes:
    fp, ep = E / "fundamentals" / f"{c}.json.gz", E / "eod" / f"{c}.parquet"
    if not (fp.exists() and ep.exists()):
        continue
    try:
        d = json.load(gzip.open(fp))
        mc = float(d.get("Highlights", {}).get("MarketCapitalization") or 0)
        if mc < 3e10:
            continue
        sh = pd.Series({pd.Timestamp(v["dateFormatted"]): float(v["shares"]) for v in d["outstandingShares"]["quarterly"].values()}).sort_index()
        px = pd.read_parquet(ep)
        px.index = pd.to_datetime(px["date"])
        close = px["close"].sort_index()
        sp = E / "splits" / f"{c}.parquet"
        if sp.exists():                       # actions rétro-ajustées des splits -> cours ajusté des splits postérieurs
            for _, r in pd.read_parquet(sp).iterrows():
                a, b = (float(x) for x in r["split"].split("/"))
                close = close.where(close.index >= pd.Timestamp(r["date"]), close / (a / b))
        s = sh.reindex(close.index, method="ffill")
        cap = (close * s).dropna()
        caps[c] = cap.reindex(ends, method="ffill", tolerance=pd.Timedelta(days=10))
        caps[c].name = d["General"].get("Name")
    except Exception as e:
        print(c, e)
df = pd.DataFrame(caps).T
ranks = df.rank(ascending=False)
score = ranks.fillna(200).mean(axis=1).sort_values()
out = pd.DataFrame({"name": [caps[c].name for c in score.index], "mean_rank": score.round(1),
                    "rank_2016": ranks[ends[0]], "rank_now": ranks[ends[-1]],
                    "cap_now_bn": (df[ends[-1]] / 1e9).round(0)}, index=score.index)
print(out.head(30).to_string())
out.head(20).to_csv("myfiles/nasdaq20/leaders.csv")
