"""Extrait les news EODHD des 20 leaders (2016-12 → aujourd'hui) -> myfiles/nasdaq20/news/<TICKER>.parquet
(date UTC, title, content, link, symbols, tags, sentiment) et imprime le volume pour le budget Haiku."""
import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

TICK = pd.read_csv("myfiles/nasdaq20/leaders.csv", index_col=0).index.tolist()
SYM = {f"{t}.US": t for t in TICK}
OUT = Path("myfiles/nasdaq20/news")


def scan(fp):
    rows = []
    for line in gzip.open(fp, "rt"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        hit = sorted({SYM[s] for s in r.get("symbols") or [] if s in SYM})
        if hit:
            r["tickers"] = hit
            r["n_symbols"] = len(r.get("symbols") or [])
            r["sentiment"] = json.dumps(r.get("sentiment"))
            rows.append(r)
    return rows


if __name__ == "__main__":
    files = sorted(f for f in Path("data/eodhd/news").glob("*/*.jsonl.gz") if f.name >= "2016-12-01")
    with Pool(24) as p:
        rows = [r for chunk in p.imap_unordered(scan, files, chunksize=8) for r in chunk]
    df = pd.DataFrame(rows).drop_duplicates(subset=["link"])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "all.parquet")
    print(len(files), "fichiers ;", len(df), "news uniques ; dernière", df.date.max())
