import sys, io, requests, pandas as pd
out = sys.argv[1]
def get(sid):
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": sid, "cosd": "2004-01-01"}, timeout=60)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text)); d.columns = ["date", "v"]
    d["date"] = pd.to_datetime(d["date"]); d["v"] = pd.to_numeric(d["v"], errors="coerce")
    return d.set_index("date")["v"].dropna()
pce = get("PCEPILFE").pct_change(12, fill_method=None).mul(100).dropna()
cpi = get("CPILFESL").pct_change(12, fill_method=None).mul(100).dropna()
wti = get("DCOILWTICO")
fed = get("DFF")
ndx = get("NASDAQ100")
fed_lo = get("DFEDTARL")
fed_hi = get("DFEDTARU")
for k, v in {"core_pce": pce, "core_cpi": cpi, "wti": wti, "fed": fed, "ndx": ndx, "fed_lo": fed_lo, "fed_hi": fed_hi}.items():
    v.to_frame(k).to_parquet(f"{out}/{k}.parquet"); print(k, v.index[-1].date(), round(v.iloc[-1], 2))
