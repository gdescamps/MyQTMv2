"""Télécharge le VIX1D (^VIX1D) et le S&P 500 (^GSPC) en intraday via yfinance.
Usage : python -I vix1d_spx_intraday_fetch.py <dossier> [intervalle=5m] [période=60d]"""
import sys, yfinance as yf
out = sys.argv[1]; iv = sys.argv[2] if len(sys.argv) > 2 else "5m"; per = sys.argv[3] if len(sys.argv) > 3 else "60d"
for t, k in [("^VIX1D", "vix1d"), ("^GSPC", "spx")]:
    s = yf.download(t, period=per, interval=iv, progress=False)["Close"].squeeze().dropna()
    s.index = s.index.tz_convert("America/New_York")
    s.rename(k).to_frame().to_parquet(f"{out}/{k}_{iv}.parquet")
    print(k, iv, len(s), s.index.min(), "->", s.index.max(), round(float(s.iloc[-1]), 2))
