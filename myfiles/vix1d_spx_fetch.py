"""Télécharge le Cboe 1-Day Volatility Index (^VIX1D), le VIX 30 j (^VIX) et le S&P 500 (^GSPC) via yfinance."""
import sys, yfinance as yf
out = sys.argv[1]
for t, k in [("^VIX1D", "vix1d"), ("^VIX", "vix"), ("^GSPC", "spx")]:
    s = yf.download(t, start="2010-01-01", auto_adjust=False, progress=False)["Close"].squeeze().dropna()
    s.rename(k).to_frame().to_parquet(f"{out}/{k}.parquet"); print(k, s.index.min().date(), s.index.max().date(), round(float(s.iloc[-1]), 2), len(s))
