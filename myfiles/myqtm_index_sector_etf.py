"""Top 2 à 5 inverse volatilité + risk-off + garde-fous macro, avec les ETF sectoriels du S&P 500 (2000 → aujourd'hui).

Univers = les 11 ETF sectoriels SPDR (XLK, XLF, XLV, XLE, XLI, XLY, XLP, XLU, XLB depuis 1998 ; XLRE depuis 2015 ;
XLC depuis 2018), cours yfinance ajustés des dividendes, mis en cache dans myfiles/sector_etf/.
Chaque fin de mois : classement des secteurs cotés depuis au moins 126 séances, les N premiers (N = 2, 3, 4, 5), poids inverse de la
volatilité 63 j, achat à l'ouverture suivante, frais 0,05 % par sens.
Classements (il n'y a pas de « capitalisation » pour un ETF sectoriel, donc plusieurs règles simples) :
momentum 6 mois, momentum 12 mois, faible volatilité 63 j, momentum 6 mois / volatilité ;
références : les 11 secteurs en inverse volatilité, et le SPY.
Limitation de l'exposition : formule risk-off (+ garde-fous macro) de myqtm_index_vol_overlay.py, signal calculé
sur le SPY (l'indice) ou sur les secteurs équipondérés.

    PYTHONPATH=.:myfiles python myfiles/myqtm_index_sector_etf.py [--download]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import myqtm_index_long as IL
import myqtm_index_sharpe as IS
import myqtm_index_vol_overlay as VO

ETFS = ["XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]
CACHE = Path("myfiles/sector_etf")
NS = (2, 3, 4, 5)
N = max(NS)
LIMITS = ("sans limitation", "risk-off (formule complète)", "risk-off + garde-fous macro")
RANKINGS = {"momentum 6 mois": "mom6", "momentum 12 mois": "mom12", "faible volatilité 63 j": "lowvol",
            "momentum 6 mois / volatilité": "mom6_vol"}


def load(ticker, refresh):
    path = CACHE / f"{ticker}.parquet"
    if refresh or not path.exists():
        import yfinance as yf
        df = yf.download(ticker, start="1998-01-01", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        df.index = pd.to_datetime(df.index).tz_localize(None)
        CACHE.mkdir(exist_ok=True)
        df[["open", "close"]].dropna().to_parquet(path)
    return pd.read_parquet(path)


def decisions(opens, closes):
    """→ lignes (date, entry, exit, symbol, mom6, mom12, lowvol, mom6_vol, vol63_d, cap) à chaque fin de mois."""
    days = opens.index
    r = closes.pct_change()
    vol = r.rolling(63, min_periods=40).std()
    f = {"mom6": closes / closes.shift(126) - 1, "mom12": closes / closes.shift(252) - 1, "lowvol": -vol,
         "mom6_vol": (closes / closes.shift(126) - 1) / vol, "vol63_d": vol}
    last = pd.Series(days, index=days).groupby(days.to_period("M")).last().to_numpy()
    pos = {d: i for i, d in enumerate(days)}
    rows = []
    for d, nxt in zip(last[:-1], last[1:]):
        d, nxt = pd.Timestamp(d), pd.Timestamp(nxt)
        if pos[nxt] + 1 >= len(days):
            break
        g = pd.DataFrame({k: v.loc[d] for k, v in f.items()}).dropna(subset=["mom6", "vol63_d"])
        if len(g) < N:
            continue
        rows.append(g.rename_axis("symbol").reset_index().assign(date=d, entry=days[pos[d] + 1], exit=days[pos[nxt] + 1], cap=1.0))
    return pd.concat(rows, ignore_index=True)


def main():
    refresh = "--download" in sys.argv
    px = {t: load(t, refresh) for t in ETFS + ["SPY"]}
    spy = px.pop("SPY")
    days = spy.index
    opens = pd.DataFrame({t: d["open"] for t, d in px.items()}).reindex(days).ffill()
    closes = pd.DataFrame({t: d["close"] for t, d in px.items()}).reindex(days).ffill()
    p = decisions(opens, closes)
    periods, groups = IS.prepare(p, opens)
    n_sym = opens.shape[1]
    print(f"{len(groups)} décisions {p['date'].min():%Y-%m} → {p['date'].max():%Y-%m}, cours jusqu'au {days[-1]:%Y-%m-%d}")

    d0, d1 = periods[0][0][0], periods[-1][0][-1]
    spy_v = (spy["open"].loc[d0:d1] / spy["open"].loc[d0]).iloc[:-1]
    ew, _ = IS.simulate(periods, [(g["j"].to_numpy(), np.full(len(g), 1 / len(g))) for g in groups], n_sym)
    allv, turn = IS.simulate(periods, [(g["j"].to_numpy(), IS.weights(g, "inverse volatilité")) for g in groups], n_sym)
    ports = {"SPY": (spy_v, np.nan), "tous les secteurs, inverse volatilité": (allv, 12 * turn)}
    tops, grid = {}, {}
    for name, col in RANKINGS.items():
        for n in NS:
            picks = []
            for g in groups:
                t = g.nlargest(n, col)
                picks.append((t["j"].to_numpy(), IS.weights(t, "inverse volatilité")))
            v, turn = IS.simulate(periods, picks, n_sym)
            ports[f"top {n} {name}"] = (v, 12 * turn)
            grid[f"top {n} {name}"] = (name, n)
        tops[name] = groups[-1].nlargest(N, col)

    rows = []
    for src, s in (("SPY", spy_v), ("secteurs équipondérés", ew)):
        sig = VO.signals(s.pct_change().shift(-1))
        for name, (v, turn) in ports.items():
            for lim in LIMITS:
                if lim == LIMITS[0] and src != "SPY":
                    continue
                ov, expo = VO.overlay(v, sig[lim])
                rows.append(dict(portefeuille=name, limitation=lim, signal="—" if lim == LIMITS[0] else src,
                                 exposition_moy_pct=100 * expo, rotation_an_x=turn, **IL.stats(ov)))
    out = pd.DataFrame(rows)
    out.to_csv("myfiles/myqtm_index_sector_etf.csv", index=False)
    pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format, "display.max_rows", 400)
    cols = ["limitation", "signal", "exposition_moy_pct"] + [f"sharpe_{k}" for k in IL.PERIODS] + \
           ["rendement_an_pct", "max_dd_pct", "volatilité_pct"]
    for name, g in out[~out["portefeuille"].isin(grid)].groupby("portefeuille", sort=False):
        print(f"\n--- {name}" + ("" if np.isnan(ports[name][1]) else f" (rotation {ports[name][1]:.2f}×/an)"))
        print(g[cols].to_string(index=False))

    # grille top N × classement, sans / avec limitation (signal SPY)
    g = out[out["portefeuille"].isin(grid) & out["signal"].isin(["—", "SPY"])].copy()
    g["classement"] = g["portefeuille"].map(lambda k: grid[k][0])
    g["top"] = g["portefeuille"].map(lambda k: grid[k][1])
    for col in [f"sharpe_{k}" for k in IL.PERIODS] + ["rendement_an_pct", "max_dd_pct", "volatilité_pct"]:
        print(f"\n{col} — top N inverse volatilité, signal SPY")
        print(g.pivot(index="classement", columns=["limitation", "top"], values=col).reindex(list(RANKINGS))[list(LIMITS)].to_string())
    print("\nrotation annuelle (×)")
    print(g[g["limitation"] == LIMITS[0]].pivot(index="classement", columns="top", values="rotation_an_x").reindex(list(RANKINGS)).to_string())

    # composition de la dernière décision complète + exposition courante
    print(f"\ndernière décision : {groups[-1]['date'].iloc[0]:%Y-%m-%d}")
    for name, t in tops.items():
        w = 100 * IS.weights(t, "inverse volatilité")
        print(f"  {name} : " + ", ".join(f"{s} {x:.0f} %" for s, x in sorted(zip(t["symbol"], w), key=lambda z: -z[1])))
    sig = VO.signals(spy_v.pct_change().shift(-1))["risk-off + garde-fous macro"]
    print(f"exposition risk-off + garde-fous macro (signal SPY) au {sig.index[-1]:%Y-%m-%d} : {100 * sig.iloc[-1]:.0f} %")


if __name__ == "__main__":
    main()
