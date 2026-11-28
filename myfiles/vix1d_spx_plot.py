"""S&P 500 (haut) et Cboe 1-Day Volatility Index VIX1D + VIX 30 j (bas), depuis le lancement du VIX1D."""
import sys, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
S, out = sys.argv[1], sys.argv[2]
rd = lambda k: pd.read_parquet(f"{S}/{k}.parquet")[k]
v1, vix, spx = rd("vix1d"), rd("vix"), rd("spx")
start = v1.index.min()
vix, spx = vix[vix.index >= start], spx[spx.index >= start]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#e5e7eb"
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.1, 1], "hspace": 0.12})
a1.plot(spx.index, spx, color="#1f5fbf", lw=1.8)
dd = spx / spx.cummax() - 1
pk = spx.idxmax()
a1.annotate(f"{spx.iloc[-1]:,.0f} pts".replace(",", " ") + f"\n{dd.iloc[-1]:+.1%} vs plus haut\n({spx.max():,.0f} le {pk:%d/%m/%Y})".replace(",", " "), (spx.index[-1], spx.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
a1.set_ylabel("S&P 500 (points)", color=INK); a1.set_ylim(top=spx.max() * 1.03)
a1.set_title("S&P 500 et volatilité implicite Cboe 1 jour (VIX1D) vs VIX 30 jours — depuis la création du VIX1D", fontsize=13, color=INK, loc="left")
a2.plot(v1.index, v1, color="#cf222e", lw=1.0, alpha=.85, label="VIX1D — volatilité implicite à 1 jour (annualisée)")
a2.plot(vix.index, vix, color=INK, lw=1.6, label="VIX — volatilité implicite à 30 jours")
for s, dy, nm in ((v1, -9, "VIX1D"), (vix, 9, "VIX")):
    a2.annotate(f"{nm} {s.iloc[-1]:.1f}", (s.index[-1], s.iloc[-1]), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9, color=INK)
a2.set_ylabel("Volatilité implicite (%)", color=INK); a2.legend(loc="upper left", frameon=False, fontsize=9)
for a in (a1, a2):
    a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    a.spines["left"].set_color(GRID); a.spines["bottom"].set_color(GRID); a.tick_params(colors=MUTED, labelsize=9)
a2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.text(0.01, 0.005, f"Source : Yahoo Finance (^GSPC, ^VIX1D, ^VIX), clôtures quotidiennes. Début : {start:%d/%m/%Y} (création du VIX1D). Dernière obs. : {spx.index[-1]:%d/%m/%Y}.", fontsize=8, color=MUTED)
fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
