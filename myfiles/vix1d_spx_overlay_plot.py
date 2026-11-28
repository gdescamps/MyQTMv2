"""S&P 500 (axe gauche) superposé au VIX1D (axe droit), depuis la création du VIX1D."""
import sys, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
S, out = sys.argv[1], sys.argv[2]
MONTHS = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # 0 = depuis la création du VIX1D
rd = lambda k: pd.read_parquet(f"{S}/{k}.parquet")[k]
v1, vix, spx = rd("vix1d"), rd("vix"), rd("spx")
start = v1.index.min()
if MONTHS:
    start = max(start, v1.index.max() - pd.DateOffset(months=MONTHS))
v1 = v1[v1.index >= start]
PERIOD = f"{MONTHS} derniers mois" if MONTHS else "depuis la création du VIX1D"
vix, spx = vix[vix.index >= start], spx[spx.index >= start]
INK, MUTED, GRID, BLUE, RED = "#1f2328", "#6e7781", "#e5e7eb", "#1f5fbf", "#cf222e"
fig, a1 = plt.subplots(figsize=(13, 6.5))
a2 = a1.twinx()
# volatilité derrière (zorder bas), S&P devant
a2.plot(v1.index, v1, color=RED, lw=0.9, alpha=.75, label=f"VIX1D — vol. implicite 1 jour (axe droit) : {v1.iloc[-1]:.1f} ; max {v1.max():.1f} le {v1.idxmax():%d/%m/%Y}")
a1.plot(spx.index, spx, color=BLUE, lw=1.1, label=f"S&P 500 (axe gauche) : {spx.iloc[-1]:,.0f} pts ; {spx.iloc[-1] / spx.max() - 1:+.1%} vs plus haut ({spx.max():,.0f} le {spx.idxmax():%d/%m/%Y})".replace(",", " "))
a1.set_zorder(a2.get_zorder() + 1); a1.patch.set_visible(False)
# échelles : S&P dans le haut du cadre, volatilité dans le bas, pour limiter l'emmêlement
if MONTHS:
    r = spx.max() - spx.min(); a1.set_ylim(spx.min() - 1.1 * r, spx.max() + 0.35 * r)
else:
    a1.set_ylim(spx.min() * 0.55, spx.max() * 1.04)
a2.set_ylim(0, v1.max() * 1.6)
a1.set_ylabel("S&P 500 (points)", color=BLUE); a1.tick_params(axis="y", colors=BLUE, labelsize=9)
a2.set_ylabel("VIX1D — volatilité implicite 1 jour (%)", color=RED); a2.tick_params(axis="y", colors=RED, labelsize=9)
a1.tick_params(axis="x", colors=MUTED, labelsize=9)
a1.grid(axis="y", color=GRID, lw=.8)
for a in (a1, a2):
    a.spines["top"].set_visible(False); a.spines["bottom"].set_color(GRID)
a1.spines["left"].set_color(BLUE); a2.spines["right"].set_color(RED); a1.spines["right"].set_visible(False); a2.spines["left"].set_visible(False)
h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
a1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=9)
a1.xaxis.set_major_locator(mdates.MonthLocator() if MONTHS and MONTHS <= 12 else mdates.MonthLocator(bymonth=[1, 4, 7, 10])); a1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
a1.set_title(f"S&P 500 et volatilité implicite Cboe 1 jour (VIX1D) — {PERIOD}", fontsize=13, color=INK, loc="left")
fig.text(0.01, 0.005, f"Source : Yahoo Finance (^GSPC, ^VIX1D), clôtures quotidiennes. Début : {start:%d/%m/%Y}{"" if MONTHS else " (création du VIX1D)"}. Dernière obs. : {spx.index[-1]:%d/%m/%Y}. Deux axes : bleu = S&P (gauche), rouge = VIX1D (droite).", fontsize=8, color=MUTED)
fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
