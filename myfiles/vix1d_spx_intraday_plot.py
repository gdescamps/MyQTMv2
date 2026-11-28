"""S&P 500 (axe gauche) superposé au VIX1D (axe droit) en intraday, sur les N dernières séances.
Usage : python -I vix1d_spx_intraday_plot.py <dossier> <sortie.png> [séances=5] [intervalle=5m]
L'axe x est en barres consécutives (nuits et week-ends retirés), avec un séparateur par séance."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
S, out = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 5
IV = sys.argv[4] if len(sys.argv) > 4 else "5m"
rd = lambda k: pd.read_parquet(f"{S}/{k}_{IV}.parquet")[k]
df = pd.concat([rd("spx"), rd("vix1d")], axis=1).dropna()
days = sorted(set(df.index.date))[-N:]
df = df[np.isin(df.index.date, days)]
# grille complète 9h30 -> dernière barre de la séance pour chaque jour : une barre absente chez Yahoo = un trou visible, pas une séance tassée
step = pd.to_timedelta({"1m": "1min", "2m": "2min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "60min"}[IV])
tz = df.index.tz
grid = pd.DatetimeIndex(np.concatenate([pd.date_range(pd.Timestamp(f"{d} 09:30", tz=tz), pd.Timestamp(f"{d} 16:00", tz=tz) - step, freq=step).values for d in days])).tz_localize("UTC").tz_convert(tz)
n_missing = int(df.reindex(grid)["spx"].isna().sum())
df = df.reindex(grid)
x = np.arange(len(df))
INK, MUTED, GRID, BLUE, RED = "#1f2328", "#6e7781", "#e5e7eb", "#1f5fbf", "#cf222e"
JOURS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]
fig, a1 = plt.subplots(figsize=(13 if N <= 10 else 15, 6.5))
a2 = a1.twinx()
spx, v1 = df["spx"], df["vix1d"]
a2.plot(x, v1, color=RED, lw=1.0, alpha=.85,
        label=f"VIX1D — vol. implicite 1 jour (axe droit) : {v1.iloc[-1]:.1f} ; max {v1.max():.1f} le {v1.idxmax():%d/%m à %Hh%M}")
a1.plot(x, spx, color=BLUE, lw=1.1,
        label=f"S&P 500 (axe gauche) : {spx.iloc[-1]:,.0f} pts ; min {spx.min():,.0f} le {spx.idxmin():%d/%m à %Hh%M}".replace(",", " "))
a1.set_zorder(a2.get_zorder() + 1); a1.patch.set_visible(False)
r = spx.max() - spx.min(); a1.set_ylim(spx.min() - 1.1 * r, spx.max() + 0.35 * r)
a2.set_ylim(0, v1.max() * 1.6)
# séparateurs et étiquettes de séance
d = df.index.date
starts = [0] + [i for i in range(1, len(df)) if d[i] != d[i - 1]]
for k, i0 in enumerate(starts):
    i1 = starts[k + 1] if k + 1 < len(starts) else len(df)
    day = df.index[i0]
    new_week = k and day.weekday() < df.index[i0 - 1].weekday()
    if k: a1.axvline(i0 - 0.5, color=MUTED if (new_week and N > 10) else GRID, lw=1.2 if (new_week and N > 10) else 1)
    a1.text((i0 + i1 - 1) / 2, -0.06 if N <= 10 else -0.02, (f"{JOURS[day.weekday()]} {day:%d/%m}" if N <= 10 else f"{JOURS[day.weekday()][:2]}\n{day:%d/%m}"), transform=a1.get_xaxis_transform(), ha="center", va="top", fontsize=9, color=INK)
# heures dans chaque séance (10h, 12h, 14h, 16h-ε)
ticks = [] if N > 10 else [i for i, t in enumerate(df.index) if t.minute == 0 and t.hour in ((10, 12, 14) if N <= 5 else (12,))]
a1.set_xticks(ticks); a1.set_xticklabels([f"{df.index[i]:%H}h" for i in ticks])
a1.set_xlim(-1, len(df))
a1.set_ylabel("S&P 500 (points)", color=BLUE); a1.tick_params(axis="y", colors=BLUE, labelsize=9)
a2.set_ylabel("VIX1D — volatilité implicite 1 jour (%)", color=RED); a2.tick_params(axis="y", colors=RED, labelsize=9)
a1.tick_params(axis="x", colors=MUTED, labelsize=8)
a1.grid(axis="y", color=GRID, lw=.8)
for a in (a1, a2):
    a.spines["top"].set_visible(False); a.spines["bottom"].set_color(GRID)
a1.spines["left"].set_color(BLUE); a2.spines["right"].set_color(RED); a1.spines["right"].set_visible(False); a2.spines["left"].set_visible(False)
h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
a1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=9)
a1.set_title(f"S&P 500 et VIX1D en intraday ({IV}) — {N} dernières séances", fontsize=13, color=INK, loc="left")
fig.text(0.01, 0.005, f"Source : Yahoo Finance (^GSPC, ^VIX1D), barres {IV}, heures de New York (séance 9h30-16h00 = 15h30-22h00 Paris). Nuits et week-ends retirés de l'axe. Dernière barre : {df.index[-1]:%d/%m/%Y %Hh%M}." + (f" {n_missing} barres absentes chez Yahoo (trous dans les courbes)." if n_missing else "")+"", fontsize=8, color=MUTED)
fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
