import sys, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
S, out = sys.argv[1], sys.argv[2]
YEARS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
pce = pd.read_parquet(f"{S}/core_pce.parquet")["core_pce"]
cpi = pd.read_parquet(f"{S}/core_cpi.parquet")["core_cpi"]
wti = pd.read_parquet(f"{S}/wti.parquet")["wti"]
start = pd.Timestamp.today().normalize().replace(day=1) - pd.DateOffset(years=YEARS)
fed, lo, hi = (pd.read_parquet(f"{S}/{k}.parquet")[k] for k in ("fed", "fed_lo", "fed_hi"))
fed, lo, hi = fed[fed.index >= start], lo[lo.index >= start], hi[hi.index >= start]
pce, cpi, wti = pce[pce.index >= start], cpi[cpi.index >= start], wti[wti.index >= start]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#e5e7eb"
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1], "hspace": 0.12})
a1.plot(pce.index, pce, color="#1f5fbf", lw=2.2, label="Core PCE (hors énergie & alimentation) — cible Fed")
a1.plot(cpi.index, cpi, color="#7fa7e0", lw=1.6, ls="--", label="Core CPI (hors énergie & alimentation)")
band = pd.concat([lo, hi], axis=1).ffill()
a1.fill_between(band.index, band.iloc[:, 0], band.iloc[:, 1], step="post", color="#2da44e", alpha=.18, lw=0, label="Fourchette cible Fed funds")
a1.plot(fed.index, fed, color="#1a7f37", lw=1.8, label="Fed funds effectif (DFF)")
a1.annotate(f"{fed.iloc[-1]:.2f} %", (fed.index[-1], fed.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
a1.axhline(2, color=MUTED, lw=1, ls=":"); a1.text(fed.index[-1], 1.85, "Objectif Fed 2 %", color=MUTED, fontsize=9, ha="right", va="top")
for s, c in [(pce, "#1f5fbf"), (cpi, "#7fa7e0")]:
    a1.annotate(f"{s.iloc[-1]:.2f} %", (s.index[-1], s.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
a1.set_ylabel("%", color=INK); a1.legend(loc={5: "upper right", 10: "upper left"}.get(YEARS, "upper center"), frameon=False, fontsize=9)
a1.set_title(f"Inflation sous-jacente US, taux Fed, pétrole et Nasdaq-100 — {YEARS} dernières années", fontsize=13, color=INK, loc="left")
ndx = pd.read_parquet(f"{S}/ndx.parquet")["ndx"]
ndx = ndx[ndx.index >= start]
b_wti, b_ndx = wti / wti.iloc[0] * 100, ndx / ndx.iloc[0] * 100
LOG = YEARS > 5
if LOG:
    neg = wti[wti <= 0]
    b_wti = b_wti.where(wti > 0)  # log : le WTI négatif du 20/04/2020 est masqué et annoté
    a2.set_yscale("log")
    from matplotlib.ticker import FixedLocator, ScalarFormatter
    a2.yaxis.set_major_locator(FixedLocator([25, 50, 100, 200, 400, 800, 1600])); a2.yaxis.set_major_formatter(ScalarFormatter()); a2.yaxis.set_minor_locator(FixedLocator([]))
    for d, v in neg.items():
        a2.annotate(f"WTI {v:.0f} $ le {d:%d/%m/%Y}", (d, 30), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=MUTED)
a2.axhline(100, color=MUTED, lw=1, ls=":")
a2.plot(b_wti.index, b_wti, color="#b35c1e", lw=1.4, label=f"Pétrole WTI (base 100 = {wti.iloc[0]:.1f} $ le {wti.index[0]:%d/%m/%Y})")
a2.plot(b_ndx.index, b_ndx, color="#6f42c1", lw=1.6, label=f"Nasdaq-100 (base 100 = {ndx.iloc[0]:,.0f} pts)".replace(",", " "))
a2.annotate(f"{b_wti.iloc[-1]:.0f} ({wti.iloc[-1]:.1f} $)", (b_wti.index[-1], b_wti.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
a2.annotate(f"{b_ndx.iloc[-1]:.0f} ({ndx.iloc[-1]:,.0f} pts)".replace(",", " "), (b_ndx.index[-1], b_ndx.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
a2.set_ylabel("Base 100" + (" (échelle log)" if LOG else ""), color=INK); a2.legend(loc="upper left", frameon=False, fontsize=9)
for a in (a1, a2):
    a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    a.spines["left"].set_color(GRID); a.spines["bottom"].set_color(GRID); a.tick_params(colors=MUTED, labelsize=9)
a2.xaxis.set_major_locator((mdates.MonthLocator(bymonth=[1, 7]) if YEARS <= 5 else mdates.YearLocator(1 if YEARS <= 10 else 2))); a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y" if YEARS <= 5 else "%Y"))
fig.text(0.01, 0.005, f"Source : FRED (PCEPILFE, CPILFESL, DFF, DFEDTARL/U, DCOILWTICO, NASDAQ100). Dernières obs. : PCE {pce.index[-1]:%m/%Y}, CPI {cpi.index[-1]:%m/%Y}, WTI {wti.index[-1]:%d/%m/%Y}, Fed et Nasdaq {fed.index[-1]:%d/%m/%Y}.", fontsize=8, color=MUTED)
fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
