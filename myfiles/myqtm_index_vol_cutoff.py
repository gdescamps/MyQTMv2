"""Indice concentré « 20 plus grosses » + coupure (cut-off) sur la volatilité de l'indice.

Coupure tout-ou-rien, contrairement au plafond de vol proportionnel de myqtm_index_vol_overlay.py :
    exposition = 0 dès que la volatilité réalisée (w séances, annualisée) dépasse `seuil`,
    retour à 100 % quand elle repasse sous `retour × seuil` (retour = 1 : pas d'hystérésis).
Volatilité mesurée soit sur l'univers équipondéré (« univers »), soit sur l'indice concentré lui-même (« indice »).
Exécution identique à l'overlay : signal connu à l'ouverture J−1, appliqué à l'ouverture J, frais 0,05 % sur
|Δ exposition|, cash rémunéré à 0.

Deux historiques :
- 2019 → 2026 : univers S&P 500 de monthly_rank (choix sur 2019-2023, vérification sur 2024 → fin) ;
- 2000 → 2026 : plus grosses capitalisations NYSE + NASDAQ de myqtm_index_long.py (biais du survivant avant ~2010).

    PYTHONPATH=.:myfiles python myfiles/myqtm_index_vol_cutoff.py
"""
import numpy as np
import pandas as pd

import myqtm_index_long as IL
import myqtm_index_sharpe as IS
import myqtm_index_vol_overlay as VO
from src.portefolio_strategy.myqtm import monthly_rank as M
from src.risk_off_strategy import strategy as RS

WINDOWS = (10, 20)
THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
REENTRY = (1.0, 0.8)
REFS = ("sans limitation", "plafond de vol 15% (10 j)", "risk-off + garde-fous macro")
SCHEMES = ("inverse volatilité", "égal")


def cutoff(vol, thr, back):
    """vol : volatilité annualisée par date → exposition 0 / 1 (hystérésis : sortie > thr, retour < back·thr)."""
    x, out, on = vol.to_numpy(), np.ones(len(vol)), True
    for t, s in enumerate(x):
        if np.isfinite(s):
            on = s < back * thr if not on else s <= thr
        out[t] = float(on)
    return pd.Series(out, index=vol.index)


def cut_signals(ro):
    """ro : rendements (ouverture t → t+1) de la série qui porte le signal → {(w, seuil, retour): exposition}."""
    r = ro.fillna(0)
    out = {}
    for w in WINDOWS:
        vol = pd.Series(RS.realized_vol(r.to_numpy(), w), index=ro.index)
        for thr in THRESHOLDS:
            for back in REENTRY:
                out[(w, thr, back)] = cutoff(vol, thr, back).shift(2).fillna(1.0)
    return out


def evaluate(uni, indices, stats):
    """uni : valeur de l'univers ; indices : {nom: valeur} → lignes de résultats (références + grille de coupures)."""
    ref = VO.signals(uni.pct_change().shift(-1))
    src_uni = cut_signals(uni.pct_change().shift(-1))
    rows = []
    for name, v in indices.items():
        for lim in REFS:
            ov, expo = VO.overlay(v, ref[lim])
            rows.append(dict(portefeuille=name, limitation=lim, exposition_moy_pct=100 * expo, **stats(ov)))
        for src, sig in (("univers", src_uni), ("indice", cut_signals(v.pct_change().shift(-1)))):
            for (w, thr, back), tg in sig.items():
                ov, expo = VO.overlay(v, tg)
                t = tg.reindex(v.index).fillna(1.0)
                years = (v.index[-1] - v.index[0]).days / 365.25
                rows.append(dict(portefeuille=name, limitation="coupure", signal=src, fenêtre=w, seuil_pct=100 * thr,
                                 retour=back, exposition_moy_pct=100 * expo,
                                 sorties_an=float(((t.shift(1) == 1) & (t == 0)).sum() / years), **stats(ov)))
    return pd.DataFrame(rows)


def recent():
    opens, bench = pd.read_parquet(M.OPENS), pd.read_parquet(M.BENCH)
    p = pd.read_parquet(M.PREDS)
    p = p[p["exit"].notna()].reset_index(drop=True)
    periods, groups = IS.prepare(p, opens)
    ro = bench["ro"].loc[periods[0][0][0]:periods[-1][0][-1]]
    uni = (1 + ro.fillna(0)).cumprod().shift(1, fill_value=1.0).iloc[:-1]
    idx = {}
    for scheme in SCHEMES:
        picks = []
        for g in groups:
            t = g.nlargest(20, "cap")
            picks.append((t["j"].to_numpy(), IS.weights(t, scheme)))
        idx[f"top 20, {scheme}"], _ = IS.simulate(periods, picks, opens.shape[1])
    return evaluate(uni, idx, IS.stats)


def long():
    m, opens = pd.read_parquet(IL.MONTHLY), pd.read_parquet(IL.OPENS).ffill()
    p = IL.decisions(m, opens.index, "cap")
    periods, groups = IS.prepare(p, opens)
    n_sym = opens.shape[1]
    uni, _ = IS.simulate(periods, [(g["j"].to_numpy(), np.full(len(g), 1 / len(g))) for g in groups], n_sym)
    idx = {}
    for scheme in SCHEMES:
        picks = []
        for g in groups:
            t = g.nlargest(20, "cap")
            picks.append((t["j"].to_numpy(), IS.weights(t, scheme)))
        idx[f"top 20, {scheme}"], _ = IS.simulate(periods, picks, n_sym)
    return evaluate(uni, idx, IL.stats)


def show(out, sharpes, pick):
    """Références, puis les coupures triées selon `pick` (colonne de choix)."""
    base = ["exposition_moy_pct"] + sharpes + ["rendement_an_pct", "max_dd_pct", "volatilité_pct"]
    for name, g in out.groupby("portefeuille", sort=False):
        print(f"\n--- {name} : références")
        print(g[g["limitation"] != "coupure"][["limitation"] + base].to_string(index=False))
        c = g[g["limitation"] == "coupure"].sort_values(pick, ascending=False)
        print(f"--- {name} : 12 meilleures coupures selon {pick} (sur {len(c)})")
        print(c.head(12)[["signal", "fenêtre", "seuil_pct", "retour", "sorties_an"] + base].to_string(index=False))
        s = c[(c["retour"] == 1.0) & (c["fenêtre"] == 10)]
        print(f"--- {name} : {pick} par seuil (fenêtre 10 j, sans hystérésis)")
        print(s.pivot(index="signal", columns="seuil_pct", values=pick).to_string())
        print(f"--- {name} : max_dd_pct par seuil (fenêtre 10 j, sans hystérésis)")
        print(s.pivot(index="signal", columns="seuil_pct", values="max_dd_pct").to_string())


def main():
    pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format, "display.max_rows", 400)
    a = recent()
    print("=== 2019 → 2026 (S&P 500) — choix sur 2019-2023, vérification sur 2024-26")
    show(a, ["sharpe_2019_23", "sharpe_2024_26", "sharpe"], "sharpe_2019_23")
    b = long()
    print("\n=== 2000 → 2026 (plus grosses capitalisations NYSE + NASDAQ)")
    show(b, [f"sharpe_{k}" for k in IL.PERIODS], "sharpe_2000-26")
    pd.concat([a.assign(historique="2019-26"), b.assign(historique="2000-26")]).to_csv(
        "myfiles/myqtm_index_vol_cutoff.csv", index=False)


if __name__ == "__main__":
    main()
