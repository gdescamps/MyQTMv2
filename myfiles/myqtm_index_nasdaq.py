"""Top 20 inverse volatilité + risk-off + garde-fous macro, appliqué au Nasdaq (2000 → aujourd'hui).

Univers = approximation du Nasdaq-100 : chaque fin de mois, les 100 plus grosses capitalisations parmi les actions
ordinaires américaines cotées au NASDAQ, hors financières (données et nettoyage de myqtm_index_long.py).
Portefeuille = les 20 plus grosses de cet univers, poids inverse de la volatilité 63 j (et parts égales en
comparaison), rotation mensuelle, frais 0,05 % par sens.
Limitation de l'exposition = formule risk-off (+ garde-fous macro) calculée sur l'univers équipondéré, comme dans
myqtm_index_vol_overlay.py ; variante avec le signal calculé sur l'univers pondéré par la capitalisation
(l'équivalent du QQQ sur lequel tourne la stratégie en production).

Limites : place de cotation et secteur d'aujourd'hui (ou de la radiation), pas ceux de l'époque ; sociétés
étrangères du Nasdaq-100 (ASML, PDD…) absentes ; biais du survivant avant ~2010 (nombre d'actions inconnu pour
beaucoup de titres radiés).

    PYTHONPATH=.:myfiles python myfiles/myqtm_index_nasdaq.py
"""
import numpy as np
import pandas as pd

import myqtm_index_long as IL
import myqtm_index_sharpe as IS
import myqtm_index_vol_overlay as VO
from src.portefolio_strategy import config as PC
from src.portefolio_strategy import eod

LIMITS = ("sans limitation", "risk-off (formule complète)", "risk-off + garde-fous macro")
SIZE = 100


def nasdaq_symbols(symbols):
    ex = pd.concat([pd.read_parquet(PC.EODHD / f"{n}.parquet")[["Code", "Exchange"]]
                    for n in ("symbols_active", "symbols_delisted")]).drop_duplicates("Code")
    keep = []
    for c in sorted(set(ex[ex["Exchange"] == "NASDAQ"]["Code"]) & set(symbols)):
        g = (eod.load_fund(c) or {}).get("General") or {}
        if (g.get("GicSector") or g.get("Sector") or "") not in PC.EXCLUDED_SECTORS:
            keep.append(c)
    return keep


def main():
    m, opens = pd.read_parquet(IL.MONTHLY), pd.read_parquet(IL.OPENS).ffill()
    nas = nasdaq_symbols(m["symbol"].unique())
    m = m[m["symbol"].isin(nas)]
    p = IL.decisions(m, opens.index, "cap", size=SIZE, min_n=80)
    periods, groups = IS.prepare(p, opens)
    n_sym = opens.shape[1]
    print(f"{len(nas)} titres NASDAQ hors financières ; {len(groups)} décisions {p['date'].min():%Y-%m} → {p['date'].max():%Y-%m}")

    uni, _ = IS.simulate(periods, [(g["j"].to_numpy(), np.full(len(g), 1 / len(g))) for g in groups], n_sym)
    capw, _ = IS.simulate(periods, [(g["j"].to_numpy(), IS.weights(g, "capitalisation")) for g in groups], n_sym)
    ports = {"univers 100 équipondéré": (uni, np.nan), "univers 100 pondéré capitalisation (≈ Nasdaq-100)": (capw, np.nan)}
    for scheme in ("inverse volatilité", "égal"):
        picks = []
        for g in groups:
            t = g.nlargest(20, "cap")
            picks.append((t["j"].to_numpy(), IS.weights(t, scheme)))
        v, turn = IS.simulate(periods, picks, n_sym)
        ports[f"top 20, {scheme}"] = (v, 12 * turn)

    rows = []
    for src, s in (("univers équipondéré", uni), ("univers pondéré capitalisation", capw)):
        sig = VO.signals(s.pct_change().shift(-1))
        for name, (v, turn) in ports.items():
            for lim in LIMITS:
                if lim == LIMITS[0] and src != "univers équipondéré":
                    continue
                ov, expo = VO.overlay(v, sig[lim])
                rows.append(dict(portefeuille=name, limitation=lim, signal="—" if lim == LIMITS[0] else src,
                                 exposition_moy_pct=100 * expo, rotation_an_x=turn, **IL.stats(ov)))
    out = pd.DataFrame(rows)
    out.to_csv("myfiles/myqtm_index_nasdaq.csv", index=False)
    pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format, "display.max_rows", 400)
    cols = ["limitation", "signal", "exposition_moy_pct"] + [f"sharpe_{k}" for k in IL.PERIODS] + \
           ["rendement_an_pct", "max_dd_pct", "volatilité_pct"]
    for name, g in out.groupby("portefeuille", sort=False):
        print(f"\n--- {name}" + ("" if np.isnan(ports[name][1]) else f" (rotation {ports[name][1]:.2f}×/an)"))
        print(g[cols].to_string(index=False))

    # composition actuelle : dernière fin de mois connue
    last = m[m["month"] == sorted(m["month"].unique())[-2]]
    last = last[last["us_known"] & (last["dvx"] * 252 / last["cap"] >= PC.UNIVERSE_MIN_TURNOVER)
                & ~last["symbol"].isin(IL.EXCLUDE)].nlargest(20, "cap")
    last = last.assign(poids_pct=100 * IS.weights(last, "inverse volatilité"), cap_Md=last["cap"] / 1e9,
                       vol63_pct=100 * last["vol63_d"] * np.sqrt(252))
    print(f"\ncomposition top 20 inverse volatilité, fin {last['month'].iloc[0]}")
    print(last.sort_values("poids_pct", ascending=False)[["symbol", "cap_Md", "vol63_pct", "poids_pct"]].round(1).to_string(index=False))
    sig = VO.signals(uni.pct_change().shift(-1))["risk-off + garde-fous macro"]
    print(f"\nexposition risk-off + garde-fous macro au {sig.index[-1]:%Y-%m-%d} : {100 * sig.iloc[-1]:.0f} %")


if __name__ == "__main__":
    main()
