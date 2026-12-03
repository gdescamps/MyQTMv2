"""Budget Haiku 5.5 pour myfiles/nasdaq20/summarize_news.py (filtrage + fusion + traduction + catégorie + sentiment,
un appel par ticker-jour, mêmes prompts).

Entrée : caractères mesurés exactement sur les news réelles (prompt système + news du jour), convertis en tokens
par 3 caractères/token (count_tokens Bedrock indisponible sans credentials ; texte de news anglais avec URL et
chiffres : 3 à 4 car/token).
Sortie (estimée, à confirmer sur un test --limit) : nombre de news retenues après filtrage et fusion = taux de
rétention × news envoyées ; tokens par news retenue :
  - titre + résumé en français (1-2 phrases)       ~ 145 tokens (titre ~30, résumé ~85, JSON/ids/cat/note ~30)
  - titre + traduction intégrale de l'extrait       ~ 350 tokens (extrait de 800 caractères traduit ~290)
Thinking désactivé, effort low -> pas de tokens de réflexion facturés.

    python myfiles/nasdaq20/budget_haiku.py [--top N]
"""
import sys

import pandas as pd

sys.path.insert(0, "myfiles/nasdaq20")
from summarize_news import SYSTEM, day_items, day_prompt, top_tickers  # noqa: E402

PIN, POUT = 0.10, 0.50                    # $/M tokens, Haiku 5.5, API Anthropic (prompt < 100 k)
CHARS_PER_TOKEN = 3.0
TOK_ITEM = {"titre + résumé FR": 145, "titre + extrait traduit": 350}
KEEP = {"30 % retenues": 0.3, "50 %": 0.5, "70 %": 0.7}

e = pd.read_parquet("myfiles/nasdaq20/data/news.parquet",
                    columns=["date", "title", "content", "ticker", "n_symbols", "relevant", "is_head", "n_sources"])
e = e[e.relevant & e.is_head]
if "--top" in sys.argv:
    top = top_tickers(int(sys.argv[sys.argv.index("--top") + 1]))
    e = e[e.ticker.isin(top)]
    print("titres :", ", ".join(top))
e["day"] = e.date.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
rows = []
for (t, d), g in e.groupby(["ticker", "day"]):
    g = day_items(g)
    rows.append((t, d, len(day_prompt(g, t)) + len(SYSTEM), len(g)))
r = pd.DataFrame(rows, columns=["ticker", "day", "chars", "n"])
tin = r.chars.sum() / CHARS_PER_TOKEN
print(f"ticker-jours {len(r)} ; news envoyées {r.n.sum():,} ; entrée {tin/1e6:.0f} M tokens = {tin/1e6*PIN:.1f} $")
print(f"{'':26s}" + "".join(f"{k:>20s}" for k in KEEP))
for name, tok in TOK_ITEM.items():
    cells = []
    for keep in KEEP.values():
        tout = r.n.sum() * keep * tok
        c = tin / 1e6 * PIN + tout / 1e6 * POUT
        cells.append(f"{c:6.1f} $ ({c/2:4.1f} B)")
    print(f"{name:26s}" + "".join(f"{x:>20s}" for x in cells))
print("(B = Batch, -50 %)")
