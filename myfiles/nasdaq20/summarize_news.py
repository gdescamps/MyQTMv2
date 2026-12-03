"""Traitement des news des leaders du Nasdaq par Claude Haiku 5.5 (Bedrock) : filtrage, fusion des news similaires,
traduction en français, catégorisation et note de sentiment par news.

Un appel par (titre, jour de bourse New York). Entrée : les news pertinentes (la société est nommée) et déjà
dédoublonnées par titre en local (une seule par groupe de reprises, cf. myfiles/nasdaq20/dedup.py — le nombre de
sources est indiqué), au plus MAX_NEWS par jour, les plus reprises d'abord. Haiku :
  1. écarte les news qui ne concernent pas vraiment la société (simple mention, liste, contenu générique) ;
  2. fusionne les news qui rapportent le même fait ;
  3. pour chaque news retenue (fusionnée) : titre en français, résumé en français (1 à 2 phrases), catégorie,
     sentiment = effet attendu sur le cours, entier de -3 (très négatif) à +3 (très positif) — |note| 0 neutre,
     1 < 1 %, 2 de 1 à 3 %, 3 > 3 %.
Écrit myfiles/nasdaq20/haiku/<TICKER>.jsonl, une ligne par jour : {ticker, day, sent: [liens envoyés],
items: [{links, titre, resume, cat, sentiment}], tokens_in, tokens_out}. Reprenable (jours déjà faits sautés).
La webapp n'affiche alors, pour les jours traités, que les news retenues et fusionnées.

Coût : myfiles/nasdaq20/budget_haiku.py. NE PAS lancer sans --limit avant validation du budget.

    PYTHONPATH=. python myfiles/nasdaq20/summarize_news.py --top 10 --limit 5          # test sur 5 ticker-jours
    PYTHONPATH=. python myfiles/nasdaq20/summarize_news.py --top 10 --since 2021-01-01 --workers 8
    PYTHONPATH=. python myfiles/nasdaq20/summarize_news.py --tickers NVDA --since 2026-11-01
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

OUT = Path("myfiles/nasdaq20/haiku")
MAX_NEWS, CONTENT_CHARS = 40, 800
CATS = ["Résultats", "Guidance", "Analystes", "Produits / techno", "IA", "Réglementation / justice",
        "M&A / partenariats", "Management / gouvernance", "Macro / marché", "Rachats / dividendes",
        "Supply chain / production", "Autre"]
SYSTEM = ("Tu es analyste actions. On te donne les news en anglais d'UNE société cotée pour UNE journée (index, heure "
          "de New York, nombre de sources qui reprennent l'information, titre, extrait). Travail :\n"
          "1. Écarte les news qui ne concernent pas vraiment cette société : simple mention parmi d'autres, listes "
          "d'actions, contenu promotionnel ou générique, sujet portant sur une autre entreprise.\n"
          "2. Fusionne les news qui rapportent le même fait (même événement, même annonce, même chiffre), même si "
          "les titres diffèrent.\n"
          "3. Pour chaque news retenue (fusionnée ou non), donne :\n"
          "   - ids : les index des news d'origine qu'elle regroupe ;\n"
          "   - titre : titre en français, traduction fidèle du titre le plus informatif ;\n"
          "   - resume : résumé en français, 1 à 2 phrases factuelles, avec les chiffres clés s'il y en a ;\n"
          "   - cat : une catégorie parmi " + json.dumps(CATS, ensure_ascii=False) + " ;\n"
          "   - sentiment : effet attendu sur le cours de l'action, entier de -3 à +3 ; signe = sens (positif = "
          "hausse, négatif = baisse), valeur absolue 0 = neutre ou déjà connu, 1 = faible (< 1 %), 2 = notable "
          "(1 à 3 %), 3 = majeur (> 3 % : résultats ou prévisions très au-dessus ou en dessous des attentes, "
          "acquisition significative, décision réglementaire lourde, départ du dirigeant...). Une information reprise "
          "par beaucoup de sources est plus probablement importante, sans que ce soit automatique.\n"
          "Réponds UNIQUEMENT par un objet JSON : {\"items\": [{\"ids\": [int], \"titre\": str, \"resume\": str, "
          "\"cat\": str, \"sentiment\": int}]}, dans l'ordre chronologique ; {\"items\": []} si rien n'est retenu.")


def day_items(g):
    return g.sort_values(["n_sources", "n_symbols"], ascending=[False, True]).head(MAX_NEWS).sort_values("date")


def day_prompt(g, ticker):
    lines = [f"Société : {ticker}"]
    for i, r in enumerate(g.itertuples()):
        lines.append(f"[{i}] {r.date.tz_convert('America/New_York'):%H:%M} ({r.n_sources} source{'s' if r.n_sources > 1 else ''})"
                     f" {r.title}\n{(r.content or '')[:CONTENT_CHARS]}")
    return "\n\n".join(lines)


def top_tickers(n):
    return pd.read_csv("myfiles/nasdaq20/leaders.csv", index_col=0).index[:n].tolist()


def load_groups(tickers, since, until):
    """News pertinentes et uniques (têtes de groupe), groupées par (ticker, jour NY)."""
    e = pd.read_parquet("myfiles/nasdaq20/data/news.parquet",
                        columns=["date", "title", "content", "link", "ticker", "n_symbols", "relevant", "is_head", "n_sources"])
    e = e[e.relevant & e.is_head]
    if tickers:
        e = e[e.ticker.isin(tickers)]
    e["day"] = e.date.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    e = e[(e.day >= since) & (e.day <= until)]
    return [(t, d, day_items(g)) for (t, d), g in e.groupby(["ticker", "day"])]


def parse(text):
    """Premier objet JSON complet de la réponse (ignore un éventuel texte ou objet en trop après)."""
    return json.JSONDecoder().raw_decode(text[text.find("{"):])[0]


def clean_items(res, links):
    """Remplace les index par les liens, borne le sentiment, écarte les entrées invalides."""
    out = []
    for it in res.get("items", []):
        ids = [i for i in it.get("ids", []) if isinstance(i, int) and 0 <= i < len(links)]
        if not ids or not it.get("titre"):
            continue
        try:
            sent = max(-3, min(3, int(it.get("sentiment", 0))))
        except (TypeError, ValueError):
            sent = 0
        out.append({"links": [links[i] for i in ids], "titre": it["titre"], "resume": it.get("resume", ""),
                    "cat": it.get("cat") if it.get("cat") in CATS else "Autre", "sentiment": sent})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--top", type=int, help="les N premiers leaders (rang moyen de capitalisation sur 10 ans)")
    ap.add_argument("--since", default="2016-12-01")
    ap.add_argument("--until", default="2099-01-01")
    ap.add_argument("--limit", type=int, help="nombre max de ticker-jours traités (test)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    tickers = (a.tickers or []) + (top_tickers(a.top) if a.top else [])
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in OUT.glob("*.jsonl"):
        done |= {(r["ticker"], r["day"]) for r in map(json.loads, f.read_text().splitlines())}
    todo = [x for x in load_groups(tickers, a.since, a.until) if (x[0], x[1]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} ticker-jours à traiter ({len(done)} déjà faits)")

    sys.path.insert(0, "tests")
    load_dotenv(".env")
    from test_llm import make_client, model_id  # client Bedrock du projet
    client, mid = make_client(), model_id("claude-haiku-5-5")
    lock, usage = threading.Lock(), {"in": 0, "out": 0, "err": 0, "sent": 0, "kept": 0}

    def one(t, d, g):
        r = client.messages.create(model=mid, max_tokens=12000, system=SYSTEM,
                                   thinking={"type": "disabled"}, output_config={"effort": "low"},
                                   messages=[{"role": "user", "content": day_prompt(g, t)}])
        if r.stop_reason == "max_tokens":
            raise RuntimeError("réponse tronquée (max_tokens)")
        links = g["link"].tolist()
        items = clean_items(parse("".join(b.text for b in r.content if b.type == "text")), links)
        row = {"ticker": t, "day": d, "sent": links, "items": items,
               "tokens_in": r.usage.input_tokens, "tokens_out": r.usage.output_tokens}
        with lock:
            usage["in"] += r.usage.input_tokens
            usage["out"] += r.usage.output_tokens
            usage["sent"] += len(links)
            usage["kept"] += len(items)
            with open(OUT / f"{t}.jsonl", "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, *x): x[:2] for x in todo}
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                fu.result()
            except Exception as e:
                usage["err"] += 1
                print("erreur", futs[fu], type(e).__name__, str(e)[:200])
            if k % 200 == 0 or k == len(todo):
                cost = usage["in"] / 1e6 * 0.10 + usage["out"] / 1e6 * 0.50
                print(f"{k}/{len(todo)} | news envoyées {usage['sent']:,} -> retenues {usage['kept']:,} | tokens in "
                      f"{usage['in']:,} out {usage['out']:,} | ~{cost:.2f} $ (tarif API) | erreurs {usage['err']}", flush=True)


if __name__ == "__main__":
    main()
