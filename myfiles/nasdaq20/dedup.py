"""Regroupement des news redondantes (même fait repris par plusieurs sources), par titre, sans LLM.

Pour chaque titre (ticker), dans l'ordre chronologique : une news rejoint le groupe d'une news « tête » publiée
moins de WINDOW avant si la similarité de Jaccard de leurs mots de titre (mots ≥ 3 lettres, hors mots vides et
nom de la société) atteint THRESHOLD ; sinon elle devient une nouvelle tête. La tête = première publication.
La taille du groupe (nombre de reprises) est un signal d'importance gratuit, transmis à Haiku.
"""
import re
from collections import Counter, defaultdict, deque

import pandas as pd

WINDOW = pd.Timedelta(hours=48)
THRESHOLD = 0.5
STOP = set("""the and for with from that this its into after over amid says said will than more about are has have
was were been new why how what who when stock stocks shares share inc corp corporation company nasdaq nyse today
week year could would should may might can just now buy sell report reports update news investors""".split())
NAMES = {"AAPL": "apple", "MSFT": "microsoft", "GOOGL": "alphabet google", "AMZN": "amazon", "META": "meta facebook",
         "NVDA": "nvidia", "AVGO": "broadcom", "CSCO": "cisco", "PEP": "pepsico pepsi", "NFLX": "netflix",
         "COST": "costco", "ASML": "asml", "TSLA": "tesla", "INTC": "intel", "AMGN": "amgen", "TXN": "texas instruments",
         "ADBE": "adobe", "QCOM": "qualcomm", "CMCSA": "comcast", "TMUS": "t-mobile mobile tmus"}
WORD = re.compile(r"[a-z0-9][a-z0-9.'%-]+")


def words(title, ticker):
    drop = STOP | set(NAMES.get(ticker, "").split()) | {ticker.lower()}
    return frozenset(w for w in WORD.findall((title or "").lower()) if len(w) >= 3 and w not in drop)


def cluster(ts, titles, ticker):
    """ts trié croissant. Renvoie (head_index, cluster_size) par news (positions 0..n-1)."""
    n = len(ts)
    head = list(range(n))
    toks = [words(t, ticker) for t in titles]
    recent = deque()                       # têtes dans la fenêtre
    inv = defaultdict(set)                 # mot -> têtes récentes
    for i in range(n):
        while recent and ts[i] - ts[recent[0]] > WINDOW:
            h = recent.popleft()
            for w in toks[h]:
                inv[w].discard(h)
        a = toks[i]
        best, best_j = None, 0.0
        if a:
            cnt = Counter(h for w in a for h in inv.get(w, ()))
            for h, inter in cnt.items():
                j = inter / (len(a) + len(toks[h]) - inter)
                if j > best_j:
                    best, best_j = h, j
        if best is not None and best_j >= THRESHOLD:
            head[i] = best
        else:
            recent.append(i)
            for w in a:
                inv[w].add(i)
    size = Counter(head)
    return head, [size[head[i]] for i in range(n)]


def add_clusters(df):
    """df : colonnes ticker, date (UTC), title, link. Ajoute is_head, head_link, n_sources."""
    out = []
    for t, g in df.groupby("ticker", sort=False):
        g = g.sort_values("date")
        head, size = cluster(g["date"].tolist(), g["title"].tolist(), t)
        links = g["link"].to_numpy()
        g = g.assign(head_link=links[head], n_sources=size)
        g["is_head"] = g["head_link"] == g["link"]
        out.append(g)
    return pd.concat(out)
