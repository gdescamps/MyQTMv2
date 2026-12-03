#!/usr/bin/env bash
# Webapp Nasdaq 20 leaders (myfiles/nasdaq20/webapp.py) sur http://127.0.0.1:8085
#
#   ./webapp.sh            # lance au premier plan (Ctrl+C pour arrêter)
#   ./webapp.sh --prepare  # reconstruit d'abord les données à partir des fichiers locaux
#   ./webapp.sh --update   # rafraîchit d'abord les cours chez EODHD (~130 appels) puis reconstruit
#
# Variables : NASDAQ20_PORT (défaut 8085), NASDAQ20_HOST (défaut 127.0.0.1, local uniquement).
set -euo pipefail
cd "$(dirname "$0")"
source venv/bin/activate
export PYTHONPATH=.
export NASDAQ20_PORT="${NASDAQ20_PORT:-8085}"
export NASDAQ20_HOST="${NASDAQ20_HOST:-127.0.0.1}"

case "${1:-}" in
  --prepare) python myfiles/nasdaq20/prepare_data.py ;;
  --update)  python myfiles/nasdaq20/prepare_data.py --download ;;
  "") ;;
  *) echo "usage : $0 [--prepare|--update]" >&2; exit 1 ;;
esac

if [ ! -f myfiles/nasdaq20/data/news.parquet ]; then
  echo "Données absentes : lancement de prepare_data.py" >&2
  python myfiles/nasdaq20/prepare_data.py
fi

if ss -ltn 2>/dev/null | grep -q ":${NASDAQ20_PORT} "; then
  echo "Le port ${NASDAQ20_PORT} est déjà occupé." >&2
  exit 1
fi

echo "Nasdaq 20 -> http://${NASDAQ20_HOST}:${NASDAQ20_PORT}"
exec python myfiles/nasdaq20/webapp.py
