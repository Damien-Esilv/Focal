#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

PORT="${PORT:-8765}"
URL="http://127.0.0.1:${PORT}"

if [ ! -x ".venv/bin/uvicorn" ]; then
  echo "Environnement virtuel .venv introuvable. Lancez d'abord : ./install.sh"
  exit 1
fi

open_browser() {
  if [ "$(uname -s)" = "Darwin" ]; then
    open "$1"
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$1" >/dev/null 2>&1 &
  else
    echo "Ouvrez manuellement : $1"
  fi
}

echo "Démarrage de Focal (100 % local) sur ${URL} ..."
.venv/bin/uvicorn app:app --host 127.0.0.1 --port "$PORT" &
SERVER_PID=$!

cleanup() {
  echo ""
  echo "Arrêt de Focal..."
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup INT TERM

for _ in $(seq 1 30); do
  if curl -sSf "${URL}/api/status" >/dev/null 2>&1; then
    open_browser "$URL"
    break
  fi
  sleep 0.3
done

wait "$SERVER_PID"
