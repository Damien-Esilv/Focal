#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

PYTHON_BIN=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)" 2>/dev/null; then
      PYTHON_BIN="$(command -v "$cand")"
      break
    fi
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "[Focal] Python 3.10–3.12 is required."
  echo "  - macOS: brew install python@3.12  (or download from https://www.python.org/downloads/)"
  echo "  - Linux: sudo apt install python3.12 python3.12-venv  (or your distro package manager)"
  exit 1
fi

echo "[Focal] Using $PYTHON_BIN"
if [ ! -x ".venv/bin/python" ]; then
  "$PYTHON_BIN" -m venv .venv
fi

.venv/bin/python scripts/setup_runtime.py --install-deps
chmod +x start.sh "Focal.app/Contents/MacOS/Focal"
if [ "$(uname -s)" = "Darwin" ]; then
  touch "$DIR/Focal.app" 2>/dev/null || true
fi

if [ "$(uname -s)" = "Linux" ]; then
  DESKTOP_FILE="$DIR/Launch Focal.desktop"
  cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Focal
Comment=Local AI photo finder for event galleries
Exec="$DIR/start.sh"
Path=$DIR
Icon=$DIR/assets/logo.png
Terminal=false
Categories=Graphics;Photography;
StartupNotify=true
EOF
  chmod +x "$DESKTOP_FILE"
  if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_FILE" metadata::trusted true >/dev/null 2>&1 || true
  fi

  APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
  if mkdir -p "$APPS_DIR" 2>/dev/null; then
    cp "$DESKTOP_FILE" "$APPS_DIR/focal.desktop"
    chmod +x "$APPS_DIR/focal.desktop"
    if command -v update-desktop-database >/dev/null 2>&1; then
      update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
    fi
  fi
fi

echo ""
echo "[Focal] Setup complete!"
if [ "$(uname -s)" = "Darwin" ]; then
  echo "  Double-click 'Focal.app' in Finder (or run './start.sh')."
elif [ "$(uname -s)" = "Linux" ]; then
  echo "  Run './start.sh', double-click 'Launch Focal.desktop', or open Focal from your application menu."
else
  echo "  Run './start.sh' to launch Focal in your browser."
fi
