#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

# Auto-detect OS language (French if system locale starts with fr, else English)
_detect_lang() {
  local loc="${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}"
  if [ -z "$loc" ] && [ "$(uname -s)" = "Darwin" ]; then
    loc="$(defaults read -g AppleLocale 2>/dev/null || true)"
  fi
  case "$loc" in
    fr*|FR*) echo "fr" ;;
    *) echo "en" ;;
  esac
}
FOCAL_LANG="$(_detect_lang)"

msg() {
  if [ "$FOCAL_LANG" = "fr" ]; then
    printf '%s\n' "$1"
  else
    printf '%s\n' "$2"
  fi
}

is_compatible_python() {
  local bin="$1"
  [ -x "$bin" ] || return 1
  "$bin" -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)" >/dev/null 2>&1
}

find_compatible_python() {
  local cand=""
  for cand in \
    "$DIR/.python/python/bin/python3" \
    "$DIR/.python/bin/python3" \
    python3.12 \
    /opt/homebrew/bin/python3.12 \
    /usr/local/bin/python3.12 \
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 \
    python3.11 \
    python3.13 \
    python3.10 \
    python3; do
    if [[ "$cand" == /* ]]; then
      if is_compatible_python "$cand"; then
        echo "$cand"
        return 0
      fi
    elif command -v "$cand" >/dev/null 2>&1; then
      local resolved
      resolved="$(command -v "$cand")"
      if is_compatible_python "$resolved"; then
        echo "$resolved"
        return 0
      fi
    fi
  done
  return 1
}

install_isolated_python312() {
  local os_name arch_name target_triple api_json dl_url tmp_tar dest_dir
  os_name="$(uname -s)"
  arch_name="$(uname -m)"
  if [ "$os_name" = "Darwin" ]; then
    if [ "$arch_name" = "arm64" ]; then
      target_triple="aarch64-apple-darwin"
    else
      target_triple="x86_64-apple-darwin"
    fi
  else
    if [ "$arch_name" = "aarch64" ] || [ "$arch_name" = "arm64" ]; then
      target_triple="aarch64-unknown-linux-gnu"
    else
      target_triple="x86_64-unknown-linux-gnu"
    fi
  fi

  dest_dir="$DIR/.python"
  msg \
    "[Focal] Téléchargement de Python 3.12 isolé ($target_triple) dans $dest_dir ..." \
    "[Focal] Downloading standalone Python 3.12 ($target_triple) into $dest_dir ..." >&2
  api_json="$(curl -fsSL -H "Accept: application/vnd.github+json" -H "User-Agent: Focal-Installer" "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest")"
  dl_url="$(printf '%s' "$api_json" | grep -Eo "https://[^\"]+cpython-3\.12\.[0-9]+(\+|%2B)[0-9]+-${target_triple}-install_only\.tar\.gz" | head -n 1 || true)"
  if [ -z "$dl_url" ]; then
    msg \
      "[Focal] ERREUR : Impossible de trouver l'archive Python 3.12 pour $target_triple." \
      "[Focal] ERROR: Could not locate standalone Python 3.12 archive for $target_triple." >&2
    return 1
  fi

  tmp_tar="$(mktemp /tmp/focal-py312.XXXXXX.tar.gz)"
  curl -fL --retry 5 --connect-timeout 20 "$dl_url" -o "$tmp_tar"
  rm -rf "$dest_dir"
  mkdir -p "$dest_dir"
  tar -xzf "$tmp_tar" -C "$dest_dir"
  rm -f "$tmp_tar"

  if [ -x "$dest_dir/python/bin/python3" ]; then
    echo "$dest_dir/python/bin/python3"
    return 0
  fi
  return 1
}

install_system_python312() {
  if [ "$(uname -s)" = "Darwin" ]; then
    if command -v brew >/dev/null 2>&1; then
      msg \
        "[Focal] Installation de Python 3.12 via Homebrew (emplacement dev macOS par défaut)..." \
        "[Focal] Installing Python 3.12 via Homebrew (default macOS dev location)..." >&2
      brew install python@3.12 >&2
    else
      local pkg_url tmp_pkg
      pkg_url="https://www.python.org/ftp/python/3.12.9/python-3.12.9-macos11.pkg"
      tmp_pkg="/tmp/focal-python-3.12.9-macos11.pkg"
      msg \
        "[Focal] Téléchargement de l'installeur officiel Python 3.12 macOS (.pkg)..." \
        "[Focal] Downloading official Python 3.12 macOS installer (.pkg)..." >&2
      curl -fL --retry 5 "$pkg_url" -o "$tmp_pkg"
      msg \
        "[Focal] Ouverture de l'installeur macOS. Terminez l'assistant puis appuyez sur Entrée ici..." \
        "[Focal] Opening macOS installer. Complete the wizard, then press Enter here..." >&2
      open "$tmp_pkg"
      read -r _
    fi
  else
    if command -v apt-get >/dev/null 2>&1; then
      msg "[Focal] Installation de Python 3.12 via apt..." "[Focal] Installing Python 3.12 via apt..." >&2
      sudo apt-get update >&2 && sudo apt-get install -y python3.12 python3.12-venv >&2
    elif command -v dnf >/dev/null 2>&1; then
      msg "[Focal] Installation de Python 3.12 via dnf..." "[Focal] Installing Python 3.12 via dnf..." >&2
      sudo dnf install -y python3.12 >&2
    elif command -v pacman >/dev/null 2>&1; then
      msg "[Focal] Installation de Python 3.12 via pacman..." "[Focal] Installing Python 3.12 via pacman..." >&2
      sudo pacman -Sy --noconfirm python >&2
    else
      msg \
        "[Focal] Gestionnaire de paquets Linux non pris en charge. Installez Python 3.12 manuellement." \
        "[Focal] Unsupported Linux package manager. Please install Python 3.12 manually." >&2
      return 1
    fi
  fi
  find_compatible_python
}

PYTHON_BIN=""
if PYTHON_BIN="$(find_compatible_python)"; then
  :
else
  FOUND_INCOMPAT=""
  if command -v python3 >/dev/null 2>&1; then
    FOUND_INCOMPAT="$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}")' 2>/dev/null || true)"
  fi

  echo ""
  if [ -n "$FOUND_INCOMPAT" ]; then
    msg \
      "[Focal] Version de Python incompatible détectée : $FOUND_INCOMPAT" \
      "[Focal] Incompatible Python detected: $FOUND_INCOMPAT"
    msg \
      "[Focal] Focal nécessite Python 3.10 à 3.13 (3.12 recommandé) pour les librairies IA précompilées." \
      "[Focal] Focal requires Python 3.10 to 3.13 (3.12 recommended) for prebuilt AI wheels."
  else
    msg \
      "[Focal] Python n'est pas encore installé sur cet ordinateur." \
      "[Focal] Python is not installed on this computer yet."
    msg \
      "[Focal] Focal peut télécharger et installer Python 3.12 automatiquement pour vous." \
      "[Focal] Focal can download and install Python 3.12 automatically for you."
  fi
  echo ""
  msg "Où souhaitez-vous installer Python 3.12 ?" "Where would you like to install Python 3.12?"
  msg \
    "  [1] Uniquement dans Focal (.python/) - Isolé, ne touche pas à votre système (Recommandé)" \
    "  [1] Inside Focal only (.python/)     - Isolated, never touches your system (Recommended)"
  if [ "$(uname -s)" = "Darwin" ]; then
    msg \
      "  [2] Emplacement dev macOS par défaut - Homebrew (/opt/homebrew) ou .pkg officiel python.org" \
      "  [2] Default macOS dev location       - Homebrew (/opt/homebrew) or official python.org .pkg"
  else
    msg \
      "  [2] Emplacement système Linux        - apt / dnf / pacman (/usr/bin/python3.12)" \
      "  [2] Default Linux system location    - apt / dnf / pacman (/usr/bin/python3.12)"
  fi
  msg "  [3] Annuler" "  [3] Cancel"
  echo ""
  if [ "$FOCAL_LANG" = "fr" ]; then
    read -r -p "Votre choix [1/2/3] (par défaut : 1) : " CHOICE
  else
    read -r -p "Your choice [1/2/3] (default: 1): " CHOICE
  fi
  CHOICE="${CHOICE:-1}"

  case "$CHOICE" in
    1)
      PYTHON_BIN="$(install_isolated_python312)"
      ;;
    2)
      PYTHON_BIN="$(install_system_python312)"
      ;;
    *)
      msg \
        "[Focal] Installation annulée. Installez Python 3.12 depuis https://www.python.org/downloads/ puis relancez ./install.sh." \
        "[Focal] Setup cancelled. Install Python 3.12 from https://www.python.org/downloads/ and re-run ./install.sh."
      exit 1
      ;;
  esac
fi

if [ -z "$PYTHON_BIN" ] || ! is_compatible_python "$PYTHON_BIN"; then
  msg \
    "[Focal] ERREUR : Une version compatible de Python (3.10–3.13) est requise." \
    "[Focal] ERROR: Compatible Python 3.10–3.13 is required."
  exit 1
fi

PY_VER="$("$PYTHON_BIN" --version 2>&1)"
msg "[Focal] Utilisation de $PYTHON_BIN ($PY_VER)" "[Focal] Using $PYTHON_BIN ($PY_VER)"
if [ -x ".venv/bin/python" ] && ! is_compatible_python ".venv/bin/python"; then
  msg \
    "[Focal] Le .venv existant utilise une version de Python incompatible. Recréation de .venv..." \
    "[Focal] Existing .venv uses an incompatible Python version. Recreating .venv..."
  rm -rf .venv
fi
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
echo "============================================================"
msg \
  "  [Focal] Installation terminée ! Tout est prêt." \
  "  [Focal] Setup complete! Everything is ready."
echo "============================================================"
echo ""
msg "  Prochaine étape :" "  Next step:"
if [ "$(uname -s)" = "Darwin" ]; then
  msg \
    "    1. Double-cliquez sur 'Focal.app' dans le Finder (ou lancez './start.sh')." \
    "    1. Double-click 'Focal.app' in Finder (or run './start.sh')."
  msg \
    "    2. Votre navigateur ouvrira Focal automatiquement." \
    "    2. Your browser will open Focal automatically."
elif [ "$(uname -s)" = "Linux" ]; then
  msg \
    "    1. Double-cliquez sur 'Launch Focal.desktop', ouvrez Focal depuis le menu d'applications, ou lancez './start.sh'." \
    "    1. Double-click 'Launch Focal.desktop', open Focal from your app menu, or run './start.sh'."
  msg \
    "    2. Votre navigateur ouvrira Focal automatiquement." \
    "    2. Your browser will open Focal automatically."
else
  msg \
    "    1. Lancez './start.sh' pour ouvrir Focal dans votre navigateur." \
    "    1. Run './start.sh' to launch Focal in your browser."
fi
msg \
  "    3. En cas de souci au démarrage, consultez : data/server.log" \
  "    3. If anything ever fails to start, check: data/server.log"
echo ""
