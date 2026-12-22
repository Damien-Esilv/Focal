#!/bin/bash
# CI only, inside a Fedora container: install the .rpm, open Focal, run a full search, then kill the window.
set -euo pipefail
SECONDS=0
# keepcache: the folder of the packages is kept between runs. minrate: leave a mirror below 200 kB/s
dnf install -y --setopt=install_weak_deps=False --setopt=keepcache=True --setopt=minrate=200k --setopt=timeout=15 /repo/*.rpm \
  xorg-x11-server-Xvfb dbus-daemon procps-ng python3.12 > /tmp/dnf.log 2>&1 || { tail -30 /tmp/dnf.log; exit 1; }
command -v zenity
grep "Need to download" /tmp/dnf.log; echo "Installed in ${SECONDS} s"
python3.12 -m venv /tmp/venv
/tmp/venv/bin/pip install -q -c /repo/constraints.txt numpy pillow pillow-heif

export HOME=/tmp/home
mkdir -p "$HOME"
xvfb-run -a dbus-run-session focal-desktop > /tmp/desktop.log 2>&1 &
/tmp/venv/bin/python /repo/scripts/e2e_api_check.py --app-data-dir "$HOME/.local/share/com.damienesilv.focal" \
  --group-photo /repo/t1.jpg --report /repo/report-installer-fedora.json || { cat /tmp/desktop.log; exit 1; }

pkill -x focal-desktop
sleep 4
if pgrep -f focal-server/focal-server; then echo "::error::focal-server is still running after Focal was killed"; exit 1; fi
rpm -e "$(rpm -qa | grep -i '^focal')"
test ! -e /usr/bin/focal-desktop
