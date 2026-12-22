#!/usr/bin/env bash
# U1 Scan Studio setup (Linux): a private Python 3.10 environment in .venv (uv, no system Python needed), the
# packages, optionally the model-building packages (NVIDIA or AMD graphics card), and an application-menu entry.
#   ./setup.sh [--gpu auto|yes|no] [--no-shortcut]   (AMD card: about 6 GB download, 16 GB on disk)
# Run again any time: it only adds what is missing. Needs x86_64 and glibc 2.35+ (Ubuntu 22.04, Debian 12, Fedora 36).
set -euo pipefail
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP"
GPU=auto; SHORTCUT=1
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="${2:-}"; shift 2 ;;
    --gpu=*) GPU="${1#*=}"; shift ;;
    --no-shortcut) SHORTCUT=0; shift ;;
    -h|--help) sed -n 2,5p "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)"; exit 2 ;;
  esac
done
case "$GPU" in auto|yes|no) ;; *) echo "--gpu takes auto, yes or no"; exit 2 ;; esac
mkdir -p .tools
exec > >(tee -a .tools/setup.log) 2>&1
trap 'echo; echo "Setup failed. Log: $APP/.tools/setup.log"' ERR
step() { printf '\n== %s\n' "$1"; }

[ "$(uname -m)" = x86_64 ] || { echo "U1 Scan Studio needs an x86_64 PC (this is $(uname -m))."; exit 1; }

# 1. uv (a small Python installer, kept inside the app folder)
UV="$APP/.tools/uv/uv"
if [ ! -x "$UV" ]; then
  step "Downloading uv"
  mkdir -p .tools/uv
  url="https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-unknown-linux-gnu.tar.gz"
  if command -v curl >/dev/null 2>&1; then curl -fsSL "$url"; else wget -qO- "$url"; fi | tar -xz -C .tools/uv --strip-components=1
fi
export UV_PYTHON_INSTALL_DIR="$APP/.tools/python" UV_CACHE_DIR="$APP/.tools/cache"

# 2. Python 3.10 + packages
PY="$APP/.venv/bin/python"
if [ ! -x "$PY" ]; then step "Python 3.10"; "$UV" venv .venv --python 3.10 --managed-python; fi
step "Packages"
"$UV" pip install --python "$PY" -r requirements.txt

# 3. the window (Qt WebEngine) needs a few system libraries: name the missing ones
step "Checking system libraries"
QT="$("$PY" -c 'import os, PyQt6; print(os.path.join(os.path.dirname(PyQt6.__file__), "Qt6"))')"
missing="$( { ldd "$QT/plugins/platforms/libqxcb.so" "$QT/lib/libQt6WebEngineCore.so.6" 2>/dev/null || true; } | awk '/not found/ {print $1}' | sort -u | tr '\n' ' ')"
if [ -n "$missing" ]; then
  echo "Missing system libraries for the app window: $missing"
  echo "Ubuntu / Debian:  sudo apt install libnss3 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libegl1 libasound2 libxcomposite1 libxdamage1 libxrandr2 libxtst6"
  FPK="nss libxkbcommon-x11 xcb-util-cursor xcb-util-wm xcb-util-keysyms libglvnd-egl alsa-lib libXcomposite libXdamage libXrandr libXtst"
  if [ -e /run/ostree-booted ]; then   # Fedora Atomic (Silverblue, Kinoite): no dnf on the host
    echo "Fedora Silverblue / Kinoite:  sudo rpm-ostree install $FPK   (then restart the PC)"
  else
    echo "Fedora:           sudo dnf install $FPK"
  fi
  echo "Then start U1 Scan Studio (no need to run setup again)."
else
  echo "ok"
fi

# 4. model building: NVIDIA (CUDA) or AMD (ROCm, experimental) graphics card
has_nvidia=0; command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && has_nvidia=1
# AMD: the chips the ROCm build of PyTorch has code for (torch.cuda.get_arch_list()), as the kernel names them (gfx1201 = 120001)
has_amd=0
for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do
  [ -r "$f" ] || continue
  case "$(awk '$1 == "gfx_target_version" {print $2}' "$f" 2>/dev/null)" in
    90000|90006|90008|90010|90402|90500|100300|110000|110001|110002|110003|110500|110501|120000|120001) has_amd=1 ;;
  esac
done
if [ "$GPU" = auto ]; then GPU=$([ $has_nvidia = 1 ] || [ $has_amd = 1 ] && echo yes || echo no); fi
if [ "$GPU" = yes ] && [ $has_nvidia = 0 ] && [ $has_amd = 0 ]; then
  echo "No NVIDIA driver (nvidia-smi) and no supported AMD card found: skipping model building. Scans can be exported and built on another PC."; GPU=no
fi
if [ "$GPU" = yes ] && [ $has_nvidia = 1 ]; then
  step "Model building (PyTorch with CUDA, about 3 GB)"
  "$UV" pip install --python "$PY" --index-strategy unsafe-best-match -r requirements-gpu.txt
  "$PY" -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
elif [ "$GPU" = yes ]; then
  step "Model building for AMD, experimental (PyTorch with ROCm, about 6 GB download, 16 GB on disk)"
  "$UV" pip install --python "$PY" --index-strategy unsafe-best-match -r requirements-gpu-amd.txt
  if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
    echo "This user has no access to the graphics card. Run:  sudo usermod -aG render,video $USER   then log out and in again."
  else
    "$PY" tools/gpu.py || echo "The graphics card check failed (see above): scans work, but build the models on another PC."
  fi
  command -v gcc >/dev/null 2>&1 || command -v clang >/dev/null 2>&1 || echo "No C compiler found: builds work but are slower. Install gcc to speed them up."
else
  echo "Model building not installed: this PC scans; export scans to build them on a PC with an NVIDIA card (or AMD on Linux)."
fi

# 5. application menu entry
chmod +x "$APP/u1-scan-studio" "$APP/setup.sh" 2>/dev/null || true
if [ $SHORTCUT = 1 ]; then
  step "Application menu"
  dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"; mkdir -p "$dir"
  cat > "$dir/u1-scan-studio.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=U1 Scan Studio
Comment=3D scanning with the Snapmaker U1 camera and a turntable
Exec="$APP/u1-scan-studio"
Icon=$APP/app/icon.png
Terminal=false
Categories=Graphics;3DGraphics;
EOF
  command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$dir" >/dev/null 2>&1 || true
  echo "added: $dir/u1-scan-studio.desktop"
fi
step "Done. Start U1 Scan Studio from the application menu, or run: $APP/u1-scan-studio"
