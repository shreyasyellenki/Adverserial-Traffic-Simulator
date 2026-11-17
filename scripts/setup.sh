#!/usr/bin/env bash
# Rebuild the local environment after a fresh clone.
# third_party/ is gitignored, so this script is what checks out CTG,
# the trajdata fork, and spline-planner and installs them.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CTG_REV="f916c008c3ecf2360bfa050639606eaab7c207f5"
TRAJDATA_REV="79ea54ce36d8b2b09b4bb4b43579ef2520352158"
PPLAN_REV="c3d172917f337531209149546670503fa8ed1d3c"

clone_at() {
  local url="$1" dest="$2" rev="$3"
  if [[ ! -d "$dest/.git" ]]; then
    git clone "$url" "$dest"
  fi
  git -C "$dest" fetch --depth 1 origin "$rev"
  git -C "$dest" checkout "$rev"
}

if [[ ! -x .venv/bin/python ]]; then
  if command -v python3.9 >/dev/null 2>&1; then
    python3.9 -m venv .venv
  elif command -v conda >/dev/null 2>&1; then
    conda create -y -p .venv python=3.9 pip setuptools wheel
  else
    echo "Python 3.9 was not found and conda is not installed." >&2
    echo "Install Python 3.9, then run this script again." >&2
    exit 1
  fi
fi

# pip 26 rejects pytorch-lightning==1.8.3.post0 because that release has invalid metadata.
.venv/bin/python -m pip install 'pip==24.0' setuptools wheel

clone_at "https://github.com/NVlabs/CTG.git" third_party/CTG "$CTG_REV"
clone_at "https://github.com/AIasd/trajdata.git" third_party/trajdata "$TRAJDATA_REV"
clone_at "https://github.com/NVlabs/spline-planner.git" third_party/Pplan "$PPLAN_REV"

# CTG pins torch==1.11. On macOS that resolves to the CPU wheel. Do not install
# the README's torch==1.11.0+cu113 pin here; scene loading does not need a GPU.
# l5kit is skipped: it requires numpy~=1.19 while CTG pins numpy==1.23.4, and
# CTG does not import it for the nuScenes path.
# torchtext is pinned to 0.12.0 so pip does not upgrade torch.
.venv/bin/python -m pip install \
  'numpy==1.23.4' \
  'pytorch-lightning==1.8.3.post0' \
  'wandb' \
  'torch==1.11' \
  'torchvision==0.12.0' \
  'torchtext==0.12.0' \
  'pyemd' \
  'h5py' \
  'imageio-ffmpeg' \
  'casadi' \
  'protobuf==3.20.1' \
  'einops==0.6.0'

# These repos have no top-level __init__.py. The default editable installer
# records an empty package map, so import fails. compat mode puts the repo root
# on the path, which is what their original setup.py develop install did.
.venv/bin/python -m pip install -e third_party/CTG --no-deps --config-settings editable_mode=compat

.venv/bin/python -m pip install -r third_party/trajdata/trajdata_requirements.txt
.venv/bin/python -m pip install -e third_party/trajdata

# trajdata_requirements pulls numpy 2 and opencv 5. numpy 2 breaks pandas 1.4,
# and opencv 5 requires numpy 2. Put both back to versions that match CTG.
.venv/bin/python -m pip install 'numpy==1.23.4' 'opencv-python==4.10.0.84'

.venv/bin/python -m pip install -e third_party/Pplan --config-settings editable_mode=compat

.venv/bin/python -c "import trajdata, tbsim, torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "Setup finished. Activate with: source .venv/bin/activate"
