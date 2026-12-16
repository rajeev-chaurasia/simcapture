#!/usr/bin/env bash
# Runs on the GPU machine once: Isaac Sim 5.1 from NVIDIA's package index into
# a Python 3.11 environment, then this project into the same environment.
set -euo pipefail
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH="$HOME/.local/bin:$PATH"
uv venv -q --python 3.11 ~/isaac
uv pip install -q --python ~/isaac/bin/python "isaacsim[all,extscache]==5.1.0" \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
uv pip install -q --python ~/isaac/bin/python -e ~/simcapture
# The user accepted NVIDIA's Omniverse license for this project.
grep -q OMNI_KIT_ACCEPT_EULA ~/.bashrc || echo 'export OMNI_KIT_ACCEPT_EULA=YES' >> ~/.bashrc
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
