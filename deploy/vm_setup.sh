#!/usr/bin/env bash
# Runs on the GPU machine once: Isaac Sim 5.1 from NVIDIA's package index into
# a Python 3.11 environment, then this project into the same environment.
set -euo pipefail
# The image ships the compute-only server driver; rendering needs its graphics
# libraries (same version), the Vulkan loader and the X11 client libraries.
DRIVER=$(dpkg-query -W -f='${Version}' nvidia-utils-580-server)
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "libnvidia-gl-580-server=$DRIVER" \
  libvulkan1 vulkan-tools libgl1 libglu1-mesa libegl1 libx11-6 libxext6 libxrender1 libxi6 \
  libxkbcommon0 libsm6 libxt6 >/dev/null
vulkaninfo --summary 2>/dev/null | grep -q "NVIDIA L4" || { echo "Vulkan cannot see the GPU" >&2; exit 1; }
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH="$HOME/.local/bin:$PATH"
uv venv -q --python 3.11 ~/isaac
uv pip install -q --python ~/isaac/bin/python "isaacsim[all,extscache]==5.1.0" \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
uv pip install -q --python ~/isaac/bin/python -e ~/simcapture
# Isaac Sim pins NumPy 1.26; pyarrow 16 is the newest that runs on it.
uv pip install -q --python ~/isaac/bin/python "pyarrow>=16,<17"
# The user accepted NVIDIA's Omniverse license for this project.
grep -q OMNI_KIT_ACCEPT_EULA ~/.bashrc || echo 'export OMNI_KIT_ACCEPT_EULA=YES' >> ~/.bashrc
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
