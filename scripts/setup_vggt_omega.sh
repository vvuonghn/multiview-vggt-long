#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
source_dir="${VGGT_OMEGA_SOURCE_DIR:-${repo_root}/third_party/vggt-omega}"
checkpoint="${VGGT_OMEGA_CHECKPOINT:-${repo_root}/weights/vggt_omega_1b_512.pt}"
revision="${VGGT_OMEGA_REVISION:-f6c3c5bb26cdaa2e1525e8f9d08acb74ebfcf447}"

if [[ ! -x "${python_bin}" ]]; then
    echo "Python environment is not executable: ${python_bin}" >&2
    exit 1
fi

if [[ ! -d "${source_dir}/.git" ]]; then
    mkdir -p "$(dirname "${source_dir}")"
    git clone https://github.com/facebookresearch/vggt-omega.git "${source_dir}"
fi
git -C "${source_dir}" fetch origin "${revision}"
git -C "${source_dir}" checkout --detach "${revision}"

"${python_bin}" -m pip install --no-deps --editable "${source_dir}"

if [[ -f "${checkpoint}" ]]; then
    echo "VGGT-Omega checkpoint already exists: ${checkpoint}"
else
    mkdir -p "$(dirname "${checkpoint}")"
    echo "Downloading gated facebook/VGGT-Omega checkpoint..."
    echo "If this fails with 401/403, request access at https://huggingface.co/facebook/VGGT-Omega and run: hf auth login"
    "$(dirname "${python_bin}")/hf" download facebook/VGGT-Omega vggt_omega_1b_512.pt \
        --local-dir "$(dirname "${checkpoint}")"
fi

"${python_bin}" -c "from vggt_omega.models import VGGTOmega; print('VGGT-Omega setup OK')"
echo "Checkpoint: ${checkpoint}"
