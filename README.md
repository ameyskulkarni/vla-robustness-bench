# vla-robustness-bench

Measuring and improving how well the SmolVLA vision-language-action policy handles camera-viewpoint
shifts, evaluated on LIBERO-Spatial and the camera category of LIBERO-Plus.

**Status: in progress.** Results, figures and full reproduction steps will be added when the
experiments are finished.

## Setup (current state)

Linux with an NVIDIA GPU (24 GB) is assumed. The order of the pip steps matters, so follow it exactly.

```bash
conda env create -f environment.yml       # Python 3.12, ffmpeg, dev tools, MUJOCO_GL=egl
conda activate vla

# Load the env's own C++ runtime first. Without this, `import torch` loads the system libstdc++,
# which is too old for conda-forge's ICU/SQLite, and lerobot-train fails with
# "CXXABI_1.3.15 not found". LD_PRELOAD changes only this one library (unlike LD_LIBRARY_PATH,
# which would also swap in conda's libEGL and break MuJoCo's GPU rendering).
conda env config vars set LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
conda deactivate && conda activate vla

# PyTorch for CUDA 12.6 (works with NVIDIA drivers older than 580.65)
pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision
pip install --index-url https://download.pytorch.org/whl/cpu "torchcodec<0.18"

# LeRobot from source, pinned (run in the folder next to this repo)
git clone https://github.com/huggingface/lerobot.git ../lerobot
git -C ../lerobot checkout 09227cf4ec76287a2a3858645b532418b799cdf1
pip install -e "../lerobot[smolvla,libero,training]"

# This package, plus git hooks
pip install -e ".[dev]"
pre-commit install
python scripts/check_env.py
```

## Pinned versions

| Component | Version |
| --- | --- |
| LeRobot | commit `09227cf4ec76287a2a3858645b532418b799cdf1` (0.7.2) |
| PyTorch | 2.14.1+cu126, torchvision 0.29.1+cu126, torchcodec 0.17.0+cpu |
| Python | 3.12 |
