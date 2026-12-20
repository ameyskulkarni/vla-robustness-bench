# vla-robustness-bench

Does cheap 2D image augmentation make a vision-language-action (VLA) policy robust to a moved
camera? This repo fine-tunes [SmolVLA](https://huggingface.co/docs/lerobot/smolvla) on
LIBERO-Spatial twice, with and without augmentation of the third-person camera, and scores both
models on the 376 camera-shift variants of LIBERO-Plus.

> **Status: the code is complete, the results are pending.** Runs A and B have not been trained and
> evaluated yet, so this README shows no results.

<!-- RESULTS. When `make results` and `make gif` have run:
     1. Replace the status note above with one sentence that states the finding, with numbers.
     2. Paste results/headline.md below and delete these comment markers.

## Result

(paste results/headline.md here)

Success rate with 95% Wilson interval: 200 clean episodes, 376 camera-shift variants, one training
seed per model.

![Same camera-shifted scene: baseline left, augmented right](results/figures/a_vs_b.gif)

*One example, chosen for illustration; the table carries the claim.*

![Success rates by kind of camera shift and by difficulty level](results/figures/camera_success.png)

**Failures.** (three lines from your labels: `make count-labels`)
-->

## Method

- **Model:** SmolVLA (450M parameters), fine-tuned from `lerobot/smolvla_base`. The vision-language
  model stays frozen; the action expert and projection layers train (99.9M parameters).
- **Data:** the 432 LIBERO-Spatial episodes of `lerobot/libero`. No LIBERO-Plus data is used for
  training, so the test views stay unseen.
- **Run A (baseline):** 30,000 steps, batch size 32, fp32 weights with bf16 autocast, seed 1000.
- **Run B (augmented):** the same recipe plus the augmentation below, on the third-person camera only.
  The wrist camera is never changed.
- **Evaluation:** one script for every model. Clean: 10 tasks × 20 episodes. Camera: 376 LIBERO-Plus
  variants, 1 episode each. The policy re-plans every 10 steps.

| Augmentation | Setting | Imitates |
| --- | --- | --- |
| Random crop, resized back | 80–100% of the area | Camera closer or sideways |
| Perspective warp | 0.2, in half of the samples | Tilt or pan |
| Rotation | ±5° | Camera roll |
| Color jitter | brightness, contrast, saturation 0.3; hue 0.05 | Lighting |
| Gaussian noise | standard deviation 0.02 | Sensor noise |
| View dropout | black image in 15% of samples | Unusable scene camera |

![Training images before and after augmentation, with the wrist view](results/figures/augment_grid.png)

**Instructions are cleaned.** LIBERO-Plus appends a code such as `view 0 0 100 2 352 initstate 0` to the
instruction of each camera variant. We remove it, so that the score measures the camera shift and not
the odd text. In a check on 63 variants, the public checkpoint `lerobot/smolvla_libero` solved 18 with the
code and 32 without it. Our camera scores are therefore not directly comparable with scores measured on
the original instructions.

## Reproduce

Needs Linux and an NVIDIA GPU. Times are for an RTX 3090 (24 GB). Checkpoints take about 15 GB.

```bash
make train-ab        # train Run A, then Run B                          ~9-10 h
make eval-smoke      # optional: test every evaluation on one task      ~8 min
make eval-all        # public checkpoint, Run A, Run B; clean + camera  ~3-4 h
make results         # results/summary.csv, headline table, figure
make failures        # pick 30 failed episodes to label by hand
make count-labels    # after filling in results/failure_labels.csv
make gif             # list candidate scenes, then: make gif TASK=<id>
```

`make help` lists every target. `make lint test` runs the checks; it needs no GPU or simulator.

### Environment 1: `vla` (training and clean evaluation)

The order of the pip steps matters.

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

### Environment 2: `vla-plus` (camera evaluation)

LIBERO-Plus replaces the `libero` package, so it needs its own environment. Follow the commands of
Phase 2 in the [implementation plan](<docs/VLA Implementation Plan Phases for Claude Code.md>), which
also explain each step. `make eval-all` switches between the two environments by itself.

## Pinned versions

| Component | Version |
| --- | --- |
| LeRobot | commit `09227cf4ec76287a2a3858645b532418b799cdf1` (0.7.2) |
| LIBERO-Plus | commit `4976dc30028e805ff8094b55501d532c48fec182` |
| `lerobot/libero` (dataset) | revision `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4` |
| `lerobot/smolvla_base` | revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` |
| `lerobot/smolvla_libero` | revision `1611e7bf8e0769ca05e39c7604fdee32a96dd82d` |
| PyTorch | 2.14.1+cu126, torchvision 0.29.1+cu126, torchcodec 0.17.0+cpu |
| Python | 3.12 |

## Limitations

- **One training seed per model.** The intervals cover luck in the evaluation, not luck in training.
- **One suite and one kind of perturbation:** LIBERO-Spatial with camera shifts, in simulation only.
- **2D warps are not camera moves.** They can't reproduce parallax or objects hiding each other.
- **No zoom-out.** The crop only zooms in, but 76 of the 376 variants move the camera farther away.
- **Frozen vision encoder.** The augmentation can only teach the action expert to cope with changed
  features; it can't change the features.

## Next steps

Unfreeze the vision encoder; train without view dropout to measure its share; add a small feature
adapter; render the demonstrations from new 3D viewpoints.

## Repository layout

| Path | Contents |
| --- | --- |
| `configs/` | One YAML per training run, the training episodes, the evaluated variants |
| `src/vla_robust/` | The logic: config, augmentation, evaluation subset, statistics, figures |
| `scripts/` | Thin command-line programs around it |
| `results/` | Tables, figures and failure labels |
| `docs/` | Start with the [codebase guide](<docs/VLA Codebase Guide.md>); also the implementation plan, background notes, measured speeds |

## Acknowledgements

Built on [LeRobot](https://github.com/huggingface/lerobot),
[SmolVLA](https://arxiv.org/abs/2506.01844), [LIBERO](https://arxiv.org/abs/2306.03310) and
[LIBERO-Plus](https://arxiv.org/abs/2510.13626). Licensed under Apache-2.0.
