# vla-robustness-bench

Does simple 2D image augmentation make a vision-language-action (VLA) policy robust to a moved
camera? This repo fine-tunes [SmolVLA](https://huggingface.co/docs/lerobot/smolvla) on
LIBERO-Spatial with and without augmentation of the third-person camera. It then tests both models
on 376 camera-shifted scenes from [LIBERO-Plus](https://arxiv.org/abs/2510.13626), and on several
follow-up tests that show what the augmentation changed.

![The same camera-shifted scene: baseline (left) fails, augmented model (right) succeeds](results/figures/a_vs_b.gif)

*Scene 664, with the camera orbited around the table. One example chosen for illustration; the
numbers below carry the claim.*

**In short**

- With the camera moved, success rises from **71.8% (baseline) to 91.8% (augmented)**. Clean
  success stays about the same (85.5% vs 87.5%).
- The augmented model gets there mostly by **not relying on the moved camera**: with that camera
  replaced by a black image, it still scores 91.8%. It relies more on the wrist camera instead.
- That has a cost: it is worse when the table texture changes (−7 points) or the robot starts in an
  unusual pose (−10 points). Neither model handles unusual start poses well (25% and 15%).

## The task

The policy controls a simulated Franka arm in [LIBERO](https://arxiv.org/abs/2306.03310) from two
cameras (a third-person "scene" camera and a wrist camera) and a language instruction, such as
*"pick up the black bowl between the plate and the ramekin and place it on the plate"*.
LIBERO-Plus re-renders the same scenes with the scene camera moved: orbited around the table,
turned in place, or moved farther away. None of these views appear in training.

![The original scene and camera-shifted versions of it from LIBERO-Plus](docs/images/libero_plus_camera.png)

## Results

| Model | Clean LIBERO-Spatial | Camera shifts |
| --- | --- | --- |
| Public checkpoint (`lerobot/smolvla_libero`) | 84.5% [78.8, 88.9] | 49.7% [44.7, 54.8] |
| Run A: baseline | 85.5% [80.0, 89.7] | 71.8% [67.1, 76.1] |
| Run B: augmented | 87.5% [82.2, 91.4] | 91.8% [88.5, 94.1] |

Success rate with 95% Wilson interval; 200 clean episodes (10 tasks × 20) and 376 camera-shift
scenes (1 episode each). Paired over the same scenes, Run B solves 91 scenes that Run A fails and
Run A solves 16 that Run B fails (McNemar p = 6×10⁻¹⁴). On the clean tasks the difference is not
significant (p = 0.64).

![Success rates by kind of camera shift and by LIBERO-Plus difficulty level](results/figures/camera_success.png)

The public checkpoint is shown for reference: it was trained by others with a different recipe,
so the gap between it and Run A is not part of this experiment. All camera scores use the same
cleaned instructions (see [Method](#method)).

## Follow-up tests

Two further tests (`scripts/probe.sh`), with no extra training:

1. **Hide one camera.** Repeat the camera test with the scene camera or the wrist camera replaced by
   a black image. This shows which camera each model relies on.
2. **Other changes.** Lighting, table textures, object layout and robot start pose, all from
   LIBERO-Plus and all unseen in training.

![Follow-up tests: one camera hidden, and four other kinds of change](results/figures/probe_success.png)

| Test (scenes) | Run A | Run B | B − A | Paired p |
| --- | --- | --- | --- | --- |
| Camera shifts, scene camera black (376) | 59.6% | 91.8% | +32.2 | 2×10⁻²⁷ |
| Camera shifts, wrist camera black (376) | 41.2% | 51.3% | +10.1 | 0.0008 |
| Lighting (292) | 91.1% | 90.8% | −0.3 | 1.0 |
| Table textures (258) | 94.2% | 87.2% | −7.0 | 0.006 |
| Object layout (385) | 72.7% | 81.3% | +8.6 | 0.002 |
| Robot start pose (350) | 25.1% | 15.4% | −9.7 | 0.0005 |

What this suggests:

- **Run B learned to work without the scene camera.** Its training blacked out that camera in 15%
  of samples (view dropout), and hiding it at test time costs nothing. Hiding the wrist camera costs
  Run B 40 points (Run A: 31). So much of the camera robustness comes from depending less on the
  scene camera, not from understanding the moved view.
- **This shifts the weak spot to the wrist view.** Run B does better where the scene camera's view
  changes (camera, layout) and worse where the wrist camera's view changes (table textures, start
  pose). That fits the result above, but it is an interpretation, not a separate test.
- **Unusual start poses are hard for both.** The demonstrations all start within about 2 cm and 0.3°
  of one hand pose. In this test the arm's joints are pushed away from that pose, and the gripper
  often starts tilted by 10–30°. In a sample of 20 such scenes, no training frame matched that tilt
  early in the task, and success falls as the push grows (Run A: 81% for the smallest, 10% for
  the largest).

**Run C (in progress)** trains Run B's recipe with the wrist camera also hidden in 15% of samples
(never both cameras at once), to test whether the model then uses both cameras.
`bash scripts/run_c.sh results` compares it with Runs A and B.

## Method

- **Model:** SmolVLA (450M parameters), fine-tuned from `lerobot/smolvla_base`. The
  vision-language model stays frozen; the action expert and projection layers train (99.9M
  parameters). The policy predicts chunks of 50 actions with flow matching and re-plans every 10.
- **Data:** the 432 LIBERO-Spatial demonstrations in `lerobot/libero`. No LIBERO-Plus data is used
  for training.
- **Training:** 30,000 steps, batch size 32 (about 18 epochs), fp32 weights with bf16 autocast,
  seed 1000. About 4.5 h per run on one RTX 3090.
- **Run B** is Run A plus the augmentation below, on the scene camera only. The configs differ only
  in that block: `diff configs/runs/run_a_baseline.yaml configs/runs/run_b_augment.yaml`.

| Augmentation | Setting | Imitates |
| --- | --- | --- |
| Random crop, resized back | 80–100% of the area | Camera closer or sideways |
| Perspective warp | 0.2, in half of the samples | Tilt or pan |
| Rotation | ±5° | Camera roll |
| Color jitter | brightness, contrast, saturation 0.3; hue 0.05 | Lighting |
| Gaussian noise | standard deviation 0.02 | Sensor noise |
| View dropout | black image in 15% of samples | Unusable scene camera |

![Training images: original scene view, augmented scene view, and the unchanged wrist view](docs/images/augment_examples.png)

**Evaluation.** One script (`scripts/eval.sh`) scores every model with the same seed and settings,
so results differ only by the model. Statistics are per-episode success with Wilson intervals, and
exact McNemar tests for paired comparisons on the same scenes.

**Instructions are cleaned.** LIBERO-Plus appends a code such as `view 0 0 100 2 352 initstate 0` to
each scene's instruction. We remove it, so the score measures the perturbation and not the odd text.
On 63 scenes, the public checkpoint solved 18 with the code and 32 without it. Our numbers are
therefore not directly comparable with scores measured on the original instructions.

## Reproduce

Needs Linux and an NVIDIA GPU. Times are for an RTX 3090 (24 GB). Checkpoints take about 7.6 GB per
run, and the LIBERO-Plus assets about 9 GB.

```bash
make train-ab                              # train Run A, then Run B                     ~9-10 h
make eval-all                              # public, Run A, Run B; clean + camera        ~3-4 h
make results                               # table, paired tests, results figure
bash scripts/probe.sh start --parallel     # follow-up tests of Runs A and B             ~5-6 h
make probe-figure                          # follow-up figure
bash scripts/run_c.sh start --parallel     # optional: train and test Run C              ~7 h
make gif                                   # list scenes, then: make gif TASK=<id>
```

Long jobs run in the background; `probe.sh` and `run_c.sh` also take `status`, `results` and `stop`,
and continue where they stopped. `--parallel` runs two evaluations at once; it needs about 12 GB of
free RAM. `make help` lists every target, and `make lint test` runs the checks (no GPU needed).

### Environment 1: `vla` (training and clean evaluation)

The order of the pip steps matters.

```bash
conda env create -f environment.yml       # Python 3.12, ffmpeg, dev tools, MUJOCO_GL=egl
conda activate vla

# Load the env's own C++ runtime first. Without it, lerobot-train fails with
# "CXXABI_1.3.15 not found" (the system libstdc++ is too old for conda-forge's libraries).
conda env config vars set LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
conda deactivate && conda activate vla

# PyTorch for CUDA 12.6 (works with NVIDIA drivers older than 580.65)
pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision
pip install --index-url https://download.pytorch.org/whl/cpu "torchcodec<0.18"

# LeRobot from source, pinned, in the folder next to this repo
git clone https://github.com/huggingface/lerobot.git ../lerobot
git -C ../lerobot checkout 09227cf4ec76287a2a3858645b532418b799cdf1
pip install -e "../lerobot[smolvla,libero,training]"

pip install -e ".[dev]"                   # this package
python scripts/check_env.py
```

### Environment 2: `vla-plus` (LIBERO-Plus evaluation)

LIBERO-Plus installs under the same `libero` package name, so it gets its own environment, cloned
from the first. Run from the folder that contains this repo.

```bash
conda create -y -n vla-plus --clone vla && conda activate vla-plus
git clone https://github.com/sylvestf/LIBERO-plus.git
git -C LIBERO-plus checkout 4976dc30028e805ff8094b55501d532c48fec182
pip install "robosuite==1.4.1" bddl easydict mujoco wand scikit-image gym
pip install --no-deps -e LIBERO-plus && pip uninstall -y hf-libero

# Its own paths: the fork's root on PYTHONPATH, its own LIBERO config file, its own libstdc++
conda env config vars set PYTHONPATH=$PWD/LIBERO-plus LIBERO_CONFIG_PATH=$HOME/.libero-plus \
  MUJOCO_GL=egl PYTHONNOUSERSITE=1 LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
conda deactivate && conda activate vla-plus
(cd ~ && python -c "import libero.libero")   # first import asks about a dataset folder: answer N

# Scene assets (about 9 GB unpacked); they must end up in LIBERO-plus/libero/libero/assets
hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir LIBERO-plus/_downloads
unzip -q LIBERO-plus/_downloads/assets.zip -d LIBERO-plus/_downloads/extract
mv "$(find LIBERO-plus/_downloads/extract -type d -name assets | head -1)" LIBERO-plus/libero/libero/assets
rm -rf LIBERO-plus/_downloads
```

The evaluation scripts switch between the two environments themselves. Each step is explained in
the [implementation plan](<docs/VLA Implementation Plan Phases for Claude Code.md>) (Phase 2).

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

- **One training seed per model.** The intervals cover chance in the evaluation, not in training.
- **One suite, in simulation only.** LIBERO-Spatial; other suites and real robots are not tested.
- **2D warps are not camera moves.** They can't reproduce parallax or objects hiding each other.
- **The crop only zooms in**, although 76 of the 376 scenes move the camera farther away.
- **Frozen vision encoder.** The augmentation can only teach the action expert to cope with
  changed image features; it can't change the features.
- **The follow-up interpretation is indirect.** Hiding a camera shows what a model relies on, not
  why it fails in a particular scene.

## Repository layout

| Path | Contents |
| --- | --- |
| `configs/` | One YAML per training run, the training episodes, the evaluated camera scenes |
| `src/vla_robust/` | The logic: config, augmentation, evaluation helpers, statistics, figures |
| `scripts/` | Command-line programs: training, evaluation, follow-up tests, figures |
| `results/` | Summary tables and figures |
| `tests/` | Unit tests; no GPU or simulator needed |
| `docs/` | The [codebase guide](<docs/VLA Codebase Guide.md>), background notes on action chunking, flow matching, SmolVLA and LIBERO-Plus, and measured setup details |

## Acknowledgements

Built on [LeRobot](https://github.com/huggingface/lerobot),
[SmolVLA](https://arxiv.org/abs/2506.01844), [LIBERO](https://arxiv.org/abs/2306.03310) and
[LIBERO-Plus](https://arxiv.org/abs/2510.13626). Licensed under Apache-2.0.
