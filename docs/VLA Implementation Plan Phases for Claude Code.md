# VLA Implementation Plan: Phases for Claude Code

Dec 14, 2026 · @Cooldude

This plan builds the first version of the camera-robustness project in eight phases, from an empty machine to a published GitHub repo. Hand it to Claude Code and say "teach me how to implement Phase X".

## Instructions for Claude Code

You are teaching, not just building. The learner is new to robot learning, wants to understand every design decision, and wants hands-on experience. You write most of the code; they must understand every file and run every command themselves.

**When asked "teach me how to implement Phase X":**

1. **Check the starting point.** Confirm the previous phase's checkpoint passes (run its verification commands or ask the learner to). If it doesn't, fix that first.
2. **Frame the phase in 3–4 sentences:** what we build, why the project needs it, and what "done" looks like.
3. **Teach the concepts first** listed under the phase, in plain words with a small example, before any code. Keep each to a few minutes.
4. **One file at a time.** Before writing a file, explain what it is for, its inputs and outputs, and the main design choice. Write it. Then walk through the important lines and ask the learner one question about it before moving on.
5. **The learner runs every command.** Give the command, explain each flag, and ask them to paste the output. Ask them to predict the result first when it is interesting (a tensor shape, a success rate, a parameter count). Never run long jobs silently on their behalf.
6. **Verify.** Run the phase's checkpoint commands and tests together. Explain any failure before fixing it.
7. **Quiz.** Ask 2–3 of the phase's review questions. Let the learner answer first, then correct or deepen. Have them write the answers in their own words in `docs/learning_log.md`.
8. **Commit.** Have the learner stage, review the diff, and commit with a conventional message (for example `feat(augment): add agentview-only camera augmentation`).

**Rules that hold in every phase:**

- **Don't expand scope.** Build only what the phase lists. Anything else goes in the "Out of scope" list at the end.
- **Check the installed LeRobot before writing code against it.** LeRobot changes fast; module paths and flags in this plan were checked against `main` on 2026-12-10. Use `grep`, `python -c "import ...; help(...)"` or `lerobot-train --help` and show the learner how you checked.
- **Verify every step the learner reports.** Don't take pasted output or the learner's reading of it on trust. Read the output critically, and where the machine is reachable, check it independently (for example `nvidia-smi --query-gpu=...`, `python -c "import torch; ..."`, `git rev-parse HEAD`, `conda env list`). If the learner's conclusion or a stated system fact (driver version, CUDA support, GPU memory, installed package, which env is active) is wrong or incomplete, say so plainly, show the evidence, and explain the correct reading. This applies to Claude Code's own earlier statements too: if a check shows one was wrong, correct it openly.
- **Fixed experimental settings:** `n_action_steps=10` for every evaluation; fp32 weights with bf16 autocast (`--accelerator.mixed_precision=bf16`), never `--policy.dtype=bfloat16` for training; same steps, batch size, seed and evaluation episodes for every run.
- **Never train on LIBERO-Plus data.** It is the test set.
- **Keep the clean-code conventions** in the section below. Small modules, type hints, tests for pure logic, no hard-coded paths.
- **Pace:** stop after each file and each command for the learner's response. If they say "just do it", still give a one-paragraph explanation of what was written.

## Scope and weekend schedule

This is the trimmed first version agreed in the assessment: Runs A and B only, the LIBERO-Spatial suite only, and only the camera-viewpoint category of LIBERO-Plus. The headline result is one table and one plot: success on clean Spatial and on camera-shifted Spatial, for the baseline (Run A) and the augmented model (Run B).

**Assumed hardware:** Linux (LIBERO and MuJoCo need it), one NVIDIA GPU with 24 GB, about 100 GB free disk.

| Phase | What you build | Your time | Machine time | When |
| --- | --- | --- | --- | --- |
| 0 | Conda env, PyTorch, LeRobot, repo skeleton, GitHub | 2–3 h | installs | Friday evening |
| 1 | Smoke test: simulator + public checkpoint, speed numbers | 1 h | 30 min | Friday evening |
| 2 | LIBERO-Plus env + camera evaluation subset | 2 h | 30 min | Saturday morning |
| 3 | Diagnose the public checkpoint (clean vs camera) | 30 min | 3–5 h eval | Saturday, in background |
| 4 | Baseline training, Run A | 1.5 h | 5–8 h train | Start Saturday midday |
| 5 | Augmentation module + tests, Run B | 3 h | 5–8 h train | Build Saturday afternoon, train Saturday night |
| 6 | Evaluate A and B, statistics, plots, failure labels | 3 h | 6–10 h eval | Sunday (eval may run into Sunday night) |
| 7 | README, GIF, release | 2 h | — | Sunday evening |

Machine times are estimates; Phase 1 measures the real numbers, and step counts are set from them. If training or evaluation runs past Sunday, finish them on weekday nights; that is the "extra time for training" allowance and needs no new work from you.

The GPU is shared: Phase 3's evaluation and Run A can overlap only if memory allows. If either runs out of memory, run them one after the other and do Phase 5's coding in the meantime.

## Repo name and structure

**Repo name: `vla-robustness-bench`** (local path `~/projects/vla-robustness-bench`). The name is model-agnostic on purpose: v1 studies SmolVLA under camera shifts, but the same harness can later take other VLAs and other perturbation categories.

External clones (LeRobot, LIBERO-Plus) live next to it in `~/projects/`.

The Python package inside is `vla_robust` (short, importable). The repo is a thin, tested layer on top of LeRobot: LeRobot does the training and evaluation, and your code adds the augmentation, the evaluation subset, the analysis and the reproducible configs. You do not fork LeRobot.

```text
vla-robustness-bench/
├── README.md                  # result first, then reproduction steps
├── pyproject.toml             # package metadata, dependencies, ruff/mypy/pytest settings
├── environment.yml            # conda spec for the main env (vla)
├── Makefile                   # short aliases: make lint, make test, make train RUN=a ...
├── .pre-commit-config.yaml    # ruff + basic hygiene hooks on every commit
├── .gitignore                 # outputs/, data caches, videos, .env
├── configs/
│   ├── runs/run_a_baseline.yaml   # one file per training run
│   ├── runs/run_b_augment.yaml
│   ├── data/spatial_episodes.json # generated list of training episodes
│   └── eval/camera_subset.json    # generated list of LIBERO-Plus task ids
├── src/vla_robust/
│   ├── __init__.py
│   ├── config.py              # typed dataclasses for run configs
│   ├── data/episodes.py       # pick LIBERO-Spatial episodes from lerobot/libero
│   ├── augment/camera.py      # geometric + photometric transform
│   ├── augment/view_dropout.py
│   ├── augment/wrapper.py     # applies both to the agentview camera only
│   ├── eval/subsets.py        # camera subset from task_classification.json
│   ├── analysis/stats.py      # Wilson confidence intervals
│   ├── analysis/results.py    # eval JSON -> tidy table
│   └── analysis/plots.py
├── scripts/                   # thin CLIs; logic lives in src/
│   ├── check_env.py
│   ├── make_camera_subset.py
│   ├── select_episodes.py
│   ├── preview_augment.py
│   ├── train.py
│   ├── eval.sh
│   ├── summarize.py
│   ├── plot_results.py
│   ├── sample_failures.py
│   └── make_gif.py
├── tests/                     # fast unit tests, no GPU or simulator needed
├── results/                   # small committed outputs: CSV tables, figures, failure labels
├── docs/learning_log.md       # your answers to the review questions
└── outputs/                   # gitignored: checkpoints, eval videos, logs
```

You create files only when a phase needs them, so the tree grows phase by phase.

## Clean-code conventions

| Area | Convention | Why it matters |
| --- | --- | --- |
| Layout | `src/` layout package; `scripts/` are thin CLIs (parse args, call a function in `src/`, exit) | Logic is importable and testable; scripts stay readable |
| Module size | One responsibility per module, roughly under 200 lines; functions under \~40 lines | Easy to explain file by file |
| Typing | Type hints on every public function; `from __future__ import annotations`; tensors documented with shape in the docstring, e.g. `(B, C, H, W) float32 in [0, 1]` | Shape bugs are the most common bug in this project |
| Config | Each run is one YAML in `configs/runs/`, loaded into a typed dataclass in `config.py`; runs differ only by config, never by edited code | Shows the A/B comparison is controlled |
| No magic values | No hard-coded paths, seeds or step counts in code; paths come from config or environment variables (`HF_HOME`, `LIBERO_CONFIG_PATH`) | Reproducible on another machine |
| Formatting and lint | `ruff format` and `ruff check` (rules E, F, I, B, UP, SIM), line length 100; `mypy` on `src/` | Consistent style without arguing about it |
| Pre-commit | Hooks run ruff, end-of-file fixer, trailing whitespace, check-yaml, and a large-file check (blocks files over 5 MB) | Checkpoints never end up in git |
| Tests | `pytest` for pure logic: augmentation output shape, dtype and value range; view-dropout rate; Wilson interval against known values; subset selection. No GPU or simulator in tests | Fast tests you can run before every commit |
| Logging | `logging` module, not `print`, in `src/`; log the config at the start of every run | Every result can be traced to its settings |
| Determinism | One seed in config, passed to LeRobot and to your own RNGs (`torch.Generator`) | Fair comparison between runs |
| Docstrings | Google style, one-line summary first; explain why, not what | Reviewers read the why |
| Git | Conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`); commit at the end of each file or step; work on `main` is fine for a solo project, but tag releases | A history that reads like the plan |
| Reproducibility | Pin the LeRobot commit, the LIBERO-Plus commit and the dataset revision in the README | Results are only comparable on the same code and data |

## Phase 0: Environment setup and repo skeleton

**Goal:** a working `vla` conda env with GPU PyTorch, LeRobot (pinned), SmolVLA and LIBERO, plus an empty but well-formed repo pushed to GitHub. About 2–3 hours, mostly installs.

**Concepts to understand first**

- **NVIDIA driver vs CUDA toolkit vs PyTorch's CUDA build.** The driver is system-wide; PyTorch wheels bring their own CUDA runtime. You only need a driver new enough for that runtime. LeRobot's default Linux wheels are CUDA 13 builds and need driver 580.65 or newer; older drivers use the `cu126` index.
- **Conda env vs pip.** Conda gives an isolated Python 3.12 and non-Python libraries such as `ffmpeg`; pip installs Python packages inside it. Phase 2 needs a second env because LIBERO-Plus replaces the `libero` package.
- **Editable install (`pip install -e`).** The package points at your source folder, so code changes apply without reinstalling.
- **Pinning.** LeRobot changes weekly. Record the exact commit you install so results can be reproduced.
- **Headless rendering.** MuJoCo draws camera images with OpenGL. `MUJOCO_GL=egl` renders on the GPU without a display.
- **One `libstdc++` per process.** A process loads only one copy of the C++ runtime, and the first copy loaded is used by every later library. PyTorch's wheels don't search the conda env's `lib/`, so `import torch` loads the system copy. On Ubuntu 22.04 that copy is too old for conda-forge's ICU (needs `CXXABI_1.3.15`), which SQLite links against, so `lerobot-train` crashes when it imports `trackio` → `sqlite3`. Preloading the env's newer copy with `LD_PRELOAD` fixes it; newer copies keep every older version tag.

**Commands (learner runs each)**

```bash
# 1. Check the GPU and driver
nvidia-smi                      # note the driver version and GPU memory

# 2. System packages (Ubuntu)
sudo apt update && sudo apt install -y build-essential cmake git git-lfs \
  libegl1 libgl1 libglib2.0-0 libexpat1 libfontconfig1-dev libmagickwand-dev

# 3. Miniforge (skip if conda is already installed)
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh

# 4. Main env
conda create -y -n vla python=3.12
conda activate vla
conda install -y ffmpeg -c conda-forge
conda env config vars set MUJOCO_GL=egl PYTHONNOUSERSITE=1   # re-activate the env afterwards
# PYTHONNOUSERSITE=1 hides ~/.local/lib/python3.12/site-packages, so packages installed
# with `pip install --user` outside conda can't leak into this env
conda env config vars set LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6   # re-activate afterwards
# Load the env's libstdc++ first. Otherwise `import torch` loads the older system copy and a later
# `import sqlite3` (pulled in by lerobot-train via trackio) fails with
# "CXXABI_1.3.15 not found (required by libicui18n.so.79)". Don't use LD_LIBRARY_PATH instead:
# the env's lib/ holds conda's libEGL/libGL, which would shadow NVIDIA's EGL and break rendering.

# 5. Only if the driver is older than 580.65: install PyTorch for CUDA 12 first
pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision
# torchcodec: CPU build, version inside LeRobot's cap (check `grep torchcodec pyproject.toml` in the clone).
# Without the pin, step 6 replaces it with PyPI's build, which links CUDA 13 (libnvrtc.so.13) and fails to import.
pip install --index-url https://download.pytorch.org/whl/cpu "torchcodec<0.18"

# 6. LeRobot from source, pinned
cd ~/projects
git clone https://github.com/huggingface/lerobot.git && cd lerobot
git rev-parse HEAD              # record this SHA in the README later
pip install -e ".[smolvla,libero,training]"
pip list | grep -E "^(torch|torchvision|torchcodec) "   # torch/torchvision must still be +cu126, torchcodec +cpu
python -c "import torchcodec, torch; print(torchcodec.__version__, torch.__version__)"

# 7. Dev tools and Hugging Face login
pip install ruff mypy pytest pre-commit
hf auth login                   # needs a free Hugging Face token

# 8. Quick GPU check
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

**Repo setup.** Create an empty private repo named `vla-robustness-bench` on github.com (no README, so the first push is clean), then:

```bash
cd ~/projects/vla-robustness-bench     # the folder already exists
git init -b main
# ... Claude Code creates the files below, one at a time ...
pip install -e .
pre-commit install
make lint test
python scripts/check_env.py
conda env export --from-history > environment.yml
git add . && git commit -m "chore: project skeleton and environment check"
git remote add origin git@github.com:<your-username>/vla-robustness-bench.git
git push -u origin main
```

**Files to create**

| File | What it does |
| --- | --- |
| `pyproject.toml` | Package name `vla_robust`, Python 3.12, `src/` layout, and the ruff, mypy and pytest settings. Lists `lerobot` as a dependency without a version, because it is installed from the pinned clone |
| `.gitignore` | Ignores `outputs/`, `wandb/`, `trackio/`, `*.mp4`, `*.safetensors`, `.env`, caches |
| `.pre-commit-config.yaml` | ruff format, ruff check, end-of-file fixer, trailing whitespace, check-yaml, check-added-large-files (5 MB) |
| `Makefile` | `lint`, `format`, `test`, and later `train`, `eval`, `summarize` targets, so commands are short and documented |
| `src/vla_robust/__init__.py` | Package marker with `__version__` |
| `scripts/check_env.py` | Prints Python, torch and CUDA versions, GPU name and memory, LeRobot version and git SHA, `MUJOCO_GL`, and whether `libero` imports. Exits non-zero if anything is missing |
| `tests/test_package.py` | One test that imports `vla_robust`, so `make test` has something to run from day one |
| `README.md` | Title, one-line goal, "Status: in progress". Filled in Phase 7 |
| `docs/learning_log.md` | Empty headings per phase for your notes and review answers |
| `environment.yml` | Generated by `conda env export --from-history`, then edited to add the pip lines |

**Checkpoint**

- `python scripts/check_env.py` shows CUDA available, the GPU with about 24 GB, and `libero` importable.
- `make lint test` passes, and `git commit` triggers the pre-commit hooks.
- The repo is on GitHub with one commit.

**Review questions**

- What is the difference between the NVIDIA driver, the CUDA toolkit, and the CUDA version PyTorch was built with?
- Why did you pin the LeRobot commit, and how would someone reproduce your environment?
- Why use a `src/` layout and an editable install?
- What does `MUJOCO_GL=egl` do, and what fails without it on a headless server?

## Phase 1: Smoke test the simulator and a public checkpoint

**Goal:** prove that the simulator renders, a pretrained SmolVLA runs in it, and training starts on your GPU. Measure the two speeds every later estimate depends on: seconds per evaluation episode and training steps per second. About 1 hour.

**Concepts to understand first**

- **The evaluation loop.** Reset the env, get observations (two camera images, 8-dim state, task text), call `policy.select_action`, step the simulator, repeat until success or the step limit. The success flag comes from LIBERO's goal check, not from the policy.
- **Action chunks and `n_action_steps`.** SmolVLA predicts 50 actions at once; `n_action_steps=10` executes 10 and then re-plans from fresh images. The default of 50 is open loop and scores far lower.
- **Camera keys and `--rename_map`.** LIBERO calls its cameras `observation.images.image` (agentview, third-person) and `observation.images.image2` (wrist). SmolVLA checkpoints expect `camera1`, `camera2`. The rename map connects them.
- **What `lerobot-eval` writes.** `eval_info.json` with per-task and overall success rates and a 95% Wilson interval, plus episode videos.

**Commands**

```bash
conda activate vla
cd ~/projects/vla-robustness-bench

# 1. One task, 5 episodes, public LIBERO-fine-tuned SmolVLA
lerobot-eval \
  --policy.path=lerobot/smolvla_libero \
  --policy.n_action_steps=10 \
  --policy.device=cuda \
  --env.type=libero --env.task=libero_spatial --env.task_ids='[0]' \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.n_episodes=5 --eval.batch_size=1 --seed=1000 \
  --output_dir=outputs/smoke/eval_public

# 2. Look at the result and a video
cat outputs/smoke/eval_public/eval_info.json | head -40
ls outputs/smoke/eval_public/videos

# 3. Training speed: 200 steps, then stop. Downloads lerobot/libero (about 1.9 GB) once
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/libero \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --batch_size=32 --steps=200 --log_freq=20 \
  --accelerator.mixed_precision=bf16 \
  --trackio.enable=false \
  --output_dir=outputs/smoke/train_speed

# In a second terminal while it runs
watch -n 2 nvidia-smi             # peak GPU memory at batch 32
```

### What these commands do and why

This section explains the two commands above in detail. The facts below were checked against the pinned LeRobot commit (`09227cf`), the checkpoints' `config.json` files and the dataset's `meta/info.json`. If you upgrade LeRobot, check them again.

#### Why this phase exists

Every later phase depends on two questions that can only be answered by running things:

1. **Does the whole chain work?** Simulator → camera images → policy → actions → simulator, plus dataset → training step → GPU. Finding a broken link now costs minutes. Finding it in hour 5 of a training run costs a night.
2. **How fast is it on this machine?** The weekend schedule has fixed time slots. Training steps per second decides how many steps Runs A and B get. Seconds per episode decides how many evaluation episodes Phases 3 and 6 can afford. Without measured numbers, every later step count is a guess.

So command 1 tests the evaluation path, command 2 tests the training path, and both act as stopwatches. Neither result is a project result.

#### The pieces involved

| Piece | What it is | Its role in this project |
| --- | --- | --- |
| **LIBERO** | A benchmark of tabletop tasks for a simulated Franka Panda arm, built on robosuite and the MuJoCo physics engine. Four suites of 10 tasks each | The test bench. Each task has a language instruction and a goal check written in a task file (BDDL) |
| **LIBERO-Spatial** | The suite where the objects are the same but their layout changes, so the policy must use spatial words ("the bowl *between the plate and the ramekin*") | The only suite in v1. Task 0 is "pick up the black bowl between the plate and the ramekin and place it on the plate" |
| **`lerobot/libero`** | A Hugging Face dataset of human teleoperated demonstrations: 1,693 episodes, about 273k frames, 40 tasks (all four suites), recorded at 10 fps | Training data for Runs A and B. Phase 4 keeps only the Spatial episodes; the speed test uses the whole dataset, which doesn't change speed |
| **`lerobot/smolvla_base`** | SmolVLA after pretraining on community robot data (a different arm: 6-dim state and actions, 3 cameras). It has never seen LIBERO | The starting point for your own training runs |
| **`lerobot/smolvla_libero`** | SmolVLA already fine-tuned on LIBERO by the LeRobot team | A known-good model: if it fails, the setup is broken, not the model. Phase 3 measures how its camera robustness holds up |
| **`lerobot-eval`, `lerobot-train`** | LeRobot's command-line programs for evaluation and training | You call them with flags; you don't modify them. Your own code (Phase 5) plugs into them |

#### Command 1, flag by flag

| Flag | Meaning | Why this value |
| --- | --- | --- |
| `--policy.path=lerobot/smolvla_libero` | Download (once, into the Hugging Face cache) and load this checkpoint | A model that should already succeed, so failures point at the setup |
| `--policy.n_action_steps=10` | Execute 10 actions of each predicted 50-action chunk, then re-plan | A fixed setting for the whole project. This checkpoint already defaults to 10, but passing it explicitly means a checkpoint default can never change it |
| `--policy.device=cuda` | Run the network on the GPU | CPU inference would be far too slow |
| `--env.type=libero --env.task=libero_spatial` | Build a LIBERO env from the Spatial suite | The suite v1 studies |
| `--env.task_ids='[0]'` | Only task 0 (ids start at 0 here) | One task is enough for a smoke test |
| `--rename_map=...` | Rename the env's camera keys to the names the policy was trained with | See "Camera keys" above; without it the policy finds none of its image inputs |
| `--eval.n_episodes=5 --eval.batch_size=1` | 5 attempts, one simulator at a time | Small and simple. `batch_size>1` runs several simulators in parallel, which is faster but makes per-episode timing harder to read |
| `--seed=1000` | Seed for the environment and the noise used by the policy | Same seed means same initial scenes, so runs are comparable |
| `--output_dir=outputs/smoke/eval_public` | Where the JSON and videos go | `outputs/` is gitignored, so videos never reach git |

#### What happens inside one evaluation episode

1. **Reset.** The env loads task 0 and places the objects using one of the task's fixed initial states (episode *i* uses initial state *i*). It then sends 10 "do nothing" actions so objects settle under gravity before the policy sees anything.
2. **Observe.** The env returns:
   - two 360×360 RGB images (LeRobot's LIBERO render size; the training dataset stores 256×256, and SmolVLA resizes both to 512×512), `observation.images.image` (agentview, the third-person camera) and `observation.images.image2` (wrist camera), rotated 180° by LeRobot because MuJoCo renders them upside down;
   - an 8-dim state: gripper position (3), gripper orientation as axis-angle (3), and the two finger positions (2);
   - the task sentence.
3. **Rename and preprocess.** The rename map turns `image`/`image2` into `camera1`/`camera2`. LeRobot's preprocessor normalizes the state with the training statistics, resizes each image to 512×512 with padding, and tokenizes the sentence.
4. **Predict a chunk.** When the action queue is empty, SmolVLA runs once: the vision-language model reads the images, sentence and state, and the small *action expert* turns random noise into a chunk of 50 actions in 10 denoising steps (flow matching, see `docs/VLA Learning 2 Flow matching.md`). The first 10 actions go into a queue.
5. **Act.** Each simulator step pops one action from the queue and sends it to the arm. An action is 7 numbers: change in gripper position (3), change in orientation (3), and gripper open/close (1). The controller runs at 20 Hz.
6. **Check success.** After every step, LIBERO runs the task's goal check (for task 0: is the black bowl on the plate?). That check, not the policy, decides success. If it is true, the episode ends as a success.
7. **Repeat** steps 2–6. When the queue empties after 10 steps, step 4 runs again with fresh images; this is closed-loop control. If 280 steps (14 simulated seconds; the longest Spatial demonstration is 193 steps) pass without success, the episode ends as a failure.

So one episode makes at most 28 policy calls (280 / 10) and 280 physics steps. With `n_action_steps=50`, the policy would look at the scene only every 50 steps and could not correct a slip, which is why the score drops so much.

#### Reading the eval output

`eval_info.json` has three levels:

- `per_task[k]`: one entry per task. `metrics.successes` is the list of per-episode results (`[true, true, ...]`), and `metrics.per_episode` repeats each one with its seed. **This is where the per-episode success is stored.**
- `per_group.libero_spatial`: the same numbers averaged over the suite.
- `overall`: everything combined, plus timing: `eval_s` (total seconds) and `eval_ep_s` (**seconds per episode, the number Phase 1 needs**).

Every level has `pc_success` (success rate in %) and `pc_success_ci95`, a 95% Wilson confidence interval. Example from the first run on this machine: 5/5 successes gave `pc_success: 100.0` and `pc_success_ci95: [56.6, 100.0]`. Five out of five only shows the true rate is probably above 57%. That is why later phases use many more episodes, and why Phase 6 reports intervals and not single numbers.

`eval_ep_s` was about 4 s, because all 5 episodes succeeded early. Failed episodes run all 280 steps and take longer, so when budgeting, use a slower per-episode time than the one from an all-success run.

`videos/libero_spatial_0/eval_episode_*.mp4` shows what the policy did. Watch one and match it to the task sentence in `task_descriptions.json`.

#### Command 2, flag by flag

| Flag | Meaning | Why this value |
| --- | --- | --- |
| `--policy.path=lerobot/smolvla_base` | Start from the pretrained, not yet LIBERO-tuned, model | This is the real starting point of Runs A and B, so its speed is the one that matters |
| `--policy.push_to_hub=false` | Don't upload checkpoints to the Hugging Face Hub | A throwaway run |
| `--dataset.repo_id=lerobot/libero` | Train on this dataset (about 1.9 GB, downloaded once into the Hugging Face cache) | The training data of the project |
| `--rename_map=...` | Same camera renaming, applied to dataset keys | The dataset uses the same key names as the env |
| `--batch_size=32` | 32 training samples per step | The planned batch size; peak memory at this size decides whether it fits on the GPU |
| `--steps=200 --log_freq=20` | Stop after 200 optimizer steps; print a log line every 20 | Long enough for the speed to settle after start-up, short enough to finish in minutes |
| `--accelerator.mixed_precision=bf16` | Weights stay fp32; most math runs in bfloat16 (autocast) | Faster and lighter than fp32 while staying stable. A fixed project setting |
| `--trackio.enable=false` | Don't start the experiment tracker | Not needed for a speed test |
| `--output_dir=outputs/smoke/train_speed` | Logs, config and checkpoints go here | Gitignored |

#### What happens inside one training step

1. **Adapt the model to the dataset.** `smolvla_base` was pretrained with 6-dim actions and 3 cameras. LeRobot replaces its output feature with the dataset's 7-dim action. `camera3` has no data in LIBERO, so it is skipped (`empty_cameras=0`). Internally, states and actions are padded to 32 dims, so different robots fit the same network.
2. **Load a batch.** The data loader (4 worker processes) picks 32 random frames. For each it decodes both camera images from the dataset's video files (on the CPU, because torchcodec is the CPU build) and also loads the **next 50 actions** as the target chunk.
3. **Flow-matching loss.** For each sample, pick a random time *t* and blend the true action chunk with random noise according to *t*. The model sees the images, sentence, state and this noisy chunk, and predicts the direction from noise to the true chunk (the velocity). The loss is the mean squared error between predicted and true velocity.
4. **Update.** Backpropagate, clip the gradients, and take one AdamW step. With `smolvla_base`'s own settings (`freeze_vision_encoder=true`, `train_expert_only=true`), only the action expert and the small input/output projections learn. The vision-language model stays frozen.

#### Reading the training log

Every 20 steps a line like this appears (from the first run on this machine, shortened):

`step:40 smpl:1K ep:8 epch:0.00 loss:1.052 grdn:3.575 lr:9.4e-05 data_s:0.001 prep_s:0.002 updt_s:0.564 step_s:0.568 smp/s:56 mem_gb:7.14`

The fields that matter most:

| Field | Meaning |
| --- | --- |
| `loss` | The flow-matching loss. Should fall, but don't read much into it here (see below) |
| `grdn` | Gradient norm before clipping. Huge or `nan` values mean unstable training |
| `lr` | Current learning rate |
| `updt_s` | Seconds for the forward + backward + optimizer step on the GPU |
| `data_s` | Seconds the GPU waited for the next batch. If this is close to `updt_s` or larger, the CPU (video decoding) is the bottleneck, not the GPU |
| `step_s` | Total seconds per step (about `data_s` + `prep_s` + `updt_s`); steps per second is 1 / `step_s` |
| `smp/s` | Training samples per second (batch size / `step_s`) |
| `mem_gb` | Peak GPU memory held by tensors (`torch.cuda.max_memory_allocated`), in GiB. `nvidia-smi` shows more, because it also counts PyTorch's cache and the CUDA context |

**Steps per second ≈ 1 / (`updt_s` + `data_s`)**, or more simply: 200 divided by the wall-clock time from the first to the last log line. Ignore the first log line, which includes start-up.

SmolVLA's schedule is a 1,000-step warmup followed by cosine decay over 30,000 steps. When a run is shorter than the decay length, LeRobot shrinks both to fit and logs `Auto-scaling LR scheduler: ...`. In this 200-step run the warmup became 6 steps and the decay 200 steps, so the learning rate peaked almost at once and fell to its minimum by the end. The loss going down only shows the pipeline learns; it doesn't predict final quality. This run is a stopwatch, not an experiment. Keep the auto-scaling in mind when choosing Phase 4's step count.

`watch -n 2 nvidia-smi` in a second terminal shows GPU memory every 2 seconds. Write down the highest value. It tells you whether batch 32 fits (24 GB card, about 1.2 GB already used by the desktop), and whether Phase 3's evaluation can run on the GPU at the same time as Run A.

#### From measurements to the plan

`docs/setup_notes.md` turns the three numbers into budgets:

- **Training steps in 8 hours** = 8 × 3600 × steps per second. Round down to leave room for checkpoint saving.
- **Evaluation hours** = number of episodes × seconds per episode / 3600. Use a per-episode time that includes failures.
- **Can they overlap?** Peak training memory + evaluation memory + desktop must stay under 24 GB.

Phases 3–6 read their step and episode counts from those numbers.

If the public checkpoint's name or revision differs in your LeRobot version, Claude Code should check the LeRobot LIBERO and simulation docs in the cloned repo (`docs/source/libero.mdx`, `docs/source/simulation.mdx`) and use the one listed there. If `smolvla_base` reports a camera-feature mismatch, inspect its `config.json` input features and adjust the rename map or `--policy.empty_cameras`, and explain the fix.

**Files to create**

| File | What it does |
| --- | --- |
| `docs/setup_notes.md` | Measured numbers: seconds per episode, steps/sec, peak memory, LeRobot SHA. Every later phase reads its step counts from here |
| `Makefile` (update) | `smoke-eval` and `smoke-train` targets wrapping the two commands above |

No Python yet: this phase is about understanding the tools you will wrap.

**Checkpoint**

- 5 episodes finish, `eval_info.json` exists, and you can find where the success value per episode is stored.
- You watched one video and can say what the robot was asked to do.
- `docs/setup_notes.md` has the measured speeds, and you can compute how many steps fit in 8 hours.

**Review questions**

- Walk me through one step of the evaluation loop. Where do the images go and where does the success signal come from?
- What is an action chunk, and what changes when `n_action_steps` goes from 50 to 10?
- Why do your camera names need a rename map?
- How many episodes do you need before a success rate means anything? (Preview of Phase 6.)

## Phase 2: LIBERO-Plus env and the camera evaluation harness

**Goal:** a second env, `vla-plus`, that runs camera-shifted LIBERO-Spatial tasks, a generated list of exactly which task variants you evaluate, and one evaluation script used for every model in the project. About 2 hours.

**Concepts to understand first**

- **Why a second env.** LIBERO-Plus installs under the same `libero` package name and uninstalls LeRobot's `hf-libero`, and it needs `robosuite==1.4.1` where `hf-libero` pins 1.4.0. One env can hold only one of each. Swapping them in a single env would make the same command mean different benchmarks depending on what was installed last. Keeping it separate means the training env never changes, and the env name tells you which benchmark you are running.
- **Namespace packages and `PYTHONPATH`.** The fork's top-level `libero/` folder has no `__init__.py`, so Python treats it as a *namespace package*: it imports, but `libero.__file__` is `None`, and the real code lives one level down in `libero.libero`. Its `setup.py` uses `find_packages()`, which skips folders without `__init__.py`, so `pip install -e .` reports success but maps no package. LeRobot's own install (`docker/Dockerfile.sim`, stage `libero_plus_native`) therefore puts the clone's root on `PYTHONPATH`. Test imports from a neutral folder such as `~`: inside the clone, Python also searches the current folder and the import "works" for the wrong reason.
- **One LIBERO config file per env.** On first import, LIBERO writes its task, init-state and asset paths to `$LIBERO_CONFIG_PATH/config.yaml` (default `~/.libero/config.yaml`), and both LIBEROs read the same default file. If `vla-plus` read `vla`'s file, LIBERO-Plus would look for task files in the original LIBERO and could silently run the original tasks. Setting `LIBERO_CONFIG_PATH=~/.libero-plus` in `vla-plus` gives it its own file.
- **Registered variants.** LIBERO-Plus turns the 10 Spatial tasks into 2,402 variants across 7 perturbation categories. 376 of them are "Camera Viewpoints", with difficulty levels 1–5 (67, 133, 114, 40 and 22 variants). LeRobot runs them with `--env.type=libero_plus` and selects variants with `--env.task_ids`.
- **`task_classification.json`.** Maps each variant id to its name, category and difficulty. Its ids start at 1; check whether LeRobot's `task_ids` start at 0. Confirm by comparing the task names LeRobot writes to `task_descriptions.json` with the names in the classification file. An off-by-one here silently evaluates the wrong tasks.
- **One variant, one episode.** For LIBERO-Plus you evaluate many distinct variants once each, rather than one variant many times.
- **One evaluation entry point.** Every model is evaluated by the same script with the same seed, `n_action_steps` and rename map, so differences come only from the model.

**Commands**

```bash
# 1. Clone the main env, then install LIBERO-Plus into the clone
conda create -y -n vla-plus --clone vla
conda activate vla-plus
# Point LD_PRELOAD at this env's own libstdc++ (a cloned value would still point into vla), then check
conda env config vars set MUJOCO_GL=egl PYTHONNOUSERSITE=1 LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
conda deactivate && conda activate vla-plus
conda env config vars list
cd ~/projects
git clone https://github.com/sylvestf/LIBERO-plus.git && cd LIBERO-plus
git checkout 4976dc30028e805ff8094b55501d532c48fec182   # the revision LeRobot's docs count against
pip install "robosuite==1.4.1" bddl easydict mujoco wand scikit-image gym
# pip now warns "hf-libero 0.1.6 requires robosuite==1.4.0": expected, it goes away with the uninstall below
pip install --no-deps -e .     # registers the package with pip, but maps no files (see "Namespace packages")
pip uninstall -y hf-libero     # so `import libero` can only mean the fork
# Make the fork importable from anywhere, and give this env its own LIBERO config file
conda env config vars set PYTHONPATH=$HOME/projects/LIBERO-plus LIBERO_CONFIG_PATH=$HOME/.libero-plus
conda deactivate && conda activate vla-plus
cd ~                           # test from a neutral folder, never from inside the clone
# Import libero.libero, not libero: the top level is a namespace package and its __file__ is always None.
# First import asks "Do you want to specify a custom path for the dataset folder? (Y/N)": answer N.
python -c "import libero.libero as L, os; print(os.path.dirname(L.__file__))"   # ~/projects/LIBERO-plus/libero/libero
cat ~/.libero-plus/config.yaml   # all five paths must point inside ~/projects/LIBERO-plus
pip check                        # "No broken requirements found."

# 2. Asset pack (large download): extract where the LIBERO-Plus README says
hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir ~/projects/LIBERO-plus/_downloads
cat ~/projects/LIBERO-plus/_downloads/.cache/huggingface/download/assets.zip.metadata | head -1
# ^ revision; LeRobot's Dockerfile.sim pins dd2bd61b7d9a6fef1abc52d606e983b41886a149
# The zip holds ~458k files (about 9 GB unpacked) under a long folder prefix ending in .../assets.
# Scene XMLs are found relative to the package (libero/libero/assets), ignoring config.yaml, so the
# folder must end up exactly there. Same steps as LeRobot's docker/Dockerfile.sim:
cd ~/projects/LIBERO-plus/_downloads
unzip -q assets.zip -d extract
mv "$(find extract -type d -name assets | head -1)" ~/projects/LIBERO-plus/libero/libero/assets
ls ~/projects/LIBERO-plus/libero/libero/assets          # scenes, textures, ... (not another assets/)
rm -rf extract assets.zip                                # frees about 6.4 GB once the move worked

# 3. Build the camera subset (Claude Code writes the script first)
cd ~/projects/vla-robustness-bench
python scripts/make_camera_subset.py --suite libero_spatial --category "Camera Viewpoints" \
  --out configs/eval/camera_subset.json
pytest tests/test_subsets.py -v

# 4. Smoke test: public checkpoint on 3 camera variants
bash scripts/eval.sh --policy lerobot/smolvla_libero --bench camera --limit 3 --out outputs/smoke/eval_camera
```

If `~/.libero/config.yaml` exists from Phase 1, it points at the old LIBERO paths. Claude Code should show the learner how to check it and point it at the LIBERO-Plus clone in the `vla-plus` env (for example by setting `LIBERO_CONFIG_PATH` as a conda env variable so the two envs don't share one file).

**Files to create**

| File | What it does |
| --- | --- |
| `src/vla_robust/eval/subsets.py` | `load_classification(path)`, `select_variants(entries, suite, category, levels=None)` returning typed records (id, name, category, difficulty), and `to_lerobot_task_ids(...)` that applies the verified id offset. Pure functions, no simulator |
| `scripts/make_camera_subset.py` | CLI around `subsets.py`; writes `configs/eval/camera_subset.json` with the task ids, each variant's difficulty, the LIBERO-Plus commit and the count per level |
| `configs/eval/camera_subset.json` | Generated and committed: the exact list every model is scored on |
| `tests/test_subsets.py` | Uses a tiny fixture JSON (5 fake entries) to test filtering, level counts and the id offset |
| `scripts/eval.sh` | The single evaluation entry point. Arguments: policy path, `--bench clean` (LIBERO Spatial, all 10 tasks, 20 episodes each) or `--bench camera` (`libero_plus`, ids from the subset file, 1 episode each), output dir, optional `--limit`. Fixes `n_action_steps=10`, the seed, the rename map, batch size and `--env.init_states=true`. Refuses to run `--bench camera` outside `vla-plus` |

**Checkpoint**

- The subset file lists 376 variants (or a documented, seeded sample if Phase 1's timing says the full set takes over 5 hours per model).
- The 3-variant smoke test finishes, and the videos show a visibly moved camera compared with Phase 1.
- You checked the id mapping: the task names LeRobot ran match the names in your subset file.

**Review questions**

- What perturbation categories does LIBERO-Plus have, and why did you evaluate only camera viewpoints?
- How did you make sure every model was evaluated on exactly the same tasks?
- Why one episode per variant instead of ten episodes of one variant?
- Why does LIBERO-Plus live in its own environment?

## Phase 3: Diagnose the public checkpoint

**Goal:** the motivating number for the README, with no training: how much the public LIBERO-fine-tuned SmolVLA drops from clean Spatial to camera-shifted Spatial, broken down by difficulty level. You also write the small results-parsing code that every later phase reuses. About 30 minutes of your time plus 3–5 hours of evaluation in the background.

**Concepts to understand first**

- **Why diagnose before fixing.** If the public model does not drop under camera shift, there is no project. This run is cheap insurance and gives the "before" figure.
- **Wilson confidence interval.** For k successes in n episodes, the Wilson interval is the standard 95% range for a success rate; it behaves well near 0% and 100%, unlike the simple ±1.96·√(p(1−p)/n). `lerobot-eval` already reports it overall; you compute it yourself for each difficulty level.
- **Aggregation.** Overall success, success per difficulty level, and success per original task. Each answers a different question.

**Commands**

```bash
# Clean Spatial (vla env): 10 tasks x 20 episodes = 200 episodes
conda activate vla
nohup bash scripts/eval.sh --policy lerobot/smolvla_libero --bench clean \
  --out outputs/eval/public/clean > outputs/eval/public_clean.log 2>&1 &

# Camera subset (vla-plus env), can run after or alongside if GPU memory allows
conda activate vla-plus
nohup bash scripts/eval.sh --policy lerobot/smolvla_libero --bench camera \
  --out outputs/eval/public/camera > outputs/eval/public_camera.log 2>&1 &

tail -f outputs/eval/public_camera.log     # check progress, Ctrl+C to stop watching

# When both finish
pytest tests/test_stats.py tests/test_results.py -v
python scripts/summarize.py --runs public --out results/public_summary.csv
```

Run long jobs with `nohup` (or inside `tmux`) so they survive a closed terminal. Claude Code should explain both and let the learner pick one.

**Files to create**

| File | What it does |
| --- | --- |
| `src/vla_robust/analysis/stats.py` | `wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]`. About 15 lines |
| `src/vla_robust/analysis/results.py` | `load_eval(dir) -> pd.DataFrame` with one row per episode or variant (task id, success), and `summarize(df, subset)` that joins difficulty levels from `camera_subset.json` and returns success, n and Wilson interval per level and overall |
| `scripts/summarize.py` | CLI: reads `outputs/eval/<run>/{clean,camera}`, writes a CSV to `results/` and prints a small table |
| `tests/test_stats.py` | Checks Wilson against known values (for example 9/10 gives roughly 0.60–0.98, matching LeRobot's docs), and edge cases 0/n and n/n |
| `tests/test_results.py` | Builds a fake `eval_info.json` in a temp dir and checks the per-level summary |

Claude Code should open a real `eval_info.json` with the learner before writing `results.py`, so the parsing matches the file rather than a guess.

**Checkpoint**

- `results/public_summary.csv` shows clean success and camera success with intervals, overall and per difficulty level. (The camera part was measured with LIBERO-Plus's view code in the instructions. Phase 6 measures it again without the code and explains why.)
- You can state the drop in one sentence, for example "clean 7x% vs camera 3x%", and whether it grows with difficulty.
- Your Wilson numbers for the overall rate match `pc_success_ci95` in `eval_info.json`.

**Review questions**

- Why did you evaluate an existing checkpoint before training anything?
- What is a Wilson interval and why not use the normal approximation?
- If success drops more at higher difficulty, what does that suggest about the cause?
- Why is the public checkpoint not a fair baseline for your own models? (It was trained on all four suites with a much larger budget.)

## Phase 4: Train the baseline (Run A)

**Goal:** fine-tune `lerobot/smolvla_base` on LIBERO-Spatial demonstrations with the default recipe and no augmentation, launched from a config file through your own `train.py`. This is the reference every other number is compared with. About 1.5 hours of your time, then 5–8 hours of training.

**Concepts to understand first**

- **Fine-tuning from a base model.** `smolvla_base` was pretrained on community robot data; you adapt it to LIBERO-Spatial. By default the vision-language backbone is frozen and only the action expert trains (`freeze_vision_encoder=true`, `train_expert_only=true`).
- **Trainable parameter count.** Always print it before a long run. It is the quickest way to catch a config that silently trains nothing or everything.
- **The loss.** Flow matching: the action expert learns to predict the velocity that moves noisy actions toward the demonstrated chunk. Lower loss means it fits the demos, not that it succeeds in the simulator.
- **Normalization stats.** States and actions are normalized with dataset statistics saved inside the checkpoint; evaluation must use the same ones.
- **Steps vs epochs.** One step is one batch. Compute how many epochs your step count covers from the number of Spatial frames.
- **Precision.** `--accelerator.mixed_precision=bf16` keeps fp32 master weights and runs the forward pass in bf16. Training with `--policy.dtype=bfloat16` instead silently loses most small updates.

**Commands**

```bash
conda activate vla
cd ~/projects/vla-robustness-bench

# 1. Pick the Spatial episodes out of lerobot/libero (40 tasks, 1,693 episodes)
python scripts/select_episodes.py --suite libero_spatial --out configs/data/spatial_episodes.json
pytest tests/test_episodes.py tests/test_config.py -v

# 2. Print the exact lerobot-train command without running it, and read every flag
python scripts/train.py --run configs/runs/run_a_baseline.yaml --dry-run

# 3. Launch overnight (`make train RUN=a` does these two lines)
mkdir -p outputs/logs
nohup python scripts/train.py --run configs/runs/run_a_baseline.yaml > outputs/logs/run_a.log 2>&1 &
grep -i "trainable\|num_learnable" outputs/logs/run_a.log    # check the parameter count
tail -f outputs/logs/run_a.log                                # loss should fall in the first 1k steps
```

### What these commands do and why

Facts below were checked against the pinned LeRobot commit (`09227cf`) and with 60-step test runs on this machine (2026-12-19).

#### The big picture

```text
configs/runs/run_a_baseline.yaml ─┐
                                  ├─> scripts/train.py ─> lerobot-train ─> outputs/train/run_a/checkpoints/
configs/data/spatial_episodes.json┘
```

You write down *what* to train in a config file. `train.py` translates it into `lerobot-train` flags. LeRobot does the training. Nothing about the experiment lives in your shell history or in edited code.

#### Command 1: `select_episodes.py`

`lerobot/libero` mixes all four LIBERO suites, and nothing in it says "this episode is Spatial". The script works that out in three steps:

1. Ask LIBERO for the 10 task sentences of `libero_spatial`.
2. Look up each sentence in the dataset's `meta/tasks.parquet`. This gives its `task_index`.
3. Read the `episode_index` and `task_index` columns of every frame, and keep the episodes whose task is one of the 10.

Result: **432 episodes, 52,970 frames**, 35 to 47 episodes per task. The JSON is committed, so Runs A and B train on exactly the same demonstrations. It also stores the dataset revision, and `train.py` refuses to use the list with any other revision, because episode 1300 could be a different demonstration there.

#### Command 2: the dry run, flag by flag

`--dry-run` prints the command and stops. Read it before every long run: a wrong flag costs a minute now or a night later.

| Flag | Meaning | Why this value |
| --- | --- | --- |
| `--policy.path=lerobot/smolvla_base` | Start from the pretrained model | Fine-tuning needs far less data than training from scratch |
| `--policy.pretrained_revision`, `--dataset.revision` | Exact Hugging Face commits | A later upload can't change your experiment |
| `--policy.input_features=null` | Take the input list from the dataset | `smolvla_base` declares a 6-dim state and 3 cameras, LIBERO has 8 and 2. Without this, training runs but `lerobot-eval` rejects the checkpoint |
| `--policy.device=cuda` | Train on the GPU | |
| `--policy.push_to_hub=false` | Keep checkpoints on this machine | |
| `--dataset.episodes=[1261,...,1692]` | Use only these episodes | The Spatial suite |
| `--rename_map` | LIBERO camera names → SmolVLA's names | Same map as in `eval.sh`; training and evaluation must agree |
| `--seed=1000` | Fixes the data order and the flow-matching noise | Runs A and B see the same frames in the same order |
| `--steps=30000` | Number of optimizer updates | See "Why 30,000 steps" |
| `--batch_size=32` | Frames per update | Fits easily in memory, speed measured in Phase 1 |
| `--accelerator.mixed_precision=bf16` | fp32 weights, bf16 math | See "Precision" in the concepts above |
| `--save_freq=5000` | Save a checkpoint every 5,000 steps | A crash costs at most about 45 minutes |
| `--log_freq=100` | One log line every 100 steps | |
| `--trackio.enable=false` | No experiment tracker | The log file is enough |

#### Why 30,000 steps

- **Time:** at about 0.54 s per step, 30,000 steps take about 4.6 hours.
- **Epochs:** 30,000 steps × 32 frames = 960,000 samples. Divided by 52,970 frames, the model sees each frame about 18 times.
- **Learning rate:** SmolVLA's schedule is built for 30,000 steps. The rate climbs to 1e-4 over the first 1,000 steps (warmup, so early large gradients don't wreck the pretrained weights), then falls along a cosine curve to 2.5e-6 (small, careful steps at the end). A shorter run would be rescaled automatically; 30,000 runs it as designed.

#### Command 3: the launch line, piece by piece

```bash
nohup python scripts/train.py --run ... > outputs/logs/run_a.log 2>&1 &
```

| Piece | Meaning |
| --- | --- |
| `nohup` | Keep running when the terminal closes |
| `> file` | Write normal output to the file. `>>`, which `make train` uses, appends instead of overwriting |
| `2>&1` | Send error output to the same place. Python logs to the error stream, so without this the log would be almost empty |
| `&` | Run in the background and give you the prompt back |

It keeps running if you close the terminal, but not if the computer sleeps, reboots or loses power.

#### What is trained and what is frozen

| Part | Parameters | Trained? |
| --- | --- | --- |
| Vision-language model (reads images and the instruction) | about 350M | No, frozen |
| Action expert and projection layers (turn that into actions) | 99.9M | Yes |
| Total | 450M | 22% is trained |

The log line `num_learnable_params=99880992 (100M)` confirms it. If it said 450M or 0, the config would be wrong: stop the run.

Keep this in mind for Run B: with a frozen vision encoder, augmentation can't change how the model *sees*. It can only teach the action expert to cope with what the encoder outputs.

#### Reading the log

Phase 1's "Reading the training log" explains every field. During Run A, check:

| Check | Healthy | Worry if |
| --- | --- | --- |
| `loss` | Falls quickly at first, then slowly, with noise | It rises steadily or is `nan` |
| `grdn` | Settles at a small number | It jumps to hundreds or `nan` |
| `step_s` | about 0.54–0.6 s | Much higher: something else is using the GPU |
| `data_s` | about 0.001 s | Close to `updt_s`: the CPU can't keep up |
| `nvidia-smi` | about 9.5 GB in total, including about 1.4 GB for the desktop | Near 24 GB |

Hours left = steps left × `step_s` / 3600.

#### What a checkpoint contains

```text
outputs/train/run_a/checkpoints/
├── 005000/
│   ├── pretrained_model/    # for evaluation: weights, config, normalization statistics
│   └── training_state/      # for resuming: optimizer, learning-rate schedule, random state, step
├── ...
├── 030000/
└── last -> 030000           # link to the newest one
```

`eval.sh` needs `pretrained_model/`. The normalization statistics travel with the weights because the model predicts *normalized* actions: un-normalizing them with other numbers would move the arm by wrong amounts. Each checkpoint is about 1.26 GB, so a run needs 7.6 GB.

#### If the run crashes

```bash
make resume RUN=a
```

This continues from `last`. It was tested by stopping at step 30 of 60: the resumed run's losses were identical to the uninterrupted run's.

#### Why your own baseline?

The public checkpoint was trained on all four suites with its whole network unfrozen, under a different recipe. If Run B beat or lost to it, you couldn't say why. Run A differs from Run B in exactly one thing, the augmentation, so any difference between them can be put down to it (and to chance, which Phase 6 handles).

**Files to create**

| File | What it does |
| --- | --- |
| `src/vla_robust/config.py` | Typed dataclasses: `RunConfig` (name, seed, steps, batch size, save frequency, dataset repo and pinned revision, episodes file, output dir) and an optional `AugmentConfig` (filled in Phase 5). `load_run_config(path)` reads YAML and validates it |
| `src/vla_robust/data/episodes.py` | Finds the episode indices whose task text matches the 10 LIBERO-Spatial tasks, using LIBERO's own benchmark task list so no task names are hard-coded |
| `scripts/select_episodes.py` | CLI that writes `configs/data/spatial_episodes.json` with the indices, the count, and the dataset revision |
| `configs/runs/run_a_baseline.yaml` | `seed: 1000`, `steps` from Phase 1 timing (target about 20k at batch 32), `batch_size: 32`, `save_freq: 5000`, the dataset revision, no `augment` block |
| `scripts/train.py` | Loads the run config, builds the `lerobot-train` argument list (policy path, rename map, `--dataset.episodes` from the JSON, bf16 autocast, seed, output dir `outputs/train/<run name>`), logs it, and calls LeRobot's training entry point in-process. `--dry-run` only prints. In Phase 5 it also installs the augmentation hook |
| `tests/test_config.py` | Loading a valid YAML works; a missing field or wrong type fails with a clear message |
| `tests/test_episodes.py` | Matching logic on a small fake task table |

**Checkpoint**

- The dry-run command contains every fixed setting: `smolvla_base`, rename map, Spatial episodes only, bf16 autocast, seed, batch 32.
- It also contains `--policy.input_features=null`. `smolvla_base` declares a 6-dim state and 3 cameras; without this flag the checkpoint keeps that declaration and `lerobot-eval` rejects it.
- The log shows the trainable parameter count, and you can explain why it is much smaller than 450M.
- The loss falls, and `outputs/train/run_a/checkpoints/` has a saved checkpoint by morning.
- Optional sanity check on the first saved checkpoint: `bash scripts/eval.sh --policy outputs/train/run_a/checkpoints/005000/pretrained_model --bench clean --limit 1`.

**Review questions**

- Which parts of SmolVLA did you train for the baseline and why?
- How did you choose the number of training steps?
- What does the flow-matching loss measure, and why doesn't a lower loss guarantee a higher success rate?
- Why train your own baseline instead of comparing against the public checkpoint?
- What goes wrong if you train with bf16 weights?

## Phase 5: Build the augmentation and train Run B

**Goal:** your main code contribution. A tested augmentation that simulates small camera moves and lighting changes on the agentview camera only, plus view dropout, plugged into training without forking LeRobot. Then Run B: Run A's exact recipe plus this augmentation. About 3 hours of your time (while Run A trains), then 5–8 hours of training.

**Concepts to understand first**

- **Domain randomization and data augmentation.** If training images vary in the ways test images will vary, the policy learns to ignore those changes. Small crops, perspective warps and rotations approximate a moved camera; color jitter and noise approximate lighting and sensor changes.
- **Why agentview only.** The wrist camera moves with the gripper, so a scene-camera shift does not affect it. Augmenting only the third-person view targets the failure.
- **View dropout.** With probability about 0.15, blank the agentview image so the policy also learns to act from the wrist camera when the scene view is unreliable.
- **Too strong is harmful.** If the target object often leaves the frame, labels stop matching images and clean success drops. You check this by looking at a grid of augmented frames.
- **Tensor conventions.** During training, LeRobot's dataset yields images as uint8 in \[0, 255\] with shape `(1, C, H, W)` (a time dimension of 1). The transforms need float32 in \[0, 1\], so the wrapper converts there and back. Shape, dtype and range must come out as they went in.
- **Hooking without forking.** LeRobot applies one transform to every camera, so it cannot target a single camera. You wrap the training dataset so that reading a sample (`__getitem__`) or a batch (`__getitems__`) augments only `observation.images.image`. The hook lives in one small function in `train.py`.

**Augmentation settings (from the project plan)**

| Part | Setting | Mimics |
| --- | --- | --- |
| Random resized crop | scale 0.8–1.0, aspect ratio about 1, resized back to the original size | Camera moving closer or sideways |
| Random perspective | distortion about 0.2, p = 0.5 | Camera tilt or pan |
| Rotation | ±5° | Camera roll |
| Color jitter | brightness, contrast, saturation 0.3; hue 0.05 | Lighting changes |
| Gaussian noise | std about 0.02 | Sensor noise |
| View dropout | p = 0.15, agentview set to zeros | Unreliable scene camera |

**Commands**

```bash
conda activate vla
pytest tests/test_augment.py -v

# Look at what the model will see (writes results/figures/augment_grid.png)
python scripts/preview_augment.py --run configs/runs/run_b_augment.yaml --n 32   # or: make preview

# Confirm only the augment block differs from Run A
diff configs/runs/run_a_baseline.yaml configs/runs/run_b_augment.yaml
python scripts/train.py --run configs/runs/run_b_augment.yaml --dry-run

# Launch. Pick one:
make train-ab          # Run A, then Run B, unattended overnight (about 9-10 h)
make train RUN=b       # only Run B, if Run A has already been trained
```

### What these commands do and why

#### The idea in one example

In every training image the camera stands in the same spot. The policy can therefore learn a shortcut: "when the bowl is at pixel (120, 90), reach 30 cm forward". Move the camera and the bowl appears at (150, 70), but the shortcut still points to the old place. If training images are shifted, tilted and recolored at random, the shortcut stops working *during training*, and the policy has to use relations that survive, such as where the bowl is compared with the gripper.

#### How a training image travels

```text
video file
  └─ LeRobotDataset            decodes a frame: uint8, (1, 3, 256, 256)
      └─ AgentviewAugmentedDataset            <- your code, runs in 4 CPU worker processes
          ├─ agentview: crop → perspective → rotation → color → noise → maybe black
          └─ wrist, state, actions, instruction: untouched
              └─ batch of 32 ─> GPU ─> rename map, normalize, resize to 512 ─> SmolVLA
```

Each time a frame is used it gets new random values, so over 18 epochs the policy sees about 18 versions of it. Nothing is stored on disk. Evaluation never goes through this path, so the test images stay untouched.

The action labels don't change. Only the picture is warped; the demonstrated motion is still the right one, as long as the important objects stay in view.

#### The files, in reading order

1. **`AugmentConfig` in `config.py`:** every strength, with its meaning. Loading checks ranges, so `15` typed for `0.15` fails immediately.
2. **`augment/camera.py`:** the torchvision pipeline. The order copies a real camera: position (geometry), light (color), sensor (noise).
3. **`augment/view_dropout.py`:** black image with probability 0.15.
4. **`augment/wrapper.py`:** applies both to one camera and passes everything else through.
5. **`install_augmentation_hook` in `train.py`:** gets the wrapper into LeRobot.

#### Three traps this code avoids

**1. The batch method.** PyTorch's data loader prefers a method called `__getitems__` (a whole batch) over `__getitem__` (one sample). LeRobot's dataset has one. A wrapper that only changes `__getitem__` and forwards the rest would hand the loader LeRobot's own `__getitems__`: no error, no augmentation, and Run B would be a second baseline. The wrapper defines both, and a test reads batches through a real data loader to prove it.

**2. Where to put the hook.** `lerobot_train.py` contains `from lerobot.datasets import make_train_eval_datasets`. That line gives `lerobot_train` its own name for the function. Replacing the original in `lerobot.datasets` would change nothing; the hook must replace the name in `lerobot_train`, where it is used. Replacing a function at run time is called *monkey-patching*. It depends on LeRobot's internals, which is one more reason the LeRobot commit is pinned. If the function disappears in a later version, the hook stops with an error.

**3. Randomness in worker processes.** Four processes augment in parallel. If all started from the same random state, they would repeat each other's "random" values. PyTorch seeds each worker with base seed + worker number, and the base seed comes from the run's `seed`. The code relies on that and creates no generator of its own.

#### Command by command

**`pytest tests/test_augment.py -v`** checks the rules the code promises: same shape, type and value range; same seed gives the same result; the wrist image never changes; the dropout rate is right; `enabled: false` changes nothing.

**`preview_augment.py`** draws 32 random training frames as original, augmented and wrist, using the same wrapper as training. Ask of each augmented image: *could I still do the task from this picture?* If the bowl or plate is often missing, lower `crop_scale`'s strength (for example `[0.9, 1.0]`), `perspective_distortion` or `rotation_degrees`, and write down why in the learning log. Black corners are normal: they are areas the warped picture doesn't cover. About 15% should be fully black; in 32 frames, anything from 1 to 9 is ordinary chance.

**`diff run_a run_b`** is the controlled experiment in one command. Apart from comments, only the name and the `augment` block differ. A test checks this too.

**`train.py --run run_b --dry-run`** prints the same command as Run A except for the name, plus the line `Augmentation: on (agentview only)`. The augmentation is not a LeRobot flag, so it can't appear in the command itself.

**`make train-ab`** trains Run A and then Run B, unattended: about 4.6 hours each, 9–10 hours together. They run one after the other because the GPU is the bottleneck: two runs at once would share it, each at roughly half speed, with nothing gained and a risk of running out of memory. If Run A fails, Run B still starts. If Run A has already been trained, use `make train RUN=b`.

#### Checking Run B in the first minutes

```bash
grep -E "hook active|num_learnable" outputs/logs/run_b.log
```

- `Augmentation hook active: AugmentConfig(enabled=True, ...` must be there. Without it you are training a second baseline: stop the run.
- `num_learnable_params` must be the same 99,880,992 as Run A.
- `data_s` should stay near 0.001 s. The CPU workers have time to spare, so augmentation costs no training time.

Measured with 60-step runs:

| Run | Loss at step 10 / 30 / 60 | `step_s` |
| --- | --- | --- |
| Run A | 1.774 / 1.087 / 1.055 | 0.54 s |
| Run B with `enabled: false` | 1.774 / 1.087 / 1.055 | 0.56 s |
| Run B | 1.780 / 1.093 / 1.060 | 0.56 s |

The middle row is the important one: the wrapper by itself changes nothing, so any difference between A and B comes from the augmented images. Run B's loss is slightly higher because its task is harder: the images vary and some are black. Loss is measured on *its own* training images, so it can't tell you which model is better. Only Phase 6 can.

If Run B crashes, use `make resume RUN=b`, never plain `lerobot-train --resume`, which would finish the run without augmentation.

#### What the augmentation covers, and what it doesn't

The 376 test variants change one thing each (counted from the variant names; success is the public checkpoint's Phase 3 result):

| Test shift | Variants | Public checkpoint | Imitated by |
| --- | --- | --- | --- |
| Camera orbits the scene | 238 | 35% | Perspective, partly; parallax and occlusion can't be imitated in 2D |
| Camera turns in place | 62 | 19% | Rotation, perspective, crop |
| Camera moves farther away (1.15–2×) | 76 | 11% | **Nothing.** The crop only zooms in; these variants make the scene smaller |

Color jitter and noise match other LIBERO-Plus categories (light, sensor noise), which this version doesn't evaluate. View dropout helps with any agentview shift, because it trains the fallback to the wrist camera.

This gives you predictions to test in Phase 6: Run B should gain least on the "farther away" variants, unless view dropout does most of the work.

**Files to create**

| File | What it does |
| --- | --- |
| `src/vla_robust/augment/camera.py` | `CameraAugment(cfg: AugmentConfig)`: a `torchvision.transforms.v2` pipeline built from the config (geometric then photometric then noise). Uses PyTorch's global random state, which the data loader seeds per worker. Docstring states the input and output shape and range |
| `src/vla_robust/augment/view_dropout.py` | `ViewDropout(p)`: returns zeros with probability p, else the input unchanged |
| `src/vla_robust/augment/wrapper.py` | `AgentviewAugmentedDataset`: wraps a LeRobot dataset, applies `CameraAugment` then `ViewDropout` to one camera key from config, and delegates every other attribute (`meta`, `features`, `__len__`) to the wrapped dataset |
| `config.py` (update) | Fill in `AugmentConfig` with the fields in the table above plus `camera_key` and `enabled` |
| `scripts/train.py` (update) | `install_augmentation_hook(cfg)`: wraps LeRobot's training-dataset factory so the returned train dataset is wrapped. Before writing it, Claude Code shows the learner where the pinned LeRobot builds the dataset (`grep -n make_train_eval_datasets` in `lerobot_train.py` at the time of writing) and explains the choice. Asserts that LeRobot's own image transforms are disabled so augmentation is not applied twice |
| `scripts/preview_augment.py` | Loads 32 random frames, applies the augmentation, saves a labelled grid (original vs augmented, wrist untouched) |
| `configs/runs/run_b_augment.yaml` | Copy of Run A with a different name and an `augment` block |
| `tests/test_augment.py` | Shape, dtype and \[0, 1\] range preserved; same seed gives same output; `enabled: false` is the identity; the wrist key is never changed; dropout rate within ±2% of p over 10,000 draws; the wrapper forwards `meta` |

**Checkpoint**

- All augmentation tests pass with no GPU or simulator.
- In the grid, the target bowl and plate stay in view in nearly every frame; if not, reduce crop and perspective strength and say so in the learning log.
- The diff between the two run configs is only the name and the `augment` block.
- Run B's log shows the same trainable parameter count as Run A, and the loss falls (it may sit a little higher than Run A's, which is expected).

**Review questions**

- Which of your augmentations mimics which LIBERO-Plus perturbation, and which perturbations does none of them cover?
- Why only the agentview camera? What does view dropout add?
- How did you add a per-camera augmentation without forking LeRobot? What breaks if LeRobot changes that function?
- Why is a 2D image warp only an approximation of a real camera move? (Parallax and occlusion change in 3D.)
- Why might Run B's training loss be higher than Run A's even if it is the better model?

## Phase 6: Evaluate and analyze A vs B

**Goal:** the results. Score Run A and Run B on clean Spatial and on the camera subset with the same script, then produce the headline table, the success-vs-difficulty plot, and about 30 hand-labelled failures. About 3 hours of your time plus 3–4 hours of evaluation (five evaluations: Runs A and B on both benchmarks, and the public checkpoint again on the camera subset with clean instructions).

**Concepts to understand first**

- **Same episodes for every model.** Same seed, same subset file, same `n_action_steps`, `--env.init_states=true`. Then a difference between A and B comes from training, not from luck in which episodes were drawn.
- **Reading overlapping intervals.** If the Wilson intervals of A and B overlap a lot, you have not shown a difference. Say so rather than over-claiming.
- **Difficulty level is not shift size.** LIBERO-Plus levels 1–5 count how many of its four reference models failed a variant, not how far the camera moved. A line per model over levels 1–5 is still the main figure, but label it "difficulty level".
- **Failure analysis.** Success rates say how often; videos say why. If B's failures move away from "reached for the wrong place" toward grasp errors, that supports the claim that augmentation fixed perception.
- **The trade-off check.** Robustness that costs a lot of clean success is not a free win. Report the clean number honestly.

**Commands**

```bash
conda activate vla
cd ~/projects/vla-robustness-bench

# 1. See what would run, then test the whole chain on one task each (about 8 min)
make eval-dry
make eval-smoke

# 2. The real evaluations, in the background (about 3-4 h)
make eval-all
tail -f outputs/logs/eval_all.log

# 3. Table, paired test and figure
make results
make results TITLE="Your finding in one sentence"      # again, once you know the result

# 4. Failure analysis
make failures                  # writes results/failure_labels.csv
# open the listed videos, fill in the label column, then:
make count-labels
```

### What these commands do and why

Each `make` target is a short name for the script call you can read in the `Makefile`. The whole chain was tested on 2026-12-19: all six evaluations on one task each with barely trained checkpoints, and the analysis with made-up results.

#### The experiment in one table

| | Clean Spatial (200 episodes) | Camera shifts (376 variants) |
| --- | --- | --- |
| Run A | Can the baseline do the tasks at all? | How far does it fall when the camera moves? |
| Run B | What did augmentation cost? | What did augmentation gain? |

The result of the project is the right column, B minus A. The left column keeps it honest: a model that gained robustness by getting worse at the normal task is a trade, not a win.

#### Commands 1 and 2: the evaluations

`scripts/eval_all.sh` calls `scripts/eval.sh` once for every cell of the table above, plus the public checkpoint:

| Model | Clean | Camera |
| --- | --- | --- |
| Public checkpoint | Done in Phase 3, skipped | Evaluated again, see below |
| Run A, Run B | New | New |

What it takes care of:

- **Conda envs.** Clean needs the original LIBERO (`vla`), camera needs LIBERO-Plus (`vla-plus`). Both install a package called `libero`, so one env can hold only one. `conda run -n vla-plus ...` runs a single command in another env, so you stay in `vla`.
- **The right checkpoint.** `checkpoints/last` is a link to the newest checkpoint. The script checks that it is the final one (step 30,000), because after a crash it points to an earlier step, and comparing a finished run with an unfinished one would be unfair.
- **Restarting.** Finished evaluations are skipped. An interrupted one is set aside under another name and run again. So after a problem, just run `make eval-all` again.

Each evaluation writes `eval_info.json` (results), `eval_run.txt` (exact command and commits), `eval.log` and `videos/` to `outputs/eval/<run>/<bench>/`. For the public checkpoint, clean took 15 minutes and camera 53. Failures take longest because they run all 280 steps, so a weaker model needs more time. One evaluation uses about 2 GB of GPU memory.

`make eval-smoke` does the same on one task each and writes to `outputs/smoke/eval_all/`, so test results can't be mistaken for real ones. Run it after training: if something is broken, you find out in minutes and not the next morning. If you want to run it again, delete that folder first, because finished evaluations are skipped there too.

Use the *final* checkpoint of both runs. Trying several checkpoints and reporting the best would be choosing on the test set, which makes results look better than they are.

#### Why the instructions are cleaned

LIBERO-Plus builds a camera variant's instruction from its file name, so the policy reads `... on the plate view 0 0 100 2 352 initstate 0`. The camera moves *and* the text turns strange: two changes at once. A check on every 6th variant (63 variants, public checkpoint, 2026-12-19):

| Instruction | Success |
| --- | --- |
| With the code (as in Phase 3) | 18/63 (29%) |
| Code removed | 32/63 (51%) |

`eval.sh --bench camera` therefore removes the code (`src/vla_robust/eval/instructions.py`). It does so by replacing LIBERO-Plus's `get_task` function at run time, the same technique as Phase 5's hook. One detail: LeRobot runs each simulator in a separate process, and that process imports the start script again. The patch must therefore sit *outside* the `if __name__ == "__main__":` guard, or the simulator process would not get it.

Two consequences:

- The public checkpoint's Phase 3 camera score (27.4%) is out of date. `make eval-all` renames that folder to `camera_with_view_code` and evaluates again. `summarize.py` refuses a table that mixes both kinds of instructions.
- Your camera scores are not directly comparable with published LIBERO-Plus scores if those used the unmodified text. Say so in the README (it already does).

#### Command 3: `make results`

Turns the raw JSON files into one CSV: one row per run, bench and group, with count, success rate and 95% Wilson interval. The groups are overall, each difficulty level, and each kind of camera shift (`shift_orbit`, `shift_turn`, `shift_farther`). It stops if any variant is missing or if its interval differs from the one LeRobot computed. It also writes `results/headline.md`, the table for the README.

Then it prints a paired comparison of Runs A and B, for example (made-up numbers):

```text
camera: run_b - run_a = +19.1 points. Solved only by run_a: 41, only by run_b: 113 of 376. McNemar p = 5.6e-09
```

Both models ran the same variants, so you can compare them one by one. Variants that both solved or both failed don't help to decide which model is better. Only those that exactly one model solved do, here 41 + 113 = 154. If the models were equally good, each of these would be a coin flip, and you would expect about 77 : 77. The p-value is the probability of a split at least as uneven as 41 : 113 from fair coin flips. Below 0.05 is the usual threshold for "unlikely to be luck".

#### Reading the numbers

- **An interval is the range of true success rates that fit what you saw.** With 376 variants its half-width is about ±5 points, with 200 episodes about ±5 to ±7. With the 22 variants of level 5 it is about ±20, so single levels can't support strong claims.
- **If A's and B's intervals don't overlap**, the difference is very unlikely to be luck.
- **If they overlap a lot**, you have not shown a difference. That is not the same as showing there is none.
- **If they overlap a little**, use the paired test: both models ran the *same* variants, which carries more information than two separate intervals.
- **The intervals cover luck in the evaluation, not luck in training.** With one training seed per run, a different seed might shift both results by a few points. State this as a limitation.

#### The figure

`results/figures/camera_success.png` has two panels with the same y-axis:

- **Left:** clean tasks, all camera shifts, and each kind of shift. The drop from "Clean" to "All camera shifts" is what the moved camera costs. The distance between Runs A and B is what augmentation gained. Phase 5's prediction can be checked here: does Run B gain least on "Moves farther away"?
- **Right:** difficulty levels 1–5. A level says how many of LIBERO-Plus's four reference models *failed* the variant, not how far the camera moved. The public checkpoint's success was flat across levels in Phase 3 (27, 25, 26, 35 and 36%), so don't expect a clean downward slope.

The `n=` under each label is the number of episodes. Small groups have long error bars: compare models there with care. Give the figure a title that states the finding, so that it can be understood without the text around it.

#### Command 4: labelling failures

`make failures` picks 15 random failed camera episodes per run and lists their videos. Random and seeded, so you can't pick convincing examples without noticing. It refuses to overwrite an existing label file. Watch each video and write one label into the `label` column; `make count-labels` stops if one is missing or misspelled:

| Label | What you see | What it suggests |
| --- | --- | --- |
| `mislocalized` | The gripper closes next to the bowl | Perception: the model is wrong about *where* |
| `grasp_drop` | Right place, but the bowl slips or falls | Motor control: perception was good enough |
| `wrong_object` | It goes for another object | Perception or language |
| `timeout` | It hesitates or wanders without a clear attempt (every failure lasts until the step limit, so judge the behavior, not the length) | The input looks unfamiliar |
| `other` | Anything else | |

If your fix works for the reason you think, B should have a smaller *share* of `mislocalized` than A. With 15 videos per run this is a hint, not a proof.

Camera evaluations save a video of every episode. Clean ones save only the first 10 of each task's 20.

#### Possible outcomes

| Camera success | Clean success | Conclusion |
| --- | --- | --- |
| B clearly higher | About equal | The augmentation works |
| B clearly higher | B clearly lower | A trade-off; report both numbers |
| Intervals overlap | About equal | No effect shown. The frozen vision encoder is a likely reason; Run C would test it |
| B lower | B lower | The augmentation is probably too strong; look at the preview grid again |

**Files to create**

| File | What it does |
| --- | --- |
| `scripts/eval_all.sh` | Runs every evaluation in sequence, in the right conda env; skips finished ones. `Makefile` targets `eval-dry`, `eval-smoke`, `eval-all`, `results`, `failures`, `count-labels` wrap the commands |
| `src/vla_robust/eval/instructions.py`, `scripts/lerobot_eval_clean_text.py` | Remove LIBERO-Plus's view code from the instructions; `eval.sh --bench camera` uses them |
| `src/vla_robust/analysis/stats.py` (update) | `mcnemar_exact`: paired test of two models on the same tasks |
| `src/vla_robust/analysis/failures.py` | Draws failed episodes and counts labels |
| `src/vla_robust/analysis/plots.py` | `plot_success(table, title)`: left panel with clean, all shifts and each kind of shift; right panel with one line per model over difficulty levels 1–5. Wilson error bars everywhere. Returns a matplotlib figure; saving happens in the script |
| `scripts/plot_results.py` | CLI around `plots.py` |
| `scripts/sample_failures.py` | Picks a seeded random sample of failed camera episodes per run and writes a CSV with run, task id, difficulty, video path and an empty `label` column |
| `results/failure_labels.csv` | Your labels: `mislocalized`, `grasp_drop`, `wrong_object`, `timeout`, `other` |
| `src/vla_robust/analysis/results.py` (update) | `headline_markdown(table)`: rows = public, Run A, Run B; columns = clean success and camera success, each as `xx.x% [lo, hi]`. `compare_paired`: the counts behind the paired test |
| `tests/test_plots.py` | The plotting function runs on a tiny fake table and returns a figure with one line per model |

**Checkpoint**

- `results/summary.csv` and the headline Markdown table have a number and interval for every cell.
- The plot is readable on its own: axis labels, legend, units (%), title stating the finding.
- Failure label counts per run are in the learning log, with one sentence on what changed between A and B.
- You can say the result in one sentence, including the clean-success cost, whether it is positive, null or negative. A null result honestly reported is still a valid project.

**Review questions**

- Did augmentation help? By how much, and how confident are you?
- Where along the difficulty scale did it help most, and why might it stop helping at level 5?
- What did the failure videos show? Give one specific example.
- How much clean success did you give up, and is that a good trade?
- What would you try next, and why? (Answer from the out-of-scope list below.)

## Phase 7: Package the repo

**Goal:** a repo a newcomer understands in 30 seconds and an engineer can reproduce. README with the result first, a side-by-side GIF, pinned versions, a tagged release, and a one-sentence summary of the result. About 2 hours.

**Concepts to understand first**

- **Result-first README.** The first screen shows the one-sentence finding, the GIF and the headline table. Setup instructions come after.
- **Reproducibility block.** LeRobot commit, LIBERO-Plus commit, dataset revision, seed, GPU, and the exact commands (they are your `make` targets).
- **Honest limitations.** One suite, one seed per run, 2D warps instead of real 3D camera moves. Stating these earns more trust than hiding them.

**Commands**

```bash
# 1. Side-by-side GIF: the same camera-shifted variant, Run A failing and Run B succeeding
make gif                           # lists the variants that only Run B solved
make gif TASK=<id from the list>   # writes results/figures/a_vs_b.gif

# 2. Fill in the README's RESULTS block (see below), then check and release
make lint test                     # everything green before the release
git add . && git commit -m "docs: results, figures and reproduction steps"
git tag -a v1.0 -m "First results: Run A vs Run B on LIBERO-Plus camera shifts"
git push && git push --tags
```

Optional, the learner's call: push the Run B checkpoint to the Hugging Face Hub (`--policy.repo_id` or `hf upload`) and link it from the README. Making the GitHub repo public is done by the learner in the repo settings.

### What these commands do and why

#### Command 1: the side-by-side GIF

Without `TASK`, the command lists every variant that Run A failed and Run B solved, with its kind of shift. With `TASK`, it builds the GIF from the two saved videos. An episode that succeeds ends early; its last frame then stays visible while the other video goes on.

One picture of the same scene, baseline failing on the left and augmented model succeeding on the right, explains the project faster than any table. Both videos show the same variant, so the camera shift, the scene and the starting position are identical and only the model differs.

It is still one example, chosen because it looks good. Say so in the caption, and let the table carry the claim.

Why a GIF and not the `.mp4`? GitHub plays GIFs inside a README. Why under 5 MB? Large files make the page slow, and the repo's pre-commit hook blocks them.

#### Filling in the README

Everything except the results is written. The results block is an HTML comment (`<!-- RESULTS ... -->`), so GitHub doesn't show it yet. When you have numbers:

1. Replace the status note at the top with one sentence that states the finding.
2. Paste `results/headline.md` at the marked place.
3. Add three lines on the failure labels, then delete the comment markers `<!--` and `-->` and the instructions.
4. Read the "Limitations" section again: is anything missing, now that you know the result?

Every number in the README must also be in `results/`, so that a reader can check it.

#### Command 2: `make lint test`

The last check before others see the code. `lint` looks for style problems and type errors without running anything; `test` runs the unit tests. Neither needs a GPU, so anyone who clones the repo can do this first.

#### Commands 3–5: commit, tag, push

| Command | What it does |
| --- | --- |
| `git add . && git commit` | Records the final state. Run `git status` first: `add .` takes everything that isn't ignored |
| `git tag -a v1.0 -m "..."` | Gives this exact commit a permanent name. `-a` stores a message, author and date with it |
| `git push` | Uploads commits. Tags are **not** included |
| `git push --tags` | Uploads the tags |

A branch moves with every new commit; a tag stays. When the README says "results from v1.0", a reader can get exactly that code with `git checkout v1.0`, even years later.

#### Can someone else repeat it?

A result depends on more than your code. Each part needs a fixed version in the README:

| Part | Fixed by |
| --- | --- |
| Your code and configs | The `v1.0` tag |
| LeRobot, LIBERO-Plus | Commit hashes |
| Dataset, base model | Hugging Face revisions in `configs/runs/*.yaml` |
| Training episodes, test variants | `configs/data/spatial_episodes.json`, `configs/eval/camera_subset.json` |
| Randomness | `seed: 1000` in configs and in `eval.sh` |
| Python packages | PyTorch version and CUDA build |

Even then, another GPU model can give slightly different numbers, because floating-point operations may run in another order. The results should agree within the confidence intervals, not digit by digit.

The real test is a fresh clone: follow your own README in a new folder and see where you get stuck. Steps you know by heart are the ones usually missing.

#### Writing the limitations

State them before a reader finds them: one suite, one training seed, 2D warps that can't show parallax, no augmentation that imitates a camera farther away, and the cleaned instructions. A limitation you name is a known boundary; one the reader discovers makes them doubt the rest.

**Files to create**

| File | What it does |
| --- | --- |
| `scripts/make_gif.py` | Finds the two episode videos for one task id, puts them side by side with "Baseline" and "Augmented" labels and a success/fail tag, writes a GIF under 5 MB |
| `README.md` | Sections: one-sentence result; GIF; headline table; success-vs-difficulty plot; method in five bullets (model, data, augmentation table, what is frozen, evaluation protocol); failure analysis in three lines; reproduce (env setup, `make` targets, pinned versions); limitations; next steps; acknowledgements and citations (SmolVLA, LIBERO, LIBERO-Plus, LeRobot) |
| `LICENSE` | Apache-2.0, the same as LeRobot |
| `CITATION.cff` (optional) | Lets others cite the repo |
| `docs/learning_log.md` (final pass) | Your answers to every phase's review questions, in your own words |

**One-sentence summary (fill in the numbers)**

*Improved robustness of the SmolVLA vision-language-action model to camera-viewpoint shifts via agentview-targeted augmentation and view dropout, raising LIBERO-Plus camera-perturbation success from X% to Y% while holding clean LIBERO-Spatial success at Z%.*

If the result is null or negative, rewrite it around what you measured: "Built a reproducible robustness evaluation for SmolVLA on LIBERO-Plus and showed that 2D augmentation alone does not close the camera-shift gap (X% vs Y%)."

**Checkpoint**

- A fresh reader sees the finding, GIF and table without scrolling.
- Every number in the README appears in `results/summary.csv`.
- `make lint test` passes on a fresh clone, and `v1.0` is tagged on GitHub.
- You can give a two-minute walkthrough of the repo, file by file, without notes.

**Review questions**

- Walk me through this project in two minutes.
- How would I reproduce your numbers on my machine?
- What are the main limitations of your result?
- If you had another week, what would you do first and why?

## Out of scope for this weekend

These come from the project plan and stay out of this version. If Claude Code is asked to add one during a phase, it should point here and continue with the phase.

- **Run C:** unfreeze the vision encoder (`freeze_vision_encoder=false`, which also needs `train_expert_only=false`).
- **Run D:** Run B without view dropout.
- **Run E:** the \~4K-parameter feature adapter (FTM) on the vision tokens.
- Lighting, background and sensor-noise categories of LIBERO-Plus.
- True 3D viewpoint randomization by re-rendering demos from new camera poses.
- Other suites (Object, Goal, Long), multiple training seeds, and a real robot.

These are the next steps, in priority order.

## Sources

- [LeRobot installation guide](https://huggingface.co/docs/lerobot/installation)
- [LeRobot LIBERO docs](https://huggingface.co/docs/lerobot/libero)
- [LeRobot LIBERO-Plus docs](https://huggingface.co/docs/lerobot/libero_plus)
- [LeRobot SmolVLA fine-tuning guide](https://huggingface.co/docs/lerobot/smolvla)
- [LIBERO-Plus repo](https://github.com/sylvestf/LIBERO-plus) and its [task classification file](https://github.com/sylvestf/LIBERO-plus/blob/4976dc30028e805ff8094b55501d532c48fec182/libero/libero/benchmark/task_classification.json)
- [LeRobot source](https://github.com/huggingface/lerobot) (flags, transform config and training entry point checked on `main`, commit 09227cf, 2026-12-10)
- [VLA Camera-Robustness Project Plan](https://claude.ai/artifact/1RqHFsnx1qCXStHE29Tur8) (scope and run definitions)
