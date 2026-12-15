# VLA Camera-Robustness Project Plan

Dec 6, 2026 · @Cooldude

## Goal and headline result

Show that a small VLA fails under camera shifts because of perception, then reduce those failures with viewpoint-robust training while keeping clean-task success about the same.

The README opens with one table: success rate on clean LIBERO and on perturbed LIBERO-Plus (camera, lighting, background, noise), for the baseline and for your model.

Budget: one 24 GB GPU, two weekends, plus weekday evenings with training running overnight.

How to use this plan: work through Steps 0–4 in order. Each step opens with a short reading list (about 6 hours of reading in total) and ends with a checkpoint question; answer it before moving on.

## Step 0: Background reading (\~3 hours, before Evening 0)

Read these in order. Together they cover what a VLA is, how SmolVLA produces actions, and the robustness problem you are fixing.

1. [LeRobot imitation learning guide](https://huggingface.co/docs/lerobot/il_robots) — skim (20 min). Learn the vocabulary you'll use daily: datasets, episodes, policies, the train → eval loop.
2. [SmolVLA paper](https://arxiv.org/abs/2506.01844) — abstract, method and experiments (1 h). Focus on the frozen vision-language backbone, the action expert, action chunks, and which layers are trained. This is the model you'll modify.
3. [ACT paper](https://arxiv.org/abs/2304.13705) — intro and the action-chunking section only (20 min). Learn why policies predict chunks of actions and what `n_action_steps` controls.
4. [An introduction to Flow Matching](https://mlg.eng.cam.ac.uk/blog/2024/01/20/flow-matching.html) — first half (30 min). Learn how SmolVLA's action expert turns noise into actions. Intuition only; skip the proofs.
5. [LIBERO-Plus paper](https://arxiv.org/abs/2510.13626) — intro, perturbation design and results (45 min). Learn the failure you're fixing and how it's measured.

Optional context: [OpenVLA](https://arxiv.org/abs/2406.09246) and [π0](https://arxiv.org/abs/2410.24164), the larger VLAs SmolVLA is usually compared with.

**Checkpoint:** explain in two sentences what goes into SmolVLA, what comes out, and why a camera shift can break it.

## Setup decisions to keep fixed

| Decision | Choice | Why |
| --- | --- | --- |
| Model | SmolVLA (\~450M), fine-tuned from `lerobot/smolvla_base` | Fits a 24 GB card at batch size 32 |
| Task suite | LIBERO-Spatial only | Tasks depend on relative positions, so camera shifts hurt most; one suite keeps training and evaluation affordable |
| Baseline | Train your own, same recipe as every other run | The public checkpoint used all four suites and a much larger budget, so comparing against it isn't fair |
| Precision | fp32 weights + bf16 autocast; never train with `--policy.dtype=bfloat16` | Full fine-tuning without an fp32 master copy silently loses most updates ([paper](https://arxiv.org/pdf/2610.31859)); use bf16 only for inference |
| Action execution | One `n_action_steps` (e.g. 10) for every run | Open-loop and closed-loop execution give very different numbers ([79/100 closed-loop on Spatial](https://huggingface.co/HuggingFaceVLA/smolvla_libero/discussions/1)) |
| Controls | Same steps, batch size, seed and evaluation episodes across runs | Differences should come only from the method |

**Read (30 min):** [PyTorch automatic mixed precision](https://pytorch.org/docs/stable/amp.html) and the summary of [the fp32 master copy paper](https://arxiv.org/pdf/2610.31859), to understand why bf16 weights lose small updates.

## Step 1 · Evening 0: de-risk the setup (2–3 hours)

**Read first (\~1 hour)**

- [LeRobot LIBERO docs](https://huggingface.co/docs/lerobot/libero) — the eval and train commands, image keys and `MUJOCO_GL` setting you'll use tonight.
- [LIBERO paper](https://arxiv.org/abs/2306.03310) — skim the task-suite section (15 min) so you know what LIBERO-Spatial tests.
- [LIBERO-Plus README](https://github.com/sylvestf/LIBERO-plus) — install steps and the task classification file.

Most of the risk is plumbing, so get the simulator and evaluator working before the weekend.

- [ ] **Env A (LeRobot):** `pip install -e ".[smolvla]"`; `export MUJOCO_GL=egl` if headless. Run `lerobot-eval` on `HuggingFaceVLA/smolvla_libero` for 1 task × 5 episodes to confirm the simulator and policy work.
- [ ] **Env B (LIBERO-Plus), separate conda env:** it replaces the installed LIBERO package. Download `assets.zip` from the `Sylvest/LIBERO-plus` dataset and unzip it into `LIBERO-plus/libero/libero`. Point `~/.libero/config.yaml` at the LIBERO-Plus clone.
- [ ] **Check LeRobot's evaluator runs a perturbed task.** If it can't address the extra task IDs, write your own loop (\~150 lines: LIBERO `OffScreenRenderEnv` → `policy.select_action`). Match LeRobot's image preprocessing exactly: LIBERO renders flipped images and every pipeline corrects that.
- [ ] **Pick the evaluation subset** from `task_classification.json` (task ID → perturbation category and difficulty): Spatial-suite tasks for camera, light, background and sensor noise.
- [ ] **Measure speed:** training steps/sec and seconds per evaluation episode. Set step counts so each run finishes overnight.

**Checkpoint:** you can run one evaluation episode and point to where its success flag comes from.

## Step 2 · Weekend 1: diagnose and train the baseline

**Read first (\~1.5 hours)**

- [Domain randomization (Tobin et al., 2017)](https://arxiv.org/abs/1703.06907) — intro and method (30 min). The core idea behind randomizing what the camera sees.
- [DrQ: Image Augmentation Is All You Need](https://arxiv.org/abs/2004.13649) — sections 1–3 (30 min). Why simple random shifts make visual policies more robust.
- [torchvision transforms v2](https://pytorch.org/vision/stable/transforms.html) — `RandomResizedCrop`, `RandomPerspective`, `ColorJitter` (15 min).
- [LeRobot SmolVLA fine-tuning guide](https://huggingface.co/docs/lerobot/smolvla) — training flags and defaults (15 min).

**Saturday**

- [ ] **Free diagnosis, no training:** evaluate the public `smolvla_libero` checkpoint on clean Spatial and the LIBERO-Plus subset. This gives the motivating plot (success drops from X% to Y% under camera shift).
- [ ] **Start Run A overnight (baseline):** default recipe (backbone frozen, action expert trained), no augmentation, \~20k steps at batch 32, on Spatial episodes from `lerobot/libero`.

**Sunday: build the fix**

- [ ] Write a custom augmentation for the third-person (agentview) camera only:
  - **Geometric:** random resized crop (scale 0.8–1.0), mild random perspective warp, ±5° rotation, to approximate small camera moves.
  - **Photometric:** brightness, contrast, saturation and hue jitter plus Gaussian noise. LeRobot's built-in transforms cover color (`--dataset.image_transforms.enable=true`); add the geometric ones yourself.
  - **View dropout:** with p≈0.15, blank the agentview image so the policy also learns to use the wrist camera, which a camera shift doesn't move.
- [ ] Save a grid of 32 augmented frames and inspect it. If the target object often leaves the frame, the augmentation is too strong.
- [ ] **Start Run B overnight:** Run A's recipe plus the augmentation.

**Checkpoint:** name which of your augmentations mimics which LIBERO-Plus perturbation, and which perturbations none of them cover.

## Step 3 · Weekday evenings: run matrix

**Read first (\~30 min):** [The Unsurprising Effectiveness of Pre-Trained Vision Models for Control](https://arxiv.org/abs/2203.03580) — intro and results. Background for Run C: when a frozen pretrained encoder is enough for control and when it isn't.

Evaluate each run on clean Spatial (20 episodes per task) and on the perturbed subset; one model's evaluation takes a few hours of simulation, so run it overnight.

| Run | What changes | What it tests |
| --- | --- | --- |
| A | Baseline | Reference numbers |
| B | + augmentation (geometric + photometric + view dropout) | Does robust training help? |
| C | B + `freeze_vision_encoder=false` | Must the vision encoder adapt, or is the action head enough? |
| D (optional) | B without view dropout | How much does the wrist camera contribute? |

Run C is the most telling one for a perception engineer: SmolVLA freezes the vision encoder by default, so augmentation alone can't change what the encoder sees.

**Checkpoint:** before Run C's results arrive, write down whether you expect it to beat Run B and why. Compare with the result afterwards.

## Step 4 · Weekend 2: analyze and package

**Read first (\~45 min)**

- [Binomial proportion confidence intervals](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval) — the Wilson interval section (15 min). How to put error bars on success rates.
- [Deep RL at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264) — intro (20 min). Why results from few episodes mislead.
- [LIBERO-Plus paper](https://arxiv.org/abs/2510.13626) — the failure-analysis appendix (10 min). Reuse its failure categories for your own labels.

**Saturday: analysis**

- [ ] Break results down by perturbation category and difficulty level. Plot success vs. camera-shift magnitude, one line per run; this is the strongest single figure.
- [ ] Hand-label \~30 failures: mislocalized the target, grasped and dropped, wrong object, or timed out. A shift away from mislocalization after the fix supports the perception story.
- [ ] Confirm clean-task success dropped by no more than a couple of points. If it dropped more, say so plainly.

**Sunday: package**

- [ ] **GitHub README:** one-sentence result, headline table, shift-magnitude plot, exact reproduction commands (pin the dataset revision and LeRobot commit).
- [ ] **Side-by-side GIF:** the same perturbed episode with the baseline failing and your model succeeding. Put it at the top of the README and in the write-up.
- [ ] **Short write-up:** a blog post with the GIF, the plot and 3 takeaways.
- [ ] **One-sentence summary:** *Improved robustness of the SmolVLA vision-language-action model to camera-viewpoint shifts via viewpoint-randomized fine-tuning, raising LIBERO-Plus camera-perturbation success from X% to Y% while holding clean-task success at Z%.*

**Checkpoint:** every number in your headline table has a confidence interval, and you can explain the result in one sentence.

## Step 5 (optional) · Stretch goal: true 3D viewpoint randomization

**Read first:** the [LIBERO repo](https://github.com/Lifelong-Robot-Learning/LIBERO) — how demos are stored and how scenes and cameras are defined, which you need in order to replay demos from new viewpoints.

Replace the 2D image warps with re-rendered views. Replay the recorded LIBERO demo states in the simulator and render the agentview from randomized camera poses, as in BlenderProc domain randomization. Keep the training pose range separate from the LIBERO-Plus test shifts. This version would stand out most to a robotics team.

## Step 6 (optional) · Stretch goal: tiny vision-feature adapter (Run E)

**Read first:** [VLA Models Are More Generalizable Than You Think](https://arxiv.org/abs/2512.02902) — method and viewpoint results. It argues camera-shift failures come from misaligned visual features, not from the action head. On π0.5 it raises novel-viewpoint LIBERO success from 48.5% to about 87% by training only Feature Token Modulation (FTM): a learned per-channel scale and shift (γ, β) on the visual tokens, about 4K parameters. A low-rank variant inside the SigLIP encoder (FLA, about 4.7M parameters) reaches 90.8%.

Add FTM to SmolVLA (it also uses a SigLIP encoder): insert γ and β right after the vision encoder's output tokens, initialise γ = 1 and β = 0, and train only those plus the action expert, with Run B's augmentation and data. Compare Run E against Run B (augmentation only) and Run C (full encoder unfrozen). The question it answers: does a few thousand parameters of feature correction match unfreezing the whole encoder?

## Pitfalls

- **Benchmark leakage:** LIBERO-Plus also publishes perturbed training data. Don't train on it, or the robustness numbers mean nothing.
- **Too few episodes:** report confidence intervals. One trial per perturbed task still gives hundreds of episodes per category; 20 episodes total is not enough.
- **Wrong time estimates:** the times here are rough. Use the speeds measured on Evening 0 and adjust step counts so runs finish overnight.

## Sources

- [LIBERO-Plus paper](https://arxiv.org/abs/2510.13626) and [repo](https://github.com/sylvestf/LIBERO-plus)
- [LeRobot LIBERO docs](https://huggingface.co/docs/lerobot/libero)
- [LeRobot SmolVLA fine-tuning guide](https://huggingface.co/docs/lerobot/smolvla)
- [Full-Weight VLA Fine-Tuning Without an fp32 Master Copy Silently Erases Most Updates](https://arxiv.org/pdf/2610.31859)
- [Reproducible LIBERO-Spatial eval for SmolVLA](https://huggingface.co/HuggingFaceVLA/smolvla_libero/discussions/1)
