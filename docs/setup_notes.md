# Setup notes

Measured numbers from the Phase 1 smoke tests on this machine. Later phases read their step and
episode counts from here, so update this file if the hardware, LeRobot commit or batch size changes.

Measured 2026-12-18. Commands: the two `lerobot-eval` / `lerobot-train` commands in Phase 1 of the
implementation plan.

## Machine and software

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3090, 24 GB (23.7 GiB usable), compute capability 8.6 |
| Driver | 535.309.01 (so PyTorch uses the cu126 wheels) |
| GPU memory used by the desktop at idle | about 1.1 GB |
| PyTorch | 2.14.1+cu126, torchvision 0.29.1+cu126, torchcodec 0.17.0+cpu |
| LeRobot | 0.7.2, commit `09227cf4ec76287a2a3858645b532418b799cdf1` |
| Env fix | `LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6` (see README); without it `lerobot-train` fails to import |

## Pinned Hugging Face revisions

These are the revisions downloaded during Phase 1. Pass them with `--policy.revision` /
`--dataset.revision` if results ever need to be reproduced exactly.

| Repo | Revision |
| --- | --- |
| `lerobot/libero` (dataset) | `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4` |
| `lerobot/smolvla_base` | `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` |
| `lerobot/smolvla_libero` | `1611e7bf8e0769ca05e39c7604fdee32a96dd82d` |

## Evaluation speed

Public checkpoint `lerobot/smolvla_libero`, LIBERO-Spatial task 0, 5 episodes, `batch_size=1`,
`n_action_steps=10`, seed 1000.

| Measurement | Value | Source |
| --- | --- | --- |
| Success | 5/5 (100%, 95% Wilson CI 56.6–100%) | `eval_info.json` → `overall` |
| Total evaluation time | 20.0 s | `overall.eval_s` |
| Seconds per episode (all successes) | 4.0 s | `overall.eval_ep_s` |
| Episode length | 75–83 steps (mean 79) | frame count of each episode video (1 frame per step, 20 fps) |
| Seconds per simulator step | about 0.051 s (20.0 s / 395 steps), policy call included | derived |
| Estimated seconds per **failed** episode | about 14 s (280 steps × 0.051 s) | derived, not measured |

Every episode here succeeded early, so 4 s is a best case. A failed episode runs the full 280-step
limit and takes about 3.5 times longer. For budgets, use the range 4–14 s per episode; the true average
depends on the success rate.

Full Phase 3 runs (public checkpoint, same settings, 2026-12-18; the two overlapped for about 6 minutes):

| Bench | Episodes | Success | Seconds per episode | Total |
| --- | --- | --- | --- | --- |
| Clean | 200 | 84.5% | 4.4 s | 15 min |
| Camera | 376 | 27.4% | 8.4 s | 53 min |

## Training speed

`lerobot/smolvla_base` on `lerobot/libero`, batch 32, 200 steps, bf16 autocast, 4 data-loader workers.

| Measurement | Value | Source |
| --- | --- | --- |
| Total parameters | 450.0 M | log: `num_total_params` |
| Trainable parameters | 99.9 M (22%): action expert and projections; vision-language model frozen | log: `num_learnable_params` |
| `updt_s` (forward + backward + optimizer step) | 0.564–0.597 s, typically 0.57 s | log, steps 40–200 |
| `data_s` (GPU waiting for the next batch) | 0.001 s (0.234 s in the first 20 steps, while workers start) | log |
| `step_s` (total time per step) | 0.57–0.60 s | log, steps 40–200 |
| **Steps per second** | **1.73** (180 steps from step 20 at 17:17:20 to step 200 at 17:19:04 = 104 s) | log timestamps |
| Samples per second | 55–56 | log: `smp/s` |
| Peak GPU memory held by tensors | 7.14 GiB | log: `mem_gb` (`torch.cuda.max_memory_allocated`) |
| Start-up before step 1 | 3 min 13 s dataset download + 66 s model download and load (first run only; both are cached now) | log timestamps 17:12:42 → 17:17:04 |
| Loss | 1.587 (step 20) → 0.800 (step 200) | log |
| Checkpoint size | 1.26 GB (867 MB model + 394 MB optimizer state) | `du -sh` on `checkpoints/000200` |

Measured again for Phase 5 with 60-step runs through `scripts/train.py` (2026-12-19, nothing else on the GPU):

| Run | `step_s` | `data_s` | Total GPU memory (`nvidia-smi`, with about 1.4 GB desktop) |
| --- | --- | --- | --- |
| Run A | 0.54 s | 0.001 s | 9.5 GB |
| Run B (augmentation on) | 0.56 s | 0.001 s | 9.5 GB |

30,000 steps therefore take about 4.6 h per run. Augmentation costs no measurable training time. One
evaluation uses about 3.4 GB in total, so roughly 2 GB on top of the desktop.

What the numbers say:

- **The GPU is the bottleneck, not data loading.** `data_s` is 0.001 s against `updt_s` 0.57 s, so the 4
  CPU workers decode video fast enough. An augmentation that runs in the data loader (Phase 5) has room
  before it slows training; compare `data_s` in Run B with this value.
- **`mem_gb` is lower than what `nvidia-smi` shows.** It counts only memory held by tensors. `nvidia-smi`
  also counts PyTorch's cached free blocks and the CUDA context (a few hundred MB), so expect a higher
  reading there. Measure it with `nvidia-smi` during Phase 3 / Run A if the GPU gets tight.
- **The learning-rate schedule was shortened automatically.** The log line `Auto-scaling LR scheduler:
  num_training_steps (200) < num_decay_steps (30000). Scaling warmup: 1000 → 6, decay: 30000 → 200`
  shows that LeRobot shrinks warmup and cosine decay to fit any run shorter than 30,000 steps. Here the
  learning rate peaked at step 6 and decayed to 2.5e-6 by step 200. A Run A/B shorter than 30k steps gets
  the same proportional squeeze; at 30k or more it uses the configured 1,000-step warmup.
- **The model adapted to LIBERO as expected.** The config printed at start-up still shows the base model's
  6-dim action, because it is printed before the dataset is read. The saved checkpoint's `config.json`
  has a 7-dim action. `observation.state` stays declared as 6-dim, and `camera3` stays listed. Training
  is not affected: SmolVLA pads the real 8-dim state to 32 dims without cutting it, and skips the
  missing camera. **Evaluation is affected:** `lerobot-eval` compares the declared inputs with the
  simulator and stops with `Checkpoint feature shape mismatch for observation.state: expected (6,), got
  (8,)`. `scripts/train.py` therefore passes `--policy.input_features=null`, which makes LeRobot take the
  inputs from the dataset. Checked on 2026-12-19 with two 60-step runs: the logged losses are the same with
  and without the flag, and only the checkpoint trained with it can be evaluated.

The smoke run saved the base model's `n_action_steps=50` into its checkpoint config. That doesn't
matter for training, but it is why every evaluation passes `--policy.n_action_steps=10` explicitly.

## Budgets

### Evaluation (per model)

The plan's evaluation for one model is 200 clean episodes (10 Spatial tasks × 20) plus 376
camera-viewpoint variants (1 episode each) = 576 episodes. Three models are evaluated: the public
checkpoint (Phase 3), Run A and Run B (Phase 6).

| Set | Episodes | All succeed (4 s) | All fail (14 s) |
| --- | --- | --- | --- |
| Clean Spatial | 200 | 13 min | 47 min |
| Camera subset | 376 | 25 min | 1.5 h |
| One model, both sets | 576 | 38 min | 2.3 h |
| Three models | 1,728 | 1.9 h | 6.8 h |

Conclusion: the full 376-variant camera set takes at most about 1.5 h per model, well under the plan's
5-hour limit, so Phase 2 does not need to sample it. Caveat: these numbers come from the `vla` env.
LIBERO-Plus scenes may render more slowly; re-time 3 camera variants in Phase 2's smoke test and update
this table if they are slower.

### Training (per run)

At 1.73 steps/s, batch 32 (a checkpoint save takes about 1 s and is ignored here):

| Steps | Training time | Epochs over all of `lerobot/libero` (273k frames) |
| --- | --- | --- |
| 20,000 | 3.2 h | 2.3 |
| 30,000 | 4.8 h | 3.5 |
| 40,000 | 6.4 h | 4.7 |
| 50,000 | 8.0 h | 5.9 |

- **Steps in 8 hours** = 8 × 3600 × 1.73 ≈ 49,800.
- **Candidate for Runs A and B: 30,000 steps (about 4.8 h each).** It fits the plan's 5–8 h slot with
  room for start-up, evaluation overlap or a slower Run B. It also equals SmolVLA's configured decay length,
  so the learning-rate schedule runs as designed, without auto-scaling. The final number is decided in
  Phase 4 and must be the same for both runs.
- **Decided in Phase 4: 30,000 steps.** Phase 4 trains on the 432 Spatial episodes only (52,970 frames), so
  30,000 steps × 32 samples is 18.1 epochs, not the 3.5 in this table.
- **Phase 3 evaluation and Run A at the same time:** training holds 7.1 GiB of tensors, the desktop about
  1.1 GB, leaving roughly 14–15 GB after allowing for PyTorch's cache. Evaluation runs inference only, with
  no gradients or optimizer state, so it should fit alongside. Running both also slows each one down,
  because they share the GPU's compute. Confirm with `nvidia-smi` when you start them together.

### Disk

| Item | Size |
| --- | --- |
| Free space on `/home` after Phase 1 | 46 GB |
| One training checkpoint | 1.26 GB |
| Hugging Face cache (`~/.cache/huggingface/hub`), mostly models from other projects | 63 GB |

Runs A and B use `save_freq: 5000`, so a 30k-step run saves 6 checkpoints: 7.6 GB per run, 15 GB for both.
On 2026-12-19 `/home` had 26 GB free. Both runs fit, but the free space is tight. Remove unused models from the Hugging
Face cache (`hf cache list` shows them, `hf cache rm <repo>` removes one) before Phase 4.
