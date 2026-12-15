# Imitation Learning with LeRobot: A Beginner's Guide

Dec 7, 2026 · @Cooldude

Imitation learning trains a robot by showing it examples: record a person doing a task many times, then train a neural network to copy what they did. LeRobot is Hugging Face's library that handles the datasets, models, training and evaluation for this.

## The big picture

&#91;embedded content: imitation learning loop · 6 stages\]

LIBERO already did steps 1 and 2 for you, so your project starts at step 3. You change how training sees the images, then compare success rates in step 6.

## Vocabulary

These 13 terms cover almost everything in the LeRobot docs. The examples use LIBERO, the simulated benchmark in your project.

| Term | Plain meaning | LIBERO example |
| --- | --- | --- |
| Task | One thing the robot should do, written as a sentence | "Pick up the black bowl next to the cookie box and place it on the plate" |
| Episode (demonstration) | One complete recording of the task being done, start to finish | One run of the arm picking up the bowl and placing it |
| Frame | One moment inside an episode: what the robot saw and did at that instant | One time step; LIBERO records 10 frames per second |
| Observation | Everything the robot senses at a frame | Two camera images + the robot's state |
| State | The robot's own body readings (no camera) | 8 numbers: gripper position, orientation, finger opening |
| Action | The command sent to the robot at that frame | 7 numbers: move the gripper by (x, y, z), rotate it, open/close |
| Dataset | A collection of episodes, stored in LeRobot's format | `lerobot/libero`: \~1,700 episodes across 4 task suites |
| Policy | The neural network that maps observation → action. The thing you train | SmolVLA |
| Training step | One update of the policy's weights on a small batch of frames | `--batch_size=32` frames per step |
| Checkpoint | A saved copy of the policy's weights at some point in training | `outputs/train/<run>/checkpoints/last/pretrained_model` |
| Environment (simulator) | The virtual world where a policy is tested | LIBERO's MuJoCo kitchen and table scenes |
| Rollout | Running the trained policy in the environment to see what it does | The policy controls the arm for one attempt at the task |
| Success rate | Share of rollouts in which the task was completed | 41 of 50 rollouts succeed → 82% |

A **VLA (vision-language-action model)** is a policy built on a pretrained vision-language model. It also takes the task sentence as input, so one model can do many tasks.

## The dataset: episodes made of frames

A dataset is a long table with one row per frame. Each row says which episode it belongs to, its time within that episode, what the robot observed, and what action was taken.

One LIBERO frame, as the training code receives it:

| Key | Shape | What it is |
| --- | --- | --- |
| `observation.images.image` | 3 × 256 × 256 | Third-person camera ("agentview"), the camera your project perturbs |
| `observation.images.image2` | 3 × 256 × 256 | Wrist camera, mounted on the gripper |
| `observation.state` | 8 | Robot body readings |
| `action` | 7 | What the demonstrator commanded at this frame |
| `task` | text | The task sentence |
| `timestamp` | 1 | Seconds since the episode started |

On disk, a LeRobot dataset has three parts:

- `meta/`: the schema (keys, shapes, frames per second), normalization statistics (mean and std of every key), the task sentences, and where each episode starts and ends.
- `data/`: the per-frame numbers (state, action, timestamps) in Parquet files.
- `videos/`: camera images, compressed as MP4 per camera.

In Python, `LeRobotDataset("lerobot/libero")[i]` returns frame *i* as a dictionary of tensors like the table above. You rarely need more than that.

## The policy: observation in, actions out

A policy is a function: give it the current observation (and, for a VLA, the task sentence), and it returns what the robot should do next.

**Action chunks.** Modern policies predict several future actions at once, called a chunk. SmolVLA predicts 50 actions per call by default (`chunk_size=50`). Two settings control how they are used:

- `chunk_size`: how many actions the model predicts per call.
- `n_action_steps`: how many of those are actually executed before the model looks at the camera again.

With `n_action_steps=50`, the robot runs 50 steps "blind" (open loop): fast, but it can't correct mistakes mid-chunk. With `n_action_steps=1`, it re-plans every step (closed loop): slow, but reactive. That's why the plan fixes one value for every run; changing it changes the success rate.

**Inside SmolVLA**, in one line each:

- A **vision encoder** turns each camera image into features. Frozen by default, so its weights don't change during fine-tuning.
- A small **language model** combines image features, the task sentence and the robot state.
- An **action expert** produces the action chunk using flow matching: it starts from random noise and refines it into actions over a few steps.

In code, the evaluation loop calls `policy.select_action(observation)` every step. Behind the scenes, the policy keeps a queue of actions from the current chunk and only runs the network when the queue is empty.

## Training: what `lerobot-train` does

Training is supervised learning: the demonstrator's actions are the correct answers, and the policy learns to predict them from the observations.

Each training step:

1. Sample a batch of random frames from the dataset (e.g. 32), each with the next 50 demonstrated actions as the target chunk.
2. Normalize states and actions using the dataset's mean and std, so all numbers are on a similar scale.
3. Apply image augmentation if enabled (this is where your project's fix goes).
4. The policy predicts an action chunk; a loss measures how far it is from the demonstrated chunk.
5. The optimizer nudges the trainable weights to reduce that loss.

This repeats for `--steps` steps, saving a checkpoint every so often. The latest one lands in `outputs/train/<run>/checkpoints/last/pretrained_model`.

| Flag | What it controls |
| --- | --- |
| `--policy.path=lerobot/smolvla_base` | Start from these pretrained weights (fine-tuning) |
| `--policy.type=smolvla` | Which model architecture to use when not starting from a path |
| `--dataset.repo_id=lerobot/libero` | Which dataset to train on |
| `--steps`, `--batch_size` | How long to train and how many frames per step |
| `--output_dir` | Where logs and checkpoints go |
| `--policy.device=cuda` | Train on the GPU |
| `--dataset.image_transforms.enable=true` | Turn on LeRobot's built-in image augmentation |

**Steps vs. epochs.** An epoch means every frame seen once. Epochs ≈ steps × batch size ÷ frames in the dataset. LeRobot's guide notes imitation learning usually converges within 5–10 epochs.

**The main weakness: compounding errors.** The policy only saw states the demonstrator visited. A small mistake puts it somewhere slightly new, where its next prediction is a bit worse, and the errors add up. A shifted camera does the same thing from the first frame: every image looks unfamiliar. That's the failure your project measures and reduces.

## Evaluation: what `lerobot-eval` does

Training loss tells you how well the policy copies the demos; only rollouts tell you whether it can do the task. Evaluation runs the policy in the simulator and counts successes.

One rollout:

1. Reset the scene to a starting arrangement (LIBERO ships fixed starting states, so every model faces the same ones).
2. Render the cameras and read the robot state → the observation.
3. `policy.select_action(observation)` → one action.
4. The simulator applies the action and moves time forward one step.
5. Repeat from 2 until the task succeeds or a step limit runs out.

The simulator checks success itself (e.g. "is the bowl on the plate?"), so no one has to judge videos.

```bash
lerobot-eval \
  --policy.path=outputs/train/<run>/checkpoints/last/pretrained_model \
  --env.type=libero \
  --env.task=libero_spatial \
  --eval.n_episodes=10 \
  --eval.batch_size=1
```

For a fair comparison between two models, use the same tasks, starting states, seed, episode count and `n_action_steps`. With few episodes, success rates are noisy: 8/10 and 6/10 may not be a real difference. That's why the project reports confidence intervals.

For real robots, LeRobot uses `lerobot-rollout` instead; your project stays in simulation.

## How this maps to your project

| Project step | Concept it uses |
| --- | --- |
| Evening 0: run one eval of `smolvla_libero` | Rollout, environment, success rate |
| Weekend 1: diagnose with LIBERO-Plus | The same rollouts, but with the camera moved or lighting changed |
| Weekend 1: train Run A | Fine-tuning a policy from a checkpoint on a dataset |
| Weekend 1: write the augmentation | Step 3 of each training step: change images so the policy can't memorize one exact view |
| Run C: unfreeze the vision encoder | Letting the image features change during training, not just the action expert |
| Weekend 2: compare runs | Fair evaluation and confidence intervals |

If you can explain each row in your own words, you're ready to start Step 1 of the plan.

## Sources

- [LeRobot imitation learning guide](https://huggingface.co/docs/lerobot/il_robots)
- [LeRobotDataset v3 format](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- [LeRobot LIBERO docs](https://huggingface.co/docs/lerobot/libero)
- [SmolVLA paper](https://arxiv.org/abs/2506.01844)
- [LIBERO dataset card used for shapes](https://huggingface.co/Toooka/smolvla-libero-finetune-test)

## LIBERO vs. LeRobot

LIBERO is the **test**: a set of simulated robot tasks with demonstrations. LeRobot is the **toolkit**: software that loads that data, trains a policy and runs the test. In computer vision terms, LIBERO is like COCO, and LeRobot is like Detectron2 or MMDetection.

|  | LIBERO | LeRobot |
| --- | --- | --- |
| What it is | A benchmark for robot manipulation | An open-source PyTorch library for robot learning |
| Made by | UT Austin researchers ([paper](https://arxiv.org/abs/2306.03310)) | Hugging Face ([docs](https://huggingface.co/docs/lerobot)) |
| What's inside | A simulator with kitchen and tabletop scenes, 130 tasks grouped into suites (Spatial, Object, Goal, Long), and 50 human demos per task | A dataset format, ready-made policies (ACT, Diffusion Policy, SmolVLA, π0), the `lerobot-train` and `lerobot-eval` commands, and drivers for real robot arms |
| What it answers | "How good is this policy at these tasks?" | "How do I train and run a policy?" |
| Works without the other? | Yes, with its own scripts | Yes, with other datasets, simulators or real robots |

**How they meet in your project:**

1. LIBERO's demos were converted into LeRobot's dataset format and published as `lerobot/libero`.
2. LeRobot trains SmolVLA on that dataset (`lerobot-train`).
3. LeRobot runs the trained policy inside LIBERO's simulator (`lerobot-eval --env.type=libero`). LIBERO decides whether each rollout succeeded.

**Where LIBERO-Plus fits:** it is a modified copy of LIBERO with the same tasks plus perturbations (moved cameras, new lighting, different backgrounds). You install it in place of LIBERO, and LeRobot uses it the same way. Nothing about training changes; only the test gets harder.

Rule of thumb: if a question is about tasks, scenes, demos or success checks, it's LIBERO. If it's about datasets on disk, models, training flags or commands, it's LeRobot.

## Your project and what makes it rigorous

**The project in one sentence:** make a small VLA (SmolVLA) keep working when the camera moves or the lighting changes, and prove it with numbers on LIBERO-Plus.

**Why this problem:** VLAs score well on clean benchmarks, but LIBERO-Plus showed their success can collapse under small camera shifts, mostly because they misjudge where objects are. That's a perception failure, which matches your background in sim-to-real, domain adaptation and synthetic data.

**What you'll do, in short:**

1. Measure the problem: run an existing SmolVLA on clean and perturbed LIBERO-Spatial.
2. Train a baseline yourself (Run A), so every comparison is fair.
3. Train with viewpoint and lighting augmentation (Run B), then also unfreeze the vision encoder (Run C).
4. Compare success rates on clean and perturbed tests, and analyze why failures change.
5. Publish the code, results and a video.

### What makes it count

Anyone can fine-tune a model by following a tutorial. What turns a fine-tuning run into a credible result is engineering and research judgment. These are the things that show it:

| Do this | Why it matters |
| --- | --- |
| Train your own baseline with the same recipe as your method | Shows you know how to run a fair experiment |
| Test on perturbations you did not train on | Shows real robustness, not memorizing the test |
| Report clean-task success next to robustness | Shows you checked for trade-offs instead of hiding them |
| Put confidence intervals on every success rate | Shows you know small evaluations are noisy |
| Run the frozen vs. unfrozen encoder comparison (Run C) | Answers a real question: is the problem in the image features or the action head? |
| Hand-label failures before and after the fix | Explains why it works, not just whether it works |
| Make it reproducible: pinned versions, exact commands, released checkpoints | Signals production-quality engineering |
| Lead with a side-by-side GIF | Gets the click; a robot failing then succeeding is understood in two seconds |

A modest result reported honestly beats a big claim that falls apart under scrutiny. Even if your method helps only a little, the analysis is still worth showing.

### What to put out

- **GitHub repo:** README with the one-line result, the GIF, the headline table, the shift-magnitude plot and reproduction commands.
- **Model checkpoints** on the Hugging Face Hub.
- **Short write-up:** a blog post with the GIF and three takeaways.
- **One-sentence summary** (fill in your numbers): *Improved robustness of the SmolVLA vision-language-action model to camera-viewpoint shifts via viewpoint-randomized fine-tuning, raising LIBERO-Plus camera-perturbation success from X% to Y% while holding clean-task success at Z%.*

### The two-minute summary

Keep a two-minute version of the project ready: the problem (VLAs break under camera shifts), the hypothesis (it's a perception problem), what you tried, the result with its confidence interval, and one surprise you found.
