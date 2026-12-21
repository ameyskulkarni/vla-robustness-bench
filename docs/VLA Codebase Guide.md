# VLA codebase guide

This guide takes you from the data, through the model, to one training step and one robot rollout. Each part explains the idea, points to the code, and gives you something to run. The shapes, counts and losses below were measured on this machine with the installed versions.

**How to use it.** Read with the code open in a second window. Run each snippet from the repo root in the `vla` env. Plan about one part per evening. The older notes give more background: [action chunking](<VLA Learning 1 Action chunking.md>), [flow matching](<VLA Learning 2 Flow matching.md>), [SmolVLA](<VLA Learning 3 SmolVLA.md>), [LIBERO-Plus](<VLA Learning 4 LIBERO-Plus.md>).

| Part | Question it answers |
| --- | --- |
| [1. Map](#1-the-map) | What are the pieces, and which file is each one in? |
| [2. LIBERO data](#2-the-training-data-libero) | What does the model learn from? |
| [3. Tests](#3-the-tests-libero-and-libero-plus) | How is it tested, and what is measured? |
| [4. Model](#4-the-model) | What are the backbones and the action expert? |
| [5. Flow matching](#5-flow-matching) | How does noise become an action? |
| [6. Freezing](#6-freezing-and-unfreezing) | Which parts learn, and how do I change that? |
| [7. Training step](#7-one-training-step) | What happens 30,000 times? |
| [8. Rollout](#8-one-rollout) | How does the model drive the robot? |
| [9. Run A and Run B](#9-run-a-and-run-b) | What did we compare, and what came out? |
| [10. Commands](#10-the-commands) | What do I type to train and evaluate? |
| [11. Exercises](#11-exercises) | Did I understand it? |

---

## 1. The map

A vision-language-action model (VLA) takes camera images, a sentence and the robot's state, and returns robot actions.

```mermaid
flowchart LR
    I["2 camera images"] --> V["Vision encoder<br/>SigLIP"]
    V --> C["Connector<br/>64 tokens per image"]
    C --> L["Language model<br/>SmolLM2, 16 layers"]
    T["Instruction"] --> L
    S["Robot state, 8 numbers"] --> P["state_proj"] --> L
    L -->|"keys and values"| E["Action expert<br/>16 layers"]
    N["Noisy actions + time t"] --> E
    E --> O["Velocity"] --> A["After 10 steps:<br/>50 actions"]
```

Citations look like `file.py:123`, where 123 is the line. These are the files:

| Short name | Full path | What is in it |
| --- | --- | --- |
| `modeling_smolvla.py` | `~/projects/lerobot/src/lerobot/policies/smolvla/` | The policy: input preparation, flow matching, loss |
| `smolvlm_with_expert.py` | same folder | The two transformers side by side, freezing |
| `configuration_smolvla.py` | same folder | Every setting and its default |
| `processor_smolvla.py` | same folder | Tokenizing and normalizing |
| `flow_matching.py` | `~/projects/lerobot/src/lerobot/policies/common/` | The flow matching math |
| `vla_utils.py` | same folder | Attention masks, time embedding, image resize |
| `modeling_smolvlm.py` | `~/miniconda3/envs/vla/lib/python3.12/site-packages/transformers/models/smolvlm/` | Vision encoder and connector layers |
| `dataset_reader.py` | `~/projects/lerobot/src/lerobot/datasets/` | Turns files into training samples |
| `normalize_processor.py` | `~/projects/lerobot/src/lerobot/processor/` | Normalizing and its reverse |
| `lerobot_train.py`, `lerobot_eval.py` | `~/projects/lerobot/src/lerobot/scripts/` | Training loop, rollout loop |
| `libero.py` | `~/projects/lerobot/src/lerobot/sim/integrations/` | Connects the simulator to LeRobot |
| `env_wrapper.py` | `~/projects/LIBERO-plus/libero/libero/envs/` | LIBERO-Plus: reads the change from the file name |
| `libero_tabletop_manipulation.py` | `~/projects/LIBERO-plus/libero/libero/envs/problems/` | LIBERO-Plus: places the camera, checks success |

Paths starting with `src/`, `scripts/` or `configs/` are in this repo. Line numbers are for LeRobot commit `09227cf` and LIBERO-Plus commit `4976dc3`. After an update, search for the function name instead.

---

## 2. The training data: LIBERO

### The big picture

**LIBERO** is a robot benchmark built on a physics simulator (robosuite/MuJoCo): a Franka Panda arm in front of a table with bowls, plates, mugs and drawers. To make training data, a person steered the simulated arm with a 3D mouse and completed each task 40 to 50 times. Every attempt was recorded.

A robot dataset is a pile of these recordings. Think of it as three levels:

```text
dataset    1,693 episodes, 40 tasks
└─ episode    one recorded attempt at one task, e.g. "put the black bowl on the plate": 75 to 193 frames
   └─ frame     one moment in time:
                  2 camera images   what the robot saw (a view of the scene, and from its wrist)
                  state             where the gripper was (8 numbers)
                  action            what the person told the arm to do next (7 numbers)
                  task              the instruction sentence, the same for the whole episode
```

The 40 tasks come in four groups ("suites") of 10, each testing one skill:

| Suite | Changes between its tasks | Example |
| --- | --- | --- |
| **Spatial** (ours) | *Where* the bowl is; the objects are the same | "pick up the black bowl next to the ramekin and place it on the plate" |
| Object | *Which* object to pick | "pick up the ketchup and place it in the basket" |
| Goal | *What* to do in the same scene | "open the middle drawer of the cabinet" |
| Long (LIBERO-10) | Two steps in a row | "put the white mug on the plate and put the chocolate pudding to the right of the plate" |

We train on the 10 **Spatial** tasks only: episodes 1261 to 1692, which is 432 episodes and 52,970 frames. The episodes have 75 to 193 frames each (median 123).

This is **imitation learning**. There is no reward in the data. The label for each frame is simply what the person did next. The model learns to map "what I see, what I was told, where my arm is" to "what the person did."

### Where it is

`lerobot/libero` is **not a folder**. It's a name on the Hugging Face Hub, written as `owner/dataset`, much like a GitHub repo. There are two places to find it:

**1. Online** at <https://huggingface.co/datasets/lerobot/libero>. The "Files and versions" tab shows the same files as below. The [LeRobot dataset visualizer](https://huggingface.co/spaces/lerobot/visualize_dataset) plays any episode in the browser with its state and action plots. Type `lerobot/libero` into it.

**2. On this machine.** The first training run downloaded it (about 1.9 GB) into LeRobot's cache:

```bash
cd ~/.cache/huggingface/lerobot/hub/datasets--lerobot--libero/snapshots/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4
ls        # README.md  data  meta  videos
```

The long folder name is the dataset **revision**: the exact version we pinned as `dataset_revision` in `configs/runs/run_a_baseline.yaml`. The files in it are links into a `blobs/` folder next to `snapshots/`, which is how Hugging Face's cache stores them. Open them as normal files.

`~/.cache/huggingface/hub/datasets--lerobot--libero` also exists, but it holds only `meta/info.json`. A metadata lookup fetched it. The data is in the `lerobot/hub` folder above.

### Look at it

Three ways, from quickest to most detailed:

```bash
# 1. Plot one episode: camera frames plus every state and action value over time
python scripts/show_data.py libero --episode 1261     # try any number from 1261 to 1692

# 2. Watch it as a video. Many episodes share one .mp4 file, so cut out this episode's 11 seconds
#    (where it starts and which file it's in are explained in "How it is stored" below)
cd ~/.cache/huggingface/lerobot/hub/datasets--lerobot--libero/snapshots/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4
ffplay -ss 474 -t 11 videos/observation.images.image/chunk-000/file-027.mp4

# 3. Read the raw numbers: see the Python snippet in "How it is stored"
```

`ffplay` comes with the `vla` env. Press `q` to close it. The videos are AV1, which some older players can't open; VLC and ffplay can.

`show_data.py` prints the values and saves this picture to `outputs/data_samples/`:

![One LIBERO demonstration: both cameras and the recorded actions](images/libero_episode.png)

Read it from left to right. The arm moves forward (`x` is high) and down (`z` is negative). At frame 47 the gripper closes on the bowl. The arm lifts (`z` jumps up) and moves sideways (`y`) to the plate. At frame 102 the gripper opens.

```text
frame  22  state  [ 0.00 -0.01  1.08  3.13  0.09  0.20  0.04 -0.04]
           action [ 0.94  0.06 -0.47 -0.00  0.01  0.05 -1.00]
```

### What the numbers mean

| | Index | Meaning | Unit |
| --- | --- | --- | --- |
| **State** (8) | 0–2 | Gripper position x, y, z | meters |
| | 3–5 | Gripper orientation as an axis-angle vector. About 3.14 in the first number means "pointing down" | radians |
| | 6–7 | Position of the two fingers. 0.04 and −0.04 is open, near 0 is closed | meters |
| **Action** (7) | 0–2 | Move by this much in x, y, z | 1.0 = a target 5 cm away |
| | 3–5 | Rotate by this much | 1.0 = a target 0.5 rad away |
| | 6 | Gripper command | −1 open, +1 close |

Actions are **relative** ("move a bit left"), not absolute positions. The scale comes from robosuite's controller settings (`osc_pose.json`). The arm doesn't reach the target within one step: in episode 1261 an action of 1.0 moved it about 1.2 cm per frame.

### One training sample, worked through

Every frame of every episode is one sample. Training picks 32 at random, from any episodes and any point in them. Here is frame 40 of episode 1261, which is 110 frames long:

```mermaid
flowchart LR
    subgraph EP["Episode 1261: 110 frames, one sentence for all of them"]
        direction LR
        F0["frame 0"] ~~~ F39["…"] ~~~ F40["<b>frame 40</b>"] ~~~ F41["frame 41 … frame 89"] ~~~ F90["frame 90 … 109"]
    end
    F40 --> IN["<b>Input</b><br/>2 images of frame 40<br/>state of frame 40<br/>'pick up the black bowl next to<br/>the cookie box and place it on the plate'"]
    F40 --> LAB["<b>Label</b><br/>actions of frames 40, 41, … 89<br/>50 × 7 numbers"]
    F41 --> LAB
```

- **The model sees only the present.** Earlier frames and earlier actions aren't inputs (`n_obs_steps = 1`, `configuration_smolvla.py:28`). It has no memory of what it did before.
- **The instruction is the same for every frame.** It's the episode's task (`task_index`, constant within all 1,693 episodes). Frame 0 and frame 109 get the same sentence. Where the robot is in the task, the model must tell from the images and the state.
- **The label is the person's next 50 actions**, starting with the one taken at this very frame.

A sample has these keys:

| Key | Shape | Role |
| --- | --- | --- |
| `observation.images.image` | 3 × 256 × 256 | Input: third-person camera ("agentview") |
| `observation.images.image2` | 3 × 256 × 256 | Input: wrist camera |
| `observation.state` | 8 | Input: robot state |
| `task` | text | Input: the instruction |
| `action` | **50** × 7 | **Label**: the next 50 actions |
| `action_is_pad` | 50 | True where the 50 actions run past the end of the episode. Those are ignored in the loss |

- The 50 comes from `chunk_size` (`configuration_smolvla.py:29`), which becomes a list of time offsets (`configuration_smolvla.py:158`).
- `dataset_reader.py:479` (`get_items`) builds the sample: it reads the table row, looks up the next 50 actions, decodes one frame per camera, and adds the sentence.

**How the loss uses the 50 actions.** Every one of the 50 × 7 numbers is scored, and all count equally: action 50 as much as action 1. Near the end of an episode there aren't 50 actions left:

```text
sample at frame 40 of 110:   actions 40 … 89 all exist           → 50 × 7 = 350 numbers scored
sample at frame 100 of 110:  actions 100 … 109 exist, 40 missing → 10 × 7 =  70 numbers scored
                              the missing ones are filled with copies of the last action and marked action_is_pad = True
```

The loss is the average over the scored numbers only (`modeling_smolvla.py:329`–`352`). Part 5 explains *what* is compared: not the actions themselves, but a direction ("velocity") toward them.

### How it is stored

This is the LeRobot dataset format (v3.0). It splits each frame in two. The **numbers** go in tables (Parquet files, which you can open with pandas). The **images** go in videos, because 273,465 frames × 2 cameras would be huge as separate pictures. The `meta/` folder ties the two together.

```text
snapshots/a1aaacb…/
├── README.md
├── meta/
│   ├── info.json                    frame rate, counts, shape and type of every column
│   ├── tasks.parquet                the 40 sentences and their task_index
│   ├── stats.json                   mean, std, min, max of every column (used for normalizing)
│   └── episodes/chunk-000/file-000.parquet   one row per episode: length, which files hold it
├── data/chunk-000/
│   └── file-000.parquet … file-376.parquet   one row per frame: state, action, indices (377 files, 21 MB)
└── videos/
    ├── observation.images.image/chunk-000/    third-person camera: file-000.mp4 … file-036.mp4
    └── observation.images.image2/chunk-000/   wrist camera: same layout (1.8 GB for both)
```

A row of `data/` has 7 columns: `observation.state`, `action`, `timestamp`, `frame_index` (position in its episode), `episode_index`, `index` (position in the whole dataset) and `task_index`. The images aren't there. A video file holds 15 to 50 episodes back to back.

**Finding one episode.** Its row in `meta/episodes/` says where everything is. For episode 1261:

| Column | Value | Meaning |
| --- | --- | --- |
| `length` | 110 | 110 frames |
| `data/file_index` | 308 | Its numbers are in `data/chunk-000/file-308.parquet` |
| `videos/observation.images.image/file_index` | 27 | Its images are in `file-027.mp4` (which holds episodes 1228 to 1277) |
| `…/from_timestamp`, `…/to_timestamp` | 474.0, 485.0 | Seconds 474 to 485 of that video |

This is how the `ffplay -ss 474 -t 11` command above found the episode. LeRobot does the same lookup for every training sample.

You can read the table without LeRobot:

```python
import json
from pathlib import Path

import pandas as pd

root = next(Path("~/.cache/huggingface/lerobot/hub/datasets--lerobot--libero/snapshots").expanduser().iterdir())
table = pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))])
print(table.columns.tolist())
print(table[table.episode_index == 1261].iloc[22])
print(pd.read_parquet(root / "meta/tasks.parquet").head())
print(json.loads((root / "meta/stats.json").read_text())["action"]["mean"])
```

Two details that confuse people:

- `info.json` says 10 frames per second, but the simulator runs 20 steps per second. One row is one simulator step; the 10 is only a label.
- The dataset doesn't say which suite an episode belongs to. `src/vla_robust/data/episodes.py:97` finds the Spatial ones by their sentence and saves them in `configs/data/spatial_episodes.json`.

---

## 3. The tests: LIBERO and LIBERO-Plus

### Training copies, testing plays

Training and testing work in completely different ways:

| | Training | Testing (both benchmarks) |
| --- | --- | --- |
| Where the images come from | Recorded videos | The simulator renders them live, from wherever the robot really is |
| What the model's output does | Gets compared with the recorded actions | **Moves the robot** in the simulator |
| What is checked | "Were your actions close to the person's?" (the loss) | "Is the bowl on the plate?" (success) |
| Recorded data needed? | Yes | **No.** Only a scene and a goal |

So neither test uses recorded episodes. The "clean" LIBERO test doesn't reuse `lerobot/libero` either: it puts the robot in the 10 original Spatial scenes. LIBERO-Plus supplies **changed scenes** (moved camera, new lights, other objects…) for the same tasks. That's why it isn't a dataset of images and labels: it's a list of scene descriptions for the simulator to build. We never train on it.

### One test episode, step by step

The model and the simulator take turns in a loop. This is a **closed loop**: each new image shows the result of the model's own earlier actions.

```mermaid
sequenceDiagram
    participant S as Simulator (LIBERO / LIBERO-Plus)
    participant P as Policy (SmolVLA)
    Note over S: reset: load the scene, place objects<br/>at a start state, wait 10 steps
    loop until the bowl is on the plate, or 280 steps
        S->>P: 2 images + 8-number state + instruction
        Note over P: predict 50 actions, keep the first 10
        loop 10 times
            P->>S: one action (7 numbers)
            Note over S: physics moves the arm one step,<br/>then checks the goal
        end
    end
    Note over S: success = goal reached before step 280
```

Here is a real one: camera variant 619 (camera turned, difficulty level 3), with Run A and Run B starting from the same state. These are frames from `outputs/eval/run_{a,b}/camera/videos/libero_spatial_619/eval_episode_0.mp4`:

![One test episode: Run A wanders until the time limit, Run B succeeds at step 105](images/rollout_619.png)

| | Run A | Run B |
| --- | --- | --- |
| Inputs at step 0 | The images on the left, the state, and "pick up the black bowl next to the ramekin and place it on the plate" | same |
| What happens | Hovers around the plate without the bowl | Grasps the bowl, carries it over |
| End | Time limit of 280 steps: **failure** | Goal true after 106 steps: **success** |
| Predictions made | 28 (280 ÷ 10) | 11 |
| Recorded in `eval_info.json` | `"successes": [false]` | `"successes": [true]` |

### What is measured

**Only success.** Each episode yields one yes or no: did the goal become true before the time limit? Nothing compares the actions with a "correct next step", because a test has none: there are many good ways to move a bowl, and none was recorded for these scenes.

```text
one episode            → success: true or false       (libero.py:412 checks the goal after every step)
200 clean episodes     → 171 successes → pc_success = 171 / 200 = 85.5 %     (Run A)
                         95 % interval (Wilson) = [80.0 %, 89.7 %]
```

What each evaluation runs, and what `eval_info.json` holds:

| | Clean LIBERO | LIBERO-Plus camera |
| --- | --- | --- |
| Scenes | 10 Spatial tasks | 376 variants of them (ids 608–983) |
| Episodes | 20 per task, each from a different start state = 200 | 1 per variant = 376 |
| Per episode | `successes`: true/false | same |
| Per task (`per_task`) | `n_success`, `pc_success` (e.g. task 0: 19 of 20) | same, 1 episode each |
| Overall (`overall`) | `pc_success`, `n_success`, `n_episodes`, `pc_success_ci95` | same |

The other numbers in `overall` hold nothing new. LIBERO gives a reward of 1 only at the moment of success, so `avg_sum_reward` and `avg_max_reward` equal the success rate. `eval_s` and `eval_ep_s` are run times.

`make results` builds on the yes/no outcomes. It splits success by difficulty level, adds the intervals, and runs a **paired** comparison. Both runs played the same 376 variants, so each variant gives one of four outcomes:

| | Run B succeeds | Run B fails |
| --- | --- | --- |
| **Run A succeeds** | 254 | 16 |
| **Run A fails** | 91 (variant 619 is one) | 15 |

Only the 16 and the 91 tell the two apart. The McNemar test asks how likely a split this lopsided would be if the two runs were equally good.

### Look at it

```bash
conda activate vla-plus
python scripts/show_data.py libero-plus                          # one example per category
python scripts/show_data.py libero-plus --task-ids 801 791 796   # any ids from 0 to 2401
conda activate vla
```

There are seven kinds of change. Here is one example of each, next to the original. The picture for "Language Instructions" looks the same because only the sentence changes.

![One LIBERO-Plus example per category](images/libero_plus_categories.png)

We use the **Camera Viewpoints** category (ids 608 to 983). These are variants of a single task:

![LIBERO-Plus camera variants of one task](images/libero_plus_camera.png)

In 801 the cabinet now covers part of the table. No 2D warp of the original image can create that view, which is the main limit of Run B's augmentation.

### What defines a variant

**1. Its name.** The change is written in the name: `..._view_285_0_100_0_0_initstate_0`. LIBERO-Plus cuts the name apart (`env_wrapper.py:207`) and places the camera (`libero_tabletop_manipulation.py:305`).

| Number | Example | Meaning | We call it |
| --- | --- | --- | --- |
| 1st and 2nd | `285_0` | Circle around the table by 285° (= −75°), and up by 0° | orbit |
| 3rd | `160` | Distance from the table, in percent | farther |
| 4th and 5th | `350_2` | Camera stays, but turns by −10° and 2° | turn |

`src/vla_robust/eval/subsets.py:150` (`shift_kind`) does this sorting.

**2. A scene file** (`.bddl`), which lists the objects, where they stand, the instruction and the goal. The goal is the only "label":

```text
(:goal (And (On akita_black_bowl_1 plate_1)))
```

`libero_tabletop_manipulation.py:253` checks it after every step.

**3. Start states.** A table of 50 starting positions with 92 numbers each. Our evaluation uses the first one for every camera variant.

**4. A row in `task_classification.json`** with category and difficulty level:

```json
{"id": 802, "name": "pick_up_..._view_285_0_100_0_0_initstate_0", "category": "Camera Viewpoints", "difficulty_level": 2}
```

### Three traps

- **Off by one.** The file counts from 1, LeRobot from 0. Id 802 in the file is task 801 here (`src/vla_robust/eval/subsets.py:47`).
- **The code leaks into the instruction** ("... on the plate view 285 0 100 0 0 initstate 0"). We remove it: `src/vla_robust/eval/instructions.py:27`.
- **Shift and task are tied together.** Each task gets its own range of shifts. For example, the distances 1.51–1.60 only occur with the "on the ramekin" task. So "farther is harder" could partly mean "that task is harder". Comparing Run A with Run B is still fair, because both run the same variants.

Some Sensor Noise variants (motion blur and fog) crash with the installed NumPy 2. The camera variants are not affected.

---

## 4. The model

SmolVLA is two transformers side by side. A pretrained **vision-language model (VLM)** understands the scene. A smaller **action expert** produces the actions.

```mermaid
flowchart LR
    subgraph IN["Inputs: one moment"]
        I1["agentview image<br/>256 × 256"]
        I2["wrist image<br/>256 × 256"]
        T["instruction"]
        S["state, 8 numbers"]
    end
    subgraph VLM["VLM: frozen"]
        SIG["SigLIP vision encoder<br/>+ connector"]
        EMB["word embeddings"]
        L["language model<br/>16 layers, width 960"]
    end
    subgraph EXP["Action expert: trained"]
        E["16 layers, width 720"]
    end
    I1 --> SIG
    I2 --> SIG
    SIG -->|"64 tokens per image"| L
    T --> EMB -->|"48 tokens"| L
    S -->|"state_proj: 1 token"| L
    N["50 noisy actions + time t"] -->|"action_time_mlp: 50 tokens"| E
    L ==>|"in every layer:<br/>keys and values"| E
    E -->|"action_out_proj"| V["velocity, 50 × 32<br/>(first 7 used)"]
```

The thick arrow is the only connection between the two. Every one of the 16 layers sends something across. The sections below show what.

### The parts

| Part | Architecture | Parameters | Pretrained with | In our runs |
| --- | --- | --- | --- | --- |
| Vision encoder | SigLIP: a vision transformer, 12 layers, width 768, patches of 16 × 16 pixels | 86.4 M | Contrastive loss: match images with their captions | Frozen |
| Connector | Pixel shuffle + one linear layer | 11.8 M | Together with the VLM | Frozen |
| Language model | SmolLM2 (Llama style), width 960; first 16 of its 32 layers | 204.6 M | Cross-entropy: predict the next word | Frozen |
| Word output layer (`lm_head`) | Linear | 47.3 M | Same | Not used for actions |
| **Action expert** | Llama style, 16 layers, width 720 | 98.2 M | **Flow matching loss** on robot data | **Trained** |
| Projections | Five small linear layers | 1.6 M | Same | **Trained** |
| Total | | 450.0 M | | 99.9 M trained |

The VLM is [SmolVLM2-500M](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct), which was itself built from SigLIP and SmolLM2. The SmolVLA authors kept it frozen and trained only the expert and projections on community robot data. That gave `smolvla_base`, our starting point.

### Where each part is in the code

| Part | Created | Used |
| --- | --- | --- |
| VLM | `smolvlm_with_expert.py:94` | |
| Vision encoder | `modeling_smolvlm.py:306` | `smolvlm_with_expert.py:206` (`embed_image`) |
| Connector | `modeling_smolvlm.py:410` | `smolvlm_with_expert.py:218` |
| Language model cut to 16 layers | `smolvlm_with_expert.py:108` | `smolvlm_with_expert.py:418` (`forward`) |
| Action expert | `smolvlm_with_expert.py:122` | same `forward` |
| Projections | `modeling_smolvla.py:561` | `modeling_smolvla.py:671` (state), `705` (actions), `772` (output) |

### Follow one sample through it

Measured shapes, batch size 1:

| Step | Code | Shape |
| --- | --- | --- |
| Resize to 512 × 512, scale to −1…1 | `modeling_smolvla.py:385` | 3 × 512 × 512 |
| Vision encoder: 32 × 32 patches | `smolvlm_with_expert.py:209` | 1024 × 768 |
| Connector: every 4 × 4 patches become one token | `modeling_smolvlm.py:416` | 64 × 960 |
| Instruction: word embeddings, padded to 48 | `modeling_smolvla.py:660` | 48 × 960 |
| State: padded from 8 to 32 numbers, one linear layer | `modeling_smolvla.py:671` | 1 × 960 |
| **Prefix** = 2 images + text + state | `modeling_smolvla.py:604` | **177 × 960** |
| **Suffix** = 50 noisy actions + time | `modeling_smolvla.py:698` | **50 × 720** |
| Expert output → velocity | `modeling_smolvla.py:772` | 50 × 32 |

Each image shrinks from 1,024 patches to 64 tokens. Fine spatial detail gets lost there.

Lined up, the two token sequences look like this:

```text
prefix: 177 tokens, width 960 (VLM)                              suffix: 50 tokens, width 720 (expert)
┌────────────────┬────────────────┬──────────────┬───────┐       ┌────┬────┬────┬─────┬─────┐
│ agentview × 64 │   wrist × 64   │  words × 48  │ state │       │ a1 │ a2 │ a3 │ ... │ a50 │
└────────────────┴────────────────┴──────────────┴───────┘       └────┴────┴────┴─────┴─────┘
                                                                  each = one noisy action (7 numbers, padded to 32) + time t
```

### How the expert looks at the VLM

Both transformers have 16 layers and run in step: layer 0 of the VLM next to layer 0 of the expert, then layer 1 next to layer 1, and so on (`smolvlm_with_expert.py:452`). The VLM never reads anything from the expert. The expert reads from the VLM in one of two ways, alternating:

```mermaid
flowchart TB
    subgraph J["Even layers 0, 2 … 14: joint self-attention (smolvlm_with_expert.py:224)"]
        direction LR
        P1["177 prefix tokens"] -->|"VLM weights"| QKV1["Q, K, V"]
        A1["50 action tokens"] -->|"expert weights"| QKV2["Q, K, V"]
        QKV1 --> ATT1(["one attention over all 227 tokens<br/>the mask decides who sees whom"])
        QKV2 --> ATT1
    end
    subgraph C["Odd layers 1, 3 … 15: cross-attention (smolvlm_with_expert.py:298)"]
        direction LR
        P2["177 prefix tokens"] --> SA(["VLM attends to itself"])
        P2 -->|"VLM's K, V"| KP["expert's k_proj, v_proj<br/>(fit them to the expert)"]
        A2["50 action tokens"] -->|"expert's Q"| ATT2(["actions attend to the prefix only"])
        KP --> ATT2
    end
    J --> C
```

- **Joint layers:** each model computes queries, keys and values with its own weights. Then they are put in one list of 227 tokens and attended together, as if one model. The mask keeps the prefix from seeing the actions.
- **Cross layers:** the VLM does its normal self-attention. The expert takes the VLM's keys and values *of this layer*, passes them through its own projections, and attends to them. Here an action sees only the prefix, not the other actions.

Because nothing flows from the expert back into the VLM, the prefix gives the same result however noisy the actions are. At inference the VLM runs **once**, its keys and values are stored (the "KV cache"), and the expert alone runs the 10 denoising steps (`modeling_smolvla.py:776`).

### The attention mask, worked through

Each token gets a **block number**. A token may look at every token whose block number is less than or equal to its own (`make_att_2d_masks`, `vla_utils.py:60`). The numbers come from adding up a 0/1 flag per token: 0 for images and words (`modeling_smolvla.py:645`, `669`), 1 for the state (`682`) and for every action (`734`).

A small version with 2 image tokens, 2 words, the state and 3 actions. This grid was printed by `make_att_2d_masks` itself:

```text
flag             0   0   0   0   1   1   1   1
block number     0   0   0   0   1   2   3   4

                 img img word word state a1 a2  a3     ← can this token be seen?
 img      (0)    ✓   ✓   ✓   ✓    ·    ·   ·   ·
 img      (0)    ✓   ✓   ✓   ✓    ·    ·   ·   ·
 word     (0)    ✓   ✓   ✓   ✓    ·    ·   ·   ·
 word     (0)    ✓   ✓   ✓   ✓    ·    ·   ·   ·
 state    (1)    ✓   ✓   ✓   ✓    ✓    ·   ·   ·
 a1       (2)    ✓   ✓   ✓   ✓    ✓    ✓   ·   ·
 a2       (3)    ✓   ✓   ✓   ✓    ✓    ✓   ✓   ·
 a3       (4)    ✓   ✓   ✓   ✓    ✓    ✓   ✓   ✓
 ↑ the token that is looking
```

Read it row by row:

- **Images and words** see each other fully, in both directions (like the VLM was trained). They don't see the state or the actions. So the prefix doesn't depend on the actions, which is what makes the KV cache possible.
- **The state** sees the images, the words and itself.
- **Action 2** sees the whole prefix, action 1 and itself, never action 3. In the real model: action 20 sees actions 1–20, never 21–50. This holds in the joint layers. In the cross layers, actions see the prefix only.

Padding is masked on top: the 48 word slots include empty ones when the sentence is short, and nothing sees those.

### "Future actions" vs "previous actions": three different things

These are easy to mix up. Take the training sample from part 2 (episode 1261, frame 40) with flow time `t = 0.6`:

| What | Is it an input? | Example |
| --- | --- | --- |
| **Actions done before frame 40** | **No, never.** The model sees only the present frame | The grasp at frame 47 hasn't happened yet; the reach at frames 0–39 isn't shown either |
| **The 50 actions being predicted** (frames 40–89) | Yes, but only as **noisy** versions, all 50 at once | Token a20 holds `0.6 · noise + 0.4 · (true action of frame 59)` |
| **Which noisy actions a token may look at** | The attention mask above | a20 looks at noisy a1–a20, not a21–a50 |

So this isn't like a chatbot, which writes one word at a time and is fed the correct earlier words. Here all 50 actions are produced **together** in one forward pass, and the clean actions are never given as input. The only clean actions in training are the label the loss compares against. The causal mask only limits which *noisy* neighbours a token can use while it cleans up its own action.

A fourth, unrelated mask is `action_is_pad` from part 2: it removes labels past the end of the episode from the loss. It changes what is scored, not who sees whom.

---

## 5. Flow matching

### The idea

We want to *generate* 50 actions. Flow matching starts from random noise and moves it, step by step, until it is a sensible action sequence. The network learns one thing: **in which direction to move from here**. This direction is called the **velocity**.

Why not predict the actions directly? If half of the demos pass an object on the left and half on the right, a direct prediction learns the average: straight into it. Flow matching picks one side. The toy example below shows this.

### Training: the loss

For each sample:

| Step | Formula | Code |
| --- | --- | --- |
| 1. Take the real actions | `A`, 50 × 32 (7 real numbers, rest zeros) | `modeling_smolvla.py:468` |
| 2. Draw noise of the same shape | `ε` from a normal distribution | `modeling_smolvla.py:598` |
| 3. Draw a time between 0 and 1 | `t` from Beta(1.5, 1) | `modeling_smolvla.py:601` |
| 4. Mix them | `x_t = t·ε + (1 − t)·A` | `flow_matching.py:247` |
| 5. Compute the right answer | `u = ε − A` | `flow_matching.py:248` |
| 6. Let the network predict it | `v = expert(x_t, t, prefix)` | `modeling_smolvla.py:762` |
| 7. Compare | `loss = mean((u − v)²)` | `modeling_smolvla.py:773` |

`t = 1` is pure noise, `t = 0` is the clean action. Between them lies a straight line, and its direction is always `ε − A`. (Some papers count time the other way around. The idea is the same.)

Two masks apply before averaging: only the 7 real action numbers count (`modeling_smolvla.py:325`), and steps after the end of the episode are dropped (`modeling_smolvla.py:330`).

**This is the only loss.** There is no separate loss for vision or language. If you unfreeze those parts, the same number trains them too.

### Inference: from noise to actions

The loop is `flow_matching.py:356`:

```text
x = noise                    # t = 1
repeat 10 times:
    v = expert(x, t, prefix)
    x = x - 0.1 * v          # flow_matching.py:410-413
    t = t - 0.1
x is now the action sequence # t = 0
```

`modeling_smolvla.py:776` (`sample_actions`) runs the VLM once, stores its keys and values (the "KV cache"), and then calls the expert 10 times through `denoise_step` (`modeling_smolvla.py:827`).

### Inputs and outputs

| | Training | Inference |
| --- | --- | --- |
| Input | Prefix, noisy actions `x_t`, time `t` | Prefix, pure noise |
| Network output | Velocity, 50 × 32 | Velocity, 50 × 32, ten times |
| Final result | One loss value | 50 × 7 actions |

### How the time gets in

The expert must know how noisy its input is. `embed_suffix` (`modeling_smolvla.py:698`) does this:

1. Project each noisy action from 32 to 720 numbers.
2. Turn `t` into 720 sine and cosine values (`vla_utils.py:41`).
3. Join both (1,440 numbers) and pass them through two linear layers back to 720.

"Flow matching" is therefore not a special architecture. It is a way to train and to sample. The network is an ordinary transformer with a time input.

### Toy example: see it work in 10 seconds

One action number; the demos say +0.8 or −0.8.

```python
import torch
from torch import nn

torch.manual_seed(0)
demos = lambda n: 0.8 * (torch.randint(0, 2, (n, 1)) * 2.0 - 1)  # +0.8 or -0.8

def train(net, loss_fn):
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(3000):
        loss = loss_fn(net, demos(256))
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    return net

def flow_loss(net, A):
    noise, t = torch.randn_like(A), torch.rand_like(A)
    x_t = t * noise + (1 - t) * A
    return ((net(torch.cat([x_t, t], 1)) - (noise - A)) ** 2).mean()

mlp = lambda n_in: nn.Sequential(nn.Linear(n_in, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
direct = train(mlp(1), lambda net, A: ((net(torch.zeros_like(A)) - A) ** 2).mean())
flow = train(mlp(2), flow_loss)

with torch.no_grad():
    print("direct prediction:", direct(torch.zeros(1, 1)).item())
    x = torch.randn(8, 1)
    for step in range(10):
        t = torch.full_like(x, 1 - step / 10)
        x = x - 0.1 * flow(torch.cat([x, t], 1))
    print("flow matching:", x.flatten().numpy().round(2))
```

Direct prediction gives about 0, which no demo ever did. Flow matching gives values near +0.8 and −0.8. One of the eight ended at −0.33 here: its noise started near the middle, and a tiny network with 10 coarse steps didn't fully commit to a side.

### Watch the real model do it

This loads the public checkpoint, takes frame 40 of episode 1261, and needs about 2 GB of GPU memory.

```python
import json

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

NAME = "lerobot/smolvla_libero"
policy = SmolVLAPolicy.from_pretrained(NAME).cuda().eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=NAME)

next_50 = {"action": [i / 10 for i in range(50)]}  # the dataset is labelled 10 fps
data = LeRobotDataset("lerobot/libero", revision="a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4",
                      episodes=[1261], delta_timestamps=next_50)
names = {"observation.images.image": "observation.images.camera1",
         "observation.images.image2": "observation.images.camera2"}
sample = {names.get(key, key): value for key, value in data[40].items()}
batch = pre(torch.utils.data.default_collate([sample]))
print({key: tuple(value.shape) for key, value in batch.items() if torch.is_tensor(value)})

torch.manual_seed(0)
with torch.no_grad():
    for t in (0.05, 0.25, 0.5, 0.75, 0.95):  # loss at a fixed time, averaged over 40 noises
        time = torch.tensor([t], device="cuda")
        print(f"t={t}: loss {sum(policy(batch, time=time)[0].item() for _ in range(40)) / 40:.3f}")

    original = policy.model.denoise_step
    def spy(x_t, timestep, **kwargs):  # print the first action before each of the 10 steps
        print(f"t={timestep.item():.1f}  x,y,z = {x_t[0, 0, :3].cpu().numpy().round(2)}")
        return original(x_t=x_t, timestep=timestep, **kwargs)
    policy.model.denoise_step = spy
    actions = post(policy.predict_action_chunk(batch))
print("demo, normalized:", batch["action"][0, 0, :3].cpu().numpy().round(2))
print("predicted:", actions[0, 0].numpy().round(2))
print("demo:     ", data[40]["action"][0].numpy().round(2))
```

What came out here:

| `t` | 0.05 | 0.25 | 0.5 | 0.75 | 0.95 |
| --- | --- | --- | --- | --- | --- |
| Loss | 0.510 | 0.076 | 0.023 | 0.012 | 0.009 |

```text
t=1.0  x,y,z = [ 1.74 -1.47 -1.36]      <- pure noise
t=0.5  x,y,z = [ 0.11 -1.05 -1.47]
t=0.1  x,y,z = [-1.16 -0.74 -1.61]
demo, normalized: [-1.65 -0.78 -1.52]   <- where it should end up
predicted: [-0.42 -0.18 -0.84  0.   -0.09  0.   -0.99]
demo:      [-0.49 -0.21 -0.77  0.   -0.07 -0.   -1.  ]
```

The numbers move in almost equal steps: the path is nearly a straight line, so 10 steps are enough.

The loss is largest near `t = 0`. There `x_t` is almost clean, so the little noise left is hard to see, but the velocity depends on it. Training draws `t` more often from the noisy half, where the model decides which way to go. Because the loss depends this much on `t`, a single batch's loss jumps around; look at the trend.

This episode may have been in the checkpoint's training data, so the good match shows that the pipeline works, not that the model generalizes.

---

## 6. Freezing and unfreezing

**Frozen** means the optimizer doesn't change the weights (`requires_grad = False`). It all happens in one function: `smolvlm_with_expert.py:156` (`set_requires_grad`). Two settings control it (`configuration_smolvla.py:69`–`70`). Measured:

| `freeze_vision_encoder` | `train_expert_only` | Trainable | What learns |
| --- | --- | --- | --- |
| true | true | 99.9 M | Expert + projections. **Runs A and B** |
| **false** | true | 99.9 M | The same! `train_expert_only` freezes the whole VLM, vision included |
| true | false | 306.5 M | Plus connector and language model |
| false | false | 392.9 M | Plus vision encoder. `lerobot/smolvla_libero` was trained like this |

The second row is the classic mistake: to unfreeze the vision encoder you must change **both**. Check the count yourself:

```python
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

BASE = "lerobot/smolvla_base"
config = PreTrainedConfig.from_pretrained(
    BASE, cli_overrides=["--train_expert_only=false", "--freeze_vision_encoder=false"]
)
policy = SmolVLAPolicy.from_pretrained(BASE, config=config)
vlm = policy.model.vlm_with_expert.get_vlm_model()
parts = {"all": policy, "vision": vlm.vision_model, "connector": vlm.connector,
         "language": vlm.text_model, "expert": policy.model.vlm_with_expert.lm_expert}
for name, part in parts.items():
    count = sum(p.numel() for p in part.parameters() if p.requires_grad)
    print(f"{name:10} {count / 1e6:6.1f} M trainable")
```

Things to know:

- **In a training run,** add `--policy.train_expert_only=false` and `--policy.freeze_vision_encoder=false` to the list in `scripts/train.py:51`. Do that only for a new run, never for Run A or B.
- **To freeze something else,** set `requires_grad = False` on its parameters after the policy is created. LoRA is also possible; SmolVLA's default targets are at `modeling_smolvla.py:473`.
- **Frozen parts still pass gradients on.** `state_proj` sits *before* the frozen language model and still learns, because the gradient flows through it.
- **Unfreezing costs more** memory and time (not measured here), and a learning rate of 1e-4 can damage pretrained features. A smaller rate for the VLM is common.
- **Comparing with the public checkpoint isn't clean.** It trained the whole network on all four suites. Compare Run B with Run A.

---

## 7. One training step

```mermaid
flowchart LR
    D["Dataset sample"] --> W["Run B only:<br/>augment agentview"]
    W --> B["Batch of 32"] --> P["Rename, tokenize,<br/>normalize"]
    P --> F["Forward: velocity"] --> L["Loss"] --> G["Gradients, clip"] --> O["AdamW step"]
```

| Step | Code |
| --- | --- |
| Our launcher turns the YAML file into flags | `scripts/train.py:51` |
| The loop | `lerobot_train.py:845` |
| Run B's augmentation, inside the data loader | `src/vla_robust/augment/wrapper.py:53`, `src/vla_robust/augment/camera.py:43` |
| Rename cameras, then preprocess | `lerobot_train.py:157` |
| Tokenize and normalize | `processor_smolvla.py:65` |
| Forward pass and loss | `lerobot_train.py:258` → `modeling_smolvla.py:293` → `modeling_smolvla.py:741` |
| Backward, clip, optimizer step | `lerobot_train.py:263`–`275` |

**Normalizing.** State and actions become `(value − mean) / std` (`normalize_processor.py:365`). Without it, gripper values (±1) would dominate the loss over rotations (about 0.05). The mean and std come from `stats.json`, which covers all 40 tasks, not only Spatial. After prediction, the reverse step restores real units.

**Recipe** (`configuration_smolvla.py:74`–`83`): AdamW, learning rate up to 1e-4 over 1,000 steps, then cosine decay to 2.5e-6; gradients clipped at norm 10.

**The loss is not the success rate.** It measures how well the model copies recorded actions on recorded images. In a rollout, the robot sees the results of its own mistakes. Only simulation tells you if it works.

---

## 8. One rollout

| Step | Code |
| --- | --- |
| Reset the scene to a start state, wait 10 steps | `libero.py:375` |
| Rotate images by 180° (the simulator renders them upside down), build the 8-number state | `libero.py:49` |
| Loop until success or 280 steps | `lerobot_eval.py:303` |
| Ask the policy for one action | `modeling_smolvla.py:256` (`select_action`) |
| Send it to the simulator and check the goal | `libero.py:402` |

**The action queue.** The model predicts 50 actions, but we use only the first 10, then look again and predict anew (`modeling_smolvla.py:278`–`285`). `scripts/eval.sh:25` sets this number for every model. More steps per prediction is faster, but the robot acts longer without looking.

**Why a moved camera breaks it.** The state is measured from the robot, so it stays correct. But the image tokens change, and the expert learned to read positions from *those* tokens. It then flows to actions for the wrong place. Run B shows the expert many warped views, hoping it learns to rely on what stays the same. Because the vision encoder is frozen, only the expert can adapt.

---

## 9. Run A and Run B

### The question

A policy trained from one camera position often fails when the camera moves. **Does it cope better if we vary its training images?** To find out, we train the same model twice and change one thing.

- **Run A, the baseline:** SmolVLA fine-tuned on the 432 LIBERO-Spatial demos, with the images as recorded.
- **Run B, the experiment:** the same training, but the third-person image is changed at random each time it is used.

```mermaid
flowchart LR
    D["432 Spatial demos"] --> A1["images as recorded"] --> TA["Train 30,000 steps"] --> RA["Run A"]
    D --> B1["agentview changed at random"] --> TB["Train 30,000 steps"] --> RB["Run B"]
    RA --> E["Same two tests:<br/>clean and camera"]
    RB --> E
```

### What is the same, what is different

| | Run A | Run B |
| --- | --- | --- |
| Starting weights | `lerobot/smolvla_base` | same |
| Demos | Episodes 1261–1692 | same |
| Steps, batch size, seed | 30,000, 32, 1000 | same |
| Learning rate, loss, frozen parts | SmolVLA defaults (parts 6 and 7) | same |
| Wrist image, state, instruction, action labels | As recorded | same |
| **Agentview image in training** | **As recorded** | **Changed at random** |
| Both evaluations | Never augmented | same |

**In the evaluation, nothing differs** except which checkpoint is loaded. Run B gets no help at test time: its images come straight from the simulator, like Run A's.

### What Run B does to the image

![Original, augmented and wrist images from Run B's training](images/augment_examples.png)

These steps run in this order (`src/vla_robust/augment/camera.py:43`, then `view_dropout.py`). The values are in `configs/runs/run_b_augment.yaml`:

| Step | Setting | Imitates |
| --- | --- | --- |
| Crop, then resize back | Keep 80–100% of the area | A camera that is closer or shifted |
| Perspective warp | Strength 0.2, in half of the samples | A tilted or panned camera |
| Rotation | Up to ±5° | A rolled camera |
| Color | Brightness, contrast, saturation ±30%, hue ±0.05 | Other lighting |
| Noise | Standard deviation 0.02 (pixels are 0–1) | A noisy sensor |
| View dropout | Whole image black in 15% of samples | Nothing real. It forces the model to use the wrist camera too |

Training passes over the data about 18 times, so the model sees about 18 versions of each frame. The action labels stay the same. The lesson for the model: *the picture looks different, but the right movement is the same*.

### What came out

| | Run A | Run B |
| --- | --- | --- |
| Final training loss | 0.095 | 0.197 (its images are harder) |
| Clean success (200 episodes) | 85.5% | 87.5% |
| **Camera success (376 variants)** | **71.8%** | **91.8%** |

| Camera difficulty level | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Run A | 57 of 67 | 98 of 133 | 73 of 114 | 23 of 40 | 19 of 22 |
| Run B | 63 of 67 | 124 of 133 | 108 of 114 | 32 of 40 | 18 of 22 |

- **Camera:** 91 variants were solved only by Run B and 16 only by Run A. Luck alone would almost never give such a split (McNemar p ≈ 6 × 10⁻¹⁴).
- **Clean:** the 2-point difference is well within the uncertainty (p = 0.64). Augmentation did no visible harm, but don't claim that it helped.
- **Level 5:** no gain, but 22 variants are too few to conclude anything.

**What this doesn't show.** Each run was trained once, with one seed, so we don't know how much a repeat would vary. And Run B changed six things together, so we can't say which one helped most. For that, train again with one step switched off.

---

## 10. The commands

These are the full commands, without `make` or our launch scripts. Run them in this order. They write to `outputs/manual/`, so your finished results in `outputs/train` and `outputs/eval` stay untouched.

| Step | Conda env | Time here |
| --- | --- | --- |
| 1. Data | `vla` | Minutes (already downloaded) |
| 2. Train Run A | `vla` | 4.5 h |
| 3. Train Run B | `vla` | 4.5 h |
| 5. Clean evaluation | `vla` | 14 min per model |
| 6. Camera evaluation | **`vla-plus`** | 30–45 min per model |
| 7. Compare | `vla` | Seconds |

There are two envs because LIBERO-Plus replaces the `libero` package. **The folder is always the repo root.** Start every new terminal with:

```bash
cd ~/projects/vla-robustness-bench
conda activate vla
mkdir -p outputs/manual/logs
```

On a new computer, first create both envs: `vla` with the [README](../README.md), `vla-plus` and the LIBERO-Plus assets with Phase 2 of the [implementation plan](<VLA Implementation Plan Phases for Claude Code.md>).

**Two places need a little of our code,** because LeRobot has no flag for them: Run B's augmentation (step 3) and the cleaned instructions of the camera test (step 6). Both still run LeRobot's own program and take its normal flags.

### Step 1: Get the data

Env `vla`. Training would download it anyway; this does it up front, into LeRobot's cache:

```bash
hf download lerobot/libero --repo-type dataset \
  --revision a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4 \
  --cache-dir ~/.cache/huggingface/lerobot/hub
```

Nothing is converted: the dataset is already in LeRobot's format. The only preparation is finding the Spatial episodes by their sentence:

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd
from libero.libero import benchmark

suite = benchmark.get_benchmark_dict()["libero_spatial"]()
sentences = [suite.get_task(i).language for i in range(suite.n_tasks)]

root = Path("~/.cache/huggingface/lerobot/hub/datasets--lerobot--libero/snapshots").expanduser()
root = root / "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
task_ids = pd.read_parquet(root / "meta/tasks.parquet").loc[sentences, "task_index"]
frames = pd.concat(pd.read_parquet(f, columns=["episode_index", "task_index"])
                   for f in (root / "data").rglob("*.parquet"))
spatial = frames[frames.task_index.isin(task_ids)]
print("episodes", spatial.episode_index.min(), "to", spatial.episode_index.max(),
      "| count", spatial.episode_index.nunique(), "| frames", len(spatial))
PY
```

It prints `episodes 1261 to 1692 | count 432 | frames 52970`. That is why the training commands contain `seq -s, 1261 1692`, which writes out `1261,1262,…,1692`.

The tests need no dataset. The clean scenes come with LIBERO, the camera scenes with LIBERO-Plus.

### Step 2: Train Run A

Env `vla`. This is plain `lerobot-train`:

```bash
nohup lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.pretrained_revision=5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.input_features=null \
  --dataset.repo_id=lerobot/libero \
  --dataset.revision=a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4 \
  --dataset.episodes="[$(seq -s, 1261 1692)]" \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --seed=1000 \
  --steps=30000 \
  --batch_size=32 \
  --accelerator.mixed_precision=bf16 \
  --output_dir=outputs/manual/train/run_a \
  --job_name=run_a \
  --save_freq=5000 \
  --log_freq=100 \
  --trackio.enable=false \
  > outputs/manual/logs/run_a.log 2>&1 &
```

| Flag | Why |
| --- | --- |
| `policy.path` | Start from these pretrained weights |
| `policy.input_features=null` | Take the inputs from the dataset (2 cameras, 8 state numbers). Without it, the evaluation rejects the checkpoint |
| `dataset.episodes` | Only the Spatial demos |
| `rename_map` | LIBERO's camera names → the names SmolVLA knows |
| `mixed_precision=bf16` | Faster math; the weights themselves stay in full precision |
| `save_freq=5000` | Six checkpoints, 7.6 GB per run |
| `nohup … > log 2>&1 &` | Run in the background, write to a log, survive closing the terminal |

LeRobot refuses to start if `output_dir` already exists. Choose a new name for each new run.

### Step 3: Train Run B

Env `vla`. Wait until Run A is finished. (To queue it, type `wait` in Run A's terminal, then paste this block, and leave that terminal open.)

The flags are the same except for `output_dir` and `job_name`. Plain `lerobot-train` can't do Run B: its built-in image transforms would change the wrist camera as well. So the short Python part at the start wraps the training data in our augmentation, then starts LeRobot's normal training with the flags below it:

```bash
nohup python -c '
from lerobot.scripts import lerobot_train
from vla_robust.augment.wrapper import AgentviewAugmentedDataset
from vla_robust.config import AugmentConfig

augment = AugmentConfig(
    enabled=True,
    camera_key="observation.images.image",  # agentview only
    crop_scale=(0.8, 1.0), crop_ratio=(0.95, 1.05),
    perspective_distortion=0.2, perspective_p=0.5, rotation_degrees=5,
    brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05,
    noise_std=0.02, view_dropout_p=0.15,
)
original = lerobot_train.make_train_eval_datasets

def with_augmentation(cfg):
    train, evaluation = original(cfg)
    print("AUGMENTATION ON:", augment, flush=True)
    return AgentviewAugmentedDataset(train, augment), evaluation

lerobot_train.make_train_eval_datasets = with_augmentation
lerobot_train.main()
' \
  --policy.path=lerobot/smolvla_base \
  --policy.pretrained_revision=5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.input_features=null \
  --dataset.repo_id=lerobot/libero \
  --dataset.revision=a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4 \
  --dataset.episodes="[$(seq -s, 1261 1692)]" \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --seed=1000 \
  --steps=30000 \
  --batch_size=32 \
  --accelerator.mixed_precision=bf16 \
  --output_dir=outputs/manual/train/run_b \
  --job_name=run_b \
  --save_freq=5000 \
  --log_freq=100 \
  --trackio.enable=false \
  > outputs/manual/logs/run_b.log 2>&1 &
```

**Check that it is on:** `grep "AUGMENTATION ON" outputs/manual/logs/run_b.log`. This matters because the `train_config.json` saved with the checkpoint doesn't mention the augmentation.

### Step 4: Watch, stop, resume

```bash
tail -f outputs/manual/logs/run_a.log      # loss lines; Ctrl+C stops only the watching
nvidia-smi                                 # about 9.5 GB of GPU memory in use while training
ls outputs/manual/train/run_a/checkpoints  # 005000 010000 … last
pkill -f manual/train/run_a                # stop the run (also works after a resume)
```

Continue Run A from its last checkpoint. All other settings are read from the checkpoint:

```bash
nohup lerobot-train --resume=true \
  --config_path=outputs/manual/train/run_a/checkpoints/last/pretrained_model/train_config.json \
  >> outputs/manual/logs/run_a.log 2>&1 &
```

**Run B can't be resumed like this:** it would silently continue *without* augmentation. Use the block from step 3 again, with all `--…` flags replaced by these two and `>` by `>>`:

```text
--resume=true
--config_path=outputs/manual/train/run_b/checkpoints/last/pretrained_model/train_config.json
```

### Step 5: Clean evaluation

Env `vla`. Set the first two lines, then paste the rest. Run it once per model:

```bash
RUN=run_a
POLICY=outputs/manual/train/$RUN/checkpoints/last/pretrained_model

lerobot-eval \
  --policy.path=$POLICY \
  --policy.n_action_steps=10 \
  --policy.device=cuda \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids="[$(seq -s, 0 9)]" \
  --env.init_states=true \
  --env.observation_height=360 \
  --env.observation_width=360 \
  --env.max_parallel_tasks=1 \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.n_episodes=20 \
  --eval.batch_size=1 \
  --seed=1000 \
  --output_dir=outputs/manual/eval/$RUN/clean \
  2>&1 | tee outputs/manual/logs/${RUN}_clean.log
```

| To evaluate | `RUN=` | `POLICY=` |
| --- | --- | --- |
| New Run A | `run_a` | as above |
| New Run B | `run_b` | as above |
| The runs you already trained | `run_a` or `run_b` | `outputs/train/$RUN/checkpoints/last/pretrained_model` |
| An earlier checkpoint | e.g. `run_a_10k` | `outputs/train/run_a/checkpoints/010000/pretrained_model` |
| The public model | `public` | `lerobot/smolvla_libero` |

- `n_action_steps=10`: use 10 of the 50 predicted actions, then look again. The checkpoint's default is 50, so never leave this out.
- `n_episodes=20` is **per task**: 10 tasks × 20 = 200 episodes.
- Use the same settings for every model, or the scores can't be compared.
- Choose a new `RUN` name for each evaluation, so results never mix.

### Step 6: Camera evaluation

**Switch the env first.** Four things differ from step 5: the program, `env.type`, the task ids, and 1 episode per variant.

```bash
conda activate vla-plus

RUN=run_a
POLICY=outputs/manual/train/$RUN/checkpoints/last/pretrained_model

python scripts/lerobot_eval_clean_text.py \
  --policy.path=$POLICY \
  --policy.n_action_steps=10 \
  --policy.device=cuda \
  --env.type=libero_plus \
  --env.task=libero_spatial \
  --env.task_ids="[$(seq -s, 608 983)]" \
  --env.init_states=true \
  --env.observation_height=360 \
  --env.observation_width=360 \
  --env.max_parallel_tasks=1 \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --seed=1000 \
  --output_dir=outputs/manual/eval/$RUN/camera \
  2>&1 | tee outputs/manual/logs/${RUN}_camera.log
```

`lerobot_eval_clean_text.py` is `lerobot-eval` plus one change: it removes the camera code from the instruction (part 3, "Three traps"). You can put `lerobot-eval` in its place. That also works, but the model then reads "… on the plate view 0 0 100 2 352 initstate 0", and the scores can't be compared with ours: the public model got 27.4% that way instead of 49.7%.

The ids 608 to 983 are the 376 variants in the category "Camera Viewpoints". To see where they come from:

```bash
python - <<'PY'
import json
from pathlib import Path

path = Path("~/projects/LIBERO-plus/libero/libero/benchmark/task_classification.json").expanduser()
variants = json.loads(path.read_text())["libero_spatial"]
ids = [v["id"] - 1 for v in variants if v["category"] == "Camera Viewpoints"]  # LeRobot counts from 0
print(min(ids), "to", max(ids), "| count", len(ids))
PY
```

### Step 7: Read and compare the results

Back to env `vla`. The success rate of one evaluation:

```bash
conda activate vla
python -c "
import json, sys
for path in sys.argv[1:]:
    o = json.load(open(path))['overall']
    print(path, o['n_success'], 'of', o['n_episodes'], '=', round(o['pc_success'], 1), '%', o['pc_success_ci95'])
" outputs/manual/eval/*/*/eval_info.json
```

The table by difficulty level and the paired test of Run A against Run B. This analysis is our own code; LeRobot has no such command. It needs both evaluations of both runs:

```bash
python scripts/summarize.py --runs run_a run_b --compare run_a run_b \
  --eval-root outputs/manual/eval --out outputs/manual/summary.csv
```

For the results you already have, use `--eval-root outputs/eval`. The videos are in `<output_dir>/videos/`.

### Try it first, and variations

Before a long run, test the whole chain in a few minutes. Change only these flags, and use other names for `output_dir`:

| Goal | Change |
| --- | --- |
| Quick training test | `--steps=20 --save_freq=20 --log_freq=5` |
| Quick clean test | `--env.task_ids='[0]' --eval.n_episodes=1` |
| Quick camera test | `--env.task_ids='[608]'` |
| Another seed (is the result repeatable?) | `--seed=1001`, for **both** runs |
| Which part of the augmentation matters? | In step 3, switch one off, e.g. `view_dropout_p=0.0` |
| Train the whole network | Add `--policy.train_expert_only=false --policy.freeze_vision_encoder=false` (part 6) |

---

## 11. Exercises

Try to answer before you run anything.

1. **Data.** Show three episodes with different tasks. When does the gripper close in each? Which state numbers confirm it?
2. **Data.** In the last 49 frames of an episode, some of the 50 future actions don't exist. What does `action_is_pad` look like there? (Use the snippet in part 5 with `data[100]`.)
3. **LIBERO-Plus.** Predict how `view_60_0_100_0_0` looks, then run task id 733.
4. **Flow matching.** In the real-model snippet, set `policy.config.num_steps = 1`, then 2, then 50. How does the predicted action change?
5. **Flow matching.** Change `torch.manual_seed(0)`. Do the final actions change a lot or a little? What does that say about this scene?
6. **Perception.** Swap the two cameras in `names`. What happens to the prediction?
7. **Freezing.** Change only one of the two settings and predict the count first.
8. **Explain it.** In five sentences, without notes: how does a picture of a bowl become a gripper movement?

## Papers, in reading order

1. [SmolVLA](https://arxiv.org/abs/2506.01844): the model you train
2. [ACT](https://arxiv.org/abs/2304.13705): action chunking
3. [π0](https://arxiv.org/abs/2410.24164): the design SmolVLA builds on
4. [Flow Matching](https://arxiv.org/abs/2210.02747) and [Rectified Flow](https://arxiv.org/abs/2209.03003): the theory
5. [SigLIP](https://arxiv.org/abs/2303.15343), [SmolLM2](https://arxiv.org/abs/2502.02737), [SmolVLM](https://arxiv.org/abs/2504.05299): the backbones
6. [LIBERO](https://arxiv.org/abs/2306.03310) and [LIBERO-Plus](https://arxiv.org/abs/2510.13626): the benchmarks

## Words used here

| Word | Meaning |
| --- | --- |
| Token | One vector in a transformer's input: a piece of text, an image region, the state, or one action |
| Backbone | A large pretrained network that others are built on |
| Policy | The model that chooses actions |
| Chunk | The 50 actions predicted at once |
| Prefix / suffix | Tokens describing the scene / tokens of the noisy actions |
| KV cache | Stored results of the prefix, reused in all 10 flow steps |
| Projection | A linear layer that changes a vector's length |
| Rollout | One attempt at a task in the simulator |
| Variant | One changed version of a task in LIBERO-Plus |
