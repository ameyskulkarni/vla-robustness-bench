# VLA codebase guide

This guide takes you from the data, through the model, to one training step and one robot rollout. Each part explains the idea, points to the code, and gives you something to run. The shapes, counts and losses below were measured on this machine with the installed versions.

**How to use it.** Read with the code open in a second window. Run each snippet from the repo root in the `vla` env. Plan about one part per evening. The older notes give more background: [action chunking](<VLA Learning 1 Action chunking.md>), [flow matching](<VLA Learning 2 Flow matching.md>), [SmolVLA](<VLA Learning 3 SmolVLA.md>), [LIBERO-Plus](<VLA Learning 4 LIBERO-Plus.md>).

| Part | Question it answers |
| --- | --- |
| [1. Map](#1-the-map) | What are the pieces, and which file is each one in? |
| [2. LIBERO data](#2-the-training-data-libero) | What does the model learn from? |
| [3. LIBERO-Plus data](#3-the-test-data-libero-plus) | What is it tested on? |
| [4. Model](#4-the-model) | What are the backbones and the action expert? |
| [5. Flow matching](#5-flow-matching) | How does noise become an action? |
| [6. Freezing](#6-freezing-and-unfreezing) | Which parts learn, and how do I change that? |
| [7. Training step](#7-one-training-step) | What happens 30,000 times? |
| [8. Rollout](#8-one-rollout) | How does the model drive the robot? |
| [9. Exercises](#9-exercises) | Did I understand it? |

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
    L -- "keys and values" --> E["Action expert<br/>16 layers"]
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

### What it is

`lerobot/libero` holds recordings of a person steering a simulated robot arm: 1,693 episodes, 273,465 frames, 40 tasks. We train on the 10 **Spatial** tasks only: episodes 1261 to 1692, which is 432 episodes and 52,970 frames. An episode has 75 to 193 frames (median 123).

This is **imitation learning**. There is no reward in the data. The label for each frame is simply what the person did next.

### Look at it

```bash
python scripts/show_data.py libero --episode 1261     # try any number from 1261 to 1692
```

It prints the values and saves this picture to `outputs/data_samples/`:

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

### One training sample

A sample is one frame plus the **next 50 actions**:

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

### How it is stored

```text
meta/info.json         sizes, frame rate, shape of every column
meta/tasks.parquet     the 40 sentences and their task_index
meta/episodes/*.parquet  one row per episode: length, and where its video starts
meta/stats.json        mean, std, min, max of every column (used for normalizing)
data/*.parquet         one row per frame: state, action, indices (20 MB)
videos/<camera>/*.mp4  the images, many episodes per file (1.9 GB)
```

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

## 3. The test data: LIBERO-Plus

### It is not a set of recordings

In this project, LIBERO-Plus gives us **scenes to simulate**, not images with labels. The model acts in the scene, and the simulator decides whether it succeeded. We never train on it.

| | LIBERO training data | LIBERO-Plus |
| --- | --- | --- |
| One item | A recorded episode | A changed version of a task ("variant") |
| Images | Stored in mp4 files | Rendered live |
| Label | The person's next 50 actions | None. Success means the goal condition is true |
| Amount used | 432 episodes | 376 camera variants of LIBERO-Spatial |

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

### How the expert looks at the VLM

Both transformers run layer by layer, in step (`smolvlm_with_expert.py:452`). There are two kinds of layers, and they alternate:

| Layers | Kind | What an action token can see |
| --- | --- | --- |
| 0, 2, 4 … 14 | Joint self-attention (`smolvlm_with_expert.py:224`) | The prefix, itself and earlier actions |
| 1, 3, 5 … 15 | Cross-attention (`smolvlm_with_expert.py:298`) | Only the prefix |

The mask rules are set at `modeling_smolvla.py:682` and `734`, and built by `vla_utils.py:60`:

- Images and text see each other, but not the state or the actions.
- The state sees images and text.
- Action 20 sees the prefix and actions 1–20, never later ones.

So information flows from the VLM to the expert, never back. That is why the VLM needs to run only once per prediction.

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

## 9. Exercises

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
