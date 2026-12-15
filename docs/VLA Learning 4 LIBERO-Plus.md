# VLA Learning 4: LIBERO-Plus

Dec 10, 2026 · @Cooldude

LIBERO-Plus re-tests the LIBERO tasks under 7 kinds of controlled change, across 10,030 test tasks. Its headline: models that score 85–97% on clean LIBERO fall to between 0.3% and 66% when only the third-person camera moves. Camera viewpoint and the robot's starting pose are the two biggest weaknesses, and most failures come from the model **mislocalizing** the target object. That is the failure your project measures and tries to reduce.

Reading time: about 30 minutes.

## 1. First, plain LIBERO in 30 seconds

LIBERO is a simulated tabletop benchmark (MuJoCo) with four suites of 10 tasks each and 50 human demos per task:

| Suite | What varies between its tasks | Example |
| --- | --- | --- |
| Spatial | Where things are relative to each other | "Pick up the black bowl next to the plate and place it on the plate" |
| Object | Which object to pick | "Pick up the ketchup and place it in the basket" |
| Goal | What to do in the same scene | "Open the top drawer" |
| Long | Multi-step tasks | Two sub-tasks in a row |

The policy sees two cameras (third-person "agentview" and wrist) plus the robot state. The simulator decides success itself. Top models now score above 95% here, so clean LIBERO no longer separates good from robust. That is the gap LIBERO-Plus fills.

## 2. The idea: change one thing at a time

LIBERO-Plus takes each LIBERO task and changes exactly one factor, so any drop in success can be blamed on that factor.

```mermaid
flowchart LR
    T["Original LIBERO task"] --> P1["Camera viewpoint"]
    T --> P2["Robot initial state"]
    T --> P3["Language instruction"]
    T --> P4["Lighting"]
    T --> P5["Background texture"]
    T --> P6["Sensor noise"]
    T --> P7["Object layout"]
    P1 --> E["Evaluate: did success drop?"]
    P2 --> E
    P3 --> E
    P4 --> E
    P5 --> E
    P6 --> E
    P7 --> E
```

| Dimension | What changes |
| --- | --- |
| Camera viewpoint | Position, orientation and field of view of the third-person camera |
| Robot initial state | The arm's starting joint pose |
| Language | The instruction is reworded, made longer or more complex |
| Light | Brightness, direction, colour and shadows |
| Background | Table and scene textures and materials |
| Sensor noise | Image distortions such as blur and jitter |
| Object layout | Extra distractor objects, or the target object moved |

**Camera details**, since that is your focus. Three sub-types:

- **Distance:** the camera slides along its viewing direction to 1.01–2.00× its original distance (the scene looks smaller).
- **Spherical position:** the camera orbits the scene, changing its horizontal and vertical angle within 15°–75°.
- **Orientation:** the camera stays put but turns: yaw, pitch and roll of 2°–10°.

Only the third-person camera moves. The wrist camera rides on the gripper and is unaffected, which matters for your view-dropout idea.

## 3. Difficulty levels and how evaluation works

Each task gets a difficulty level from how many of four reference models (OpenVLA-OFT, π0, π0-fast, UniVLA) solved it:

| Level | Solved by |
| --- | --- |
| L1 | All four |
| L2 | Three |
| L3 | Two |
| L4 | One |
| L5 | None |

The file `task_classification.json` maps every task ID to its perturbation category and level. You use it to pick your subset: Spatial-suite tasks in the camera category (and later light, background and noise).

Evaluation is the normal LIBERO loop. You install LIBERO-Plus in place of LIBERO, and each perturbed task is run **once** (`num_trials_per_task = 1`) instead of 50 times. There are so many tasks that one trial each still gives hundreds of episodes per category, enough for tight confidence intervals.

**Setup pitfalls.** LIBERO-Plus replaces the `libero` package, so install it in its own conda environment. Download its `assets.zip` and unzip it into `LIBERO-plus/libero/libero`, install the extra system packages its README lists, and point `~/.libero/config.yaml` at the clone. On a machine without a display, set `MUJOCO_GL=egl`. If you get a black or blank image, it is almost always the renderer setting.

### One evaluation episode, in code

LeRobot's `lerobot-eval` does all of this for you. You need to understand it anyway: if LeRobot can't address the perturbed task IDs, you will write this loop yourself (about 150 lines with logging).

```python
import os
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = suite.get_task(task_id)                   # has .language and the scene file
init_states = suite.get_task_init_states(task_id)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
env.seed(0)
env.reset()
obs = env.set_init_state(init_states[0])         # fixed start, same for every model
policy.reset()                                   # empty the action queue

success = False
for t in range(MAX_STEPS + 10):
    if t < 10:                                   # let falling objects settle
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        continue
    batch = to_policy_input(obs, task.language)   # see below
    action = policy.select_action(batch)
    obs, reward, done, info = env.step(action)
    if done:                                     # done = the simulator says the task succeeded
        success = True
        break
env.close()
```

What `to_policy_input` must do, matching LeRobot exactly:

- `obs["agentview_image"]` and `obs["robot0_eye_in_hand_image"]` → rotate 180° (`img[::-1, ::-1]`), scale to 0–1, channels first, under the keys `observation.images.image` and `observation.images.image2`.
- State, 8 numbers: end-effector position (3), end-effector orientation as an axis-angle (3, converted from the quaternion), gripper finger positions (2).
- The task sentence, under `task`.

`MAX_STEPS` is a per-suite budget; OpenVLA's evaluation uses 220 for Spatial. Use whatever LeRobot uses, and the same for every run. The success flag is the `done` returned by `env.step`: that answers the Evening 0 checkpoint question.

## 4. The results

Success rates (%) from the paper's main table, for a few representative models:

| Model | Clean | Camera | Robot init | Language | Light | Background | Noise | Layout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OpenVLA | 76.5 | 1.1 | 4.1 | 26.8 | 4.4 | 25.3 | 19.3 | 31.6 |
| WorldVLA | 79.1 | 0.3 | 30.2 | 44.2 | 29.4 | 14.5 | 12.2 | 39.4 |
| π0-fast | 85.5 | 66.4 | 24.8 | 63.3 | 73.0 | 67.7 | 75.8 | 70.3 |
| Nora | 87.9 | 4.0 | 41.1 | 67.0 | 31.0 | 50.5 | 17.6 | 63.9 |
| π0 | 94.2 | 15.8 | 6.6 | 61.0 | 79.6 | 78.5 | 79.4 | 70.4 |
| UniVLA | 95.2 | 4.3 | 50.3 | 71.8 | 59.1 | 80.0 | 25.3 | 34.3 |
| OpenVLA-OFT, third-person camera only | 95.3 | 16.8 | 43.7 | 73.2 | 68.2 | 92.5 | 51.4 | 72.3 |
| OpenVLA-OFT | 97.1 | 59.7 | 37.2 | 81.5 | 85.8 | 92.4 | 76.7 | 77.1 |
| RIPT-VLA | 97.5 | 58.3 | 36.7 | 80.1 | 87.9 | 90.4 | 73.8 | 76.5 |

How to read it: compare each row's Clean column with its Camera column. A high clean score says nothing about robustness. UniVLA scores 95.2% clean and 4.3% under camera shifts.

SmolVLA was not tested, so your baseline numbers will add a new data point.

## 5. Five findings to remember

1. **Camera and robot start are the weak spots.** Lighting and background hurt much less. π0 keeps 79.6% under new lighting but only 15.8% under a moved camera.
2. **The wrist camera is a safety net.** OpenVLA-OFT with its wrist camera kept 59.7% under camera shifts; the same model trained on the third-person camera alone kept 16.8%. This is the evidence behind your view-dropout augmentation.
3. **Models memorise positions.** They mostly ignore distractor objects but fail when the target itself is moved. They learned "reach to roughly here", not "find the bowl".
4. **Language is often ignored.** Rewording instructions hurts less than expected, and on some suites a blank instruction barely changes success. The models lean on vision, not the sentence.
5. **Diverse training helps.** π0-fast, trained on more varied data, is the most camera-robust model in the table at 66.4%.

## 6. Why they fail: mislocalization

The paper's failure analysis puts most camera, lighting and noise failures in one bucket: **the arm goes to the wrong place** because the model misjudges where the target is. Robot-start failures differ: the path or final position drifts.

```mermaid
flowchart LR
    CAM["Camera moves"] --> FEAT["Image features change"]
    FEAT --> LOC["Model misjudges where the target is"]
    LOC --> REACH["Arm reaches to the wrong spot"]
    REACH --> FAIL["Task fails"]
```

When you hand-label failures in Step 4 of your plan, use these categories: mislocalized the target, grasped then dropped, wrong object, timed out. If your fix works for the reason you think, the share of mislocalization failures should shrink.

## 7. Their own fix, and the trap it sets for you

The authors also released **perturbed training data** and fine-tuned OpenVLA-OFT on it. On their leaderboard, camera success went from 56.4% to 92.8%, and the total from 69.6% to 79.6%. Robot-start robustness did not improve (31.9% to 30.3%).

For your project this is a trap. Training on their perturbed data means training on the same distribution you test on, so your numbers would no longer show robustness to unseen shifts. Your plan keeps the training data clean and makes the model robust through augmentation, so the test views stay unseen. Say this explicitly in your README: it is the first thing a careful reader will check.

## 8. How you'll use it

```mermaid
flowchart TB
    A["Evaluate on clean LIBERO-Spatial"] --> B["Evaluate on the perturbed Spatial subset"]
    B --> C["Split results by category: camera, light, background, noise"]
    C --> D["Split camera results by level L1 to L5 and by shift size"]
    D --> F["Hand-label about 30 failures"]
    F --> G["Compare Runs A, B, C, and E if you do it"]
```

The two numbers that matter most for each run: clean success (it must not drop much) and camera-shift success (it should rise).

### Putting error bars on success rates

A success rate is a count of yes/no outcomes, so it is noisy. Report every number with a 95% **Wilson** confidence interval, which behaves well even near 0% or 100%:

```latex
\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \quad z = 1.96
```

Here p̂ is the observed success rate and n the number of episodes. You don't need to compute it by hand:

```python
from statsmodels.stats.proportion import proportion_confint
low, high = proportion_confint(count=41, nobs=50, method="wilson")   # 0.692, 0.902
```

How many episodes are enough? The interval's half-width is roughly 1.96 × √(p(1 − p) / n):

| Episodes | Success near 50% | Success near 82% |
| --- | --- | --- |
| 50 | ± 14 points | ± 11 points |
| 200 | ± 7 points | ± 5 points |
| 800 | ± 3.5 points | ± 2.7 points |

So 50 episodes cannot show a 10-point improvement; a few hundred per category can. When you compare two runs on the **same** tasks, a paired test is fairer than eyeballing overlap: McNemar's test counts the tasks where only one of the two runs succeeded (`statsmodels.stats.contingency_tables.mcnemar`).

### The shift-magnitude plot

`task_classification.json` gives each task's category and difficulty level, not how far the camera moved. For the plot of success against shift size, read each camera task's camera pose from its perturbed scene definition and compute the change from the original (distance ratio, angle). If that turns out to be hard to recover, plot success by difficulty level L1–L5 instead: it tells a similar story.

## Check yourself

- 1\. Why does LIBERO-Plus change only one factor per task?

  So a drop in success can be blamed on that one factor.
- 2\. Which perturbations hurt most, and which least?

  Camera viewpoint and robot initial state hurt most. Lighting and background hurt least.
- 3\. Why not just fine-tune on the released perturbed training data?

  It matches the test distribution, so the results would measure memorising the benchmark, not robustness to unseen camera shifts.
- 4\. What evidence supports blanking the agentview image during training?

  OpenVLA-OFT with a wrist camera kept 59.7% under camera shifts versus 16.8% without it. The wrist camera doesn't move when the third-person camera does.

## Sources

- [LIBERO-Plus paper](https://arxiv.org/abs/2510.13626) (Fei et al., CVPR 2026): main results table and findings
- [LIBERO-Plus supplementary material](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Fei_LIBERO-Plus_A_Progressive_CVPR_2026_supplemental.pdf): camera ranges, difficulty levels, failure analysis
- [LIBERO-Plus repository](https://github.com/sylvestf/LIBERO-plus): task count, evaluation setup, leaderboard with OpenVLA-OFT+
- [LIBERO paper](https://arxiv.org/abs/2306.03310)
