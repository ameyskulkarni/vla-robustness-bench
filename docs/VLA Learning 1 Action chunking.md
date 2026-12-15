# VLA Learning 1: Action chunking

Dec 10, 2026 · @Cooldude

A robot policy that predicts one action per camera frame drifts off course. Predicting a **chunk** of the next k actions at once cuts the number of decisions by k, makes motion smoother, and was the key idea of the ACT paper. In your project two settings control it: `chunk_size` (how many actions SmolVLA predicts, 50) and `n_action_steps` (how many it executes before looking again). Keep `n_action_steps` the same in every run.

Reading time: about 20 minutes. Read this one first: the other three docs build on it.

## 1. The problem: small mistakes snowball

Imitation learning (also called behaviour cloning) trains a network to copy a demonstrator: given what the robot sees, output what the human did. The network only ever sees states the human visited. Once it makes a small mistake, it is in a state no demo covered, so its next guess is a bit worse, and the error grows.

```mermaid
flowchart LR
    A["Small error in one action"] --> B["Arm ends up slightly off the demo path"]
    B --> C["Camera shows a scene the policy never trained on"]
    C --> D["Next prediction is worse"]
    D --> A
```

Think of a learner driver who only copied an instructor on perfect drives. Drift half a metre toward the kerb and they have never seen what to do there. This is called **compounding error**, and the more decisions a task needs, the more chances it has to snowball.

A second, subtler problem: humans pause and hesitate. In one demo the arm is still for half a second, in another it moves straight away, from nearly the same image. A one-step policy sees "same picture, different action" and learns a blurry compromise.

## 2. The fix: predict a chunk, not a single action

Instead of `observation → 1 action`, the policy learns `observation → the next k actions`. Every k steps it looks at the cameras, predicts k actions, and plays them back in order.

```mermaid
sequenceDiagram
    participant Cam as Cameras + state
    participant P as Policy
    participant R as Robot
    Cam->>P: observation at step 0
    P->>R: actions 0 to k-1
    Note over R: executes k actions without looking
    Cam->>P: observation at step k
    P->>R: actions k to 2k-1
    Note over R: and so on until the task ends
```

Why this helps:

1. **Fewer decisions.** A 400-step task needs 400 decisions at k = 1, but only 4 at k = 100. The paper calls this a k-fold reduction in the effective horizon.
2. **Pauses stop confusing it.** A pause sits inside a chunk, so the model learns "pause, then move" as one smooth piece.
3. **Smoother motion.** Actions within a chunk are predicted together, so they fit each other.

The evidence from ACT ([paper](https://arxiv.org/abs/2304.13705)): averaged over its test settings, success went from **1% at k = 1 to 44% at k = 100**, with a slight dip at k = 200 and 400 because the robot then runs nearly blind. With chunking, ACT learned six fine real-world tasks (like slotting a battery) at 80–90% success from 50 demos each, about 10 minutes of data per task.

## 3. The two knobs: chunk\_size and n\_action\_steps

Predicting k actions does not mean you must execute all k. LeRobot separates the two:

| Setting | Meaning | SmolVLA default |
| --- | --- | --- |
| `chunk_size` | How many future actions the model predicts per call | 50 |
| `n_action_steps` | How many of those the robot executes before re-observing | You choose; the plan uses 10 |

```mermaid
flowchart LR
    O["Observe"] --> P["Predict 50 actions"]
    P --> E["Execute first n_action_steps"]
    E --> D["Discard the rest"]
    D --> O
```

This is a trade-off between **open loop** (execute everything, never look) and **closed loop** (look often, correct often). The SmolVLA paper measured it on LIBERO with a 50-action chunk:

| Actions executed before re-observing | LIBERO success |
| --- | --- |
| 1 | 80.3% |
| 10 | 82.8% |
| 30 | 70.8% |
| 50 (fully open loop) | 51.8% |

So success swings by 30 points from this one setting. That is why your plan fixes `n_action_steps` for every run: otherwise you can't tell whether a difference came from your method or from this knob.

The same paper also varied the chunk size itself: 1 action scored 50.0%, 10 scored 84.0%, 50 scored 80.3%, and 100 scored 74.5%. Some chunking is essential; very long chunks start to hurt.

## 4. How LeRobot runs it: the action queue

The evaluator calls `policy.select_action(observation)` once per simulator step and gets one action back. Inside, the policy keeps a queue:

1. If the queue is empty, run the network on the current observation, and put the first `n_action_steps` actions of the chunk into the queue.
2. Pop one action from the front and return it.

So the expensive network runs only once every `n_action_steps` calls. Call `policy.reset()` at the start of each episode, or leftover actions from the last episode leak into the next.

In code, the logic is only a few lines:

```python
from collections import deque

class ChunkedPolicy:
    def reset(self):
        self.queue = deque()

    def select_action(self, obs):
        if len(self.queue) == 0:
            chunk = self.predict_chunk(obs)               # 50 x 7: one VLM pass + 10 flow steps
            self.queue.extend(chunk[: self.n_action_steps])  # keep the first 10
        return self.queue.popleft()
```

A trace of the first 21 simulator steps with `chunk_size = 50` and `n_action_steps = 10`:

| Simulator step | Queue before the call | What happens |
| --- | --- | --- |
| 0 | empty | Observe, predict 50 actions, keep actions 1–10, execute action 1 |
| 1–9 | 9 down to 1 left | Pop and execute; the network doesn't run and the cameras are ignored |
| 10 | empty | Observe again, new chunk, execute its action 1 |
| 11–19 | 9 down to 1 left | Pop and execute |
| 20 | empty | Observe again |

Two consequences. A bad observation at step 10 (say, from a shifted camera) controls the arm for the next 10 steps. And between re-plans the robot is blind: if an object slips at step 12, the policy notices only at step 20.

## 5. ACT's extras, in brief

You don't need these for SmolVLA, but you will hear about them.

- **Temporal ensembling.** ACT can predict a new chunk at every step and average all the chunks that overlap on the current step, with weights w\_i = exp(−m·i), where i = 0 is the oldest prediction. It gave ACT about 3 extra points. SmolVLA in LeRobot uses the plain queue instead.
- **CVAE.** ACT is trained as a conditional variational autoencoder: during training an extra encoder squeezes the demo's action chunk into a "style" vector z, which helps it model the different ways humans did the task. At test time that encoder is thrown away and z is set to 0. SmolVLA handles the same "many valid ways" problem with flow matching instead (Learning 2).

## 6. What this means for your project

- Pick `n_action_steps` once (10 is a good choice, matching the best row above) and never change it between runs.
- A shifted camera corrupts every observation the policy re-plans from. With fewer re-plans (bigger `n_action_steps`) there are fewer chances to recover from a bad prediction.
- When you report numbers, state `chunk_size` and `n_action_steps` next to the table. Someone reproducing your work needs them.

## Check yourself

- 1\. Why does a 400-step task become easier with k = 100?

  The policy makes only 4 decisions instead of 400, so there are far fewer chances for an error to start snowballing.
- 2\. Your model predicts 50 actions and n\_action\_steps = 10. How often does the network run in a 300-step episode?

  30 times (300 ÷ 10). Actions 11–50 of each chunk are discarded.
- 3\. Run A used n\_action\_steps = 10 and Run B used 50. Run A wins. What can you conclude?

  Nothing about your method. The table above shows that setting alone can move success by 30 points.

## Sources

- [ACT paper: Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705) (Zhao et al., 2023)
- [SmolVLA paper](https://arxiv.org/abs/2506.01844), ablation tables on chunk size and executed steps
- [LeRobot SmolVLA docs](https://huggingface.co/docs/lerobot/smolvla)
