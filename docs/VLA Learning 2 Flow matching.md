# VLA Learning 2: Flow matching

Dec 10, 2026 · @Cooldude

SmolVLA's action expert does not output an action chunk directly. It starts from random noise and, in 10 small steps, pushes that noise toward a realistic action chunk, following a learned "velocity" at each step. Flow matching is how that velocity is trained, and it is just a regression loss. You only need the intuition here: your project doesn't change this part, but you should be able to explain how it works.

Reading time: about 25 minutes. Read Learning 1 (action chunking) first.

## 1. Why not just predict the action directly?

The simplest policy predicts the action and is trained with a mean squared error (or L1) loss against the demo. That breaks when demos disagree.

Suppose a mug sits in the way. In half the demos the human went around it on the left, in the other half on the right. Both are correct. A regression loss is minimised by the **average** of the answers, so the network learns to go straight through the middle, into the mug.

```mermaid
flowchart LR
    S["Same scene"] --> L["Demo A: go left of the mug"]
    S --> R["Demo B: go right of the mug"]
    L --> M["MSE learns the average"]
    R --> M
    M --> X["Straight through the mug: fails"]
```

This is called **multimodality**: several distinct good answers for one input. A **generative** model fixes it by learning the whole distribution of good actions and then sampling one of them: left or right, never the average. Diffusion and flow matching are the two popular ways to do this. SmolVLA's own ablation: flow matching scored 80.25% on LIBERO versus 75.25% for L1 regression.

## 2. The core idea: a current that carries noise to actions

Picture a cloud of random points (pure noise). Somewhere else is the cloud of real action chunks from your demos. Imagine a river current that, if you drop any noise point in it and let it drift, carries it to a spot in the real-action cloud.

The network learns that current. At each position x and time t it outputs a **velocity** v: which direction to move and how fast. Generating an action means: drop in noise, follow the velocity for a few steps, and stop.

The question is how to train the velocity without ever simulating the river. Flow matching's answer is surprisingly simple.

## 3. Training: draw a straight line and learn its direction

For each training example:

1. Take a real action chunk **A** from the dataset (50 actions × 7 numbers for LIBERO).
2. Draw random noise **ε** of the same shape.
3. Pick a random time **t** between 0 and 1.
4. Mix them: **x\_t = t·ε + (1 − t)·A**. At t = 1 it is pure noise, at t = 0 it is the clean action, and in between it lies on the straight line joining them.
5. The correct velocity along that line is constant: **target = ε − A**.
6. The network sees x\_t, t and the observation features, predicts a velocity, and the loss is the squared difference from the target.

```mermaid
flowchart LR
    A["Real action chunk A"] --> MIX["Mix: x_t = t·noise + (1-t)·A"]
    N["Random noise ε"] --> MIX
    T["Random time t"] --> MIX
    MIX --> NET["Action expert"]
    OBS["Image + text + state features"] --> NET
    NET --> V["Predicted velocity"]
    V --> LOSS["Loss = (predicted - (ε - A))²"]
```

In PyTorch, one training step is only a few lines:

```python
noise = torch.randn_like(actions)              # ε
t = sample_time(batch_size)                    # SmolVLA samples from a Beta distribution
x_t = t * noise + (1 - t) * actions            # point on the straight line
target = noise - actions                       # its velocity
pred = action_expert(x_t, t, vlm_features)
loss = ((pred - target) ** 2).mean()
```

This is the convention LeRobot's code uses (t = 1 is noise). The SmolVLA paper writes it with the roles of t swapped; the idea is identical.

**Why it works even though each line belongs to one demo.** For a given noisy point, many demos could have produced it. Squared-error training makes the network output the average of their velocities, and the theory (the conditional flow matching result in the [Cambridge blog post](https://mlg.eng.cam.ac.uk/blog/2024/01/20/flow-matching.html)) shows that this average is exactly the current that carries the whole noise cloud onto the whole action cloud. Averaging the velocity is fine; averaging the final action is not. That is the trick that solves the mug problem.

### A worked example with real numbers

Shrink the action to a single number, say how far the gripper moves left or right.

**One demo.** The demo action is A = 0.8. Draw noise ε = −1.2 and time t = 0.5.

- Mixed point: x\_t = 0.5 × (−1.2) + 0.5 × 0.8 = −0.2
- Target velocity: ε − A = −1.2 − 0.8 = −2.0
- Check: walk from x\_t back to t = 0 (a step of −0.5 in time): −0.2 − 0.5 × (−2.0) = 0.8. You land exactly on the demo action.

**Two demos that disagree.** Now half the demos say A = +0.8 (go left of the mug) and half say A = −0.8 (go right).

- Near t = 1, the point is almost pure noise and could belong to either demo. The network learns the average velocity, which points roughly toward 0. That is fine: it only moves a little.
- As t falls, the point drifts toward one side. Once it is clearly on the + side, only the +0.8 demos could have produced it, so the learned velocity commits fully to +0.8.
- The starting noise decides which side wins. A run that starts at ε = +0.5 ends near +0.8; one that starts at ε = −0.5 ends near −0.8. Neither ends at 0, the crash path.

```mermaid
flowchart LR
    N["Noise, t = 1: ambiguous"] --> M["Middle t: drifting to one side"]
    M --> L["t = 0: +0.8, go left"]
    M -.-> R["or t = 0: -0.8, go right"]
```

That is the whole trick in one picture: early steps are allowed to be vague, later steps commit.

## 4. Inference: 10 small steps from noise to an action chunk

```mermaid
flowchart LR
    S["Start: pure noise, t = 1"] --> STEP["Predict velocity v"]
    STEP --> MOVE["Move: x = x - 0.1·v, t = t - 0.1"]
    MOVE --> CHECK{"t = 0?"}
    CHECK -- no --> STEP
    CHECK -- yes --> OUT["Action chunk: 50 actions"]
```

```python
x = torch.randn(1, 50, 7)          # start from noise
dt = -1.0 / 10                     # SmolVLA uses 10 steps
for step in range(10):
    t = 1.0 + step * dt
    v = action_expert(x, t, vlm_features)
    x = x + dt * v                 # one Euler step toward the data
actions = x
```

This loop is a simple ODE solver (the Euler method). The VLM features are computed once per chunk and reused in all 10 steps, which keeps it fast. Different starting noise can land in different modes, so two runs on the same scene may pick "left" or "right" around the mug, and both are valid.

### What SmolVLA adds on top

- **Time embedding.** The network needs to know t. SmolVLA turns t into a vector of sines and cosines at many frequencies (periods from 0.004 to 4.0, the `min_period` and `max_period` config fields) and combines it with each noisy action token. Sine features let the network tell apart nearby times like 0.30 and 0.31.
- **Time sampling.** Instead of picking t uniformly, training draws it from a Beta distribution that favours the noisier end. That is where the hard decision (which mode?) happens, so it gets more practice.
- **Normalized, padded actions.** The 50 × 7 action chunk is normalized with the dataset's mean and standard deviation, then zero-padded to 50 × 32 so one model fits robots with different numbers of joints. After the last flow step, only the first 7 numbers are kept and un-normalized.
- **Cost per chunk.** One VLM pass plus 10 expert passes. With `n_action_steps = 10`, that cost is paid once every 10 simulator steps.

## 5. Flow matching vs. diffusion in one table

|  | Diffusion (e.g. Diffusion Policy) | Flow matching (SmolVLA, π0) |
| --- | --- | --- |
| Path from noise to data | Curved, set by a noise schedule | Straight line |
| Network predicts | The noise that was added | The velocity along the line |
| Typical sampling steps | Tens to hundreds | About 10 |
| Loss | Squared error | Squared error |

Straight paths are easier to follow with big steps, which is why 10 steps are enough.

## 6. What this means for your project

- The velocity depends on the **observation features**. If a camera shift makes the vision encoder describe the scene wrongly, the current carries the noise to an action chunk for the wrong scene. The flow is fine; its directions are not. That is why your fix targets perception.
- You won't change the flow matching code. Leave `num_steps` (10) and the time sampling at their defaults in every run.
- The loss value is not success rate. A lower flow matching loss doesn't guarantee more successful rollouts, so always judge runs by simulator evaluation.

## Check yourself

- 1\. Why does a regression loss fail when demos go around an obstacle on both sides?

  It learns the average action, which goes straight into the obstacle. A generative model samples one valid mode instead.
- 2\. During training, what is the target the network learns to predict?

  The velocity along the straight line from the clean action to the noise: ε − A in LeRobot's convention.
- 3\. At inference, how many times does the action expert run per chunk, and how many times does the VLM run?

  The action expert runs 10 times (once per step); the VLM runs once and its features are reused.

## Sources

- [An introduction to Flow Matching](https://mlg.eng.cam.ac.uk/blog/2024/01/20/flow-matching.html) (Cambridge MLG blog, 2024)
- [SmolVLA paper](https://arxiv.org/abs/2506.01844): flow matching objective and the regression ablation
- [π0 paper](https://arxiv.org/abs/2410.24164): the flow matching action expert SmolVLA builds on
