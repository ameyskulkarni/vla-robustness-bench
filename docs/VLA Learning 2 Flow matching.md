# VLA Learning 2: Flow matching

Dec 10, 2026 · @Cooldude

SmolVLA's action expert does not output an action chunk directly. It starts from random noise and, in 10 small steps, pushes that noise toward a realistic action chunk, following a learned "velocity" at each step. Flow matching is how that velocity is trained, and it is just a regression loss. You only need the intuition here: your project doesn't change this part, but you must be able to explain it in an interview.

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

# Part II: Flow matching for VLA robots, from first principles

Part I gave you the intuition. Part II turns it into expertise: by the end you should be able to derive the flow matching loss on a whiteboard, write a working flow matching policy from scratch, choose and defend every hyperparameter in SmolVLA or π0, and diagnose a robot that misbehaves because of the action head rather than the vision.

Reading time: about 90 minutes, plus an hour if you run the Chapter 7 code. Read it in order; each chapter uses the one before.

## How to use Part II

An expert in flow matching for VLAs can do six things. Each chapter trains one or two of them.

| Skill | What it looks like in an interview or a lab | Chapters |
| --- | --- | --- |
| Explain why robots need a generative action head | Give the multimodality argument with a concrete robot example, and say when it does not matter | 1 |
| Speak the maths | Define a velocity field, a probability path and an ODE, and say what each symbol means physically | 2 |
| Derive the loss | Show why regressing ε − A on random straight lines learns the right field, and what the network ends up predicting | 3 |
| Choose the design | Justify the straight path, velocity target, Beta time sampling and 10 steps, and know the alternatives | 4, 6 |
| Build and wire it into a VLA | Implement training and sampling, and connect the action expert to the VLM's features | 5, 7 |
| Debug and position it | Read the loss curves, find failure causes, and compare with diffusion, tokenized actions and newer one-step methods | 8, 9 |

**One convention for all of Part II.** We follow LeRobot's code, as Part I did: time t = 1 is pure noise, t = 0 is the clean action chunk A, the noisy point is x\_t = t·ε + (1 − t)·A, and the target velocity is ε − A. Sampling runs t from 1 down to 0. Many papers, including the original flow matching paper and π0, run time the other way (0 is noise). Every formula here flips cleanly if you swap t for 1 − t and the sign of the velocity, so when you read a paper, check its convention first.

**Notation.** A is a clean action chunk, ε is Gaussian noise of the same shape, o is the observation (camera images, language instruction, joint state), v\_θ is the network (the action expert) with weights θ, and H × D is the chunk shape: 50 steps × 7 numbers for LIBERO.

## Chapter 1. A robot policy is a probability distribution

A flow matching policy does not learn a function from observation to action. It learns a conditional probability distribution p(A | o) over whole action chunks, and acting means drawing one sample from it. Everything else in this tutorial follows from taking that sentence seriously.

### 1.1 An action chunk is one point in a big space

For LIBERO, one chunk is 50 future actions of 7 numbers each (6 for the end-effector motion, 1 for the gripper). Flatten it and it is a single point in a 350-dimensional space. Your dataset of demonstrations is a cloud of such points, one per (observation, chunk) pair.

Think of it as a map. Each observation o has its own small region of the map where good chunks live. For "pick up the bowl" with the bowl on the left, the region holds chunks that reach left. The policy's job is to land somewhere inside that region, not at its centre of mass.

### 1.2 Why robot data is full of multimodality

Part I used the mug example. Real teleoperation data has many more sources of several-good-answers, and an expert names them quickly:

- **Route choice.** Around an obstacle, left or right; reach over or under an arm.
- **Order of sub-tasks.** Pick the red block first or the blue one first.
- **Timing.** Humans pause, hesitate and restart. The same scene can be followed by "move now" or "wait 0.5 s then move".
- **Grasp choice.** Grasp a mug by the handle or by the rim.
- **Operator style.** Different operators move at different speeds and with different approach angles.
- **Gripper events.** Close now or one step later: a near-binary choice that averaging turns into a half-closed gripper.

The last one is easy to miss. A regression head that sees 50% "close" and 50% "stay open" at a given moment outputs 0.5, a half-closed gripper that drops objects. A generative head outputs either open or closed.

### 1.3 What a generative head buys you, and what it does not

- It lets the policy commit to one mode per chunk, so it never averages distinct strategies.
- It models the spread within a mode too, so it captures natural variation instead of collapsing to one blurry trajectory.
- It does not fix a wrong observation. If the vision features describe the wrong scene, the model samples a perfect chunk for the wrong scene. This is the core of your camera-robustness project.
- It does not help much when the data really is unimodal, for example a single scripted demonstrator. Then L1 regression is often just as good and simpler.

### 1.4 The two clouds

Every generative model in this family works with two distributions over the same 350-dimensional space:

|  | Noise distribution | Data distribution |
| --- | --- | --- |
| Symbol | p₁ (at t = 1) | p₀ = p(A \| o) (at t = 0) |
| What it is | Standard Gaussian, ε \~ N(0, I) | Real action chunks for this observation |
| Easy to sample? | Yes, one line of code | No, that is the whole problem |
| Easy to write down? | Yes | No, we only have samples (the demos) |

Flow matching learns a way to transport the first cloud onto the second. Because sampling the first is trivial, transporting a sample gives you a sample of the second. Chapter 2 makes "transport" precise.

## Chapter 2. Flows, velocity fields and ODEs

A flow is what you get when every point in space follows a velocity field over time. Flow matching trains that velocity field. This chapter gives you the four objects you need, each with a robot reading.

### 2.1 The velocity field

A velocity field v(x, t) assigns an arrow to every point x of the 350-dimensional action space at every time t. In a VLA it also depends on the observation, so write v\_θ(x, t, o). The arrow has the same shape as an action chunk: 50 × 7. It says how each of the 350 numbers of the current, still noisy chunk should change right now.

Robot reading: at time t = 0.6, the half-formed chunk says "gripper roughly moves forward and a bit left". The velocity says "sharpen this: more left on steps 10 to 30, close the gripper at step 35".

### 2.2 The ODE and the flow map

Following the arrows is an ordinary differential equation (ODE):

```latex
\frac{dx_t}{dt} = v_\theta(x_t, t, o)
```

Start at x₁ = ε and integrate from t = 1 down to t = 0. The end point x₀ is your action chunk. The function that sends each start point to its end point is the **flow map**. It is deterministic: the same noise and the same observation always give the same chunk. All randomness lives in the starting noise.

### 2.3 The probability path

Now drop not one point but the whole noise cloud into the current. At every intermediate time t the cloud has some shape; call that distribution p\_t. The sequence p₁ (Gaussian) → p\_t → p₀ (actions) is the **probability path**. A good velocity field is one whose path ends exactly at the data distribution.

The rule linking a velocity field to the path it produces is the continuity equation. You do not need to solve it, only to read it: probability mass is neither created nor destroyed, it only flows.

```latex
\frac{\partial p_t(x)}{\partial t} + \nabla \cdot \big(p_t(x)\, v(x, t)\big) = 0
```

In words: the density at x changes only because mass flows in or out of x along the arrows.

### 2.4 Solving the ODE numerically

A computer follows the arrows in discrete steps. With N steps of size Δt = 1/N, the Euler method is:

```latex
x_{t - \Delta t} = x_t - \Delta t \cdot v_\theta(x_t, t, o)
```

Each step costs one forward pass of the action expert, called one **function evaluation** (NFE). SmolVLA and π0 use N = 10, so 10 NFEs per chunk. Euler is exact when the arrows along a path never change direction, that is when paths are straight. The more paths curve, the more steps you need. Chapter 4 shows that flow matching is designed to make paths as straight as it can.

### 2.5 The question that remains

We know what to do with a good velocity field. We do not know how to get one. The ideal training loss would be "make v\_θ match the true field u that carries noise to data":

```latex
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t,\, x_t \sim p_t}\, \big\| v_\theta(x_t, t, o) - u(x_t, t) \big\|^2
```

But u is unknown, and so is p\_t. This loss is useless as written. Chapter 3 shows the trick that makes it computable.

## Chapter 3. The conditional flow matching trick, derived

The unknown true velocity u(x, t) equals the average of simple, known per-example velocities, and regressing onto those per-example velocities gives exactly the same gradients as regressing onto u. That is the whole theorem. This chapter derives it in four steps, so you can reproduce it on a whiteboard.

### Step 1: build the path one example at a time

Pick one demo chunk A and one noise sample ε. Join them with a straight line:

```latex
x_t = t\,\varepsilon + (1 - t)\,A, \qquad t \in [0, 1]
```

Its velocity is the derivative with respect to t, which is constant along the line:

```latex
u(x_t \mid A, \varepsilon) = \frac{dx_t}{dt} = \varepsilon - A
```

This is the **conditional velocity**: the velocity if you knew which demo and which noise the point came from. It is trivial to compute.

### Step 2: the true velocity is an average of these

At a given noisy point x and time t, many (A, ε) pairs could have produced it. The true, **marginal** velocity is the average of their conditional velocities, weighted by how likely each pair is to have produced x:

```latex
u(x, t) = \mathbb{E}\big[\, \varepsilon - A \;\big|\; x_t = x,\ o \,\big]
```

This is the field whose flow carries the noise cloud onto the data cloud. (The proof uses the continuity equation from Chapter 2: each straight-line family satisfies it, and averaging preserves it. See Lipman et al. 2022, Theorem 1.)

### Step 3: swap the impossible loss for a possible one

The conditional flow matching (CFM) loss regresses onto the per-example target instead:

```latex
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t,\, A,\, \varepsilon}\, \big\| v_\theta(x_t, t, o) - (\varepsilon - A) \big\|^2
```

Why is this allowed? Expand the square. Write v for v\_θ(x\_t, t, o) and c for ε − A:

```latex
\|v - c\|^2 = \|v\|^2 - 2\langle v, c\rangle + \|c\|^2
```

- The term ‖c‖² does not depend on θ, so it does not change gradients.
- In the middle term, v depends only on x\_t. Group the samples by their x\_t value and average c within each group: you get E\[c | x\_t\] = u(x\_t, t). So the expected middle term equals −2⟨v, u⟩.
- That leaves exactly the terms of ‖v − u‖² plus a constant.

```latex
\mathcal{L}_{\text{CFM}}(\theta) = \mathcal{L}_{\text{FM}}(\theta) + \text{const}
```

Same gradients, same minimiser. You train on easy targets and converge to the hard one.

### Step 4: what the trained network actually predicts

At the optimum, the network outputs the conditional mean v\*(x, t, o) = E\[ε − A | x\_t = x, o\]. Because x = tε + (1 − t)A, you can rewrite ε − A = (x − A) / t, which gives a second, very useful reading:

```latex
v^*(x, t, o) = \frac{x - \mathbb{E}[A \mid x_t = x,\ o]}{t}
```

So a velocity network is secretly a **denoiser**. From any noisy chunk you can read off the model's current best guess of the clean chunk in one line: Â = x − t·v. Chapter 6 uses this for real-time chunking, and it is the best debugging view you have (Chapter 8).

### Worked example: the mug, solved exactly

Back to one number with two demos, A = +0.8 (left) and A = −0.8 (right), equally likely. Given A, the noisy point at time t is Gaussian with mean (1 − t)A and standard deviation t. Take t = 0.5 and x = 0.3.

1. Likelihood of x under the left demo: mean 0.4, distance 0.1, weight ∝ exp(−0.01 / 0.5) = 0.980.
2. Under the right demo: mean −0.4, distance 0.7, weight ∝ exp(−0.49 / 0.5) = 0.375.
3. Normalised: 72% left, 28% right. Best guess of the clean action: E\[A | x\] = 0.8 × 0.72 − 0.8 × 0.28 = 0.36.
4. Velocity: v\* = (0.3 − 0.36) / 0.5 = −0.11. A small negative velocity, and since sampling moves x by −Δt·v, the point drifts up, toward +0.8.

Repeat at t = 0.2 with x = 0.65 and the left demo wins with over 99.9% weight: the field now points straight at +0.8. Early on the posterior is split and the field is gentle; later it has committed. You have just computed by hand what the network learns.

### The expert's footnote: memorisation versus generalisation

For a finite dataset, the exact optimum v\* is the weighted average above over your N demos. Following it perfectly would only ever reproduce training chunks. A real network cannot fit that field exactly; its smoothness bias interpolates between demos, and that is where generalisation to new object positions comes from. Two practical consequences: tiny datasets drift toward replaying demos, and a bigger or longer-trained action expert is not automatically better.

## Chapter 4. The design knobs, and why VLAs set them the way they do

Four choices define a flow matching method: the path between noise and data, what the network predicts, how training times are sampled, and how big the noise is. SmolVLA and π0 make the same four choices; knowing why is what separates a user from an expert.

| Knob | Options | SmolVLA and π0 choose | Why |
| --- | --- | --- | --- |
| Path | Straight line (rectified flow); straight line with a tiny noise floor σ\_min (Lipman et al.); curved diffusion paths (variance preserving) | Straight line | Straight conditional paths give the straightest marginal flow of the simple options, so 10 Euler steps suffice |
| Prediction target | Velocity ε − A; noise ε; clean action A | Velocity | Its scale is the same at every t, so the loss is well balanced without extra weighting |
| Time sampling | Uniform; logit-normal (Stable Diffusion 3); Beta | Beta(1.5, 1), squeezed into \[0.001, 1\] | Spends more training on the noisy end, where the mode decision is made |
| Noise | N(0, I) on normalised actions | N(0, I), actions mean-std normalised | The noise cloud must have roughly the same scale as the data cloud |

### 4.1 The path: straight per example, not straight overall

Each conditional path is a straight line, but the marginal flow is not. Two lines from different demos can cross. At the crossing point the network sees two different targets and learns their average, so the true trajectories bend away from each other instead of crossing. ODE trajectories can never cross, because a point has only one velocity.

Robot reading: in the mug example, a noise sample that starts slightly on the right but was paired with a left demo has a line crossing the middle. The learned flow untangles this by sending right-side noise right and left-side noise left. The resulting curves are gentle, which is why 10 steps work, but not perfectly straight, which is why 1 step does not.

Two known fixes straighten things further. **Reflow** (rectified flow) trains a second model on (noise, generated action) pairs from the first one, whose lines no longer cross. **Minibatch optimal transport** (OT-CFM) pairs each noise sample with a nearby demo inside the batch instead of a random one. Neither is used in SmolVLA or π0; they matter when you want 1 to 2 steps.

### 4.2 The prediction target: three views of one quantity

Given the noisy point x and time t, the velocity, the noise and the clean chunk determine each other:

| You know | Clean chunk A | Noise ε | Velocity v |
| --- | --- | --- | --- |
| Formula from v | x − t·v | x + (1 − t)·v | v |

So you could train the network to output any of the three and convert. The difference is in the loss scale. Predicting A is hard near t = 1 (you must guess everything from noise) and trivial near t = 0. Predicting ε is the reverse. The velocity target ε − A has roughly the same size at every t, so no time range dominates the gradients. Diffusion Policy predicts ε; flow VLAs predict v.

### 4.3 Time sampling: where the learning happens

The loss at different t teaches different things:

- **Near t = 1 (mostly noise).** The network must decide which mode to go for using only the observation. This is the hard, high-level decision: left or right of the mug, which object first.
- **Near t = 0 (almost clean).** The network polishes details: smoothness, exact gripper timing. Small errors here are cheap.

Uniform sampling spends equal effort on both. π0 introduced a shifted Beta distribution that oversamples the noisy end, and SmolVLA copies it. In LeRobot's convention, t = 0.999·b + 0.001 with b \~ Beta(1.5, 1), whose density grows like t^0.5. The mean training time is about 0.6, and t never hits exactly 0, which avoids a division by t in Chapter 3's formulas. Image models such as Stable Diffusion 3 found the opposite emphasis (middle times, logit-normal) works best for pictures. The π0 authors motivate the difference by noting that, unlike a picture, an action chunk is strongly constrained by the observation, so the noisy end is where training effort pays off.

### 4.4 Normalisation and noise scale

The standard Gaussian has unit spread in every coordinate. If one action dimension ranges over ±0.01 (a small rotation) and another over ±2 (the gripper), the noise swamps the first and is tiny for the second. Normalising each action dimension to zero mean and unit variance (LeRobot's MEAN\_STD for actions) puts the two clouds on the same scale. The openpi code for π0 uses quantile normalisation instead, which is more robust to outliers in teleop data. Either way, un-normalise after the last flow step.

### 4.5 Time direction: the convention trap

LeRobot's SmolVLA code uses noise at t = 1. The π0 paper uses noise at τ = 0 and data at τ = 1. Lipman et al. use noise at 0. If you copy a formula across conventions, the sign of the velocity flips and the time sampling skews the wrong way. When debugging, the first check is always: at which end is the noise, and which way does the sampler step? LeRobot's code even names this with a FlowConvention.NOISE\_AT\_ONE flag.

## Chapter 5. Conditioning: how the VLA steers the flow

In a VLA, the velocity field is conditioned on the observation through attention: the noisy action tokens attend to the VLM's image, language and state tokens. The flow machinery is identical to Chapter 3; all the intelligence about the scene enters through o.

### 5.1 The two-part architecture

SmolVLA and π0 both split the model in two:

- **The VLM (the prefix).** Takes camera images, the language instruction and (in SmolVLA) the robot state, and produces a sequence of feature tokens. It knows nothing about time t or noise.
- **The action expert (the suffix).** A smaller transformer whose input tokens are the 50 noisy actions x\_t, each combined with the time embedding of t. It outputs 50 velocity vectors. In SmolVLA it is roughly 100M parameters next to a 350M VLM; in π0 it is about 300M next to a 3B PaliGemma VLM.

```mermaid
flowchart LR
    IMG["Camera images"] --> VLM["VLM prefix: run once per chunk"]
    TXT["Instruction text"] --> VLM
    ST["Robot state"] --> VLM
    VLM --> KV["Cached keys and values"]
    XT["Noisy chunk x_t: 50 tokens"] --> EMB["Action projection + time embedding"]
    T["Time t"] --> EMB
    EMB --> EXP["Action expert: run 10 times"]
    KV --> EXP
    EXP --> V["Velocity: 50 x 32"]
    V --> STEP["Euler step: x = x - 0.1 v"]
    STEP --> XT
```

### 5.2 How the action tokens see the scene

The action tokens read the VLM's features through attention, with a mask that controls who sees whom:

- Prefix tokens (image, text, state) attend only to the prefix. They never see the noisy actions, so their keys and values do not depend on t and can be **cached** across the 10 flow steps. This is why inference costs one VLM pass plus 10 cheap expert passes.
- Action tokens attend to the whole prefix and to each other, so the 50 actions are generated jointly and stay mutually consistent. π0 lets them attend in both directions; SmolVLA's code uses a causal mask, so action k sees only actions 1 to k.
- SmolVLA alternates cross-attention layers (actions query the VLM features) with self-attention layers (actions attend to actions), and takes features from only the first half of the VLM's layers to save compute. π0 runs the action expert as a second set of weights in the same transformer stack, sharing attention with the VLM tokens.

### 5.3 Time and noisy-action embedding

Each noisy action (a 32-number padded vector) is linearly projected to the expert's width. The time t becomes a sinusoidal vector, the same trick as positional encodings in transformers, with periods from 0.004 to 4.0. The two are concatenated and mixed by a small MLP, so every action token knows both its current noisy value and how far along the flow it is. Without t, the network cannot tell "rough draft, be bold" from "nearly done, be careful".

### 5.4 What conditioning does to the modes

The observation decides which modes exist; the noise decides which one you get. If the bowl is on the left, p(A | o) has no right-reaching mode at all, and every noise sample goes left. Multimodality only appears where the observation genuinely leaves the choice open. A practical test of a well-conditioned policy: sample 20 chunks from one observation with different noise and plot them. You should see one tight bundle per real strategy, not a fan of random motions.

### 5.5 Why the gradients matter for the VLM

In SmolVLA and π0, the flow matching loss is the only training signal, and it flows back through the attention into the VLM. That is how the VLM learns robot-relevant visual features, and also how it can lose some of its web-scale knowledge. Physical Intelligence's "knowledge insulation" work (2025) addresses this by training the VLM on discrete action tokens and stopping the action expert's gradients from reaching it. For your camera-robustness project, the key fact is the dependency direction: a perception error enters through o and the flow faithfully turns it into a confident, wrong chunk.

### 5.6 Classifier-free guidance, and why VLAs mostly skip it

Image flow models often train with the condition randomly dropped and, at sampling time, push the velocity away from the unconditional one to follow the prompt harder. Standard SmolVLA and π0 do not do this: one forward pass per step is precious at 10 to 50 Hz control, and the observation is a strong enough condition. It is a valid research knob if you ever want a policy to follow the language instruction more strictly.

## Chapter 6. Sampling in depth: steps, solvers, latency and smooth hand-offs

On a real robot, sampling is a control problem as much as a maths problem: the chunk must be good, it must arrive in time, and it must join smoothly onto the chunk the robot is already executing. Flow VLAs get the first two from straight paths and caching, and the third from techniques like real-time chunking.

### 6.1 How many steps?

The step count N trades accuracy for latency. Fewer steps means bigger Euler jumps, which cut corners on the curved parts of the flow. In practice:

| Steps N | What tends to happen |
| --- | --- |
| 1 | Lands near the average of the modes the flow has not yet separated: back toward the mug problem, blurry chunks |
| 3 to 5 | Usually usable; some loss of fine detail such as exact gripper timing |
| 10 (SmolVLA, π0 default) | Standard trade-off; near the quality of many more steps on most tasks |
| 20 to 50 | Small gains at best; mostly wasted compute |

The 1-step failure is a good interview point. The first Euler step from t = 1 moves along v(ε, 1), which at pure noise is the average over all modes. One giant step along it lands between modes. Multiple steps let the field change direction once the sample has picked a side.

### 6.2 Better solvers

Euler uses one velocity per step. Heun's method (second-order) evaluates the velocity at the start and at a trial end point, then averages them. It costs 2 NFEs per step but is much more accurate per step, so 5 Heun steps (10 NFEs) can beat 10 Euler steps on curved flows. Because the flows here are nearly straight, most VLAs stay with Euler for simplicity. If you ever need to cut latency, try fewer Heun steps before anything fancier.

### 6.3 The latency budget

SmolVLA and π0 run the VLM once per chunk, then the action expert N times on cached features. For π0 at 50 Hz control with 50-step chunks, one chunk covers 1 second of motion. If computing a chunk takes 100 ms, the robot must either stop and wait, or keep moving and accept that the next chunk was planned from a stale observation. Three levers, from simplest to most involved:

1. **Execute only part of each chunk.** Run n\_action\_steps actions (say 10 to 25 of 50) and replan. Smaller means more reactive but more inference.
2. **Asynchronous inference.** Compute the next chunk in the background while the current one executes. The SmolVLA paper introduced this for LeRobot; it removes idle pauses but creates a hand-off problem.
3. **Fewer or cheaper steps.** Fewer Euler steps, a smaller expert, or a distilled one-step model (6.6).

### 6.4 The hand-off problem

Two consecutive chunks are two independent samples. Near a mode boundary, chunk k may go left of the mug and chunk k + 1 go right. Switching mid-motion makes the robot jerk or freeze between the two. Diffusion Policy's answer was temporal ensembling (averaging overlapping chunks), but averaging two modes is exactly the failure generative models exist to avoid.

### 6.5 Real-time chunking: inpainting with the flow

Real-time chunking (RTC, Black, Galliker and Levine, 2025) uses the flow itself to stitch chunks. While the robot executes the end of chunk k, the policy generates chunk k + 1. The first few actions of the new chunk will be executed before it is ready (the inference delay), so they are already fixed: they must equal what chunk k says.

RTC treats this as inpainting. At each flow step it forms the denoised guess Â = x − t·v (Chapter 3, Step 4), measures how far Â's first actions are from the fixed ones, and adds a guidance term to the velocity that pulls them together. Actions further into the overlap get a decaying weight, so the new chunk smoothly takes over. No retraining is needed: it works on any flow (or diffusion) policy at inference time. It needs extra backward passes per step, so it costs some compute.

LeRobot now ships an RTC implementation that SmolVLA's Euler sampler can call (the rtc\_processor and prefix\_attention\_schedule options in the policy code). If your project ever moves from simulation to a real arm, this is the first sampling feature to switch on.

### 6.6 One-step and few-step flows

An active research line asks: can you get flow-matching quality in 1 or 2 steps? The main families:

- **Reflow and distillation.** Generate (noise, action) pairs with the 10-step teacher and train a student to jump directly. Straighter flows make this easier.
- **Consistency and shortcut models.** Train the network to also predict where a big jump lands, by making a jump of size 2d agree with two jumps of size d. Shortcut models (Frans et al., 2024) add the step size d as an extra input.
- **MeanFlow (2025).** Learn the average velocity over an interval instead of the instantaneous one, so a single step can be exact on curved flows.

None of these is in standard SmolVLA. They are where you would look if a robot needs a chunk in under 10 ms.

## Chapter 7. Build one: a complete toy flow matching policy

This 120-line script trains a flow matching policy and an MSE regression policy on the same bimodal task, then measures how often each crashes. On a laptop CPU it runs in about 30 seconds. Running it and changing it is the fastest way to turn this tutorial into muscle memory.

**The task.** A 2D robot must move from (0, 0) to a goal at (1, g), where the goal height g is the observation. An obstacle of radius 0.2 sits at (0.5, 0). Half the demos bulge over it, half under it. Each action chunk is 16 waypoints, so 16 × 2 = 32 numbers. The action expert is a small MLP instead of a transformer, but the training step, the time sampling, the time embedding and the sampler are the same as SmolVLA's.

```python
"""Toy flow matching policy vs. MSE regression on a bimodal "go around the obstacle" task.

Observation o: the goal height g in [-1, 1].
Action chunk: H = 16 waypoints (x, y) from start (0, 0) to goal (1, g).
An obstacle sits at (0.5, 0). Demos pass it ABOVE or BELOW, 50/50.
"""
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
H, D = 16, 2                    # chunk length, action dimension
OBST, RADIUS = torch.tensor([0.5, 0.0]), 0.2


def make_demos(n):
    g = torch.rand(n, 1) * 2 - 1                         # observation: goal height
    side = torch.randint(0, 2, (n, 1)).float() * 2 - 1   # +1 above, -1 below (the mode)
    s = torch.linspace(0, 1, H)                          # progress along the path
    x = s.expand(n, H)
    y = g * s + side * 0.45 * torch.sin(math.pi * s)     # bulge around the obstacle
    y = y + 0.02 * torch.randn(n, H)                     # operator jitter
    return g, torch.stack([x, y], dim=-1)                # (n, 1), (n, H, D)


def time_embedding(t, dim=32):
    """Sinusoidal embedding of t in [0, 1], like SmolVLA's (periods 0.004 to 4)."""
    half = dim // 2
    periods = 0.004 * (4.0 / 0.004) ** torch.linspace(0, 1, half)
    ang = 2 * math.pi * t / periods
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class ActionExpert(nn.Module):
    """v_theta(x_t, t, o): a small MLP standing in for SmolVLA's transformer expert."""

    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(H * D + 32 + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, H * D),
        )

    def forward(self, x_t, t, obs):
        inp = torch.cat([x_t.flatten(1), time_embedding(t), obs], dim=-1)
        return self.net(inp).view(-1, H, D)


def sample_time(n):
    """SmolVLA / pi0 time sampling, LeRobot convention (t = 1 is noise)."""
    b = torch.distributions.Beta(1.5, 1.0).sample((n, 1))
    return b * 0.999 + 0.001


def train_flow(model, steps=4000, batch=256):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(steps):
        obs, actions = make_demos(batch)
        noise = torch.randn_like(actions)                # epsilon
        t = sample_time(batch)
        tt = t[:, :, None]
        x_t = tt * noise + (1 - tt) * actions            # point on the straight line
        target = noise - actions                         # its velocity
        loss = ((model(x_t, t, obs) - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0:
            print(f"flow step {step:5d}  loss {loss.item():.4f}")


@torch.no_grad()
def sample_flow(model, obs, num_steps=10):
    x = torch.randn(obs.shape[0], H, D)                 # start from noise at t = 1
    dt = -1.0 / num_steps
    for k in range(num_steps):
        t = torch.full((obs.shape[0], 1), 1.0 + k * dt)
        x = x + dt * model(x, t, obs)                    # Euler step toward t = 0
    return x


def train_regression(model, steps=4000, batch=256):
    """Baseline: predict the chunk directly with MSE (x_t and t are fed as zeros)."""
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(steps):
        obs, actions = make_demos(batch)
        zeros = torch.zeros_like(actions)
        pred = model(zeros, torch.zeros(batch, 1), obs)
        loss = ((pred - actions) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()


def collision_rate(chunks):
    dist = (chunks - OBST).norm(dim=-1)                  # (n, H)
    return (dist.min(dim=1).values < RADIUS).float().mean().item()


if __name__ == "__main__":
    flow, reg = ActionExpert(), ActionExpert()
    train_flow(flow)
    train_regression(reg)

    obs = torch.full((500, 1), 0.0)                      # same scene, 500 rollouts
    reg_chunks = reg(torch.zeros(500, H, D), torch.zeros(500, 1), obs).detach()
    print(f"regression collision rate: {collision_rate(reg_chunks):.0%}")
    for n in (1, 2, 5, 10):
        chunks = sample_flow(flow, obs, num_steps=n)
        above = (chunks[:, H // 2, 1] > 0).float().mean().item()
        print(f"flow, {n:2d} steps: collision rate {collision_rate(chunks):.0%}, "
              f"went above {above:.0%}")
```

**What it printed** (seed 0, PyTorch on CPU, 4,000 training steps each, 500 rollouts from the scene g = 0):

| Policy | Collision rate | Went above the obstacle |
| --- | --- | --- |
| MSE regression | 100% | Never: always through the middle |
| Flow matching, 1 step | 100% | 57% |
| Flow matching, 2 steps | 31% | 49% |
| Flow matching, 5 steps | 10% | 53% |
| Flow matching, 10 steps | 5% | 53% |

Read this table slowly; it contains most of the tutorial. Regression averages over and under into a straight line through the obstacle (Chapter 1). Flow matching with 10 steps picks a side about half the time each way and almost never crashes (Chapter 3). With 1 step it collapses back toward the average, because the first velocity at pure noise is the average over both modes (Chapter 6.1). A copy of the script is in the project files as flow-matching/toy\_flow\_policy.py.

### Exercises that build expertise

1. **Plot it.** Draw 50 sampled chunks for g = 0 and for g = 0.8. You should see two bundles, one over and one under.
2. **Watch the decision.** Store x after every Euler step and plot the denoised guess Â = x − t·v. Find the step at which each sample commits to a side.
3. **Break the time sampling.** Replace sample\_time with uniform t, then with a Beta that favours clean actions. Compare collision rates at 5 steps.
4. **Swap the target.** Train the network to predict A directly, convert with v = (x − Â) / t at sampling time, and compare.
5. **Make it unimodal.** Set side to always +1. Regression should now match flow matching, which tells you when a generative head is not worth it.
6. **Blind the policy.** Feed zeros instead of obs. Samples now ignore the goal height: a toy version of your camera-shift failure.

## Chapter 8. Practical recipe and debugging for robot data

Most flow-policy failures on real robots come from data handling and conditioning, not from the flow maths. Check the inputs and the conventions before you touch the sampler.

### 8.1 Recipe: decisions to make before training

| Decision | Sensible default | What goes wrong if you get it wrong |
| --- | --- | --- |
| Action space | What the controller expects: joint positions, or end-effector deltas (LIBERO) | Absolute targets in a delta controller, or the reverse, send the arm flying |
| Normalisation | Per-dimension mean-std (LeRobot) or quantiles (openpi), stats from training data only | Tiny-range dimensions are drowned in noise; outliers squash everything else |
| Chunk length H | About 1 s of motion: 50 at 50 Hz, shorter at low control rates | Too short loses multimodal structure; too long makes chunks stale before execution ends |
| Executed steps per chunk | 10 to 25 of 50, or all 50 with RTC | Too many: slow to react; too few: more mode switching between chunks |
| Padding | Pad to the model's max action dimension (32 in SmolVLA) and drop padded dims after sampling | Loss on padded zeros is easy and hides poor fit on the real dimensions |
| Gripper | Keep it as a continuous dimension; threshold at execution if the hardware is binary | Separate classification heads break the joint modelling of the chunk |
| Steps and time sampling | 10 Euler steps, Beta(1.5, 1) | Changing them while comparing other ideas confounds your results |

### 8.2 Reading the loss

The flow matching loss never goes to zero, even for a perfect model, because part of the target ε − A is unpredictable. At high noise the model cannot know which mode or which details the demo had. At very small t the noise is scaled down by t inside x\_t, so once t is smaller than the natural jitter in the demos, ε can no longer be read off x\_t. A plateau is normal and is not a sign of underfitting.

Here is the loss of the trained Chapter 7 model, measured at fixed times on 20,000 fresh demos:

| t | 0.01 | 0.05 | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Loss | 0.90 | 0.28 | 0.06 | 0.01 | 0.04 | 0.08 | 0.07 | 0.06 |

The most useful diagnostic is the **loss split by time**. Bucket validation loss by t (for example 10 buckets) and plot it:

- A spike at tiny t is expected and mostly harmless: the Beta sampler rarely trains there, and the last Euler step starts from t = 0.1, where the loss is already low.
- The level at middle and high t reflects the unresolved mode choice. If validation loss in that range rises while training loss falls, the model is overfitting the mode choice to training scenes. Add data or augmentation, not epochs.
- If the loss is high everywhere, including the usually easy range around t = 0.1 to 0.3, the model cannot even polish nearly clean chunks. Suspect normalisation, wrong action indices, or a model that is too small.

And once more from Part I: lower loss does not mean higher success. Always evaluate in the simulator.

### 8.3 Symptom to cause

| Symptom in rollouts | Likely cause | First check |
| --- | --- | --- |
| Smooth, confident motion to the wrong place | Conditioning: the observation features are wrong or ignored | Sample 20 chunks per scene and vary the scene. If chunks do not change with the scene, the expert ignores o |
| Hesitation, freezing, oscillating between two routes | Mode switching between consecutive chunks | Execute more of each chunk, or use RTC |
| Jerky, noisy actions within a chunk | Too few steps, wrong time direction, or un-normalisation missing | Try 20 steps; print min and max of sampled actions in raw units |
| Gripper half-closed, objects slip | Averaging behaviour: 1 to 2 steps, or regression-like collapse | Histogram the sampled gripper values: two peaks is healthy, one middle peak is not |
| Actions blow up to huge values | Convention mismatch (sign of v or direction of t) | Run the sampler on a training batch and compare with the demo |
| Works in training scenes, fails on small changes | Memorising demos, the finite-data optimum of Chapter 3 | Check diversity of samples on held-out scenes; add data or augmentation |

### 8.4 Three probes every expert runs

1. **Diversity probe.** Fix one observation, sample 20 to 50 chunks with different noise, and plot them. Count the bundles. This shows the modes the policy believes in.
2. **Denoised-guess probe.** At every sampling step, compute Â = x − t·v and plot it. You can see when the policy commits, and whether it commits to something sensible early or flails until the last step.
3. **Counterfactual probe.** Feed a perturbed observation (shifted camera, a different instruction) and compare the bundles. For your project this is the most direct way to show that a camera shift moves the modes, and that your fix moves them back.

## Chapter 9. Where flow matching sits among today's robot policies

There are three ways to output actions from a large robot model: regress them, generate them as discrete tokens like text, or generate them continuously with diffusion or flow matching. Since π0 (late 2024), a flow matching action expert attached to a VLM has become the most common design for open VLAs, but tokenized actions remain a strong rival.

| Model | Year | Action head | One-line takeaway |
| --- | --- | --- | --- |
| [Diffusion Policy](https://arxiv.org/abs/2303.04137) | 2023 | Diffusion (predicts noise), no VLM | Showed generative heads beat regression on multimodal manipulation |
| [Octo](https://arxiv.org/abs/2405.12213) | 2024 | Small diffusion head on a transformer | Early open generalist policy; diffusion on top of a modest backbone |
| [OpenVLA](https://arxiv.org/abs/2406.09246) | 2024 | Discrete tokens: each action dimension binned into 256 tokens | Language-model style; simple, but slow and coarse for high-rate control |
| [RDT-1B](https://arxiv.org/abs/2410.07864) | 2024 | Diffusion transformer | Large diffusion policy for bimanual manipulation |
| [π0](https://arxiv.org/abs/2410.24164) | 2024 | Flow matching action expert on PaliGemma | Set the template: VLM prefix, flow expert suffix, 50-step chunks, 10 Euler steps |
| [FAST / π0-FAST](https://arxiv.org/abs/2501.09747) | 2025 | Compressed discrete tokens (DCT + byte-pair encoding) | Made tokenized actions competitive; trains faster, decodes slower than flow |
| [GR00T N1](https://arxiv.org/abs/2503.14734) | 2025 | Flow matching diffusion transformer under a VLM | NVIDIA's humanoid model uses the same recipe |
| [π0.5](https://arxiv.org/abs/2504.16054) | 2025 | Flow matching expert, co-trained with discrete tokens | Better open-world generalisation from mixed web, robot and high-level data |
| [Knowledge insulation](https://arxiv.org/abs/2505.23705) | 2025 | VLM trained on tokens, flow expert with gradients stopped | Keeps VLM knowledge intact and trains faster, keeps fast flow inference |
| [SmolVLA](https://arxiv.org/abs/2506.01844) | 2025 | Flow matching expert on SmolVLM, about 450M total | The π0 recipe at a size you can train on one GPU; your project's model |

### 9.1 Flow matching versus diffusion, at expert depth

Part I's table gave the headline. The deeper truth is that flow matching with a straight path and diffusion are close relatives: a diffusion model with a particular noise schedule, rewritten as a deterministic ODE, is a flow with curved conditional paths, and the noise, clean-action and velocity predictions convert into each other (Chapter 4.2). The practical differences in VLAs come from the defaults: straight paths, velocity targets, few-step Euler and no noise schedule to tune. That is why papers sometimes call SmolVLA's head "diffusion" loosely; an expert can explain exactly what is the same and what differs.

### 9.2 Flow matching versus tokenized actions

|  | Flow matching expert | Discrete action tokens (OpenVLA, FAST) |
| --- | --- | --- |
| Output | Continuous chunk in one shot, refined over about 10 passes | Tokens one at a time, like text |
| Multimodality | Through the noise and the learned flow | Through sampling the next-token distribution |
| Inference speed | Fast: 10 passes of a small expert | Slower: one pass per token, many tokens per chunk |
| Training speed | Slower to converge from scratch | Faster; reuses the language model's machinery |
| Effect on the VLM | Gradients from a new head can disturb pretrained knowledge | Fits the VLM's native training objective |

The 2025 trend is to combine them: tokens to train the backbone, a flow expert to act fast.

### 9.3 Open questions in the field

- **Fewer steps without quality loss:** shortcut models, MeanFlow and distillation for 1 to 2 step robot control.
- **Smooth real-time execution:** RTC and its training-time variants for asynchronous, low-latency control.
- **Robustness of the conditioning:** the flow is only as good as the features it is conditioned on, which is exactly the gap your camera-robustness project targets.

## Chapter 10. Expert self-test

If you can answer these without opening the answers, you can hold your own with a researcher who works on flow policies. Say each answer out loud in under a minute.

- 1\. Write the conditional flow matching loss in LeRobot's convention, and say what each term is.

  E over t, A, ε of ‖v\_θ(x\_t, t, o) − (ε − A)‖², with x\_t = tε + (1 − t)A, t from the shifted Beta, ε standard Gaussian, A a normalised demo chunk, o the observation.
- 2\. Why does regressing onto per-example velocities learn the right field, when each line belongs to one demo?

  The CFM loss equals the true flow matching loss plus a constant. The network can only depend on x\_t, so it learns E\[ε − A | x\_t, o\], which is exactly the marginal velocity whose flow carries noise onto the data.
- 3\. Given a noisy chunk x at time t and the predicted velocity v, what is the model's current guess of the clean chunk?

  Â = x − t·v. It is used for real-time chunking guidance and for debugging when the policy commits to a mode.
- 4\. Why does 1-step sampling fail on multimodal data, and why do 10 steps work?

  At pure noise the velocity is the average over all modes, so one full step lands between them. With several steps, the sample drifts to one side early, and later velocities, which are now conditioned on that side, commit to it. Straight paths keep the needed step count low.
- 5\. Why do π0 and SmolVLA sample training times from a Beta that favours the noisy end?

  The hard decision, which mode to pursue given the observation, is made at high noise. The clean end only polishes details. Oversampling the noisy end spends training where it matters for actions.
- 6\. Conditional paths are straight. Are the sampling trajectories straight? Why or why not?

  No. Lines from different demos cross, the network averages their velocities at crossings, and ODE trajectories cannot cross, so they curve away. Reflow or minibatch optimal transport can straighten them.
- 7\. Why can the VLM run once per chunk while the action expert runs 10 times?

  The attention mask stops image, text and state tokens from attending to the noisy actions, so their keys and values do not depend on t or x\_t. They are cached and reused for every flow step.
- 8\. Your robot hesitates and alternates between two routes. What is happening and what do you try?

  Consecutive chunks sample different modes. Execute more of each chunk before replanning, or use real-time chunking to make the new chunk agree with the actions already committed. Do not average chunks, that recreates the mode-averaging failure.
- 9\. The validation loss plateaus at a clearly non-zero value. Is the model broken?

  No. Part of the target is unpredictable: the mode choice at high noise and the noise itself at very small t. Split the loss by t, compare against a baseline, and judge by simulator success, not by the loss value.
- 10\. A camera shift makes SmolVLA fail. Is the flow matching head to blame?

  Usually not. The flow faithfully transports noise to a good chunk for the scene the features describe. If the features describe the wrong scene, the chunk is confidently wrong. Fix the perception and conditioning, which is what your project does. A counterfactual diversity probe shows it directly.
- 11\. How are flow matching and diffusion related, and what changes in practice?

  Both learn to transport Gaussian noise onto data, and a diffusion model run as an ODE is a flow with curved paths set by its noise schedule; noise, clean-data and velocity predictions convert into each other. In practice flow VLAs use straight paths, a velocity target and about 10 Euler steps, with no schedule to tune.
- 12\. When would you not use a flow matching head?

  When demos are unimodal (one scripted demonstrator), regression is simpler and as good. When you want to train the backbone fast with language-model tooling, tokens like FAST are attractive, and modern systems often combine both.

## Part II glossary

| Term | Meaning in one line |
| --- | --- |
| Action chunk | A block of future actions predicted at once; 50 × 7 for LIBERO |
| Action expert | The small transformer that predicts the velocity, attached to the VLM |
| Conditional velocity | ε − A: the velocity along one example's straight line |
| Marginal velocity | E\[ε − A given x\_t and o\]: the field the network learns |
| CFM loss | Squared error between predicted velocity and conditional velocity |
| Probability path | How the noise cloud's shape changes over time t |
| Flow map | The deterministic function from a starting noise to a final chunk |
| Euler step | x ← x − Δt·v; one network call |
| NFE | Number of function evaluations: network calls per chunk |
| Denoised guess | Â = x − t·v; the model's current estimate of the clean chunk |
| Mode | One distinct good strategy, for example left of the mug |
| Rectified flow, reflow | Straight-path flow matching; retraining on generated pairs to straighten it further |
| OT-CFM | Pairing noise with nearby data in a batch to get straighter flows |
| RTC | Real-time chunking: inpainting the next chunk so it joins the executing one smoothly |
| Prefix, suffix | VLM tokens (image, text, state) and action tokens in the shared attention sequence |

## Part II sources

Opened for this part, as of Dec 14, 2026:

- [LeRobot SmolVLA code](https://github.com/huggingface/lerobot/tree/main/src/lerobot/policies/smolvla): training step, Beta(1.5, 1) time sampling, sinusoidal time embedding, 10 Euler steps, causal action mask, MEAN\_STD action normalisation
- [LeRobot RTC code](https://github.com/huggingface/lerobot/tree/main/src/lerobot/policies/rtc): real-time chunking for flow policies
- [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339) (Black, Galliker, Levine, 2025)
- [Knowledge Insulating Vision-Language-Action Models](https://arxiv.org/abs/2505.23705) (Driess et al., 2025)
- [GR00T N1](https://arxiv.org/abs/2503.14734) (NVIDIA, 2025)
- [One Step Diffusion via Shortcut Models](https://arxiv.org/abs/2410.12557) (Frans et al., 2024)
- [Mean Flows for One-step Generative Modeling](https://arxiv.org/abs/2505.13447) (2025)

Foundational papers, cited from the literature rather than re-read for this part:

- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (Lipman et al., 2022): the CFM theorem of Chapter 3
- [Flow Straight and Fast: Rectified Flow](https://arxiv.org/abs/2209.03003) (Liu et al., 2022): straight paths and reflow
- [Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport](https://arxiv.org/abs/2302.00482) (Tong et al., 2023): OT-CFM
- [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) (Lipman et al., 2024): the best single reference if you want to go deeper
- [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206) (Esser et al., 2024): logit-normal time sampling
- π0, π0.5, FAST, SmolVLA, Diffusion Policy, Octo, OpenVLA and RDT-1B: linked in Chapter 9's table
