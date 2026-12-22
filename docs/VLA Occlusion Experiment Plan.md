# Occlusion experiment plan

A plan for testing, and then improving, how the policy copes with parts of the scene being hidden.
Steps 1 and 2 are built and run by `scripts/occlusion.sh`; see "What was built" at the end.
Step 3 and the visibility analysis are not built.

## Questions

1. How much does success drop when part of a camera image is hidden, and does it matter what is
   hidden (the target object or empty table) and in which camera?
2. Can training with random occlusion make the policy more robust, without costing clean success?
3. Does that robustness carry over to occlusion types it never saw in training, such as a real
   3D object blocking the view?

## One limit to keep in mind

SmolVLA sees only the current frame (`n_obs_steps = 1` in LeRobot's `configuration_smolvla.py`).
It has no memory: if the target is hidden, the policy can't recall where it was a moment ago. So:

| Situation | Can training help? |
| --- | --- |
| Part of an image hidden | Yes, with augmentation |
| One camera blocked, the other clear | Yes; Run C is the extreme case of this |
| Target hidden in both cameras for a long time | No; that needs memory, a different architecture |

## Step 1: measure the problem (evaluation only)

Add an occluder to the camera images at evaluation time, the same way `src/vla_robust/eval/blackout.py`
replaces a camera with black. Run it on the clean LIBERO-Spatial scenes (10 tasks × 20 episodes,
about 13 min per condition), so the occlusion is the only change.

| Factor | Levels |
| --- | --- |
| Size | 10%, 25%, 40% of the image |
| Where | random position, or on the target object |
| Camera | scene, wrist |
| When | whole episode, or only part of it (for example while reaching) |

- **On the target** is the most informative condition; a random patch often covers empty table.
  The simulator knows each object's 3D position and the camera parameters, so the target can be
  projected into the image and covered exactly.
- **Same occluder for every model:** draw it from a seed fixed per episode, so models can be
  compared scene by scene (paired test).
- **Models:** Run A, Run B and Run C, plus Run D once it exists.

What to look for: how fast success falls as the occluder grows; whether covering the target is much
worse than a random patch; whether Run C, which can act from either camera, handles single-camera
occlusion best; whether wrist occlusion is Run B's weak spot, as the blackout test suggests.

If success hardly drops, that is a result in itself, and Step 2 may not be needed.

## Step 2: one fix (Run D)

Run C's recipe plus random occlusion patches during training, on the scene camera and possibly the
wrist camera. This lies between "no occlusion" and Run C's "whole camera black". It needs one more
step in `src/vla_robust/augment/wrapper.py` and new settings in a copy of Run C's config, so that
`diff` of the two configs shows the whole experiment.

## Step 3: test on occlusion not seen in training

Training on grey rectangles and testing on grey rectangles only shows that the model learned that
exact pattern. The test that matters uses occluders Run D never saw:

- **A different look:** textured patches or cut-outs of real objects instead of flat rectangles.
- **A real 3D occluder in the simulator:** for example a box or pole between the scene camera and the
  table that blocks the view but collides with nothing. It brings depth, shadows and lighting that
  2D patches lack. LIBERO builds its scenes from XML, so the object has to be added before the
  simulation starts. This is the largest piece of work in the plan, probably a day or two.

If Run D beats Run C on the 3D occluder, 2D occlusion training carries over to physical occlusion.

## Optional: natural occlusion already in the data

The robot arm often hides the target from the scene camera by itself. The simulator can render object
masks, so for each episode you can compute the fraction of time the target was visible in each
camera, then plot success against visibility for the existing evaluations. No training, real
occlusion, and a link from failures to a cause.

## How to judge the results

- **Write predictions down before running.** Example: Run D beats Run C on partial occlusion, ties on
  full blackout, and keeps clean success within about 2 points.
- **Paired McNemar test per condition**, using `scripts/compare_evals.py`.
- **A curve of success against occluder size** for each model; it says more than any single number.
- **Clean success as a check:** a fix that lowers it is a trade-off, not a win.
- **Two training seeds for Run D** if time allows. Occlusion effects may be smaller than the camera
  effect, and one seed can't separate them from training luck.

## Effort

| Part | Time |
| --- | --- |
| 2D occlusion test (evaluation only) | mostly code, then about 2 h of evaluation per model |
| Run D | about 4.5 h of training, plus evaluation |
| 3D occluder | a day or two; the biggest unknown |
| Visibility analysis | half a day; no GPU |

## Order

1. Step 1 with the on-target occluder, on Runs A, B and C. Its results decide whether Run D is
   worth training.
2. Run D, judged mainly on the held-out 3D occluder.
3. Memory-based policies are out of scope for this project.

## What was built (2026-12-22)

One command runs Steps 1 and 2 and writes the results:

```bash
bash scripts/occlusion.sh start     # about 10-12 h, in the background
bash scripts/occlusion.sh status
bash scripts/occlusion.sh results   # results/occlusion.md and results/figures/occlusion_success.png
```

**The test** (`src/vla_robust/eval/occlusion.py`). A square is drawn into one camera image, inside
the simulator process, on the 200 clean episodes of `bash scripts/eval.sh --bench clean`. It is
placed once per episode, after the scene settles, and then stays put, like a real obstacle.
Its place and look depend only on the task and start state, never on the model, so every
comparison is paired, including the one with the clean test (the same episodes without a square).

| Condition | Camera | Where | Side of the square | Look |
| --- | --- | --- | --- | --- |
| `target_small` | scene | on the target bowl | 15% of the image side | gray |
| `target_medium` | scene | on the target bowl | 25% | gray |
| `target_large` | scene | on the target bowl | 35% | gray |
| `random_medium` | scene | random | 25% | gray |
| `mosaic_medium` | scene | on the target bowl | 25% | colored tiles, never used in training |
| `wrist_medium` | wrist | random | 25% | gray |

"On the target bowl" projects the bowl's 3D position into the image with the camera's parameters.
Checked on the start frames of all 10 tasks: the 25% and 35% squares hide all of the bowl, the
15% square 62-96% of it (83% on average).

**Run D** (`configs/runs/run_d_occlusion.yaml`): Run C, plus one flat random-color rectangle over
part of each visible camera image in 25% of training samples, covering 2-16% of the image
(`src/vla_robust/augment/occlusion.py`).

**Also run for Run D:** the clean test, the camera test and both camera blackouts, to check that it
keeps what Runs B and C gained.

**Not built:** the 3D occluder (Step 3), the visibility analysis and a second training seed.
The mosaic condition is the only test on an occluder look Run D has not trained on.

### Predictions, written before any result

1. A square on the bowl hurts more than one at a random place, for every model.
2. Run A, which has only ever seen full scene images, loses at least 15 points with the 25% square
   on the bowl. Runs B and C lose less, because they learned to act from the wrist camera alone
   (Run B kept 91.8% with the scene camera black).
3. The wrist square hurts Run B more than Run C, because Run B depends on its wrist camera.
4. Run D beats Run C on the wrist square and the small scene square, and ties on the others.
   Its clean success stays within about 2 points of Run C's.
5. Every model loses more with the mosaic than with the gray square of the same size; the gap is
   largest for Run D, which only trained on flat colors.
