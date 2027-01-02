# sole2

Perceptive walking for the Unitree G1 (29 joints, Livox MID-360, RealSense D435i), after the paper
*SOLE Searching: Simulated Foot Drops for Perceptive Humanoid Locomotion*
([arXiv 2612.01397](https://arxiv.org/pdf/2612.01397), [project page](https://genrobo.github.io/SOLE/)).
This is an independent implementation from the text of the paper: in December 2026 the project page linked no code.
Walking is trained with [mjlab](https://github.com/mujocolab/mjlab) 1.6.2 (MuJoCo Warp).

> **All results below are from simulation. The policy has not walked on a real robot yet.**

> **Branch `ledges`:** everything of `model-based`, and training for steps up of 50 to 60 cm, on which the PPO policy of the
> release v0.1 mostly fails. See [A policy for higher steps](#a-policy-for-higher-steps).
>
> **Branch `stones`:** everything of `ledges`, and an attempt to get better on sparse footholds. A specialist did, but one policy for
> everything did not get enough of it, so **the best policy is still the one of the release v0.2**. See
> [Sparse footholds](#sparse-footholds-a-specialist-but-no-better-policy) and [Where this stands](#where-this-stands).

한국어: [README.ko.md](README.ko.md)

The idea: *before* any policy is trained, a single simulated foot is dropped onto the terrain millions of
times to learn whether a step at a given place would hold. This foothold score is then used twice, by the
encoder that turns sensor data into a map and by the walking policy.

```
8 million foot drops ──> foothold score model ──┬──> encoder: LiDAR + depth ──> map of heights and footholds
                                                └──> walking: bad steps are penalized or end the episode
                                                                 │
                       fine-tuning with the encoder in the loop ──> evaluation ──> robot (deploy/)
```

## Installation

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e . onnx onnxruntime pytest ruff
```

The defaults fit a GPU with 16 GB (RTX 5080). Trained networks and logs go to `outputs/`, which is **not part
of this repository**: download them (next section) or start with steps 1 to 4 below. Tests that need trained
files are skipped until then.

## Trained policies

The [release v0.1](https://github.com/jkw0701/sole2/releases/tag/v0.1) holds the trained networks. **They have only
walked in simulation, never on a real robot.**

| File | Content |
|---|---|
| `robot_model.tar.gz` | Policy of the model-based trainer (the paper's way), encoder and settings, ready to run; walks ahead only |
| `robot_ppo.tar.gz` | The same for the PPO policy, which also walks sideways and backwards |
| `model_based_26000.pt`, `ppo_22000.pt`, `encoder.pt` | Checkpoints of both policies and of the encoder, for steps 4 to 6 below |

The policy for higher steps is in the [release v0.2](https://github.com/jkw0701/sole2/releases/tag/v0.2), and has only walked in simulation too:

| File | Content |
|---|---|
| `robot_high_steps.tar.gz` | The policy with the same encoder and settings, ready to run; walks in all directions |
| `high_steps_27000.pt` | Its checkpoint; the encoder's is `encoder.pt` of v0.1 |

Its training starts from `ppo_22000.pt` of v0.1. The specialist is not published.

To let one walk, from the folder of the repository:

```bash
mkdir -p outputs && curl -L https://github.com/jkw0701/sole2/releases/download/v0.1/robot_model.tar.gz | tar xz -C outputs
.venv/bin/python scripts/sim2sim.py outputs/robot_model --kinds stairs_up,stones,gaps --levels 5 --film walk.mp4
```

And up a high step:

```bash
mkdir -p outputs && curl -L https://github.com/jkw0701/sole2/releases/download/v0.2/robot_high_steps.tar.gz | tar xz -C outputs
.venv/bin/python scripts/sim2sim.py outputs/robot_high_steps --kinds ledges --levels 9 --film climb.mp4
```

Load `.pt` files only from sources you trust: like all PyTorch checkpoints they can run code.

## Training and evaluation

| Step | Command | Time (RTX 5080) |
|---|---|---|
| 1. Foothold score | `python scripts/train_labels.py` | 8 min |
| 2. Encoder | `python scripts/train_encoder.py NAME --walks 16` | 1 h 40 min |
| 3. Walking, with imitated map errors | `python scripts/train.py NAME` | 4 h |
| 4. Fine-tuning with the real encoder | `python scripts/train.py NAME --encoder E.pt --resume P.pt --envs 2048 --iterations 14200` | 1 h 40 min |
|  | Mean of the last policies: `python scripts/average.py P.pt outputs/runs/NAME/model_*.pt` (list the ones you want) | 5 s |
|  | Walking sideways and backwards: `python scripts/train.py NAME --resume P.pt --hold P.pt --iterations 20500` | 2 h 40 min |
|  | Fine-tuning of that policy: add `--encoder E.pt --envs 2048 --iterations 22500`, then average again | 2 h |
|  | Higher steps up, first a specialist: `python scripts/train.py CLIMBER --only-ledges --resume P.pt --iterations 25000` | 1 h 5 min |
|  | Then one policy for everything: `python scripts/train.py NAME --ledges CLIMBER.pt --hold P.pt --resume P.pt --iterations 27000`, then average | 2 h 25 min |
|  | Sparse footholds, a specialist: `python scripts/train.py STEPPER --only-stones --resume P.pt --iterations 30000` (`P.pt`: the policy for higher steps), then average | 1 h 5 min |
|  | Then one policy for everything: `python scripts/train.py NAME --stones STEPPER.pt --hold P.pt --resume P.pt --iterations 31000`, then average (not better enough to be adopted) | 1 h 55 min |
| 3 and 4, the paper's way | `python scripts/train_model.py NAME --encoder E.pt --iterations 26000` (walking ahead only) | 6 h 20 min |
| 5. Benchmark: 34 kinds of terrain, 3264 walks | `python scripts/benchmark.py P.pt --encoder E.pt` | 3 min |
|  | Does it stand when told to? 1024 robots: `python scripts/stand.py P.pt --encoder E.pt` (`--walk 3`: stop after walking, `--bare`: without the controller's position hold) | 1 min |
|  | Gait, speed and drift on a flat floor: `python scripts/check_flat.py P.pt` | 1 min |
|  | All directions and speeds, changing sticks: `python scripts/directions.py P.pt --encoder E.pt` | 17 min |
| 6. Export | `python scripts/export.py P.pt outputs/robot --encoder E.pt` | 10 s |
| 7. Other simulators (sim2sim) | `python scripts/sim2sim.py outputs/robot --kinds all --levels 1,3,5,7,9,10 --seeds 2` | 6 min |
|  | The same in Isaac Sim (PhysX): add `--physics isaac` | 8 min |
| 8. The robot's programs in real time | `python scripts/live_test.py outputs/robot --kind stairs_up --level 3` | 30 s |
| 9. Real robot | [deploy/README.md](deploy/README.md) (in Korean) | |

- **Step 4:** `--hold P.pt` keeps walking ahead and standing as policy P does them, while the rest is learned.
- **Step 5:** all robots are identical, as in Tables 2 and 3 of the paper. With `--matched` they differ in motor
  gains, mass and delay, which is the paper's second condition.
- **Step 7** runs **the code of the robot itself** on simulated LiDAR points, depth images and joint readings, in
  ordinary MuJoCo. Training uses MuJoCo Warp, which computes contacts in a similar way, so `--physics isaac` lets
  PhysX move the robot instead; `tests/test_isaac.py` checks that masses, joints, motors and friction agree.
  Isaac Sim 4.5 is expected in `~/isaacsim` or `$ISAACSIM`, and nothing is written there. More options:
  `--flaws 1` (robots that differ a little from the model), `--ways 0,90,180` (ahead, left, back), `--stop 3` (walk
  for 3 s, then stand), `--drive 30` (random sticks for 30 s; `--steer`: only ahead and turning), `--circle 30`,
  `--wait 20`, `--push 100`.
- **Step 8** starts the controller (C++) and the map program as on the robot and talks to them over the robot's own
  message protocol. It runs in an isolated virtual network, so no command can reach a connected robot. `--tour`
  pushes the sticks one after the other and checks that the robot goes there. `--way 180` crosses the terrain backwards
  (90: to the left).
- **Videos:** `python scripts/video.py P.pt out.mp4 --kinds stairs_up,stones --level 5 --encoder E.pt`, or `--film
  out.mp4` in step 7. With `--sensors` the film shows the encoder's map, the depth image and the LiDAR points next to
  the robot.
- **Tests:** `pytest`.

## Results

The final policy (PPO) was trained for 22,000 iterations: 14,200 for walking ahead and the rest mostly for walking sideways and
backwards. **Everything here is measured in simulation.**

### Comparison with the paper (its Table 2)

Same procedure: 34 kinds of terrain × 6 levels × 2 terrains × 8 robots = 3264 walks. A walk succeeds if the robot
covers 3.5 m within 20 s without falling. Success rates in %, mean of 3 repetitions.

| Condition | Set | **Ours** | SOLE (paper) | Heights only (paper) | AME-2 student (paper) |
|---|---|---|---|---|---|
| Identical robots | All 34 kinds | **95.0** | 95.0 | 88.8 | 84.1 |
| Identical robots | HARD: levels 9 and 10 of the 12 foothold-critical kinds | **71.3** | 74.7 | 47.2 | 51.0 |
| Robots that differ | All 34 kinds | **94.9** | 94.2 | 88.1 | - |
| Robots that differ | HARD: levels 9 and 10 of the 12 foothold-critical kinds | **70.7** | 70.1 | 44.5 | - |

| Terrain family (identical robots) | **Ours** | SOLE (paper) | Heights only (paper) |
|---|---|---|---|
| Flat and rough ground | **100.0** | 100.0 | 99.9 |
| Stairs | **98.8** | 97.6 | 96.3 |
| High steps up and down | **79.4** | 89.3 | 87.2 |
| Gaps | **99.0** | 99.7 | 97.7 |
| Obstacles | **97.9** | 97.8 | 94.7 |
| Stepping stones and beams | **90.4** | 85.7 | 67.9 |
| Pallets and mixed terrain | **99.0** | 97.9 | 85.1 |

- Up to level 5 the success rate is 99.4%. On the 13 kinds that were not used for training it is 90.3%.
- The deficit is in the highest steps (levels 9 and 10: 57 to 62 cm up, 78 to 85 cm down), where almost all walks
  fail. They had low priority because they would endanger a real robot.
- The paper reports the mean of four trainings, this is one. The terrain was rebuilt from the paper's Table 11 and
  is not identical. Differences of 1 to 2 points mean little.
- The other methods were not run here. The ablations of the paper's Table 3 were not repeated.

### Other physics engines

The robot's own code, robots that differ a little from the model (`--flaws 1`), the same walks in both engines.
Neither engine was used for training.

| Test | Walks | Success in MuJoCo | Success in Isaac Sim (PhysX) |
|---|---|---|---|
| Ahead, 0.7 m/s, levels 1 to 5 | 102 | 102 | 102 |
| Ahead, 0.7 m/s, levels 7 to 10 | 102 | 94 | 90 |
| Diagonally ahead, 0.4 m/s, levels 1 to 5 | 102 | 100 | 98 |
| Sideways, 0.4 m/s, levels 1 to 5 | 102 | 91 | 94 |
| Diagonally back, 0.4 m/s, levels 1 to 5 | 102 | 93 | 92 |
| Back, 0.4 m/s, levels 1 to 5 | 102 | 93 | 92 |
| Walk for 3 s, then stand for 12 s | 36 | 35 | 36 |

### Directions

The paper trains and tests walking ahead only. Here the robot keeps facing the same way and walks 3.5 m in another
direction, at 0.3 to 1.0 m/s ahead and at 0.3 to 0.5 m/s otherwise (14,688 walks, robots that differ). Success rates in %.

| Direction | All levels | Levels 1 to 5 | Levels 7 to 10 |
|---|---|---|---|
| Ahead | **93.9** | 99.1 | 88.8 |
| Diagonally ahead | **88.4** | 97.3 | 79.5 |
| Sideways | **70.2** | 87.1 | 53.3 |
| Diagonally back | **63.8** | 83.5 | 44.0 |
| Back | **63.8** | 82.1 | 45.5 |

| Terrain (levels 1 to 5) | Ahead | Diagonally ahead | Sideways | Diagonally back | Back |
|---|---|---|---|---|---|
| Flat, rough, waves, rubble, ridges | 100 | 100 | 100 | 100 | 100 |
| Slopes | 100 | 100 | 98 | 98 | 100 |
| Stairs down | 100 | 100 | 100 | 98 | 100 |
| Stairs up | 100 | 100 | 100 | 83 | 96 |
| Irregular stairs | 100 | 100 | 100 | 91 | 94 |
| Hurdles | 100 | 96 | 92 | 85 | 88 |
| One high step up | 100 | 100 | 98 | 85 | 42 |
| One high step down | 100 | 100 | 85 | 83 | 88 |
| Gaps | 100 | 99 | 85 | 86 | 75 |
| Pallets | 100 | 100 | 88 | 80 | 71 |
| Regular stones, slats | 97 | 94 | 69 | 73 | 75 |
| Irregular stones, rocks | 98 | 96 | 66 | 51 | 56 |
| Beams | 94 | 73 | 41 | 36 | 44 |

- **Random sticks:** when the sticks change every 2 to 5 s for half a minute on levels 1 to 5, 138 of 204 robots are still
  up at the end, and 137 of 204 if they are only told to walk ahead, turn and stand.
- **Flat floor:** told to walk ahead at 0.3, 0.5, 0.7 and 1.0 m/s, the robot walks at 0.37, 0.54, 0.73, 1.01; backwards at 0.25 and 0.5: 0.34, 0.60;
  sideways at 0.2 and 0.4: 0.25, 0.46. Of 1,608 robots with 67 different commands none fell within 10 s.

### Standing (1024 robots, 12 s)

| Test | Moved more than 50 cm | Without the controller's position hold | Fell |
|---|---|---|---|
| Standing from the start | 0.2% | 2.7% | 0.0% |
| Standing after 3 s of walking | 2.8% | 19.1% | 1.8% |

### Other tests (the robot's own code in MuJoCo)

| Test | Success |
|---|---|
| Robot exactly like the model, levels 1 to 10 | 394/408 (96.6%) |
| Robots that differ (`--flaws 1`), levels 1 to 10 | 391/408 (95.8%) |
| Errors twice as large (`--flaws 2`), levels 1 to 5 | 194/204 (95.1%) |
| 0.3 m/s / 1.0 m/s, levels 1 to 5 | 197/204 (96.6%) / 201/204 (98.5%) |
| Walking in a circle for 30 s | 47/48 (97.9%) |
| Standing for 20 s, then walking, pushed with 100 N every 3 s | 42/42 (100%) |
| Walk for 3 s, then stand for 12 s; errors once / twice as large | 70/72 (97.2%) / 65/72 (90.3%) |

### The second trainer: through a learned model, as in the paper

`scripts/train_model.py` trains the way the paper does: a network learns how the robot moves, the policy is improved by
gradients through walks imagined with it, the real encoder makes the maps from the first iteration on, and the policy has
four free lookups. One training, 26,000 iterations (paused once at 8,000 for measurements), one run of each test, the PPO policy measured again with the same scripts.
**This policy walks ahead and turns; it was not trained to cross terrain sideways or backwards.** `export.py` takes policies of
both trainers, and the controllers run them unchanged.

| Test | Learned model | PPO |
|---|---|---|
| Identical robots, all 34 kinds / HARD | 94.0 / **72.4** | **95.1** / 70.8 |
| Robots that differ, all 34 kinds / HARD | 94.4 / **74.5** | **94.9** / 72.7 |
| The 13 kinds not used for training (robots that differ) | 87.9 | **90.5** |
| Standing from the start: moved more than 50 cm, with / without the position hold | **0.0% / 0.0%** | 0.5% / 2.8% |
| Standing after 3 s of walking: the same | **0.0% / 0.3%** | 3.0% / 19.0% |
| Standing after 3 s of walking: fell, with the position hold | **0.1%** | 1.8% |
| Flat floor, error of the speed at 0.3 to 1.0 m/s, robots that differ and are pushed | **0.05 to 0.08 m/s** | 0.17 to 0.18 m/s |
| Flat floor, length of a step at 0.7 m/s | 19 cm | **43 cm** |

| Terrain family (identical robots) | Learned model | PPO |
|---|---|---|
| Flat and rough ground | 99.9 | 100.0 |
| Stairs | 96.4 | **99.0** |
| High steps up and down | 74.5 | **79.7** |
| Gaps | 94.5 | **100.0** |
| Obstacles | **99.5** | 97.7 |
| Stepping stones and beams | 92.0 | 91.1 |
| Pallets and mixed terrain | 98.7 | 97.9 |

With the robot's own code (`sim2sim.py`), both policies on the same ground with the same errors of the robot:

| Test | Walks | Learned model | PPO |
|---|---|---|---|
| MuJoCo, robot exactly like the model, levels 1 to 10 | 408 | 391 | 394 |
| MuJoCo, `--flaws 1`, levels 1 to 10 | 408 | 383 | 391 |
| Isaac Sim (PhysX), `--flaws 1`, levels 1 to 10 | 408 | 381 | 388 |
| The same three, only levels 1 to 5 | 204 each | 203 / 202 / 204 | 204 / 203 / 204 |
| Walk for 3 s, then stand for 12 s (`--flaws 1`, levels 1 to 5) | 36 | 36 | 35 |
| Standing for 20 s, then walking, pushed with 100 N (the same) | 36 | 36 | 36 |
| Walking in a circle for 30 s (the same) | 36 | 36 | 34 |

- Many of its failures in these tests are not falls: in front of high steps up and wide gaps at levels 7 to 10 it does not get across in 20 s (6 to 11
  of 408 walks). The PPO policy fell in all of its failed walks across the terrain.
- On terrain the two are about equal: with one training each, differences of 1 to 2 points mean little. The new policy stands
  far better and keeps its speed better.
- It takes short, quick steps, about 3.6 per second at 0.7 m/s against 1.7. That probably explains the wide gaps (78% against 100%).
  One high step up is worse too (49% against 67%).
- Always run `check_flat.py` as well: an earlier policy scored 92.2 / 69.0 while hopping on both feet.

### A policy for higher steps

All other results here belong to the policy without this training. The PPO policy stops in front of high steps or fails on them,
and trained on all kinds at once it hardly learned to climb them. So the training has two stages:

1. **A specialist** (`--only-ledges`, iterations 22,000 to 25,000) goes on from the PPO policy with nothing but flat ground and
   `ledges`: a single step up of 10 to 60 cm (70 cm on the last level), 1.3 to 2.7 m ahead. On this kind each centimetre that the
   pelvis rises beyond its highest point so far is paid for, a fall costs a quarter, and standing still when told to walk costs a little.
2. **One policy for everything** (`--ledges`, iterations 22,000 to 27,000) starts again from the PPO policy, on all training kinds
   and `ledges`. Besides the rewards, its loss counts how far its actions are from those of a frozen teacher:

| Where | Teacher | Weight (times 0.05) |
|---|---|---|
| Walking ahead on `ledges` | the specialist | 40 (`FOLLOW_EXPERT`) |
| Walking in any direction elsewhere | the PPO policy | 10 (`FOLLOW`) |
| Standing | the PPO policy | 20 (`HOLD_STANDING`) |

The result is a single network of the same size. The teachers are needed only for training; on the robot nothing switches between
policies, and the policy is not told which kind of ground it is on. The encoder is the same as before. It climbs with the legs; using the hands
was not trained.

One training, one run of each test:

| Test | PPO | With higher steps |
|---|---|---|
| Step up of 50 / 60 / 70 cm, own code in MuJoCo, `--flaws 1` | 7 / 0 / 0 of 24 | **24 / 24 / 8 of 24** |
| The 32 kinds without `climb_up` and `climb_down`, the same test | 1116/1152 | 1106/1152 |
| All kinds in Isaac Sim, `--flaws 1` | 388/408 | 380/408 |
| Benchmark, identical robots, all 34 / HARD / training kinds | 95.6 / 74.0 / 98.1 | 96.1 / 79.2 / 97.9 |
| Benchmark, robots that differ, the same | 94.9 / 72.7 / 97.6 | 95.5 / 74.7 / 97.0 |
| `random_stones`, levels 7 to 10 (396 walks) | 66% | 66% |
| Ahead / sideways / back, all kinds and levels | 93.9 / 70.2 / 63.8% | 93.8 / 69.5 / 62.2% |
| Standing from the start: moved more than 50 cm | 0.3% | 0.4% |
| Standing after 3 s of walking: moved more than 50 cm / fell | 2.9 / 2.1% | 4.0 / 2.8% |

- **Do not compare its benchmark scores with the paper's:** `climb_up` is one of the kinds that the paper keeps out of the
  training, and the new steps are much like it.
- Apart from the steps it is about as good as the PPO policy. Most differences are within chance, but in both simulators with the
  robot's own code they point the same way: about 1 to 2 points less, mostly on irregular stones.
- Steps down did not get better: 78 to 85 cm (levels 9 and 10) still almost always fail.
- The specialist's weight (`FOLLOW_EXPERT`) was 10 up to iteration 24,500 and 40 from there to 27,000. The present settings
  use 40 from the start, which has not been tried.
- What did not work: holding on to the PPO policy only ahead and standing (sideways 62.9%, `random_stones` 58%), fine-tuning that
  policy with the real encoder (`random_stones` 41%), and mixing its weights with those of the PPO policy.

### Sparse footholds: a specialist, but no better policy

The same method was tried for what the climbing policy does worst. **No policy for everything came out of it, so the released one
stays the best.** The code is on the branch `stones` (`--only-stones`, `--stones SPECIALIST`).

*Why it falls.* Success of the climbing policy on levels 7, 9 and 10, by the map that it gets:

| Kind | Encoder | Imitated errors | True terrain |
|---|---|---|---|
| `random_stones` | 61% | 58% | 70% |
| `balance_beam` | 65% | 59% | 64% |
| `beams` | 73% | 64% | 78% |
| `ame2_stones` | 77% | 72% | 86% |

Even a perfect map leaves most of the failures: the walking is at fault, not the encoder. On stones the feet often land
beside a good spot that the map shows, at least 45% of these within 5 cm of it. On `balance_beam` about 85% of the failures are a loss of
balance without any bad step.

Walking slower makes it worse, also on a perfect map: from 0.7 to 0.3 m/s `random_stones` falls from 69 to 52% and `balance_beam`
from 63 to 43%.

*What training gave.* The specialist went on from the climbing policy on sparse footholds only (iterations 27,000 to 30,000), then the
climbing policy took over its skill (27,000 to 31,000). Mean over three sets of new terrain, imitated errors:

| Kind | Climbing policy | Specialist | Taken over |
|---|---|---|---|
| `random_stones` | 56% | **69%** | 63% |
| `balance_beam` | 59% | **72%** | 60% |
| `beams` | 69% | **75%** | 71% |
| `ame2_stones` | 70% | **79%** | 75% |

- The specialist is better on all four, but it was trained on nothing else and was not tested as a policy for all kinds.
- The policy that took over gets half of the gain or less, although its actions are close to the specialist's (KL divergence 1.0, against
  17 for the climbing policy). Probably a few centimetres decide here, and being close on average is not enough. It still climbs
  and stands, but it was not adopted, so directions, MuJoCo and Isaac Sim were not tested.
- A cost that grows with the distance from a good spot did not help, nor did averaging two specialists.

### Where this stands

Training with this method has ended (January 2027). Repeating it with other weights is not expected to solve what is left:

- **Sparse footholds** need more exact foot placement and better balance than following a teacher passes on.
- **High steps down** (78 to 85 cm) almost always fail, and training for them was not begun. There the aim should be stability, that is
  soft landings and a quiet trunk, and the speed should be allowed to drop.
- **Motors:** delay and gains vary in training, but the torque does not fall with the speed of the joint as in a real motor. Fast
  climbing and landing may depend on it.
- **Real robot:** not tried.

### Known weaknesses

Of the PPO policy:

- **Stopping on sparse footholds.** Told to stop in the middle of stepping stones, gaps, beams or pallets (levels 1
  to 5), the robot fell in 26 of 75 walks. It hardly ever falls there if it keeps walking. The controller also stops
  when no new map arrives, with the same risk.
- **Sideways and backwards on sparse footholds.** On stones, slats and beams only 36 to 75% of the walks succeed (levels 1 to 5),
  and backwards up a high step 42%. Turn the robot around and walk ahead there.
- **Sideways while turning** was never practised. The controller therefore slows both down when they are asked for together.
- **High steps:** about 50 cm down and 35 cm up are the limit. The robot does not refuse higher ones, it walks on and
  falls.
- **Attitude sensors that are far off:** if the errors of the attitude sensor and the joint zeros are twice as large as
  in training, 5% of the robots that should stand move more than 50 cm, and 11% after walking.

### Before training again

The final policy was trained in several stages, with changes to the settings in between. **The present settings have
never been trained from scratch in one go.** Do not pick a policy by the terrain benchmark alone: no robot in it has
to stand still, so a policy that cannot stand looks fine. Always run `stand.py` as well. Standing changes from one saved
policy to the next, so average only policies that stand well.

## Differences from the paper

Where the paper gives no value, one was chosen here. This table is about the PPO policy; the second trainer follows below.

| Topic | Paper | Here | Reason |
|---|---|---|---|
| Learning algorithm | Model-based, through a learned dynamics model | PPO; a second trainer works as in the paper | Provided by mjlab |
| Terrain | Table 11: easiest and hardest value for 34 kinds | The same values; the start platform, the depth of pits and the footprint of some objects were chosen here | Not in the table. Numbers can be compared, but the terrain is not identical |
| Encoder's estimate of its own motion | Learned | Computed from the legs and the IMU | The learned estimate did not train here, and the paper's Table 8 shows little difference |
| Where the policy reads the map | 4 footholds and 4 free points | 4 footholds and a coarse view of the whole map | This PPO code passes no gradient to the lookups, so it cannot train free points |
| Direction of travel | Ahead only | Once walking ahead is learned, half of the practice goes sideways and backwards, while walking ahead and standing are held as they are (`HOLD` in `ppo.py`) | An operator can push the stick anywhere |
| End of a walk after a bad step, sideways and backwards | Ahead: the limit rises to 0.5 within 10,000 iterations | Only where there are pits, from 0.2 to 0.5, and only new ground pays | With 0.5 from the start the robots stayed on the easy levels; on stairs they walked to and fro in front of the first step |
| Map behind the robot | Not mentioned | The encoder remembers 2.28 m behind the robot and is also trained on sideways and backward walks | The LiDAR sees nothing within 1 m behind the robot. With a memory of 1 m the height of the next step back was off by 22 cm on average |
| Turning command | Turning rate | Heading | Keeps the robot from drifting off course |
| Rewards | Velocity +2, turning rate +1, alive +0.25, penalties of unstated size | Mostly the distance covered, with a smaller reward for velocity; penalties for posture and heading | With the first version, standing in front of an obstacle paid as much as walking |
| Curriculum | Success-guided, 10 levels | A level opens at 10% success on the one before; more time where walks fail; up to level 12, about 20% beyond Table 11 | Details are not in the paper. The hardest test should not be the end of the training range |
| Left-right symmetry | In the reward | Also, every experience is used twice, once mirrored | Twice the experience in the same time |
| Maps during training | The encoder in the loop | Imitated encoder errors, the real encoder only at the end | Four times as fast. On hard terrain the same policy scored 61% and 60% with the two kinds of maps |
| Encoder's memory | Trained on walks of 2 s | Trained on walks of 20 s on average | Trained on 2 s, the error grew to 20 to 30 cm after standing for 10 s |
| Standing | Penalty for stepping when told to stand | Also 10% of the practice each for standing and for following the sticks, with constant errors of the attitude sensor and the joint zeros; the controller remembers where to stand and corrects the lean (`Anchor` in `deploy.py`) | With a wrong attitude sensor the robots leaned and drifted at 5 to 10 cm/s |
| Course when walking sideways or backwards | Not mentioned | The controller holds it with the distance measured by the legs (`Course` in `deploy.py`) | Sensor and motor errors turned the course by 15 to 20 degrees |
| LiDAR points on the robot itself | Not mentioned | Points within 8 cm of the body are dropped | With 3 cm, a mount that is off by one degree makes the legs look like a hump |
| Ankle and waist torque | Not mentioned | 35 Nm (mjlab's default: 50) | Value in the manufacturer's URDF |
| Joint protection | Penalty at the joint limits | Stronger, and one for fast joints | The ankles struck their end stops |

### The second trainer

`train_model.py` follows the paper in the learning algorithm, the encoder in the loop, the free lookups and the main rewards (velocity
+2, turning rate +1, alive +0.25). It differs in the following; the rows above on terrain, the encoder's own motion and memory, and the ankle and waist torque hold for it too, and so does the
one on the curriculum, but with the paper's 10 levels.

| Topic | Paper | Here | Reason |
|---|---|---|---|
| Robots | 8192 | 2048 | Memory of the GPU |
| Width of the velocity reward | Widens with the commanded speed for quadrupeds; not stated for the G1 | 0.6 × the commanded speed, at least 0.25 m/s | With a narrow one the robots stopped in front of obstacles |
| Gradient | Not mentioned | Limited for each imagined walk | 1% of the walks carried nearly all of it, and learning stalled |
| Turning reward | +1 | Multiplied by the velocity reward | Standing still earned it in full, and the policy learned to stop |
| Both feet in the air | Not mentioned | Penalty of 2 | The policy hopped |
| Size of the other penalties | Partly unstated | Chosen here | |

## Files

| Path | Content |
|---|---|
| `src/sole2/robot.py` | The robot: machine type, torque and speed limits |
| `src/sole2/terrain.py`, `heightgrid.py`, `contact.py` | 34 kinds of terrain, the height grid, contacts of the feet |
| `src/sole2/drops.py`, `labels.py` | Foot drops and the foothold score model |
| `src/sole2/sensors.py`, `rig.py`, `encoder.py` | Simulated sensors, the moving rig that trains the encoder, the encoder |
| `src/sole2/maps.py`, `perception.py`, `odometry.py` | Maps the policy reads (imitated or from the encoder), leg odometry |
| `src/sole2/walk.py`, `policy.py`, `task.py` | The walking task, the policy network, rewards and settings |
| `src/sole2/ppo.py`, `mirror.py` | Reinforcement learning, mirrored experience |
| `src/sole2/firstorder.py`, `dynamics.py`, `imagine.py`, `kinematics.py`, `gaze.py` | The second trainer: training loop, learned model of the robot, imagined walks and their rewards, foot positions, free lookups |
| `src/sole2/load.py` | Loads policies of both trainers |
| `src/sole2/deploy.py`, `mjrobot.py` | Export, the controller in Python, robot and sensors in ordinary MuJoCo |
| `src/sole2/isaac.py`, `scripts/physx_server.py` | The link to Isaac Sim's physics; the second runs in Isaac Sim's Python |
| `scripts/film.py` | Drawing of the videos |
| `deploy/` | What runs on the robot: C++ controller, map node, log reader, operating instructions |
| `outputs/` | Trained networks and logs (not in the repository) |

## Sources

- Method: the SOLE paper, linked above.
- Scheme of the second trainer: [SuperMimic](https://github.com/HybridRobotics/supermimic) (Apache-2.0); the code here is our own.
- Training framework and robot model: [mjlab](https://github.com/mujocolab/mjlab).
- `src/sole2/assets/mid360.npz`: scan pattern of the MID-360, converted from
  [livox_laser_simulation](https://github.com/Livox-SDK/livox_laser_simulation) (MIT License).
- Sensor mounts and joint limits: Unitree's G1 description. The controller is built with Unitree's `unitree_sdk2` and
  ONNX Runtime, which are not included.
