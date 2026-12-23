# sole2

Perceptive walking for the Unitree G1 (29 joints, Livox MID-360, RealSense D435i), after the paper
*SOLE Searching: Simulated Foot Drops for Perceptive Humanoid Locomotion*
([arXiv 2612.01397](https://arxiv.org/pdf/2612.01397), [project page](https://genrobo.github.io/SOLE/)).
This is an independent implementation from the text of the paper: in December 2026 the project page linked no code.
Walking is trained with [mjlab](https://github.com/mujocolab/mjlab) 1.6.2 (MuJoCo Warp).

> **All results below are from simulation. The policy has not walked on a real robot yet.**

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
of this repository**: start with steps 1 to 4 below. Tests that need trained files are skipped until then.

## Training and evaluation

| Step | Command | Time (RTX 5080) |
|---|---|---|
| 1. Foothold score | `python scripts/train_labels.py` | 8 min |
| 2. Encoder | `python scripts/train_encoder.py NAME --walks 16` | 1 h 40 min |
| 3. Walking, with imitated map errors | `python scripts/train.py NAME` | 4 h |
| 4. Fine-tuning with the real encoder | `python scripts/train.py NAME --encoder E.pt --resume P.pt --envs 2048 --iterations 14200` | 1 h 40 min |
|  | Mean of the last policies: `python scripts/average.py P.pt outputs/runs/NAME/model_*.pt` (list the ones you want) | 5 s |
|  | Optional, walking sideways and backwards: `python scripts/train.py NAME --resume P.pt --hold P.pt --iterations 20500` | 2 h 40 min |
|  | Fine-tuning of that policy: the same with `--encoder E.pt --envs 2048 --iterations 22500` | 2 h |
| 5. Benchmark: 34 kinds of terrain, 3264 walks | `python scripts/benchmark.py P.pt --encoder E.pt` | 3 min |
|  | Does it stand when told to? 1024 robots: `python scripts/stand.py P.pt --encoder E.pt` (`--walk 3`: stop after walking, `--bare`: without the controller's position hold) | 1 min |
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
  pushes the sticks one after the other and checks that the robot goes there.
- **Videos:** `python scripts/video.py P.pt out.mp4 --kinds stairs_up,stones --level 5 --encoder E.pt`, or `--film
  out.mp4` in step 7. With `--sensors` the film shows the encoder's map, the depth image and the LiDAR points next to
  the robot.
- **Tests:** `pytest`.

## Results

These are the results of the policy for walking ahead (14,200 iterations). Training for walking sideways and
backwards has just finished and is being evaluated.

### Comparison with the paper (its Table 2)

Same procedure: 34 kinds of terrain × 6 levels × 2 terrains × 8 robots = 3264 walks. A walk succeeds if the robot
covers 3.5 m within 20 s without falling. Success rates in %, mean of 3 repetitions.

| Condition | Set | **Ours** | SOLE (paper) | Heights only (paper) | AME-2 student (paper) |
|---|---|---|---|---|---|
| Identical robots | All 34 kinds | **94.9** | 95.0 | 88.8 | 84.1 |
| Identical robots | HARD: levels 9 and 10 of the 12 foothold-critical kinds | **69.9** | 74.7 | 47.2 | 51.0 |
| Robots that differ | All 34 kinds | **94.9** | 94.2 | 88.1 | - |
| Robots that differ | HARD | **70.4** | 70.1 | 44.5 | - |

| Terrain family (identical robots) | **Ours** | SOLE (paper) | Heights only (paper) |
|---|---|---|---|
| Flat and rough ground | **100.0** | 100.0 | 99.9 |
| Stairs | **98.6** | 97.6 | 96.3 |
| High steps up and down | **79.3** | 89.3 | 87.2 |
| Gaps | **98.7** | 99.7 | 97.7 |
| Obstacles | **98.8** | 97.8 | 94.7 |
| Stepping stones and beams | **90.1** | 85.7 | 67.9 |
| Pallets and mixed terrain | **98.6** | 97.9 | 85.1 |

- Up to level 5 the success rate is 99.5%. On the 13 kinds that were not used for training it is 90.5%.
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
| Ahead, 0.7 m/s, levels 1 to 5 | 102 | 101 | 102 |
| Ahead, 0.7 m/s, levels 7 to 10 | 102 | 88 | 84 |
| Diagonally ahead, 0.4 m/s, levels 1 to 5 | 102 | 98 | 99 |
| Sideways, 0.4 m/s, levels 1 to 5 | 102 | 76 | 67 |
| Diagonally back, 0.4 m/s, levels 1 to 5 | 102 | 55 | 53 |
| Back, 0.4 m/s, levels 1 to 5 | 102 | 51 | 51 |
| Walk for 3 s, then stand for 12 s | 36 | 35 | 35 |

### Directions

The paper trains and tests walking ahead only. Here the robot keeps facing the same way and walks 3.5 m in another
direction, at 0.3 to 1.0 m/s ahead and at 0.3 to 0.5 m/s otherwise (14,688 walks, robots that differ). Success rates in %.

| Direction | All levels | Levels 1 to 5 | Levels 7 to 10 |
|---|---|---|---|
| Ahead | **94.2** | 99.3 | 89.2 |
| Diagonally ahead | **84.4** | 92.3 | 76.5 |
| Sideways | **57.9** | 74.2 | 41.7 |
| Diagonally back | **40.4** | 54.0 | 26.7 |
| Back | **38.8** | 51.1 | 26.6 |

On flat ground and rough ground every direction works. An operator who changes the sticks at random for 30 s on
levels 1 to 5 makes the robot fall in 96 of 204 runs, or in 54 of 204 if the sticks only ask for walking ahead,
turning and standing.

### Standing (1024 robots, 12 s)

| Test | Moved more than 50 cm | Without the controller's position hold | Fell |
|---|---|---|---|
| Standing from the start | 0.4% | 2.1% | 0.1% |
| Standing after 3 s of walking | 3.6% | 22.3% | 2.5% |

### Known weaknesses

- **Stopping on sparse footholds.** Told to stop in the middle of stepping stones, gaps, beams or pallets (levels 1
  to 5), the robot fell in 28 of 75 walks. It hardly ever falls there if it keeps walking. The controller also stops
  when no new map arrives, with the same risk.
- **Backwards and sideways over obstacles** (see above): turn the robot around and walk ahead.
- **High steps:** about 50 cm down and 35 cm up are the limit. The robot does not refuse higher ones, it walks on and
  falls.
- **Attitude sensors that are far off:** if the errors of the attitude sensor and the joint zeros are twice as large as
  in training, 7% of the robots that should stand move more than 50 cm.

### Before training again

The final policy was trained in several stages, with changes to the settings in between. **The present settings have
never been trained from scratch in one go.** Do not pick a policy by the terrain benchmark alone: no robot in it has
to stand still, so a policy that cannot stand looks fine. Always run `stand.py` as well.

## Differences from the paper

Where the paper gives no value, one was chosen here.

| Topic | Paper | Here | Reason |
|---|---|---|---|
| Learning algorithm | Model-based, through a learned dynamics model | PPO | Provided by mjlab |
| Terrain | Table 11: easiest and hardest value for 34 kinds | The same values; the start platform, the depth of pits and the footprint of some objects were chosen here | Not in the table. Numbers can be compared, but the terrain is not identical |
| Encoder's estimate of its own motion | Learned | Computed from the legs and the IMU | The learned estimate did not train here, and the paper's Table 8 shows little difference |
| Where the policy reads the map | 4 footholds and 4 free points | 4 footholds and a coarse view of the whole map | Free points cannot be trained with PPO |
| Direction of travel | Ahead only | Optionally, half of the practice goes sideways and backwards once walking ahead is learned | An operator can push the stick anywhere |
| Turning command | Turning rate | Heading | Keeps the robot from drifting off course |
| Rewards | Velocity +2, turning rate +1, alive +0.25, penalties of unstated size | Mostly the distance covered; penalties for posture and heading | With the first version, standing in front of an obstacle paid as much as walking |
| Curriculum | Success-guided, 10 levels | A level opens at 10% success on the one before; more time where walks fail; up to level 12, about 20% beyond Table 11 | Details are not in the paper. The hardest test should not be the end of the training range |
| Left-right symmetry | In the reward | Also, every experience is used twice, once mirrored | Twice the experience in the same time |
| Maps during training | The encoder in the loop | Imitated encoder errors, the real encoder only at the end | Four times as fast. On hard terrain the same policy scored 61% and 60% with the two kinds of maps |
| Encoder's memory | Trained on walks of 2 s | Trained on walks of 20 s on average | Trained on 2 s, the error grew to 20 to 30 cm after standing for 10 s |
| Standing | Penalty for stepping when told to stand | Also 10% of the practice each for standing and for following the sticks, with constant errors of the attitude sensor and the joint zeros; the controller remembers where to stand and corrects the lean (`Anchor` in `deploy.py`) | With a wrong attitude sensor the robots leaned and drifted at 5 to 10 cm/s |
| Course when walking sideways or backwards | Not mentioned | The controller holds it with the distance measured by the legs (`Course` in `deploy.py`) | Sensor and motor errors turned the course by 15 to 20 degrees |
| LiDAR points on the robot itself | Not mentioned | Points within 8 cm of the body are dropped | With 3 cm, a mount that is off by one degree makes the legs look like a hump |
| Ankle and waist torque | Not mentioned | 35 Nm (mjlab's default: 50) | Value in the manufacturer's URDF |
| Joint protection | Penalty at the joint limits | Stronger, and one for fast joints | The ankles struck their end stops |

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
| `src/sole2/deploy.py`, `mjrobot.py` | Export, the controller in Python, robot and sensors in ordinary MuJoCo |
| `src/sole2/isaac.py`, `scripts/physx_server.py` | The link to Isaac Sim's physics; the second runs in Isaac Sim's Python |
| `scripts/film.py` | Drawing of the videos |
| `deploy/` | What runs on the robot: C++ controller, map node, log reader, operating instructions |
| `outputs/` | Trained networks and logs (not in the repository) |

## Sources

- Method: the SOLE paper, linked above.
- Training framework and robot model: [mjlab](https://github.com/mujocolab/mjlab).
- `src/sole2/assets/mid360.npz`: scan pattern of the MID-360, converted from
  [livox_laser_simulation](https://github.com/Livox-SDK/livox_laser_simulation) (MIT License).
- Sensor mounts and joint limits: Unitree's G1 description. The controller is built with Unitree's `unitree_sdk2` and
  ONNX Runtime, which are not included.
