"""First-order model-based training of the walking policy (paper, Sec. 3.3).

Every iteration lets the robots walk in the simulator, fits the learned dynamics to what
happened, imagines 0.64 s of walking from remembered moments, and follows the gradient of the
imagined return, which a critic extends beyond them, back into the policy. PPO instead
estimates that gradient from sampled returns; see ``sole2.ppo``.

The scheme is SuperMimic's (github.com/HybridRobotics/supermimic, Apache-2.0): replay buffer,
8-step fitting, Muon with Adam, clipped actor gradients, a policy without noise of its own.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values
from torch import nn

from sole2.dynamics import (
    JOINTS,
    PARTS,
    Dynamics,
    Machine,
    Motors,
    Normalizer,
    Observer,
    mlp,
    model_error,
    model_loss,
)  # fmt: skip
from sole2.gaze import READING, View
from sole2.imagine import BEST, UNEVEN, WEIGHTS, Imagination, Moment, Score, Task
from sole2.kinematics import Kinematics
from sole2.perception import WIDE_NX, WIDE_NY
from sole2.policy import HISTORY, PROPRIO
from sole2.task import POSE_TOLERANCE, PUSH, WalkEnv, WalkEnvCfg, make_env_cfg
from sole2.walk import SCAN_EVERY, WalkCfg

KNOWN = 4 + 9 + 2 * JOINTS + 12 + 4 + 15 + 4 + 2 * JOINTS + 3 + 5 + 17 * 11 + 2 * 25 + 1 + 2
MAPS = 16
"""Maps kept of every robot: imagined walks start at most about 1.4 s back."""


@dataclass(kw_only=True)
class TrainCfg:
    encoder: str | None = None
    """Encoder checkpoint for walking on terrain; without one, on level ground without a map."""
    iterations: int = 6000
    robots: int = 4096
    remembered: int = 400
    """Control steps per robot in the replay buffer (8 s)."""
    steps: tuple[int, ...] = (2, 3)
    """Control steps between two updates, in turn: 2.5 per robot, as in the paper."""
    explore: float = 0.2
    """Largest noise in the actions of the simulator's robots; three in four have none."""
    fit_batches: int = 10
    fit_size: int = 2048
    fit_steps: int = 8
    dreams: int = 2
    """Policy updates per iteration."""
    dream_size: int = 2048
    dream_steps: int = 32
    pushed: float = 0.3
    push: float = PUSH
    longest_slope: float = 0.5
    """Largest gradient of an imagined walk's return in one of its actions."""
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 2e-4
    last_lr: float = 0.1
    """Share of the learning rate that is left at the end of a cosine."""
    warmup: int = 100
    """Iterations in which only the model learns."""
    even_from: tuple[int, int] = (1000, 3000)
    """Iterations over which the reward for even steps comes in: it hinders the first ones."""
    actor: tuple[int, ...] = (1024, 512, 256)
    critic: tuple[int, ...] = (1024, 512, 256)
    model: tuple[int, ...] = (2048, 2048, 2048)


def grow_pushes(env: WalkEnv, env_ids: torch.Tensor | None) -> None:
    w = env.walk
    push = w.scheduled(w.cfg.pushes) * PUSH
    env.event_manager.get_term_cfg("push").params["force_range"] = (-push, push)


def flat_env_cfg(robots: int) -> WalkEnvCfg:
    """The walking task on level ground. Its rewards are not used, ``imagine.Score`` is."""
    # Schedules count 24 control steps as one: pushes grow from about iteration 1000 to 4000.
    walk = WalkCfg(names=("flat",), levels=(1,), pushes=((100, 0.0), (400, 1.0)))
    cfg = make_env_cfg(robots, walk)
    cfg.rewards = {}
    cfg.events["schedule"] = EventTermCfg(func=grow_pushes, mode="step")
    del cfg.observations["reading"], cfg.observations["critic"]
    return cfg


def terrain_env_cfg(robots: int, encoder: str) -> WalkEnvCfg:
    """The paper's training: 21 kinds, 10 levels, the frozen encoder's maps from the start."""
    walk = WalkCfg(
        levels=tuple(range(1, 11)), encoder=encoder, free_lookups=True, slowest_map=3,
        aside=((0, 0.0), (1, 0.0)), pushes=((100, 0.0), (400, 1.0)),
        # 24 control steps are 9.6 iterations: 0.2 up to iteration 2000, 0.5 from 10000 on.
        threshold=((208, 0.2), (1042, 0.5)),
    )  # fmt: skip
    cfg = make_env_cfg(robots, walk)
    cfg.rewards = {}
    cfg.events["schedule"] = EventTermCfg(func=grow_pushes, mode="step")
    del cfg.observations["critic"]
    return cfg


class Stepper(nn.Module):
    """Policy with a map: what it read there is pressed into 32 values (paper, Sec. K)."""

    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        self.norm = Normalizer(PROPRIO + READING)
        self.compress = mlp(READING, (512, 256), 32)
        self.net = mlp(PROPRIO + 32, hidden, JOINTS)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def forward(self, seen: torch.Tensor) -> torch.Tensor:
        proprio, reading = self.norm(seen).split((PROPRIO, READING), -1)
        return self.net(torch.cat([proprio, self.compress(reading)], -1))


class Walker(nn.Module):
    """Policy without a map: proprioception and command to joint targets."""

    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        self.norm = Normalizer(PROPRIO + 3)
        self.net = mlp(PROPRIO + 3, hidden, JOINTS)
        with torch.no_grad():  # start close to the default posture
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def forward(self, seen: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(seen))


class Critic(nn.Module):
    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        self.norm = Normalizer(KNOWN)
        self.net = mlp(KNOWN, hidden, 1)

    def forward(self, known: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(known))[..., 0]


class Memory:
    """The last steps of every robot, as rings of tensors (steps, robots, ...)."""

    def __init__(self, steps: int):
        self.steps, self.count, self.data = steps, 0, {}

    def add(self, **fields: torch.Tensor) -> None:
        for name, x in fields.items():
            if name not in self.data:
                self.data[name] = torch.zeros(self.steps, *x.shape, dtype=x.dtype, device=x.device)
            self.data[name][self.count % self.steps] = x
        self.count += 1

    def __len__(self) -> int:
        return min(self.count, self.steps)

    def slot(self, age: torch.Tensor) -> torch.Tensor:
        """Place in the rings of the step that is ``age`` steps older than the newest."""
        return (self.count - 1 - age) % self.steps

    def windows(self, size: int, length: int, recent: int | None = None):
        """Slots (length, size) of random unbroken stretches of a walk, and their robots."""
        over = self.data["over"]
        robots = torch.randint(over.shape[1], (4 * size,), device=over.device)
        span = min(len(self), recent or self.steps)
        last = torch.randint(span - length + 1, (4 * size,), device=over.device)
        ages = last + torch.arange(length - 1, -1, -1, device=over.device)[:, None]
        slots = self.slot(ages)
        whole = (~over[slots[:-1], robots].any(0)).nonzero()[:size, 0]
        if len(whole) < size:
            raise RuntimeError(f"only {len(whole)} of {size} stretches of {length} steps")
        return slots[:, whole], robots[whole]

    def frames(self, slots: torch.Tensor, robots: torch.Tensor) -> torch.Tensor:
        """The policy's history (n, 10, 93) at some moments; walks begin with repeated frames."""
        over, dev = self.data["over"], slots.device
        age = (self.count - 1 - slots) % self.steps
        ages = age + torch.arange(HISTORY - 1, -1, -1, device=dev)[:, None]
        kept = ages < len(self)
        broken = over[self.slot(ages[:-1].clamp(max=len(self) - 1)), robots] | ~kept[:-1]
        # A step belongs to this walk if no walk ended at it or between it and now.
        same = torch.cat([~broken, kept[-1:]]).flip(0).long().cumprod(0).flip(0).bool()
        first = torch.where(same, ages, 0).amax(0)
        ages = torch.where(same, ages, first)
        return self.data["frame"][self.slot(ages), robots].transpose(0, 1)


def optimizers(modules, lr: float, betas=(0.9, 0.999)) -> list[torch.optim.Optimizer]:
    """Muon for the matrices between the first and the last layer of each net, Adam for the rest."""
    nets = [m for module in modules for m in module.modules() if isinstance(m, nn.Sequential)]
    inner = [w for net in nets for w in [m.weight for m in net if isinstance(m, nn.Linear)][1:-1]]
    ids = {id(p) for p in inner}
    rest = [p for module in modules for p in module.parameters() if id(p) not in ids]
    return [torch.optim.Adam(rest, lr=lr, betas=betas, fused=True),
            torch.optim.Muon(inner, lr=lr, adjust_lr_fn="match_rms_adamw")]  # fmt: skip


def descend(opts, params, loss: torch.Tensor, clip: float | None = None) -> torch.Tensor:
    for o in opts:
        o.zero_grad(set_to_none=True)
    loss.backward()
    size = torch.nn.utils.clip_grad_norm_(params, 1.0)
    if clip:
        torch.nn.utils.clip_grad_value_(params, clip)
    for o in opts:
        o.step()
    return size


class Limit(torch.autograd.Function):
    """Passes actions on, but shortens the gradient that comes back to each robot's.

    Through 32 steps of contacts the gradients of a few walks explode. Limiting only their mean
    let one walk in a hundred decide where the policy went.
    """

    @staticmethod
    def forward(ctx, action: torch.Tensor, longest: float) -> torch.Tensor:
        ctx.longest = longest
        return action.view_as(action)

    @staticmethod
    def backward(ctx, slope: torch.Tensor):
        # The loss is a mean over the walks: ``longest`` is for one walk's own return.
        size = slope.norm(dim=-1, keepdim=True) * len(slope)
        return slope * (ctx.longest / size.clamp(min=ctx.longest)), None


def td_lambda(reward, over, value, gamma: float, lam: float) -> torch.Tensor:
    """Returns (steps, n); ``value`` has one entry more, for the state after the last step."""
    out, ret = torch.empty_like(reward), value[-1]
    for t in reversed(range(len(reward))):
        ahead = (1 - lam) * value[t + 1] + lam * ret
        ret = reward[t] + gamma * (1 - over[t]) * ahead
        out[t] = ret
    return out


class Trainer:
    def __init__(self, env: WalkEnv, cfg: TrainCfg, compile: bool = True):
        self.env, self.cfg, self.walk = env, cfg, env.walk
        dev, robot = env.device, env.scene["robot"]
        self.robot, self.device, names = robot, dev, tuple(robot.joint_names)
        self.action_term = env.action_manager.get_term("joints")
        scale = torch.as_tensor(self.action_term._scale, device=dev).expand(env.num_envs, JOINTS)
        chain = Kinematics(env.sim.mj_model, names)
        self.machine = Machine.of(env)
        dynamics = Dynamics(
            Observer(chain, env.grid), Motors(scale[0], self.action_term._offset[0]),
            env.step_dt, cfg.model,
        )  # fmt: skip
        _, _, tolerance = resolve_matching_names_values(POSE_TOLERANCE, names)
        limits = robot.data.soft_joint_pos_limits[0]
        score = Score(env.walk.q0[0], torch.tensor(tolerance), limits)
        self.world = Imagination(dynamics, score, env.walk.label, env.walk.cfg.slowest_map).to(dev)
        self.dynamics = self.world.dynamics
        self.sees = cfg.encoder is not None
        self.reader = env.walk.reader
        self.actor = (Stepper if self.sees else Walker)(cfg.actor).to(dev)
        self.critic = Critic(cfg.critic).to(dev)
        self.acting = [self.actor, self.reader.query] if self.sees else [self.actor]
        self.opts = {
            "model": optimizers([self.dynamics.net], cfg.lr),
            "actor": optimizers(self.acting, cfg.lr, (0.9, 0.95)),
            "critic": optimizers([self.critic.net], cfg.lr),
        }
        if self.sees:
            self.opts["landing"] = [torch.optim.Adam(self.reader.query.parameters(), cfg.lr)]
        self.memory, self.iteration = Memory(cfg.remembered), 0
        n = env.num_envs
        self.sent = torch.zeros(n, 2, JOINTS, device=dev)
        self.noise = cfg.explore * (torch.rand(n, 1, device=dev) * 4 - 3).clamp(min=0)
        if self.sees:
            size = (n, 3, WIDE_NX, WIDE_NY)
            env.walk.scanner.wide = torch.zeros(size, dtype=torch.float16, device=dev)
            self.maps = torch.zeros(MAPS, *size, dtype=torch.float16, device=dev)
            self.map_count = torch.zeros(n, dtype=torch.long, device=dev)
            self.map_level = torch.zeros(n, device=dev)
        self.push_body = robot.body_names.index("torso_link")
        self._dream = torch.compile(self.dream_step) if compile else self.dream_step
        self._foresee = torch.compile(self.foresee) if compile else self.foresee
        with torch.no_grad():
            env.reset()

    # --- In the simulator ---------------------------------------------------------------

    def state(self) -> torch.Tensor:
        d = self.robot.data
        return torch.cat([d.root_link_pos_w, d.root_link_quat_w, d.joint_pos,
                          d.root_link_lin_vel_w, d.root_link_ang_vel_w, d.joint_vel], -1)  # fmt: skip

    def task(self) -> Task:
        w = self.walk
        stand = (w.command == 0).all(-1)
        turn = torch.where(w.roam, w.drift[:, 2], 0.0)
        column = w.tile_column[w.tile]
        return Task(w.command[:, :2].clone(), w.heading.clone(), turn, stand,
                    w.air.float(), w.lead.clone(), w.stance_z.clone(), w.ref.clone(),
                    w.symmetric[column], w.high_steps[column])  # fmt: skip

    def keep_maps(self) -> dict[str, torch.Tensor]:
        """Store the maps that became ready; returns what a ``View`` of them needs to know."""
        w, now = self.walk, self.env.common_step_counter
        ids = (w.due == 0).nonzero()[:, 0]
        self.map_count[ids] += 1
        self.maps[self.map_count[ids] % MAPS, ids] = w.scanner.wide[ids]
        self.map_level = torch.where(w.map_step == w.scan_step, w.pending_z, self.map_level)
        return {
            "map": self.map_count.clone(), "level": self.map_level.clone(),
            "frame": w.maps.pose.clone(), "age": now - w.map_step, "coming": w.pending.clone(),
            "coming_zero": w.pending_z.clone(), "coming_age": now - w.scan_step,
            "due": w.due.clone(), "next": SCAN_EVERY - (now + w.phase) % SCAN_EVERY,
        }  # fmt: skip

    def collect(self, steps: int) -> dict[str, torch.Tensor]:
        """Walk on in the simulator; returns its rewards, term by term."""
        w, env = self.walk, self.env
        totals: dict[str, torch.Tensor] = {}
        fresh = []
        with torch.no_grad():  # not inference mode: the memory is used in training
            for _ in range(steps):
                w.observe()
                seen = torch.cat([w.proprio, w.reading if self.sees else w.command], -1)
                view = {f"view_{k}": v for k, v in self.keep_maps().items()} if self.sees else {}
                action = self.actor(seen) + self.noise * torch.randn(len(seen), JOINTS,
                                                                     device=self.device)  # fmt: skip
                state, task = self.state(), self.task()
                lag = self.action_term.lag // 4
                push = self.robot.data.body_external_force[:, self.push_body].clone()
                command, before = w.command.clone(), self.sent[:, 0].clone()
                sent = torch.cat([action[:, None], self.sent], 1)
                frame, imu = w.history[:, -1].clone(), w.imu_error.clone()
                _, _, ended, late, _ = env.step(action)
                over = ended | late
                self.memory.add(
                    state=state, action=action, sent=self.sent, frame=frame,
                    push=push, lag=lag, imu=imu, over=over,
                    **{f"task_{f.name}": getattr(task, f.name) for f in fields(task)}, **view,
                )  # fmt: skip
                self.sent = torch.where(over[:, None, None], 0.0, sent[:, :2])
                fresh.append((seen, state))
                # Rewards as in the imagined walks, for the robots that go on.
                body = self.dynamics.observer(self.state())
                motors, own = self.dynamics.motors, self.machine
                q, _, _, qd = state[:, 7:].split((JOINTS, 3, 3, JOINTS), -1)
                torque = motors.torque(motors.target(sent, lag, own), q, qd, own)
                after, uneven, _ = task.after(body, env.step_dt)
                logit = self.world.rating(body, after.ref)
                terms = self.world.score(body, after, logit, command, action, before, torque)
                # Robots told to walk that do not: a policy may prefer to stop at an obstacle.
                walks = ~task.stand & (task.speed.norm(dim=-1) > 0.2)
                still = (walks & (w.mean_vel.norm(dim=-1) < 0.1)).float()
                terms |= {
                    "stalled": still / walks.float().mean().clamp(min=1e-3),
                    "uneven": uneven / env.step_dt,
                    "contact": (body.on == w.on).float().mean(-1),
                }
                on = (~over).float()
                for k, x in {**terms, "fell": ended.float() / env.step_dt}.items():
                    x = x.mean() if k == "fell" else (x * on).sum() / on.sum().clamp(min=1)
                    totals[k] = totals.get(k, 0) + x / steps
        self.actor.norm.learn(torch.cat([s for s, _ in fresh]))
        return totals

    # --- The learned model ----------------------------------------------------------------

    def foresee(self, state, sent, lag, push, robot: Machine):
        body = self.dynamics.observer(state)
        return self.dynamics(state, body, sent, lag, push, robot)

    def stretch(self, size: int, length: int):
        """Random stretches of walks: states, and what the model is told at each step."""
        slots, robots = self.memory.windows(size, length)
        d = self.memory.data
        action, sent = d["action"][slots, robots], d["sent"][slots, robots]
        told = torch.cat([action[:, :, None], sent], 2)
        return (d["state"][slots, robots], told, d["lag"][slots, robots],
                d["push"][slots, robots], self.machine[robots])  # fmt: skip

    def learn_scales(self) -> None:
        state, told, lag, push, robot = self.stretch(self.cfg.robots, 1)
        with torch.no_grad():
            body = self.dynamics.observer(state[0])
            self.dynamics.norm.learn(
                self.dynamics.features(body, told[0], lag[0], push[0], robot)
            )  # fmt: skip

    def fit(self) -> dict[str, torch.Tensor]:
        cfg, out = self.cfg, []
        self.learn_scales()
        params = list(self.dynamics.net.parameters())
        for p in params:
            p.requires_grad_(True)
        for _ in range(cfg.fit_batches):
            truth, told, lag, push, robot = self.stretch(cfg.fit_size, cfg.fit_steps)
            state, guesses = truth[0], []
            for t in range(cfg.fit_steps - 1):
                state = self._foresee(state, told[t], lag[t], push[t], robot)
                guesses.append(state)
            errors = model_error(torch.stack(guesses), truth[1:])
            loss = model_loss(errors)
            descend(self.opts["model"], params, loss)
            out.append(torch.stack([loss, *errors.values()]).detach())
        mean = torch.stack(out).mean(0)
        return dict(zip(("loss", *(f"mse_{k}" for k in errors)), mean, strict=True))

    @torch.no_grad()
    def drift(self, steps: int = 32, size: int = 1024) -> dict[str, float]:
        """Errors at the end of the imagined span against what the simulator did."""
        truth, told, lag, push, robot = self.stretch(size, steps + 1)
        state = truth[0]
        for t in range(steps):
            state = self._foresee(state, told[t], lag[t], push[t], robot)
        a, b = state.split(PARTS, -1), truth[-1].split(PARTS, -1)
        moved = (truth[-1][:, :2] - truth[0][:, :2]).norm(dim=-1)
        return {
            "drift_pos_cm": 100 * float((a[0] - b[0]).norm(dim=-1).median()),
            "drift_joint_rad": float((a[2] - b[2]).square().mean().sqrt()),
            "drift_moved_cm": 100 * float(moved.median()),
        }

    # --- In imagination -------------------------------------------------------------------

    def moments(self, size: int) -> Moment:
        """Random remembered moments from which walks are imagined."""
        d = self.memory.data
        if self.sees:
            slots, robots = self.memory.windows(2 * size, 1, 5 * MAPS - 10)
            # A robot that fell again and again has had more maps since than are kept.
            kept = self.map_count[robots] - d["view_map"][slots[0], robots] < MAPS
            kept = kept.nonzero()[:size, 0]
            slots, robots = slots[0, kept], robots[kept]
        else:
            slots, robots = self.memory.windows(size, 1)
            slots = slots[0]
        if len(slots) < size:
            raise RuntimeError(f"only {len(slots)} of {size} moments still have their map")
        get = lambda name: d[name][slots, robots]  # noqa: E731
        state, view = get("state"), None
        task = Task(*(get(f"task_{f.name}") for f in fields(Task)))
        if self.sees:
            v = {k.removeprefix("view_"): get(k) for k in d if k.startswith("view_")}
            wide = self.maps[v.pop("map") % MAPS, robots]
            level = v.pop("level")
            view = View(View.prepare(wide), v["frame"], level, zero=level, **v)
        return Moment(
            state, self.dynamics.observer(state), task, get("sent"),
            self.memory.frames(slots, robots), get("lag"), get("imu"), self.machine[robots], view,
        )  # fmt: skip

    def pushes(self, size: int) -> torch.Tensor:
        """Forces (steps, n, 3) on the torso: a share of the walks gets one shove."""
        cfg, dev = self.cfg, self.device
        begin = torch.randint(cfg.dream_steps - 4, (size,), device=dev)
        last = begin + torch.randint(3, 13, (size,), device=dev)
        t = torch.arange(cfg.dream_steps, device=dev)[:, None]
        hit = (t >= begin) & (t < last) & (torch.rand(size, device=dev) < cfg.pushed)
        return hit[..., None] * cfg.push * (2 * torch.rand(size, 3, device=dev) - 1)

    def act(self, m: Moment) -> torch.Tensor:
        proprio, told = self.world.told(m)
        if self.sees:
            age = m.view.age[:, None] * self.world.dt
            _, lookups, _ = self.reader.look(proprio, told, age, m.view)
            told = self.reader.collect(told, age, m.view, lookups)
        with torch.autocast("cuda", torch.bfloat16):
            action = self.actor(torch.cat([proprio, told], -1))
        return Limit.apply(action.float(), self.cfg.longest_slope)

    def dream_step(self, m: Moment, push, evenness, threshold):
        with torch.no_grad():
            known = self.world.known(m)
        return (*self.world.step(m, self.act(m), push, evenness, threshold), known)

    def dream(self) -> dict[str, torch.Tensor]:
        """Imagine walks, improve the policy on their return, then fit the critic to them."""
        cfg = self.cfg
        frozen = [*self.dynamics.net.parameters(), *self.critic.net.parameters()]
        for p in frozen:
            p.requires_grad_(False)
        begin, end = cfg.even_from
        even = min(max((self.iteration - begin) / (end - begin), 0.0), 1.0)
        evenness = torch.tensor(even, device=self.device)
        limit = self.walk.scheduled(self.walk.cfg.threshold) if self.sees else 1e-6
        threshold = torch.tensor(max(limit, 1e-6), device=self.device)
        m, push = self.moments(cfg.dream_size), self.pushes(cfg.dream_size)
        ret, alive, rewards, ends, knowns = 0.0, 1.0, [], [], []
        for t in range(cfg.dream_steps):
            m, reward, over, known = self._dream(m, push[t], evenness, threshold)
            ret = ret + cfg.gamma**t * alive * reward
            alive = alive * (1 - over)
            rewards.append(reward.detach())
            ends.append(over.detach())
            knowns.append(known.detach())
        last = self.world.known(m)
        ceiling = BEST * self.world.dt / (1 - cfg.gamma)
        ret = ret + cfg.gamma**cfg.dream_steps * alive * self.critic(last).clamp(max=ceiling)
        params = [p for module in self.acting for p in module.parameters()]
        size = descend(self.opts["actor"], params, -ret.mean(), clip=0.1)
        rewards, ends = torch.stack(rewards), torch.stack(ends)
        knowns = torch.stack([*knowns, last.detach()])
        return {
            "return": ret.mean().detach(), "gradient": size, "survival": alive.mean().detach(),
            "reward": rewards.mean() / self.world.dt, "critic": self.judge(rewards, ends, knowns),
        }  # fmt: skip

    def judge(self, rewards, ends, knowns) -> torch.Tensor:
        cfg, params = self.cfg, list(self.critic.net.parameters())
        self.critic.norm.learn(knowns[:, ::8].flatten(0, 1))
        with torch.no_grad():
            goal = td_lambda(rewards, ends, self.critic(knowns), cfg.gamma, cfg.lam).flatten()
        for p in params:
            p.requires_grad_(True)
        x, losses = knowns[:-1].flatten(0, 1), []
        for part in torch.randperm(len(x), device=x.device).chunk(8):
            loss = (self.critic(x[part]) - goal[part]).square().mean()
            descend(self.opts["critic"], params, loss)
            losses.append(loss.detach())
        return torch.stack(losses).mean()

    def learn_landings(self, steps: int = 4, size: int = 2048) -> torch.Tensor | None:
        """Teach the first four lookups where the feet of the simulator's robots landed."""
        query, losses = self.reader.query, []
        for _ in range(steps):
            data = self.walk.landings.sample(size, min_age=12)
            if data is None:
                return None
            loss = query.loss(*data)
            descend(self.opts["landing"], list(query.parameters()), loss)
            losses.append(loss.detach())
        return torch.stack(losses).mean()

    # --- All of it --------------------------------------------------------------------------

    def iterate(self) -> dict[str, float]:
        cfg = self.cfg
        done = min(self.iteration / cfg.iterations, 1.0)
        rate = cfg.last_lr + (1 - cfg.last_lr) * 0.5 * (1 + math.cos(math.pi * done))
        for group in (g for opts in self.opts.values() for o in opts for g in o.param_groups):
            group["lr"] = cfg.lr * rate
        log = {f"sim/{k}": v for k, v in
               self.collect(cfg.steps[self.iteration % len(cfg.steps)]).items()}  # fmt: skip
        if len(self.memory) > cfg.fit_steps:
            log |= {f"model/{k}": v for k, v in self.fit().items()}
            if self.iteration >= cfg.warmup:
                for _ in range(cfg.dreams):
                    dreamt = self.dream()
                log |= {f"dream/{k}": v for k, v in dreamt.items()}
            if self.sees and (landing := self.learn_landings()) is not None:
                log["dream/landing"] = landing
        if self.sees:
            log |= self.env.extras.get("log", {})
        self.iteration += 1
        return log

    def save(self, path) -> None:
        torch.save(
            {
                "cfg": asdict(self.cfg), "iteration": self.iteration,
                "sim_step": self.env.common_step_counter,
                "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "model": self.dynamics.state_dict(), "walk": self.walk.state_dict(),
                "opts": {k: [o.state_dict() for o in v] for k, v in self.opts.items()},
            }, path,
        )  # fmt: skip

    def load(self, path) -> None:
        d = torch.load(path, map_location=self.device, weights_only=True)
        self.iteration, self.env.common_step_counter = d["iteration"], d["sim_step"]
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.dynamics.load_state_dict(d["model"])
        if self.sees:
            self.walk.load_state_dict(d["walk"])
        for k, group in self.opts.items():
            for o, state in zip(group, d["opts"][k], strict=True):
                o.load_state_dict(state)


def sim_reward(log: dict[str, torch.Tensor]) -> float:
    """The simulator's reward per second from its terms, comparable to ``dream/reward``."""
    return float(sum(WEIGHTS[k] * log[f"sim/{k}"] for k in WEIGHTS) + UNEVEN * log["sim/uneven"])
