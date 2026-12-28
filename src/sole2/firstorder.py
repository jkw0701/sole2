"""First-order model-based training of the walking policy (paper, Sec. 3.3).

Every iteration lets the robots walk in the simulator, fits the learned dynamics to what
happened, imagines 0.64 s of walking from remembered moments, and follows the gradient of the
imagined return, which a critic extends beyond them, back into the policy. PPO instead
estimates that gradient from sampled returns; see ``sole2.ppo``.

The scheme is SuperMimic's (github.com/HybridRobotics/supermimic, Apache-2.0): replay buffer,
8-step fitting, Muon with Adam, clipped actor gradients, a policy without noise of its own.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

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
from sole2.imagine import BEST, UNEVEN, WEIGHTS, Imagination, Moment, Score, Task
from sole2.kinematics import Kinematics
from sole2.policy import HISTORY, PROPRIO
from sole2.task import POSE_TOLERANCE, PUSH, WalkEnv, WalkEnvCfg, make_env_cfg
from sole2.walk import WalkCfg

KNOWN = 4 + 9 + 2 * JOINTS + 12 + 4 + 15 + 4 + 2 * JOINTS + 3 + 5


@dataclass(kw_only=True)
class TrainCfg:
    robots: int = 4096
    remembered: int = 400
    """Control steps per robot in the replay buffer (8 s)."""
    steps: tuple[int, ...] = (2, 3)
    """Control steps between two updates, in turn: 2.5 per robot, as in the paper."""
    explore: float = 0.2
    """Largest noise in the actions of the simulator's robots; half of them have none."""
    fit_batches: int = 10
    fit_size: int = 2048
    fit_steps: int = 8
    dreams: int = 2
    """Policy updates per iteration."""
    dream_size: int = 2048
    dream_steps: int = 32
    pushed: float = 0.3
    push: float = PUSH
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 2e-4
    warmup: int = 100
    """Iterations in which only the model learns."""
    even_from: tuple[int, int] = (1000, 3000)
    """Iterations over which the reward for even steps comes in: it hinders the first ones."""
    actor: tuple[int, ...] = (1024, 512, 256)
    critic: tuple[int, ...] = (512, 256)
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

    def windows(self, size: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Slots (length, size) of random unbroken stretches of a walk, and their robots."""
        over = self.data["over"]
        robots = torch.randint(over.shape[1], (4 * size,), device=over.device)
        last = torch.randint(len(self) - length + 1, (4 * size,), device=over.device)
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


def optimizers(module: nn.Module, lr: float, betas=(0.9, 0.999)) -> list[torch.optim.Optimizer]:
    """Muon for the matrices between the first and the last layer, Adam for the rest."""
    inner = [m.weight for m in module.net if isinstance(m, nn.Linear)][1:-1]
    ids = {id(p) for p in inner}
    rest = [p for p in module.parameters() if id(p) not in ids]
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
        self.world = Imagination(dynamics, score).to(dev)
        self.dynamics = self.world.dynamics
        self.actor, self.critic = Walker(cfg.actor).to(dev), Critic(cfg.critic).to(dev)
        self.opts = {
            "model": optimizers(self.dynamics, cfg.lr),
            "actor": optimizers(self.actor, cfg.lr, (0.9, 0.95)),
            "critic": optimizers(self.critic, cfg.lr),
        }
        self.memory, self.iteration = Memory(cfg.remembered), 0
        n = env.num_envs
        self.sent = torch.zeros(n, 2, JOINTS, device=dev)
        self.noise = cfg.explore * (torch.rand(n, 1, device=dev) * 2 - 1).clamp(min=0)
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
        return Task(w.command[:, :2].clone(), w.heading.clone(), turn, stand,
                    w.air.float(), w.lead.clone())  # fmt: skip

    def collect(self, steps: int) -> dict[str, torch.Tensor]:
        """Walk on in the simulator; returns its rewards, term by term."""
        w, env = self.walk, self.env
        totals: dict[str, torch.Tensor] = {}
        fresh = []
        with torch.no_grad():  # not inference mode: the memory is used in training
            for _ in range(steps):
                w.observe()
                seen = torch.cat([w.proprio, w.command], -1)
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
                    speed=task.speed, heading=task.heading, turn=task.turn_rate, stand=task.stand,
                    air=task.air, lead=task.lead,
                )  # fmt: skip
                self.sent = torch.where(over[:, None, None], 0.0, sent[:, :2])
                fresh.append((seen, state))
                # Rewards as in the imagined walks, for the robots that go on.
                body = self.dynamics.observer(self.state())
                motors, own = self.dynamics.motors, self.machine
                q, _, _, qd = state[:, 7:].split((JOINTS, 3, 3, JOINTS), -1)
                torque = motors.torque(motors.target(sent, lag, own), q, qd, own)
                terms = self.world.score(body, command, task.stand, action, before, torque)
                terms["uneven"] = task.after(body, env.step_dt)[1] / env.step_dt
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
        slots, robots = self.memory.windows(size, 1)
        slots, d = slots[0], self.memory.data
        get = lambda name: d[name][slots, robots]  # noqa: E731
        state = get("state")
        task = Task(get("speed"), get("heading"), get("turn"), get("stand"), get("air"),
                    get("lead"))  # fmt: skip
        return Moment(
            state, self.dynamics.observer(state), task, get("sent"),
            self.memory.frames(slots, robots), get("lag"), get("imu"), self.machine[robots],
        )  # fmt: skip

    def pushes(self, size: int) -> torch.Tensor:
        """Forces (steps, n, 3) on the torso: a share of the walks gets one shove."""
        cfg, dev = self.cfg, self.device
        begin = torch.randint(cfg.dream_steps - 4, (size,), device=dev)
        last = begin + torch.randint(3, 13, (size,), device=dev)
        t = torch.arange(cfg.dream_steps, device=dev)[:, None]
        hit = (t >= begin) & (t < last) & (torch.rand(size, device=dev) < cfg.pushed)
        return hit[..., None] * cfg.push * (2 * torch.rand(size, 3, device=dev) - 1)

    def dream_step(self, m: Moment, push, evenness):
        known = self.world.known(m)
        with torch.autocast("cuda", torch.bfloat16):
            action = self.actor(self.world.seen(m))
        return (*self.world.step(m, action.float(), push, evenness), known)

    def dream(self) -> dict[str, torch.Tensor]:
        """Imagine walks, improve the policy on their return, then fit the critic to them."""
        cfg = self.cfg
        frozen = [*self.dynamics.net.parameters(), *self.critic.net.parameters()]
        for p in frozen:
            p.requires_grad_(False)
        begin, end = cfg.even_from
        even = min(max((self.iteration - begin) / (end - begin), 0.0), 1.0)
        evenness = torch.tensor(even, device=self.device)
        m, push = self.moments(cfg.dream_size), self.pushes(cfg.dream_size)
        ret, alive, rewards, ends, knowns = 0.0, 1.0, [], [], []
        for t in range(cfg.dream_steps):
            m, reward, over, known = self._dream(m, push[t], evenness)
            ret = ret + cfg.gamma**t * alive * reward
            alive = alive * (1 - over)
            rewards.append(reward.detach())
            ends.append(over.detach())
            knowns.append(known.detach())
        last = self.world.known(m)
        ceiling = BEST * self.world.dt / (1 - cfg.gamma)
        ret = ret + cfg.gamma**cfg.dream_steps * alive * self.critic(last).clamp(max=ceiling)
        params = list(self.actor.net.parameters())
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

    # --- All of it --------------------------------------------------------------------------

    def iterate(self) -> dict[str, float]:
        cfg = self.cfg
        log = {f"sim/{k}": v for k, v in
               self.collect(cfg.steps[self.iteration % len(cfg.steps)]).items()}  # fmt: skip
        if len(self.memory) > cfg.fit_steps:
            log |= {f"model/{k}": v for k, v in self.fit().items()}
            if self.iteration >= cfg.warmup:
                for _ in range(cfg.dreams):
                    dreamt = self.dream()
                log |= {f"dream/{k}": v for k, v in dreamt.items()}
        self.iteration += 1
        return log

    def save(self, path) -> None:
        torch.save(
            {
                "cfg": asdict(self.cfg), "iteration": self.iteration,
                "sim_step": self.env.common_step_counter,
                "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "model": self.dynamics.state_dict(),
                "opts": {k: [o.state_dict() for o in v] for k, v in self.opts.items()},
            }, path,
        )  # fmt: skip

    def load(self, path) -> None:
        d = torch.load(path, map_location=self.device, weights_only=True)
        self.iteration, self.env.common_step_counter = d["iteration"], d["sim_step"]
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.dynamics.load_state_dict(d["model"])
        for k, group in self.opts.items():
            for o, state in zip(group, d["opts"][k], strict=True):
                o.load_state_dict(state)


def sim_reward(log: dict[str, torch.Tensor]) -> float:
    """The simulator's reward per second from its terms, comparable to ``dream/reward``."""
    return float(sum(WEIGHTS[k] * log[f"sim/{k}"] for k in WEIGHTS) + UNEVEN * log["sim/uneven"])
