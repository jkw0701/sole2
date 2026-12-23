"""The robot in Isaac Sim's physics engine is the same as in MuJoCo. Needs Isaac Sim 4.5."""

import math

import mujoco
import numpy as np
import pytest

from sole2 import terrain
from sole2.isaac import ISAAC, Body, Server
from sole2.mjrobot import DT, build


@pytest.fixture(scope="module")
def server():
    if not (ISAAC / "python.sh").exists():
        pytest.skip("Isaac Sim is not installed")
    server = Server()
    yield server
    server.close()


def robots(rng) -> tuple[mujoco.MjModel, mujoco.MjData, mujoco.MjData, np.ndarray]:
    """Twice the same robot, over flat ground."""
    heights = np.zeros((81, 81))
    model = build(heights, np.zeros(2))
    data, twin = mujoco.MjData(model), mujoco.MjData(model)
    data.qpos[:] = model.key_qpos[0]
    data.qpos[7:] += rng.uniform(-0.15, 0.15, 29)
    twin.qpos[:] = data.qpos
    return model, data, twin, heights


def test_a_falling_robot_moves_alike_in_both_engines(server):
    """Without contacts the masses, joints and motors decide everything."""
    rng = np.random.default_rng(0)
    model, data, twin, heights = robots(rng)
    joint = [model.actuator_trnid[k, 0] - 1 for k in range(model.nu)]
    for d in (data, twin):
        d.qpos[2] = 3.0
    data.ctrl[:] = twin.ctrl[:] = data.qpos[7:][joint] + rng.uniform(-0.4, 0.4, 29)
    body = Body(server, model, heights, np.zeros(2))
    before, twist = data.qpos[7:].copy(), 0.0
    for k in range(100):
        mujoco.mj_step(model, data)
        body.step(model, twin)
        if k > 5:
            pull = data.sensor("imu_lin_acc").data - twin.sensor("imu_lin_acc").data
            twist = max(twist, np.abs(pull).max())
    body.close()
    assert data.ncon == 0  # a hand that hits the thigh bounces off differently
    assert np.abs(data.qpos[7:] - before).max() > 0.25  # the motors have worked
    assert np.allclose(data.qpos[7:], twin.qpos[7:], atol=0.004)
    assert np.allclose(data.qpos[:3], twin.qpos[:3], atol=0.002)
    assert np.allclose(data.qpos[3:7], twin.qpos[3:7], atol=0.004)
    assert np.allclose(data.qvel, twin.qvel, atol=0.1)
    assert twist < 3.0


def test_a_standing_robot_weighs_the_same_in_both_engines(server):
    """The motors of the legs carry it: the law of the drives, the ground and its friction."""
    model, data, twin, heights = robots(np.random.default_rng(1))
    joint = [model.actuator_trnid[k, 0] - 1 for k in range(model.nu)]
    for d in (data, twin):
        d.qpos[7:] = model.key_qpos[0][7:]
        d.ctrl[:] = d.qpos[7:][joint]
        d.qpos[2] = 0.77
    body = Body(server, model, heights, np.zeros(2))
    knee = [model.joint(f"{s}_knee_joint").dofadr[0] for s in ("left", "right")]
    torque = []
    for _ in range(round(0.6 / DT)):
        mujoco.mj_step(model, data)
        body.step(model, twin)
        torque.append([data.qfrc_actuator[knee].sum(), twin.qfrc_actuator[knee].sum()])
    body.close()
    there, here = np.mean(torque[-100:], axis=0)
    assert abs(there) > 5
    assert there == pytest.approx(here, rel=0.15)
    assert twin.qpos[2] == pytest.approx(data.qpos[2], abs=0.01)


@pytest.mark.parametrize(("friction", "least", "most"), [(0.1, 0.06, 1.0), (0.8, 0.0, 0.05)])
def test_a_robot_slides_down_a_slope_alike_in_both_engines(server, friction, least, most):
    """The friction of the feet: one floor on which they slide, one on which they hold."""
    tilt = math.radians(20)
    heights = np.tile((np.arange(81) - 40) * terrain.CELL * math.tan(tilt), (81, 1))
    model = build(heights, np.zeros(2), friction)
    data, twin = mujoco.MjData(model), mujoco.MjData(model)
    joint = [model.actuator_trnid[k, 0] - 1 for k in range(model.nu)]
    for d in (data, twin):  # upright on the slope, which falls to its right
        d.qpos[:] = model.key_qpos[0]
        d.qpos[:3] = 0.765 * np.array([0, -math.sin(tilt), math.cos(tilt)])
        d.qpos[3:7] = math.cos(tilt / 2), math.sin(tilt / 2), 0, 0
        d.ctrl[:] = d.qpos[7:][joint]
        mujoco.mj_kinematics(model, d)
    body, foot = Body(server, model, heights, np.zeros(2)), model.body("left_ankle_roll_link")
    start = data.xpos[foot.id].copy()
    for _ in range(round(0.4 / DT)):
        mujoco.mj_step(model, data)
        body.step(model, twin)
    body.close()
    there, here = (np.linalg.norm(d.xpos[foot.id] - start) for d in (data, twin))
    print(f"slid {there:.3f} m in MuJoCo, {here:.3f} m in PhysX")
    assert least <= there <= most
    assert here == pytest.approx(there, rel=0.1, abs=0.005)
