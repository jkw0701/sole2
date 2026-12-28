"""The differentiable leg and torso chain against MuJoCo."""

import mujoco
import numpy as np
import pytest
import torch
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec
from mjlab.utils.lab_api.math import matrix_from_quat

from sole2.kinematics import LINKS, Kinematics


@pytest.fixture(scope="module")
def robot():
    model = get_spec().compile()
    names = tuple(model.joint(j).name for j in range(1, model.njnt))
    return model, Kinematics(model, names, prefix="").double()


def _random_state(model, rng):
    data = mujoco.MjData(model)
    data.qpos[:3] = rng.normal(size=3)
    quat = rng.normal(size=4)
    data.qpos[3:7] = quat / np.linalg.norm(quat)
    data.qpos[7:] = rng.uniform(-1, 1, model.nq - 7)
    data.qvel[:] = rng.normal(size=model.nv)
    mujoco.mj_forward(model, data)
    return data


def _links(chain, data):
    t = lambda x: torch.tensor(np.array(x)).double()[None]  # noqa: E731
    rot = matrix_from_quat(t(data.qpos[3:7]))
    spin = (rot @ t(data.qvel[3:6])[..., None])[..., 0]  # MuJoCo keeps it in the pelvis frame
    return chain(t(data.qpos[:3]), rot, t(data.qpos[7:]), t(data.qvel[:3]), spin, t(data.qvel[6:]))


def test_links_are_where_mujoco_has_them_and_move_as_fast(robot):
    model, chain = robot
    rng = np.random.default_rng(0)
    for _ in range(5):
        data = _random_state(model, rng)
        pos, rot, vel, spin = (x[0].numpy() for x in _links(chain, data))
        for i, name in enumerate(LINKS):
            body = model.body(name).id
            np.testing.assert_allclose(pos[i], data.xpos[body], atol=1e-6)
            np.testing.assert_allclose(rot[i], data.xmat[body].reshape(3, 3), atol=1e-6)
            twist = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, twist, 0)
            np.testing.assert_allclose(spin[i], twist[:3], atol=1e-5)
            np.testing.assert_allclose(vel[i], twist[3:], atol=1e-5)


def test_gradients_reach_the_joints(robot):
    model, chain = robot
    data = _random_state(model, np.random.default_rng(1))
    q = torch.tensor(data.qpos[7:]).double()[None].requires_grad_()
    zero, eye = torch.zeros(1, 3).double(), torch.eye(3).double()[None]
    feet = lambda q: chain(zero, eye, q, zero, zero, torch.zeros_like(q))[0]  # noqa: E731
    assert torch.autograd.gradcheck(feet, (q,), atol=1e-5)
