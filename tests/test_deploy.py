"""The exported networks and the robot's control loop give what training gives."""

import json

import numpy as np
import pytest
import torch

from sole2.deploy import ANCHOR, COURSE, Anchor, Controller, Course, DeployEncoder, DeployPolicy
from sole2.encoder import Encoder
from sole2.maps import NX, NY
from sole2.odometry import CARRIES, CORNERS
from sole2.policy import PROPRIO


def test_exported_policy_equals_the_trained_one(either_folder):
    folder = either_folder
    policy = DeployPolicy(torch.load(folder / "model.pt", weights_only=False))
    robot = Controller(folder / "robot")
    rng = np.random.default_rng(0)
    for _ in range(3):
        feed = {
            "proprio": rng.normal(size=(1, PROPRIO)), "command": rng.normal(size=(1, 3)),
            "age": rng.uniform(0.02, 0.16, (1, 1)), "map": rng.uniform(-0.5, 0.5, (1, 4, NX, NY)),
        }  # fmt: skip
        feed = {k: v.astype(np.float32) for k, v in feed.items()}
        with torch.no_grad():
            want = policy(*(torch.from_numpy(v) for v in feed.values()))
        got = robot.policy.run(None, feed)
        for a, b in zip(want, got, strict=True):
            assert np.allclose(a.numpy(), b, atol=2e-4)


def test_exported_encoder_equals_the_trained_one_over_several_sweeps(folder):
    import onnxruntime as ort

    model = DeployEncoder(Encoder.load(folder / "encoder.pt", "cpu")).eval()
    exported = ort.InferenceSession(str(folder / "robot" / "encoder.onnx"))
    rng, state = np.random.default_rng(0), model.encoder.start(1)
    kept = state.numpy()
    for _ in range(3):
        counts = (rng.uniform(size=(1, 40, 112, 80)) < 0.02).astype(np.float32)
        motion = rng.normal(0, 0.05, (1, 4)).astype(np.float32)
        with torch.no_grad():
            want, state = model(torch.from_numpy(counts), torch.from_numpy(motion), state)
        got, kept = exported.run(None, {"counts": counts, "motion": motion, "state": kept})
        assert np.allclose(want.numpy(), got, atol=2e-3)


def test_the_loop_builds_the_same_proprioception_as_training(folder):
    robot = Controller(folder / "robot")
    q0 = robot.q0
    targets = robot.act([0.4, 0, 0], [1, 0, 0, 0], q0 + 0.1, np.full(29, 2.0), [0.5, 0, 0], 0.04)
    frame = robot.history[-1]
    assert frame[0] == pytest.approx(0.1)  # gyroscope x 0.25
    assert np.allclose(frame[3:6], [0, 0, -1])
    assert np.allclose(frame[6:35], 0.1, atol=1e-6) and np.allclose(frame[35:64], 0.1)
    assert np.allclose(frame[64:], 0.0)
    assert np.allclose(targets, q0 + robot.scale * robot.action)
    robot.act([0, 0, 0], [1, 0, 0, 0], q0, np.zeros(29), [0.5, 0, 0], 0.06)
    assert np.allclose(robot.history[-1][64:], 0.25 * (targets - q0) / robot.scale, atol=1e-4)


def test_a_standing_robot_is_held_in_its_place():
    anchor, turn = Anchor(**ANCHOR), 2.0
    ahead = np.array([np.cos(turn), np.sin(turn)])

    def go(stand, way, seconds):
        """Creep on at an even speed for this long; what is added to gravity at the end."""
        steps = round(seconds / 0.02)
        for _ in range(steps):
            at[:2] += way / steps
            shift = anchor.update(stand, at, 0.02)
        return shift

    at = np.array([3.0, -1.0, turn, 0.0])
    assert np.allclose(go(False, 0.7 * ahead, 1.0), 0)  # it walks
    assert np.allclose(go(True, 0.3 * ahead, 0.9), 0)  # and comes to a halt
    go(True, 0 * ahead, 0.2)
    # It creeps 10 cm back, so it takes itself to lean back more than it seems to.
    assert np.allclose(go(True, -0.1 * ahead, 2.0), [-0.03, 0], atol=2e-3)
    # Someone drags it 2 m away: from there it does not try to come back further than the leash.
    assert np.allclose(go(True, -2.0 * ahead, 2.0), [-0.075, 0], atol=2e-3)
    assert np.allclose(go(True, 0.25 * ahead, 2.0), 0, atol=2e-3)
    go(True, 0.25 * ahead, 2.0)
    assert np.abs(go(False, 0 * ahead, 0.1)).max() > 0.03  # fades instead of jumping
    assert np.allclose(go(False, 0 * ahead, 0.5), 0)


def test_a_robot_that_drifts_off_its_course_comes_back():
    """It walks to its left with a pull of 8 cm/s to its front, first facing north, then turning."""
    for turning in (0.0, 0.3):
        course, at, dt = Course(**COURSE), np.array([3.0, -1.0, np.pi / 2, 0.0]), 0.02
        start = at.copy()
        for _ in range(500):
            ahead, left, _ = course.update([0.0, 0.3, turning], at)
            c, s = np.cos(at[2]), np.sin(at[2])
            ahead += 0.08
            at += dt * np.array([c * ahead - s * left, s * ahead + c * left, turning, 0])
            if not turning:
                assert abs(at[1] - start[1]) < 0.15  # instead of 80 cm
        if not turning:
            assert np.allclose(at[0] - start[0], -3.0, atol=0.01)  # as fast as it was told to
        # The pull is made up for, and the course turned along with the robot.
        assert np.allclose(course.update([0.0, 0.3, turning], at)[:2], [-0.08, 0.3], atol=0.02)
    # However far somebody drags it away, it is never told to come back faster than this.
    at[:2] += 5.0
    ahead, left, _ = course.update([-0.4, 0.0, 0.0], at)
    assert np.isclose(np.hypot(ahead + 0.4, left), COURSE["gain"] * COURSE["leash"])
    # Straight ahead and standing are as they were, and the way until then is forgotten.
    for command in ([0.7, 0.0, 0.2], [0.0, 0.0, 0.0]):
        assert (course.update(command, at) == command).all()
    assert np.allclose(course.update([-0.4, 0.0, 0.0], at), [-0.4, 0, 0])


def test_only_a_standing_robot_doubts_its_attitude_sensor(folder):
    robot = Controller(folder / "robot")
    still = ([0, 0, 0], [1, 0, 0, 0], robot.q0, np.zeros(29))
    for command, lean in (([0.5, 0, 0], 0.0), ([0, 0, 0], 0.03)):
        robot.reset()
        for k in range(100):
            robot.odometry.moved[0] = 0.1 * (k > 60)
            robot.act(*still, command, 0.04)
        assert np.allclose(robot.history[-1][3:6], [lean, 0, -1], atol=1e-4)


def test_constants_follow_the_motor_order_of_the_g1(folder):
    robot = json.loads((folder / "robot" / "robot.json").read_text())
    legs = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
    arms = [
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    ]
    want = [f"{s}_{j}_joint" for s in ("left", "right") for j in legs]
    want += [f"waist_{j}_joint" for j in ("yaw", "roll", "pitch")]
    want += [f"{s}_{j}_joint" for s in ("left", "right") for j in arms]
    assert robot["joints"] == want
    limit, kp = np.array(robot["torque_limit"]), np.array(robot["kp"])
    linkage = np.array(
        ["ankle" in n or n in ("waist_roll_joint", "waist_pitch_joint") for n in want]
    )
    assert np.allclose(limit[linkage], 35)
    # The actions keep mjlab's scale, which takes 50 Nm for these joints.
    assert np.allclose(np.array(robot["action_scale"]) * kp, 0.25 * np.where(linkage, 50, limit))


def test_the_robot_knows_its_feet_and_their_loads(folder):
    """Against MuJoCo: a robot standing on a tilted floor, with only its joints and its IMU."""
    import mujoco

    from sole2.robot import robot_cfg

    robot = Controller(folder / "robot")
    spec = robot_cfg().build().spec
    floor = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    floor.quat = [np.cos(0.03), 0, np.sin(0.03), 0]
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:] = model.key_qpos[0]
    data.qpos[3:7] = [np.cos(0.4), 0, 0, np.sin(0.4)]
    motor = [
        robot.robot["joints"].index(model.joint(model.actuator_trnid[k, 0]).name) for k in range(29)
    ]
    data.ctrl[:] = robot.q0[motor]
    feet = [model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
    # Let it stand for a moment, its knees giving way a little.
    for _ in range(250):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    robot.feel(data.qvel[3:6], data.qpos[3:7], data.qpos[7:], data.qfrc_actuator[6:])
    for i, foot in enumerate(feet):
        world = data.xpos[foot] + np.array(CORNERS) @ data.xmat[foot].reshape(3, 3).T
        assert np.allclose(world - data.qpos[:3], robot.odometry.corners[i], atol=1e-5)
    # Torques show the weight above the legs in full and the legs' own weight in part.
    weight = model.body_subtreemass[1] * 9.81
    hips = [model.body(f"{s}_hip_pitch_link").id for s in ("left", "right")]
    assert weight - 9.81 * model.body_subtreemass[hips].sum() < robot.loads.sum() < weight
    # Hanging by the pelvis, no foot carries anything.
    held = model.key_qpos[0][:7] + np.array([0, 0, 1, 0, 0, 0, 0])
    for _ in range(500):
        data.qpos[:7], data.qvel[:6] = held, 0
        mujoco.mj_step(model, data)
    robot.feel(data.qvel[3:6], data.qpos[3:7], data.qpos[7:], data.qfrc_actuator[6:])
    assert robot.loads.max() < CARRIES
