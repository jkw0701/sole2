"""Physics of Isaac Sim (PhysX) for scripts/sim2sim.py --physics isaac, which starts this program.

Runs in Isaac Sim's own Python, without a window and without the GPU:
    ~/isaacsim/python.sh scripts/physx_server.py SOCKET --portable-root FOLDER
Walks connect one after the other. Each describes its robot and its ground (see
sole2.isaac.describe) and sends joint targets, step by step; the answer is the robot's state 2 ms
later. A walk that is over hangs up. The program ends, and removes its folder, as soon as whoever
started it closes its standard input or ends.
"""

import io
import math
import os
import shutil
import socket
import sys
import threading

import numpy as np
from isaacsim import SimulationApp

app = SimulationApp({"headless": True}, experience=os.path.splitext(__file__)[0] + ".kit")

import omni.physics.tensors as tensors  # noqa: E402
import omni.physx  # noqa: E402
from pxr import (  # noqa: E402
    Gf,
    PhysxSchema,
    Sdf,
    Usd,
    UsdGeom,
    UsdPhysics,
    UsdShade,
    UsdUtils,
    Vt,
)

SPHERE = 2  # of mujoco.mjtGeom; the other shapes are capsules
ORDER = 61  # joint targets, torques on the joints, force on the torso


def quat(q) -> Gf.Quatf:
    return Gf.Quatf(*(float(v) for v in q))


def vec(v) -> Gf.Vec3f:
    return Gf.Vec3f(*(float(x) for x in v))


def multiply(a, b) -> np.ndarray:
    """Product of quaternions (w, x, y, z)."""
    w, v, u, s = a[0], np.asarray(a[1:]), b[0], np.asarray(b[1:])
    return np.array([w * u - v @ s, *(w * s + u * v + np.cross(v, s))])


def rotate(q, v) -> np.ndarray:
    w, u = q[0], np.asarray(q[1:])
    return v + 2 * np.cross(u, np.cross(u, v) + w * np.asarray(v))


def onto(axis) -> np.ndarray:
    """Quaternion that turns the x axis onto a unit vector."""
    if axis[0] < -0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0])
    q = np.array([1 + axis[0], 0.0, -axis[2], axis[1]])
    return q / np.linalg.norm(q)


def place(prim, pos, turn) -> None:
    x = UsdGeom.Xformable(prim)
    x.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in pos)))
    x.AddOrientOp().Set(quat(turn))


def material(stage, path: str, friction: float) -> UsdShade.Material:
    out = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(out.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(out.GetPrim()).CreateFrictionCombineModeAttr("multiply")
    return out


def solid(prim, stuff: UsdShade.Material) -> None:
    UsdPhysics.CollisionAPI.Apply(prim)
    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr(0.01)
    api.CreateRestOffsetAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        stuff, UsdShade.Tokens.weakerThanDescendants, "physics"
    )


def add_ground(stage, path: str, d: dict) -> None:
    """The heights as a triangle mesh, at rest."""
    h, cell = d["heights"], float(d["cell"])
    n, m = h.shape
    x = (np.arange(n) - 0.5 * (n - 1)) * cell + d["centre"][0]
    y = (np.arange(m) - 0.5 * (m - 1)) * cell + d["centre"][1]
    points = np.stack([*np.meshgrid(x, y, indexing="ij"), h], -1).reshape(-1, 3)
    a = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    faces = np.stack([a, a + m, a + m + 1, a, a + m + 1, a + 1], -1)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(2 * len(a), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
    solid(mesh.GetPrim(), material(stage, path + "_stuff", 1.0))
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")


def add_robot(stage, path: str, d: dict) -> None:
    """Bodies, shapes and motors, all joints at zero."""
    names = [str(n) for n in d["bodies"]]
    stuff = material(stage, path + "/stuff", float(d["friction"]))
    for b, name in enumerate(names):
        body = UsdGeom.Xform.Define(stage, f"{path}/{name}").GetPrim()
        place(body, d["pos"][b], d["turn"][b])
        UsdPhysics.RigidBodyAPI.Apply(body)
        api = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
        api.CreateLinearDampingAttr(0.0)
        api.CreateAngularDampingAttr(0.0)
        api.CreateMaxDepenetrationVelocityAttr(3.0)
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateMassAttr(float(d["mass"][b]))
        mass.CreateCenterOfMassAttr(vec(d["com"][b]))
        mass.CreateDiagonalInertiaAttr(vec(d["inertia"][b]))
        mass.CreatePrincipalAxesAttr(quat(d["axes"][b]))
    for g, (b, kind) in enumerate(zip(d["shape_body"], d["shape_kind"], strict=True)):
        spot = f"{path}/{names[b]}/shape_{g}"
        size = d["shape_size"][g]
        if kind == SPHERE:
            shape = UsdGeom.Sphere.Define(stage, spot)
        else:
            shape = UsdGeom.Capsule.Define(stage, spot)
            shape.CreateAxisAttr("Z")
            shape.CreateHeightAttr(2 * float(size[1]))
        shape.CreateRadiusAttr(float(size[0]))
        place(shape.GetPrim(), d["shape_pos"][g], d["shape_turn"][g])
        solid(shape.GetPrim(), stuff)
    for a, b in d["apart"]:  # bodies that may overlap
        api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(f"{path}/{names[a]}"))
        api.CreateFilteredPairsRel().AddTarget(f"{path}/{names[b]}")
    degree = math.pi / 180
    for j, name in enumerate(d["joints"]):
        b, parent = j + 1, int(d["parent"][j + 1])
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{path}/joints/{name}")
        joint.CreateBody0Rel().SetTargets([f"{path}/{names[parent]}"])
        joint.CreateBody1Rel().SetTargets([f"{path}/{names[b]}"])
        joint.CreateAxisAttr("X")
        along = onto(d["axis"][j])
        joint.CreateLocalPos0Attr(vec(d["offset"][b] + rotate(d["offset_turn"][b], d["anchor"][j])))
        joint.CreateLocalRot0Attr(quat(multiply(d["offset_turn"][b], along)))
        joint.CreateLocalPos1Attr(vec(d["anchor"][j]))
        joint.CreateLocalRot1Attr(quat(along))
        joint.CreateLowerLimitAttr(float(d["range"][j, 0]) / degree)
        joint.CreateUpperLimitAttr(float(d["range"][j, 1]) / degree)
        motor = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        motor.CreateTypeAttr("force")
        motor.CreateStiffnessAttr(float(d["kp"][j]) * degree)
        motor.CreateDampingAttr(float(d["kd"][j]) * degree)
        motor.CreateMaxForceAttr(float(d["limit"][j]))
        api = PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
        api.CreateArmatureAttr(float(d["armature"][j]))
        api.CreateJointFrictionAttr(0.0)
        api.CreateMaxJointVelocityAttr(1e5)
    root = stage.GetPrimAtPath(f"{path}/{names[0]}")
    UsdPhysics.ArticulationRootAPI.Apply(root)
    api = PhysxSchema.PhysxArticulationAPI.Apply(root)
    api.CreateEnabledSelfCollisionsAttr(True)
    api.CreateSolverPositionIterationCountAttr(8)
    api.CreateSolverVelocityIterationCountAttr(1)
    api.CreateSleepThresholdAttr(0.0)
    api.CreateStabilizationThresholdAttr(0.0)


def receive(link: socket.socket, size: int) -> bytes | None:
    """This many bytes, or None if the other side has hung up."""
    parts = []
    while size:
        part = link.recv(size)
        if not part:
            return None
        parts.append(part)
        size -= len(part)
    return b"".join(parts)


def make_stage(d: dict) -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    scene = UsdPhysics.Scene.Define(stage, "/scene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    api = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    api.CreateEnableGPUDynamicsAttr(False)
    api.CreateBroadphaseTypeAttr("MBP")
    api.CreateSolverTypeAttr("TGS")
    api.CreateTimeStepsPerSecondAttr(round(1 / float(d["dt"])))
    UsdGeom.Xform.Define(stage, Sdf.Path("/world"))
    add_ground(stage, "/world/ground", d)
    add_robot(stage, "/world/robot", d)
    return stage


def walk(link: socket.socket, d: dict) -> None:
    """One robot from its start until the other side hangs up."""
    dt, one = float(d["dt"]), np.zeros(1, dtype=np.int32)
    stage, cache = make_stage(d), UsdUtils.StageCache.Get()
    number = cache.Insert(stage).ToLongInt()
    physics = omni.physx.get_physx_simulation_interface()
    physics.attach_stage(number)
    physics.simulate(dt, 0.0)  # only this puts the robot into the scene
    physics.fetch_results()
    view = tensors.create_simulation_view("numpy", number)
    arm = view.create_articulation_view("/world/robot/" + str(d["bodies"][0]))
    torso = view.create_rigid_body_view("/world/robot/" + str(d["pushed"]))
    joints = [str(j) for j in d["joints"]]
    column = [joints.index(name) for name in arm.shared_metatype.dof_names]

    def row(values) -> np.ndarray:
        return np.asarray(values, dtype=np.float32)[None]

    begin = d["start"]
    arm.set_root_transforms(row([*begin[:3], *begin[[4, 5, 6, 3]]]), one)
    arm.set_root_velocities(np.zeros((1, 6), dtype=np.float32), one)
    arm.set_dof_positions(row(d["q"][column]), one)
    arm.set_dof_velocities(np.zeros((1, len(joints)), dtype=np.float32), one)
    link.sendall(b"ready")
    step, com = 0, d["com"][0]
    while (order := receive(link, 8 * ORDER)) is not None:
        order = np.frombuffer(order)
        arm.set_dof_position_targets(row(order[:29][column]), one)
        arm.set_dof_actuation_forces(row(order[29:58][column]), one)
        torso.apply_forces(row(order[58:]), one, True)
        physics.simulate(dt, step * dt)
        physics.fetch_results()
        step += 1
        root, speed = arm.get_root_transforms()[0], arm.get_root_velocities()[0].astype(float)
        state = np.empty(71)
        turn, spin = root[[6, 3, 4, 5]].astype(float), speed[3:]
        state[:3], state[3:7] = root[:3], turn
        # PhysX gives the velocity of the centre of mass.
        state[7:10] = speed[:3] - np.cross(spin, rotate(turn, com))
        state[10:13] = spin
        state[13:42][column], state[42:71][column] = arm.get_dof_positions()[0], arm.get_dof_velocities()[0]  # fmt: skip
        link.sendall(state.tobytes())
    view.invalidate()
    physics.detach_stage()
    cache.Erase(stage)


def end_with_parent(folder: str) -> None:
    sys.stdin.buffer.read()  # returns when the other end is closed
    shutil.rmtree(folder, ignore_errors=True)
    os._exit(0)


def main() -> None:
    path = os.path.abspath(sys.argv[1])
    threading.Thread(target=end_with_parent, args=(os.path.dirname(path),), daemon=True).start()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen()
    while True:
        link, _ = server.accept()
        size = int.from_bytes(receive(link, 4), "little")
        with np.load(io.BytesIO(receive(link, size))) as f:
            d = {k: f[k] for k in f.files}
        walk(link, d)
        link.close()


if __name__ == "__main__":
    main()
