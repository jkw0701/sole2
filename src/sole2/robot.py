"""The robot: mjlab's G1 with the limits that its maker gives.

The maker sells several G1 with 29 joints, which differ in gears and motors. mjlab models
the one whose machine type is 5 (g1_29dof_rev_1_0); the robot reports its type, and
deploy/controller refuses to walk any other.
"""

from __future__ import annotations

from dataclasses import replace

from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1
from mjlab.entity import EntityCfg

MACHINE_TYPE = 5
LINKAGE_TORQUE = 35.0
"""Limit (Nm) of the ankles and of waist roll and pitch in the maker's URDF; mjlab takes 50."""
MOTOR_SPEED = {
    ".*_hip_pitch_joint": 32.0, ".*_hip_roll_joint": 20.0, ".*_hip_yaw_joint": 32.0,
    ".*_knee_joint": 20.0, ".*_ankle_.*": 30.0, "waist_yaw_joint": 32.0,
    "waist_(roll|pitch)_joint": 30.0, ".*_(shoulder|elbow).*": 37.0,
    ".*_wrist_roll_joint": 37.0, ".*_wrist_(pitch|yaw)_joint": 22.0,
}  # fmt: skip
"""Top speed (rad/s) of each joint in the same URDF."""
ACTION_SCALE = g1.G1_ACTION_SCALE
"""Radians per unit of action; mjlab's, a quarter of its torque limit over the stiffness."""


def robot_cfg() -> EntityCfg:
    cfg = g1.get_g1_robot_cfg()
    linkages = (g1.G1_ACTUATOR_WAIST, g1.G1_ACTUATOR_ANKLE)
    actuators = tuple(
        replace(a, effort_limit=LINKAGE_TORQUE) if a in linkages else a
        for a in cfg.articulation.actuators
    )
    cfg.articulation = replace(cfg.articulation, actuators=actuators)
    return cfg
