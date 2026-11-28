"""Unitree G1 29-DoF robot configuration for MJLab.

The MJCF is MJLab's own G1 model (``mjlab/asset_zoo/robots/unitree_g1``,
pinned with MJLab), verified by SHA-256. The LAFAN1 G1 retargets were made on
``g1-mode_13_15.xml``; it has the same joint names, order, ranges and axes and
puts the 14 tracked link origins within 5 mm of this model over the corpus.
This module owns the project actuation: BeyondMimic PD gains, armatures,
effort limits and action scales per motor group, and the knees-bent default
pose. The joint-name mapping is explicit; no positional order is inherited.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import mujoco
from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

ROBOT_ID = "unitree_g1_29dof"
MJCF_SHA256 = "febdcbeffbbf84051556ae41a5ac1b43fb479a5d76bdb3f54824dbc2721c20aa"

# Action order: Unitree SDK order, which is also the MJCF joint order and the
# joint order of the LAFAN1 G1 retargets.
ACTION_JOINT_NAMES: tuple[str, ...] = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)
NUM_ACTIONS = len(ACTION_JOINT_NAMES)

# BeyondMimic G1 motor-group armatures and PD design rule (BM-actuation,
# whole_body_tracking@9db9158 robots/g1.py), equal to MJLab's and PartyMimic's.
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425
NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz
DAMPING_RATIO = 2.0


def _stiffness(armature: float) -> float:
  return armature * NATURAL_FREQ**2


def _damping(armature: float) -> float:
  return 2.0 * DAMPING_RATIO * armature * NATURAL_FREQ


@dataclass(frozen=True)
class JointActuation:
  kp: float
  kd: float
  effort_limit: float
  armature: float

  @property
  def action_scale(self) -> float:
    """BeyondMimic rule: 0.25 x nominal effort limit / nominal Kp."""
    return 0.25 * self.effort_limit / self.kp


def _motor(armature: float, effort: float, count: int = 1) -> JointActuation:
  """``count`` motors in a parallel linkage act as one with summed armature."""
  return JointActuation(
    count * _stiffness(armature), count * _damping(armature), effort, count * armature
  )


_HIP_PITCH_YAW_WAIST_YAW = _motor(ARMATURE_7520_14, 88.0)
_HIP_ROLL_KNEE = _motor(ARMATURE_7520_22, 139.0)
_ANKLE_WAIST_PITCH_ROLL = _motor(ARMATURE_5020, 50.0, count=2)
_ARM = _motor(ARMATURE_5020, 25.0)
_WRIST_PITCH_YAW = _motor(ARMATURE_4010, 5.0)


def _group(name: str) -> JointActuation:
  if name.endswith(("hip_pitch_joint", "hip_yaw_joint")) or name == "waist_yaw_joint":
    return _HIP_PITCH_YAW_WAIST_YAW
  if name.endswith(("hip_roll_joint", "knee_joint")):
    return _HIP_ROLL_KNEE
  if name.endswith(("ankle_pitch_joint", "ankle_roll_joint")) or name in (
    "waist_roll_joint",
    "waist_pitch_joint",
  ):
    return _ANKLE_WAIST_PITCH_ROLL
  if name.endswith(("wrist_pitch_joint", "wrist_yaw_joint")):
    return _WRIST_PITCH_YAW
  if "shoulder" in name or "elbow" in name or name.endswith("wrist_roll_joint"):
    return _ARM
  raise KeyError(name)


ACTUATION: dict[str, JointActuation] = {n: _group(n) for n in ACTION_JOINT_NAMES}
ACTION_SCALE: dict[str, float] = {n: a.action_scale for n, a in ACTUATION.items()}

# BeyondMimic knees-bent default pose; zero elsewhere, including the wrists.
DEFAULT_JOINT_POS: dict[str, float] = {n: 0.0 for n in ACTION_JOINT_NAMES}
DEFAULT_JOINT_POS.update(
  {
    "left_hip_pitch_joint": -0.312,
    "right_hip_pitch_joint": -0.312,
    "left_knee_joint": 0.669,
    "right_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363,
    "right_ankle_pitch_joint": -0.363,
    "left_elbow_joint": 0.6,
    "right_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
  }
)

# Body names used by the task. BeyondMimic's 14 tracked links, ordered with the
# pelvis first and the torso anchor second like every reward index assumes.
PELVIS_BODY = "pelvis"
ANCHOR_BODY = "torso_link"
TRACKED_BODIES: tuple[str, ...] = (
  "pelvis",
  "torso_link",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)
FOOT_GEOMS = r"^(left|right)_foot[1-7]_collision$"
NOMINAL_FOOT_FRICTION = 0.6  # MJLab G1 default; training randomizes it.

# MuJoCo's default, critically damped foot-ground contact (see the spec).
FOOT_SOLREF_TIMECONST = 0.02
FOOT_SOLREF_DAMPRATIO = 1.0


def mjcf_path() -> Path:
  return MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1.xml"


def verify_asset() -> str:
  digest = hashlib.sha256(mjcf_path().read_bytes()).hexdigest()
  if digest != MJCF_SHA256:
    raise RuntimeError(f"{ROBOT_ID} MJCF hash {digest} != pinned {MJCF_SHA256}")
  return digest


def get_spec() -> mujoco.MjSpec:
  """The pinned MJCF; it declares no actuators (MJLab adds those below) and no
  passive joint damping or friction loss."""
  verify_asset()
  return mujoco.MjSpec.from_file(str(mjcf_path()))


def _actuator_cfgs() -> tuple[BuiltinPositionActuatorCfg, ...]:
  # One config per joint, in action order, so ctrl order equals the action order.
  return tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=(f"^{name}$",),
      stiffness=a.kp,
      damping=a.kd,
      effort_limit=a.effort_limit,
      armature=a.armature,
    )
    for name, a in ACTUATION.items()
  )


FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={FOOT_GEOMS: 3, ".*_collision": 1},
  priority={FOOT_GEOMS: 1, ".*": 0},
  friction={FOOT_GEOMS: (NOMINAL_FOOT_FRICTION,)},
  solref={FOOT_GEOMS: (FOOT_SOLREF_TIMECONST, FOOT_SOLREF_DAMPRATIO)},
)

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.76),
  joint_pos=dict(DEFAULT_JOINT_POS),
  joint_vel={".*": 0.0},
)


def get_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=_actuator_cfgs(),
      soft_joint_pos_limit_factor=0.9,
    ),
  )
