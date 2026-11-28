"""Velocity-delta dynamics with SuperMimic's analytic pose integration.

Prediction: current-pelvis-frame linear/angular velocity deltas (3 each),
then NJ joint velocity deltas. Stored angular velocity is body-frame, so
next-state angular velocity must be transported between pelvis frames.
Pose integrates the current velocity plus 0.625 of the delta, matching four
semi-implicit physics substeps per control step.
Full state errors (``STATE_ERROR_DIM``) still supervise pose and velocity over rollouts.

PartyMimic's structured model (``--wm_structured``) adds 6 + NJ learned pose
corrections on top of that analytic drift: pelvis position (heading axes),
pelvis rotation vector (pelvis frame) and NJ joint positions. An increment of
2 (6 + NJ) channels carries them after the velocity deltas; 6 + NJ channels
integrate as before.
"""

from __future__ import annotations

import torch

from super_gpc.tasks.tracking.mdp import kinematics as K
from super_gpc.tasks.tracking.tracking_env_cfg import DECIMATION, PHYSICS_DT

NJ = K.NJ
JQ, JV = K.JOINT_POS, K.JOINT_VEL
INCREMENT_DIM = 6 + NJ
POSE_CORRECTION_DIM = 6 + NJ
STATE_ERROR_DIM = 12 + 2 * NJ
# PartyMimic's floors on the error normalization, in ``state_error`` layout:
# position, rotation, linear velocity, angular velocity, joint position, joint velocity.
ERROR_FLOOR = (3e-3,) * 3 + (5e-3,) * 3 + (2e-2,) * 3 + (5e-2,) * 3 + (3e-3,) * NJ + (5e-2,) * NJ


def _drift() -> tuple[float, float]:
  """Control step and the weight of the velocity delta in the pose drift."""
  return PHYSICS_DT * DECIMATION, (DECIMATION + 1) / (2 * DECIMATION)


def _heading(state: torch.Tensor) -> torch.Tensor:
  return K.yaw_matrix_from(K.quat_to_matrix(state[..., 3:7]))


def _to_heading(H: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  return (v[..., None, :] @ H)[..., 0, :]


def _from_heading(H: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  return (H @ v[..., None])[..., 0]


def increment(
  state: torch.Tensor, nxt: torch.Tensor, pose_correction: bool = False
) -> torch.Tensor:
  """Regression target of the model: velocity deltas, with ``pose_correction``
  followed by what the analytic drift leaves of the pose change."""
  q, q_next = state[..., 3:7], nxt[..., 3:7]
  dv_world = nxt[..., 7:10] - state[..., 7:10]
  dw = K.quat_rotate_inv(q, K.quat_rotate(q_next, nxt[..., 10:13])) - state[..., 10:13]
  dvj = nxt[..., JV] - state[..., JV]
  velocity = torch.cat((K.quat_rotate_inv(q, dv_world), dw, dvj), -1)
  if not pose_correction:
    return velocity
  dt, c = _drift()
  dp = nxt[..., 0:3] - state[..., 0:3] - (state[..., 7:10] + c * dv_world) * dt
  dth = K.quat_to_rotvec(K.quat_mul(K.quat_conj(q), q_next)) - (state[..., 10:13] + c * dw) * dt
  dq = nxt[..., JQ] - state[..., JQ] - (state[..., JV] + c * dvj) * dt
  return torch.cat((velocity, _to_heading(_heading(state), dp), dth, dq), -1)


def state_error(state: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
  """Pose and velocity error in heading axes, with tangent-space rotation error."""
  H = _heading(state)
  dq = K.quat_to_rotvec(K.quat_mul(K.quat_conj(state[..., 3:7]), nxt[..., 3:7]))
  return torch.cat(
    (
      _to_heading(H, nxt[..., 0:3] - state[..., 0:3]),
      dq,
      _to_heading(H, nxt[..., 7:10] - state[..., 7:10]),
      nxt[..., 10:] - state[..., 10:],
    ),
    -1,
  )


def compose(state: torch.Tensor, inc: torch.Tensor) -> torch.Tensor:
  """Next state from the predicted increment (``INCREMENT_DIM`` channels, or
  that plus ``POSE_CORRECTION_DIM``)."""
  dt, c = _drift()
  q, w = state[..., 3:7], state[..., 10:13]
  dv, dw, dvj = inc[..., :3], inc[..., 3:6], inc[..., 6:INCREMENT_DIM]
  pos = state[..., 0:3] + (state[..., 7:10] + c * K.quat_rotate(q, dv)) * dt
  rotvec = (w + c * dw) * dt
  joint_q = state[..., JQ] + (state[..., JV] + c * dvj) * dt
  if inc.shape[-1] > INCREMENT_DIM:
    n = INCREMENT_DIM
    pos = pos + _from_heading(_heading(state), inc[..., n : n + 3])
    rotvec = rotvec + inc[..., n + 3 : n + 6]
    joint_q = joint_q + inc[..., n + 6 :]
  quat = K.normalize(K.quat_mul(q, K.quat_from_rotvec(rotvec)))
  joint_v = state[..., JV] + dvj
  return torch.cat(
    (
      pos,
      quat,
      state[..., 7:10] + K.quat_rotate(q, dv),
      K.quat_rotate_inv(quat, K.quat_rotate(q, w + dw)),
      joint_q,
      joint_v,
    ),
    -1,
  )
