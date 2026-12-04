"""No-prior joystick PPO baseline: ONNX export, Miniverse bundle and checks.

One exported ``policy`` model is a single 50 Hz step: the clean sensor frame
(training ``actor_observation`` of the robot state and the executed previous
action, no calibration bias) joins the ten-frame history; the MLP maps the
history and the 4-D local command to the mean action, clipped as in
training, and joint targets. The bundle has the joystick CoLA's commands and
controls (``cola_export.build_bundle``) with its own controller.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from super_gpc.asset_zoo.robots.unitree_g1_29 import g1_29_constants as G1
from super_gpc.tasks.steering.rl import cola_export as CX
from super_gpc.tasks.steering.rl.ppo_baseline import GaussianActor
from super_gpc.tasks.tracking.mdp import observations as O
from super_gpc.tasks.tracking.mdp.kinematics import STATE_DIM
from super_gpc.tasks.tracking.rl import export as E
from super_gpc.tasks.tracking.rl import stage2_export as X
from super_gpc.tasks.tracking.tracking_env_cfg import DECIMATION

NAME = "Joystick PPO baseline (no prior)"
DESCRIPTION = (
  "Gaussian-MLP PPO trained from scratch on the joystick task, without the generative "
  "prior: the left stick sets walking velocity in the commanded facing frame, the right "
  "stick or slider sets facing. A centred stick stops the robot."
)


def interface() -> tuple[tuple, tuple]:
  inputs = (
    ("robot_state", "float32", [1, STATE_DIM]),
    ("past_obs", "float32", [1, (O.HISTORY - 1) * O.OBS_DIM]),
    ("prev_action", "float32", [1, O.ACTION_DIM]),
    ("reset", "float32", [1, 1]),
    ("command", "float32", [1, 4]),
  )
  outputs = (
    ("position_targets", O.ACTION_DIM),
    ("action", O.ACTION_DIM),
    ("history", O.HISTORY_DIM),
  )
  return inputs, outputs


class BaselinePolicyGraph(nn.Module):
  def __init__(self, actor: GaussianActor, action_clip: float):
    super().__init__()
    self.actor = copy.deepcopy(actor).cpu().eval()
    self.action_clip = action_clip
    names = G1.ACTION_JOINT_NAMES
    self.register_buffer("default_q", torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in names]))
    self.register_buffer("scale", torch.tensor([G1.ACTION_SCALE[n] for n in names]))

  def forward(self, robot_state, past_obs, prev_action, reset, command):
    keep = 1.0 - reset
    prev = prev_action * keep
    obs = O.actor_observation(robot_state, prev, torch.zeros_like(prev), self.default_q)
    past = keep * past_obs + reset * obs.repeat(1, O.HISTORY - 1)
    history = torch.cat((past, obs), -1)
    mean, _ = self.actor(torch.cat((history, command), -1))
    action = mean.clamp(-self.action_clip, self.action_clip)
    return self.default_q + self.scale * action, action, history


def build_bundle(
  out: Path,
  graph: BaselinePolicyGraph,
  bundle_id: str,
  provenance: dict,
  metadata: dict,
  speed_max: float,
  embodiment_from: Path | None = None,
) -> dict:
  return CX.build_bundle(
    out,
    graph,
    bundle_id,
    provenance,
    metadata,
    speed_max,
    embodiment_from,
    io=interface(),
    template="miniverse_ppo_policy.py",
    name=NAME,
    description=DESCRIPTION,
  )


def parity_samples(seed: int, count: int = 32) -> list[tuple]:
  """The joystick CoLA samples without the token uniforms."""
  return [s[:4] + s[5:] for s in CX.parity_samples(seed, count)]


@torch.no_grad()
def parity(graph: BaselinePolicyGraph, onnx_path: Path, samples: list[tuple]) -> dict[str, float]:
  sess = X._session(onnx_path)
  graph = graph.cpu().eval()
  inputs, outputs = interface()
  worst = {n: 0.0 for n, _ in outputs}
  for sample in samples:
    native = graph(*sample)
    feeds = {n: t.numpy() for (n, _, _), t in zip(inputs, sample, strict=True)}
    got = sess.run([n for n, _ in outputs], feeds)
    for (n, _), a, b in zip(outputs, native, got, strict=True):
      worst[n] = max(worst[n], float(np.abs(a.numpy() - b).max()))
  return {f"export/parity_max_abs_{n}": v for n, v in worst.items()} | {
    "export/parity_samples": float(len(samples))
  }


def latency(onnx_path: Path, repeats: int = 50) -> dict[str, float]:
  sess = X._session(onnx_path)
  feeds = {
    n: t.numpy() for (n, _, _), t in zip(interface()[0], parity_samples(0, 1)[0], strict=True)
  }
  for _ in range(3):
    sess.run(None, feeds)
  t0 = time.perf_counter()
  for _ in range(repeats):
    sess.run(None, feeds)
  return {"export/onnx_step_latency_ms": 1000 * (time.perf_counter() - t0) / repeats}


@torch.no_grad()
def closed_loop_check(
  bundle_dir: Path,
  graph: BaselinePolicyGraph,
  fall_height: float = 0.45,
  script=CX.SCRIPT,
  on_step=None,
) -> dict:
  """Run the bundle's own policy.py and ONNX model in native MuJoCo through the
  joystick CoLA's scripted sequence, recomputing every step with the native
  graph from the controller's exact model inputs."""
  import mujoco

  spec = mujoco.MjSpec.from_file(str(bundle_dir / "embodiment" / "robot.xml"))
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 0.05])
  model = spec.compile()
  data = mujoco.MjData(model)
  sess = X._session(bundle_dir / "models" / "policy.onnx")

  class Model:
    def run(self, feeds):
      names = [o.name for o in sess.get_outputs()]
      return dict(zip(names, sess.run(names, feeds), strict=True))

  class StepResult:
    def __init__(self, actuation, metrics=None, **_):
      self.actuation, self.metrics = actuation, metrics or {}

  scope = dict(np=np, ControllerInitialState=dict, StepResult=StepResult)
  exec(compile((bundle_dir / "policy.py").read_text(), "policy.py", "exec"), scope)
  view = E._Slices(model)
  graph = graph.cpu().eval()
  ctrl = scope["Policy"]()
  ctrl.initialize(type("Ctx", (), dict(models={"policy": Model()}))())
  init = ctrl.initial_state()
  mujoco.mj_resetData(model, data)
  data.qpos[0:3] = init["root_position"]
  x, y, z, w = init["root_rotation"]
  data.qpos[3:7] = (w, x, y, z)
  for n in G1.ACTION_JOINT_NAMES:
    data.qpos[view.joint_slice(n)] = init["joint_positions"][n]
  mujoco.mj_forward(model, data)
  names = [n for n, _, _ in interface()[0]]
  max_diff, fell_at, i = 0.0, -1, 0
  segments = []
  for seconds, stick, facing in script:
    commands = {"movement": list(stick), "facing": [facing]}
    vel = []
    for _ in range(round(seconds * 50)):
      result = ctrl.step(E._Step(data, view, commands, i))
      native = graph(*(torch.from_numpy(ctrl.last_feeds[n]) for n in names))[1]
      max_diff = max(max_diff, float((native - torch.from_numpy(ctrl.prev)).abs().max()))
      data.ctrl[:] = result.actuation
      for _ in range(DECIMATION):
        mujoco.mj_step(model, data)
      i += 1
      vel.append([result.metrics["velocity_forward_mps"], result.metrics["velocity_left_mps"]])
      if on_step is not None:
        on_step(model, data, ctrl, result.metrics)
      if data.qpos[2] < fall_height and fell_at < 0:
        fell_at = i
    v = np.asarray(vel[len(vel) // 2 :]).mean(0)
    segments.append(
      dict(movement=list(stick), facing=facing, mean_body_velocity_second_half=v.tolist())
    )
  return dict(segments=segments, steps=i, fell_at_step=fell_at, max_abs_action_diff=max_diff)
