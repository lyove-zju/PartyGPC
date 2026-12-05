"""Multi-skill CoLA packaging: one graph and one bundle for several adapters.

Each exported ``policy`` model is a single 50 Hz step with a ``skill`` one-hot
input. Every skill branch (joystick adapters, get-down adapters, the
unconditioned prior) runs on the same clean sensor frame and the controller's
four uniforms; the one-hot selects its four tokens, and the shared frozen
decoder maps the codes and the ten-frame history to joint targets. The
joystick branch reads the 4-D local command, the get-down branch builds its
five-frame task input in-graph from ``past_task`` and the current state and
returns the updated history, and the prior branch samples with the frozen
weights alone. Packaging changes no behaviour: each branch must reproduce its
single-task policy token for token (``reference_parity``), then the export is
checked against ONNX Runtime (``parity``) and in a native-MuJoCo skill
sequence (``closed_loop_check``).
"""

from __future__ import annotations

import copy
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from super_gpc.asset_zoo.robots.unitree_g1_29 import g1_29_constants as G1
from super_gpc.rl import prior as P
from super_gpc.rl.cola import ColaPolicy
from super_gpc.rl.networks import Tracker
from super_gpc.tasks.get_down import mdp as M
from super_gpc.tasks.get_down.rl import get_down_export as G
from super_gpc.tasks.get_down.rl.get_down_cfg import GetDownCfg
from super_gpc.tasks.steering.rl import cola_export as J
from super_gpc.tasks.steering.rl.cola_cfg import ColaCfg
from super_gpc.tasks.tracking.mdp import kinematics as K
from super_gpc.tasks.tracking.mdp import observations as O
from super_gpc.tasks.tracking.mdp.motion_library import POLICY_HZ
from super_gpc.tasks.tracking.rl import export as E
from super_gpc.tasks.tracking.rl import stage2_export as X
from super_gpc.tasks.tracking.rl.stage2_cfg import Stage2Cfg
from super_gpc.tasks.tracking.tracking_env_cfg import DECIMATION

SKILLS = ("Joystick", "Get down", "Stand up (prior)")
JOYSTICK, GET_DOWN, PRIOR = range(len(SKILLS))
COMMAND_DIM = ColaCfg().command_dim
PAST_TASK_DIM = G.PAST_TASK_DIM


def interface() -> tuple[tuple, tuple]:
  """The Stage 2 prior contract plus the command, task history and skill
  one-hot; the get-down branch also returns its updated task history."""
  inputs, outputs = X.interface()
  return (
    inputs
    + (
      ("command", "float32", [1, COMMAND_DIM]),
      ("past_task", "float32", [1, PAST_TASK_DIM]),
      ("skill", "float32", [1, len(SKILLS)]),
    ),
    outputs + (("task_history", M.TASK_DIM),),
  )


INPUTS, OUTPUTS = interface()


def policies_from_states(
  joystick_state: dict, get_down_state: dict
) -> tuple[ColaPolicy, ColaPolicy]:
  """The two single-task policies over one shared frozen prior and decoder.

  Both checkpoints must carry the same prior, tracker and action clip; the
  policy states record the digests. Adapters stay per skill."""
  jp, gp = joystick_state["prior_info"], get_down_state["prior_info"]
  for key in ("prior_digest", "tracker_digest", "d_model"):
    if jp[key] != gp[key]:
      raise ValueError(f"joystick and get-down checkpoints differ in {key}")
  jc, gc = joystick_state["cfg"], get_down_state["cfg"]
  if jc["action_clip"] != gc["action_clip"]:
    raise ValueError("joystick and get-down action clips differ")
  d = jp["d_model"]
  s2 = Stage2Cfg(d_model=d)
  prior = P.CodePrior(O.OBS_DIM, d, s2.num_layers, s2.num_heads, s2.dropout)
  prior.load_state_dict(joystick_state["prior"])
  tracker = Tracker(O.ENCODER_DIM, O.HISTORY_DIM, O.ACTION_DIM)
  tracker.load_state_dict(joystick_state["tracker"])
  joystick = ColaPolicy(prior, tracker, jc["action_clip"], jc["rank"], jc["alpha"], COMMAND_DIM)
  joystick.adapters.load_state_dict(joystick_state["adapters"])
  get_down = ColaPolicy(prior, tracker, gc["action_clip"], gc["rank"], gc["alpha"], M.TASK_DIM)
  get_down.adapters.load_state_dict(get_down_state["adapters"])
  return joystick, get_down


class SkillsPolicyGraph(nn.Module):
  def __init__(self, joystick: ColaPolicy, get_down: ColaPolicy):
    super().__init__()
    self.joystick = copy.deepcopy(joystick).cpu().eval()
    self.get_down = copy.deepcopy(get_down).cpu().eval()
    self.kin = M.build_kinematics("cpu")
    names = G1.ACTION_JOINT_NAMES
    self.register_buffer("default_q", torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in names]))
    self.register_buffer("scale", torch.tensor([G1.ACTION_SCALE[n] for n in names]))

  def forward(self, robot_state, past_obs, prev_action, reset, uniform, command, past_task, skill):
    keep = 1.0 - reset
    obs = O.actor_observation(
      robot_state, prev_action * keep, torch.zeros_like(prev_action), self.default_q
    )
    frame = M.task_frame(self.kin(robot_state), robot_state)
    task = torch.cat((keep * past_task + reset * frame.repeat(1, M.TASK_FRAMES - 1), frame), -1)
    tok_joystick, _ = self.joystick.sample(obs, command, uniform)
    tok_get_down, _ = self.get_down.sample(obs, task, uniform)
    tok_prior, _ = self.get_down.sample(obs, task, uniform, base=True)
    tokens = (
      skill[:, 0:1] * tok_joystick + skill[:, 1:2] * tok_get_down + skill[:, 2:3] * tok_prior
    ).long()
    past = keep * past_obs + reset * obs.repeat(1, O.HISTORY - 1)
    history = torch.cat((past, obs), -1)
    action = self.get_down.decode(tokens, history)
    return (
      self.default_q + self.scale * action,
      action,
      history,
      P.tokens_to_codes(tokens),
      tokens.float(),
      task,
    )


def initial_state() -> dict:
  """Default standing pose at the training reset height, zero yaw."""
  return J.initial_state()


def build_bundle(
  out: Path,
  graph: SkillsPolicyGraph,
  bundle_id: str,
  provenance: dict,
  metadata: dict,
  speed_max: float = 1.5,
  embodiment_from: Path | None = None,
) -> dict:
  """Write the source bundle directory and its .mini archive."""
  if out.exists():
    shutil.rmtree(out)
  if embodiment_from is None:
    actuators = E.write_embodiment(out / "embodiment")
  else:
    shutil.copytree(embodiment_from, out / "embodiment")
    actuators = [f"{n}_actuator" for n in G1.ACTION_JOINT_NAMES]
  model_path = out / "models" / "policy.onnx"
  onnx_sha = X.export_model(graph, model_path, bundle_id, provenance, actuators, INPUTS, OUTPUTS)
  constants = dict(
    INITIAL_STATE=initial_state(),
    JOINT_NAMES=list(G1.ACTION_JOINT_NAMES),
    FREE_JOINT=E.FREE_JOINT,
    OBS_DIM=O.OBS_DIM,
    ACTION_DIM=O.ACTION_DIM,
    STATE_DIM=K.STATE_DIM,
    HISTORY=O.HISTORY,
    NUM_TOKENS=P.NUM_TOKENS,
    COMMAND_DIM=COMMAND_DIM,
    PAST_TASK_DIM=PAST_TASK_DIM,
    TASK_FRAME_DIM=M.TASK_FRAME_DIM,
    SKILLS=list(SKILLS),
    SPEED_MAX=speed_max,
  )
  template = (Path(__file__).parent / "miniverse_skills_policy.py").read_text()
  source = "\n".join(f"{k} = {v!r}" for k, v in constants.items()) + "\n\n" + template
  assert len(source.encode()) < 64 * 1024, len(source.encode())
  (out / "policy.py").write_text(source)
  skill = dict(
    id="skill",
    kind="scalar",
    label="Skill",
    unit="choice",
    default=[JOYSTICK],
    range=[0, len(SKILLS) - 1],
    step=1,
    frame="selection",
    sliceLength=1,
    update="on-release",  # no restart: a skill switch continues the episode
  )
  skill_ui = dict(
    id="skill-selector",
    renderer="builtin/switcher",
    commandId="skill",
    options=dict(
      items=[dict(value=i, label=v) for i, v in enumerate(SKILLS)],
      wrap=True,
    ),
  )
  movement = dict(
    id="movement",
    kind="joystick2d",
    default=[0, 0],
    range=[-speed_max, speed_max],
    step=0.05,
    frame="base",
    sliceLength=2,
    update="continuous",
  )
  facing = dict(
    id="facing",
    kind="scalar",
    label="Facing",
    unit="rad",
    default=[0],
    range=[-float(np.pi), float(np.pi)],
    step=0.01,
    frame="base",
    sliceLength=1,
    update="continuous",
  )
  ui = [
    skill_ui,
    dict(id="movement-control", renderer="builtin/joystick2d", commandId="movement"),
    dict(id="facing-control", renderer="builtin/scalar", commandId="facing"),
    dict(
      id="movement-gamepad",
      renderer="builtin/gamepad",
      commandId="movement",
      options=dict(
        bindings=[
          dict(component=0, source="axis", input="left-stick-x"),
          dict(component=1, source="axis", input="left-stick-y", invert=True),
        ]
      ),
    ),
    dict(
      id="facing-gamepad",
      renderer="builtin/gamepad",
      commandId="facing",
      options=dict(bindings=[dict(source="angle", input="right-stick", invert=True)]),
    ),
  ]
  bundle = dict(
    version="v1",
    id=bundle_id,
    name="GPC multi-skill (packaged CoLA)",
    description=(
      "One checkpoint of the frozen generative prior with the trained joystick and "
      "get-down skills plus the unconditioned prior: switch skills at run time. The "
      "joystick sets walking velocity and facing; get down lowers the robot onto its "
      "back; stand up samples the prior alone, which gets up from the back only "
      "sometimes."
    ),
    primarySimulator="mujoco",
    embodiment=dict(kind="mjcf", path="embodiment/robot.xml"),
    models=[dict(id="policy")],
    program=dict(apiVersion="dhr.python-policy/v1", entrypoint="policy:Policy"),
    commands=[skill, movement, facing],
    ui=dict(components=ui),
    viewer=dict(camera=dict(framingScale=1.3)),
    metadata=metadata,
  )
  (out / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
  archive = out.with_suffix(".mini")
  with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for file in sorted(out.rglob("*")):
      if file.is_file():
        z.write(file, file.relative_to(out))
  return dict(
    archive=str(archive),
    archive_sha256=E.sha256(archive),
    onnx=str(model_path),
    onnx_sha256=onnx_sha,
    policy_sha256=E.sha256(out / "policy.py"),
  )


def parity_samples(bank: dict, seed: int, count: int = 32) -> list[tuple]:
  """Mixed samples cycling through the skills: joystick-style standing states
  for the joystick branch, the start bank's states for get-down and the
  prior."""
  joystick = J.parity_samples(seed, count)
  get_down = G.parity_samples(bank, seed + 1, count)
  out = []
  for i in range(count):
    k = i % len(SKILLS)
    if k == JOYSTICK:
      state, past_obs, prev, reset, uniform, command = joystick[i]
      past_task = torch.zeros(1, PAST_TASK_DIM)
    else:
      state, past_obs, prev, reset, uniform, past_task = get_down[i]
      command = torch.zeros(1, COMMAND_DIM)
    skill = torch.zeros(1, len(SKILLS))
    skill[0, k] = 1.0
    out.append((state, past_obs, prev, reset, uniform, command, past_task, skill))
  return out


@torch.no_grad()
def parity(graph: SkillsPolicyGraph, onnx_path: Path, samples: list[tuple]) -> dict[str, float]:
  """Max native/ONNX Runtime differences per output over ``samples``; a
  different token set makes that sample's downstream outputs incomparable."""
  sess = X._session(onnx_path)
  graph = graph.cpu().eval()
  worst = {n: 0.0 for n, _ in OUTPUTS}
  mismatch = 0
  for sample in samples:
    native = graph(*sample)
    feeds = {n: t.numpy() for (n, _, _), t in zip(INPUTS, sample, strict=True)}
    got = sess.run([n for n, _ in OUTPUTS], feeds)
    if (native[4].numpy() != got[4]).any():
      mismatch += 1
      continue
    for (n, _), a, b in zip(OUTPUTS, native, got, strict=True):
      worst[n] = max(worst[n], float(np.abs(a.numpy() - b).max()))
  return {f"export/parity_max_abs_{n}": v for n, v in worst.items()} | {
    "export/parity_token_mismatch_samples": float(mismatch),
    "export/parity_samples": float(len(samples)),
  }


@torch.no_grad()
def reference_parity(
  graph: SkillsPolicyGraph,
  joystick_graph: J.ColaPolicyGraph,
  get_down_graph: G.GetDownPolicyGraph,
  samples: list[tuple],
) -> dict[str, float]:
  """Combined tokens and actions against each single-task graph on the same
  inputs: the packaging must not change what a skill does. The prior branch
  is the frozen-weights path already validated by the Stage 2 export."""
  graphs = {"joystick": joystick_graph.cpu().eval(), "get_down": get_down_graph.cpu().eval()}
  out = {
    f"export/reference_{name}_{key}": 0.0
    for name in graphs
    for key in ("token_mismatch_samples", "max_abs_action_diff")
  }
  counts = {name: 0 for name in graphs}
  for sample in samples:
    k = int(sample[7].argmax())
    got = graph(*sample)
    if k == JOYSTICK:
      name, ref = "joystick", graphs["joystick"](*sample[:6])
    elif k == GET_DOWN:
      name, ref = "get_down", graphs["get_down"](*sample[:5], sample[6])
    else:
      continue
    counts[name] += 1
    if not torch.equal(got[4].long(), ref[4].long()):
      out[f"export/reference_{name}_token_mismatch_samples"] += 1
    else:
      diff = float((got[1] - ref[1]).abs().max())
      out[f"export/reference_{name}_max_abs_action_diff"] = max(
        out[f"export/reference_{name}_max_abs_action_diff"], diff
      )
  return out | {f"export/reference_{name}_samples": float(n) for name, n in counts.items()}


def latency(onnx_path: Path, sample: tuple, repeats: int = 50) -> dict[str, float]:
  """Batch-1 ONNX Runtime CPU latency of one multi-skill control step."""
  import time

  sess = X._session(onnx_path)
  feeds = {n: t.numpy() for (n, _, _), t in zip(INPUTS, sample, strict=True)}
  for _ in range(3):
    sess.run(None, feeds)
  t0 = time.perf_counter()
  for _ in range(repeats):
    sess.run(None, feeds)
  return {"export/onnx_step_latency_ms": 1000 * (time.perf_counter() - t0) / repeats}


PHASES = (  # (seconds, skill, movement [right, forward] m/s, facing rad)
  (2.0, JOYSTICK, (0.0, 0.0), 0.0),
  (3.0, JOYSTICK, (0.0, 0.8), 0.0),
  (4.0, GET_DOWN, (0.0, 0.0), 0.0),
  (60.0, PRIOR, (0.0, 0.0), 0.0),  # the get-up probe's budget; ends once it stands
)


@torch.no_grad()
def closed_loop_check(
  bundle_dir: Path,
  graph: SkillsPolicyGraph,
  phases=PHASES,
  fall_height: float = 0.45,
  lying_height: float = GetDownCfg().lying_height,
  on_step=None,
) -> dict:
  """Run the bundle's own policy.py and ONNX model in native MuJoCo through a
  skill sequence: stand, walk, get down, then stand up on the prior alone.

  Every step recomputes the tokens with the combined native graph from the
  same state, history, task input, command and uniforms. ``fell`` is the
  pelvis dropping below ``fall_height`` while on the joystick; ``lay_down`` is
  every get-down phase ending with the torso below ``lying_height``. A
  stand-up phase counts only when it starts lying, and ends once the pelvis
  is above 0.6 m and upright for 1 s (``stand_up_s``, from the start of that
  phase). ``on_step(model, data, controller, metrics)`` is called after every
  policy step (rendering).
  """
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
  past_obs = torch.zeros(1, (O.HISTORY - 1) * O.OBS_DIM)
  past_task = torch.zeros(1, PAST_TASK_DIM)
  prev = torch.zeros(1, O.ACTION_DIM)
  torso = model.body("torso_link").id
  mismatch, max_diff, i = 0, 0.0, 0
  fell = False
  lay_down = None
  stood_at, stood_run = -1.0, 0
  results = []
  for seconds, skill, stick, facing in phases:
    commands = {"skill": [float(skill)], "movement": list(stick), "facing": [facing]}
    heights, vel = [], []
    steps = round(seconds * POLICY_HZ)
    start, start_mismatch = i, mismatch
    from_lying = float(data.xpos[torso][2]) < lying_height
    for _ in range(steps):
      result = ctrl.step(E._Step(data, view, commands, i))
      s = torch.from_numpy(ctrl.robot_state(E._Step(data, view, {}, i).sim_data))
      reset = torch.tensor([[1.0 if i == 0 else 0.0]])
      ref = graph(
        s,
        past_obs,
        prev,
        reset,
        torch.from_numpy(ctrl.last_uniform),
        torch.from_numpy(ctrl.last_command),
        past_task,
        torch.from_numpy(ctrl.last_skill),
      )
      if not torch.equal(ref[4], torch.from_numpy(ctrl.last_tokens)):
        mismatch += 1
      else:
        max_diff = max(max_diff, float((ref[1] - torch.from_numpy(ctrl.prev)).abs().max()))
      past_obs = torch.from_numpy(ctrl.past.copy())
      past_task = torch.from_numpy(ctrl.past_task.copy())
      prev = torch.from_numpy(ctrl.prev.copy())
      data.ctrl[:] = result.actuation
      for _ in range(DECIMATION):
        mujoco.mj_step(model, data)
      i += 1
      q = data.qpos
      heights.append(float(q[2]))
      vel.append([result.metrics["velocity_forward_mps"], result.metrics["velocity_left_mps"]])
      if on_step is not None:
        on_step(model, data, ctrl, result.metrics)
      if skill == JOYSTICK and q[2] < fall_height:
        fell = True
      if skill == PRIOR and from_lying:
        upright = 1 - 2 * (q[4] ** 2 + q[5] ** 2)  # pelvis z axis . world z (qpos is wxyz)
        stood_run = stood_run + 1 if (q[2] > 0.6 and upright > 0.8) else 0
        if stood_run == POLICY_HZ:
          stood_at = (i - start) / POLICY_HZ
          break
    torso_height = float(data.xpos[torso][2])
    if skill == GET_DOWN:
      lay_down = lay_down is not False and torso_height < lying_height
    v = np.asarray(vel[len(vel) // 2 :]).mean(0)
    results.append(
      dict(
        skill=SKILLS[skill],
        scripted_s=float(seconds),
        ran_s=(i - start) / POLICY_HZ,
        mean_body_velocity_second_half=v.tolist(),
        end_pelvis_height_m=heights[-1],
        min_pelvis_height_m=float(np.min(heights)),
        end_torso_height_m=torso_height,
        token_mismatch_steps=mismatch - start_mismatch,
      )
    )
    if stood_at >= 0:
      break
  return dict(
    phases=results,
    steps=i,
    fell=fell,
    lay_down=lay_down,
    stood_up=stood_at >= 0,
    stand_up_s=stood_at if stood_at >= 0 else None,
    token_mismatch_steps=mismatch,
    max_abs_action_diff=max_diff,
  )
