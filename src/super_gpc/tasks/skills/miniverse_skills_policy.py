# ruff: noqa: F821
# Miniverse controller template for the packaged multi-skill CoLA policy. The
# exporter prepends constants (INITIAL_STATE, JOINT_NAMES, FREE_JOINT, OBS_DIM,
# ACTION_DIM, STATE_DIM, HISTORY, NUM_TOKENS, COMMAND_DIM, PAST_TASK_DIM,
# TASK_FRAME_DIM, SKILLS, SPEED_MAX); Miniverse supplies np, ControllerInitialState
# and StepResult. Not imported by the package.
#
# One "policy" model runs every skill branch each 50 Hz step on the same clean
# sensor frame and the four uniforms drawn here; the skill command selects
# which branch's tokens the shared frozen decoder turns into joint targets.
# Switching skills keeps the observation and task history: the get-down branch
# always maintains its five-frame task input, so it is ready the moment it is
# selected. The joystick gives the velocity in the commanded facing frame (UI
# [right, forward] -> [forward, left], m/s, at most SPEED_MAX); a changed
# facing command anchors at the current pelvis yaw, as in training.


class Policy:
  physics_hz = 200
  policy_hz = 50
  publish_hz = 50
  control_loop = "policy-then-decimation"

  def initialize(self, context):
    self.model = context.models["policy"]
    self.last_time = -1.0
    self.rng = np.random.default_rng(0)
    self.past = np.zeros((1, (HISTORY - 1) * OBS_DIM), dtype=np.float32)
    self.past_task = np.zeros((1, PAST_TASK_DIM), dtype=np.float32)
    self.prev = np.zeros((1, ACTION_DIM), dtype=np.float32)
    self.anchor = 0.0
    self.facing = 0.0
    self.last_uniform = np.zeros((1, NUM_TOKENS), dtype=np.float32)
    self.last_tokens = np.zeros((1, NUM_TOKENS), dtype=np.float32)
    self.last_command = np.zeros((1, COMMAND_DIM), dtype=np.float32)
    self.last_skill = np.zeros((1, len(SKILLS)), dtype=np.float32)
    self.last_skill[0, 0] = 1.0

  def initial_state(self):
    return ControllerInitialState(root_body_id="pelvis", **INITIAL_STATE)

  def reset_state(self, commands):
    return self.initial_state()

  def robot_state(self, data):
    positions = np.asarray(data.joint_positions, dtype=np.float64).reshape(-1)
    velocities = np.asarray(data.joint_velocities, dtype=np.float64).reshape(-1)
    root = positions[data.model.joint_slice(FREE_JOINT, velocity=False)]
    twist = velocities[data.model.joint_slice(FREE_JOINT, velocity=True)]
    if root.size != 7 or twist.size != 6:
      raise ValueError("native MuJoCo free-joint state required")
    q, qd = [], []
    for name in JOINT_NAMES:
      q.append(positions[data.model.joint_slice(name, velocity=False)][0])
      qd.append(velocities[data.model.joint_slice(name, velocity=True)][0])
    state = np.concatenate((root, twist, np.asarray(q), np.asarray(qd)))
    if not np.isfinite(state).all():
      raise ValueError("nonfinite generalized state")
    return state.astype(np.float32).reshape(1, STATE_DIM)

  def command(self, commands, state, reset):
    w, x, y, z = (float(v) for v in state[0, 3:7])
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    facing = float(commands["facing"][0])
    stick = np.asarray(commands["movement"], dtype=np.float64).reshape(2)
    velocity = np.asarray([stick[1], -stick[0]])
    if not np.isfinite(facing) or not np.isfinite(velocity).all():
      raise ValueError("nonfinite steering command")
    speed = float(np.linalg.norm(velocity))
    velocity = velocity * min(1.0, SPEED_MAX / max(speed, 1e-12))
    delta = float(np.arctan2(np.sin(facing - self.facing), np.cos(facing - self.facing)))
    if reset or abs(delta) > 1e-6:
      self.anchor, self.facing = yaw, facing
    angle = self.anchor + self.facing - yaw
    c, s = np.cos(angle), np.sin(angle)
    local = [c * velocity[0] - s * velocity[1], s * velocity[0] + c * velocity[1], c, s]
    return np.asarray([local], dtype=np.float32), yaw

  def step(self, step):
    data = step.sim_data
    time = float(data.simulation_time)
    reset = step.policy_index == 0 or time <= self.last_time
    if reset:
      self.prev = np.zeros((1, ACTION_DIM), dtype=np.float32)
      self.rng = np.random.default_rng(0)
    skill = int(float(step.commands["skill"][0]))
    if skill < 0 or skill >= len(SKILLS):
      raise ValueError("skill out of range")
    one_hot = np.zeros((1, len(SKILLS)), dtype=np.float32)
    one_hot[0, skill] = 1.0
    state = self.robot_state(data)
    command, yaw = self.command(step.commands, state, reset)
    uniform = self.rng.random((1, NUM_TOKENS)).astype(np.float32)
    outputs = self.model.run(
      {
        "robot_state": state,
        "past_obs": self.past,
        "prev_action": self.prev,
        "reset": np.asarray([[1.0 if reset else 0.0]], dtype=np.float32),
        "uniform": uniform,
        "command": command,
        "past_task": self.past_task,
        "skill": one_hot,
      }
    )
    target = np.asarray(outputs["position_targets"], dtype=np.float32).reshape(ACTION_DIM)
    action = np.asarray(outputs["action"], dtype=np.float32).reshape(1, ACTION_DIM)
    history = np.asarray(outputs["history"], dtype=np.float32).reshape(1, HISTORY * OBS_DIM)
    task = np.asarray(outputs["task_history"], dtype=np.float32).reshape(1, -1)
    if not (np.isfinite(target).all() and np.isfinite(action).all()):
      raise ValueError("nonfinite policy output")
    self.past = history[:, OBS_DIM:].copy()
    self.past_task = task[:, TASK_FRAME_DIM:].copy()
    self.prev = action.copy()
    self.last_uniform, self.last_command = uniform, command
    self.last_tokens = np.asarray(outputs["tokens"], dtype=np.float32).reshape(1, NUM_TOKENS)
    self.last_skill = one_hot
    self.last_time = time
    vx, vy = float(state[0, 7]), float(state[0, 8])
    c, s = np.cos(yaw), np.sin(yaw)
    return StepResult(
      actuation=target,
      metrics={
        "skill_index": float(skill),
        "command_forward_mps": float(command[0, 0]),
        "command_left_mps": float(command[0, 1]),
        "facing_error_rad": float(np.arctan2(command[0, 3], command[0, 2])),
        "velocity_forward_mps": c * vx + s * vy,
        "velocity_left_mps": -s * vx + c * vy,
        "pelvis_height_m": float(state[0, 2]),
        "action_rms": float(np.sqrt(np.mean(action * action))),
      },
    )
