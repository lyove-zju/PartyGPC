"""Stage 1 tracker-training configuration.

Values in the first block are SuperMimic Table A.5 settings and decisions
recorded in the spec; the others are engineering choices recorded in
docs/spec.md. The last block is the PartyMimic recipe (defaults of
PartyMimic's ``train.py`` at commit 0c17a63); the values in the comments
restore the previous CQ recipe.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

# Values of the PartyMimic recipe fields that reproduce the CQ recipe; a
# configuration stored before those fields existed is read with these.
CQ_RECIPE = dict(
  muon_weight_decay=0.0,
  actor_muon_io=False,
  world_hidden=(2048, 2048, 2048),
  world_pose_correction=False,
  world_mirror_share=0.0,
  world_guard=0.0,
  sil_weight=0.0,
  value_clip=0.0,
  value_guard=0.0,
  value_grad_weight=0.0,
  reward_std_scale=1.0,
  wrist_weight=0.0,
  reset_clusters=0,
)
# The three earlier fields whose defaults the PartyMimic recipe changed.
CQ_SIZES = dict(model_batches=10, actor_batch=4096, action_noise_std=0.1)


@dataclass
class Stage1Cfg:
  # --- Specification (SuperMimic Table A.5 and decisions) ---
  num_envs: int = 4096  # per GPU
  replay_capacity: int = 1000  # steps per env, FIFO
  initial_fill_steps: int = 64  # collection-only vector steps, no model-only warm-up
  model_window: int = 8
  model_batches: int = 5  # PartyMimic --wm_batches (CQ: 10)
  model_batch_size: int = 2048
  actor_batch: int = 2048  # PartyMimic --pi_batch (CQ: 4096)
  horizon: int = 32
  critic_epochs: int = 5
  critic_minibatches: int = 4
  action_noise_std: float = 0.0  # PartyMimic --action_noise (CQ: 0.1)
  utd: float = 0.4  # iterations per vector step -> 2 and 3 steps alternately
  lr: float = 4e-4  # CQ base rate; actor initially uses 4x this rate
  lr_floor_ratio: float = 0.03
  lr_decay_iterations: int = 250_000
  actor_betas: tuple[float, float] = (0.9, 0.95)
  grad_clip_norm: float = 1.0
  actor_grad_clip_value: float = 0.1
  gamma: float = 0.99
  lam: float = 0.95
  max_iterations: int = 320_000
  episode_seconds: float = 10.0
  # --- Engineering choices ---
  action_clip: float = 5.0  # normalized units, collection and imagination alike
  value_horizon_frames: int = 500  # critic clip-remaining feature saturation
  sampler_alpha: float = 0.25
  eval_interval: int = 500  # iterations
  eval_envs: int = 512  # half held-out validation clips, half training clips
  eval_steps: int = 500
  checkpoint_interval: int = 1000  # policy checkpoints, each published to Miniverse
  resume_interval: int = 1000  # native resumable state, overwritten in place
  log_interval: int = 10
  compile: bool = True  # torch.compile the imagined step (CPU smoke runs may disable)
  # Replay each model update and each actor+critic update from one CUDA graph
  # (needs compile and CUDA; same calculation without per-kernel host launches).
  cuda_graphs: bool = True
  bf16: bool = True  # bf16 autocast for the decoder and dynamics MLPs inside training updates
  export_workers: int = 2  # background checkpoint export/check processes; 0 exports inline
  seed: int = 1
  eval_seed: int = 12345
  example_clips: tuple[str, ...] = field(default_factory=tuple)  # Miniverse switcher
  # --- CQ recipe ---
  reference_offsets: tuple[int, ...] = tuple(range(0, 46, 5))
  reward_scale: float = 0.02
  reward_anchor: int = 0  # pelvis; encoder alignment stays torso
  contact_weight: float = 0.25  # imagination only, before reward_scale
  policy_ema_decay: float = 0.995
  actor_lr_multiplier: float = 4.0
  actor_lr_trigger: float = 0.75
  actor_lr_decay_steps: int = 300
  actor_lr_decay_by: int = 1400
  recent_failure_share: float = 0.30
  probe_share: float = 0.15
  probe_start: int = 1000
  probe_every: int = 125
  # Probe worlds, one per 300-frame tile; a larger corpus sweeps a random subset of
  # this many tiles each time (a 57 h corpus has about 40,000 tiles).
  probe_max_worlds: int = 4096
  # --- PartyMimic recipe ---
  muon_weight_decay: float = 0.1  # decoupled, Muon partitions only (CQ: 0)
  actor_muon_io: bool = True  # Muon also on the encoder/decoder first and last Linear (CQ: False)
  world_hidden: tuple[int, ...] = (1024, 1024, 1024)  # CQ: (2048, 2048, 2048)
  # 33 learned pose corrections on top of the analytic 0.625 drift, zero-initialized
  # output layer and PartyMimic's floors on the error normalization (CQ: False).
  world_pose_correction: bool = True
  world_mirror_share: float = 0.5  # share of each model batch replaced by its left-right mirror
  world_guard: float = 5.0  # skip a model step whose loss exceeds this x its running mean (0: off)
  sil_weight: float = 1.0  # self-imitation of recorded actions with positive advantage (0: off)
  sil_weight_max: float = 5.0  # cap of the advantage weight, in mean |A| units
  value_clip: float = 10.0  # bootstrap values and critic targets, return units (0: off)
  value_guard: float = 5.0  # skip a critic step whose loss exceeds this x its running mean (0: off)
  # Value-gradient consistency: fit grad_s V of imagined states to the BPTT
  # gradient of their imagined return (0: off).
  value_grad_weight: float = 0.5
  value_grad_states: int = 4096  # states per critic minibatch
  value_grad_epochs: int = 1  # in the minibatches of the first this many critic epochs
  reward_std_scale: float = 0.35  # training reward: body/anchor pose kernel stds x this
  wrist_weight: float = 0.5  # training reward: extra wrist position kernel (0: off)
  wrist_std_mult: float = 0.5  # its std as this x the scaled body position std
  reset_clusters: int = 24  # k-means clusters balancing the uniform reset share (0: off)

  def steps_for_iteration(self, iteration: int) -> int:
    return int((iteration + 1) / self.utd + 1e-9) - int(iteration / self.utd + 1e-9)

  def lr_at(self, iteration: int, base: float | None = None) -> float:
    import math

    base = self.lr if base is None else base
    floor = self.lr_floor_ratio * base
    x = min(iteration, self.lr_decay_iterations) / self.lr_decay_iterations
    return floor + (base - floor) * 0.5 * (1 + math.cos(math.pi * x))

  @property
  def training_reward(self) -> dict:
    """Keyword arguments of ``rewards.tracking_reward`` for the training reward."""
    return dict(
      anchor=self.reward_anchor,
      std_scale=self.reward_std_scale,
      wrist_weight=self.wrist_weight,
      wrist_std_mult=self.wrist_std_mult,
    )

  @classmethod
  def from_dict(cls, values: dict) -> Stage1Cfg:
    """Field values as read from JSON: lists become tuples, absent fields keep their defaults."""
    names = {f.name for f in fields(cls)}
    return cls(
      **{k: tuple(v) if k in names and isinstance(v, list) else v for k, v in values.items()}
    )

  @classmethod
  def from_stored(cls, stored: dict) -> Stage1Cfg:
    """A run's stored ``config.json``; one written before the PartyMimic recipe
    existed has none of its fields and keeps the CQ recipe it was trained with,
    and one written before value-gradient consistency keeps it off."""
    if "world_pose_correction" not in stored:
      return cls.from_dict(CQ_RECIPE | stored)
    return cls.from_dict({"value_grad_weight": 0.0} | stored)

  def to_dict(self) -> dict:
    return asdict(self)
