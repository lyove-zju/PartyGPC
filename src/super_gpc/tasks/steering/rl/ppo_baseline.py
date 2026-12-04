"""No-prior joystick baseline: Gaussian-MLP PPO on the joystick CoLA task.

The control for "is the prior worth it": the same ``SteeringEnv`` (resets,
commands, reward, terminations, physical randomization and noisy sensing),
the same critic inputs, evaluation and transition budget as the joystick
CoLA, with a policy trained from scratch instead of adapters on the frozen
Stage 2 prior and decoder. There is no KL term: there is no base policy.

The policy and PPO follow MJLab's Unitree G1 velocity recipe
(``mjlab/tasks/velocity/config/g1/rl_cfg.py``, RSL-RL PPO), reimplemented
here so the run keeps this repository's evaluation, state preservation and
Miniverse lifecycle:

- Actor: ELU MLP 512-256-128 over the running-normalized ten-frame noisy
  history (the frozen decoder's input) and the 4-D local command; Gaussian
  with a learned per-joint standard deviation (initial 1.0, normalized action
  units). Samples are clipped to the decoder's action clip before execution.
- Critic: ELU MLP 512-256-128 over the running-normalized CoLA critic input
  (clean frame, command, six privileged features).
- PPO: 24-step rollouts, 5 epochs of 4 minibatches, one Adam optimizer, LR
  1e-3 adapted to a 0.01 update KL, clipped surrogate and clipped value loss
  (coefficient 1), entropy bonus 0.01, gradient norm 1, batch-normalized
  advantages. Physical terminations do not bootstrap; timeouts bootstrap
  from the pre-reset terminal state, as in the CoLA trainer.
- Evaluation and export run the deterministic mean action.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from super_gpc.tasks.steering.rl.cola import ColaTrainer, gae
from super_gpc.tasks.steering.rl.cola_cfg import ColaCfg
from super_gpc.tasks.steering.rl.cola_env import SteeringEnv
from super_gpc.tasks.tracking.mdp import observations as O
from super_gpc.tasks.tracking.rl.stage2 import tensor_digest


@dataclass
class PpoBaselineCfg(ColaCfg):
  """Joystick task settings of ``ColaCfg`` with MJLab's G1 velocity PPO.

  The adapter, critic-width, KL and fast-recipe fields of ``RlftCfg`` are
  unused here."""

  rollout_steps: int = 24
  minibatch_size: int = 24576  # 4 minibatches of 4096 envs x 24 steps
  mini_epochs: int = 5
  entropy_coefficient: float = 0.01
  actor_lr: float = 1e-3  # initial; adapted to target_update_kl
  gradient_clip: float = 1.0
  target_update_kl: float = 0.01  # RSL-RL desired_kl of the adaptive schedule
  kl_beta: float = 0.0  # no base policy
  hidden: tuple[int, ...] = (512, 256, 128)
  init_std: float = 1.0
  value_loss_coefficient: float = 1.0
  lr_min: float = 1e-5
  lr_max: float = 1e-2
  normalizer_eps: float = 1e-2


class Normalizer(nn.Module):
  """Running mean and standard deviation over every sample seen in training
  (RSL-RL ``EmpiricalNormalization``); updated only during collection."""

  def __init__(self, dim: int, eps: float):
    super().__init__()
    self.eps = eps
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.zeros((), dtype=torch.float64))

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    n = x.shape[0]
    total = self.count + n
    rate = float(n / total)
    mean, var = x.mean(0), x.var(0, unbiased=False)
    delta = mean - self.mean
    self.mean += rate * delta
    self.var += rate * (var - self.var + delta * (mean - self.mean))
    self.count.copy_(total)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self.mean) / (self.var.sqrt() + self.eps)


def mlp(width: int, hidden, out: int) -> nn.Sequential:
  layers: list[nn.Module] = []
  for h in hidden:
    layers += [nn.Linear(width, h), nn.ELU()]
    width = h
  return nn.Sequential(*layers, nn.Linear(width, out))


class GaussianActor(nn.Module):
  def __init__(self, in_dim: int, action_dim: int, hidden, init_std: float, eps: float):
    super().__init__()
    self.norm = Normalizer(in_dim, eps)
    self.net = mlp(in_dim, hidden, action_dim)
    self.std = nn.Parameter(torch.full((action_dim,), init_std))

  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = self.net(self.norm(x))
    return mean, self.std.clamp_min(1e-3).expand_as(mean)


class Critic(nn.Module):
  def __init__(self, in_dim: int, hidden, eps: float):
    super().__init__()
    self.norm = Normalizer(in_dim, eps)
    self.net = mlp(in_dim, hidden, 1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(self.norm(x)).squeeze(-1)


def actor_dim(command_dim: int) -> int:
  return O.HISTORY_DIM + command_dim


def gaussian_kl(mu_old, std_old, mu, std) -> torch.Tensor:
  """KL(old || new) summed over action dimensions."""
  return (
    torch.log(std / std_old)
    + (std_old.square() + (mu_old - mu).square()) / (2 * std.square())
    - 0.5
  ).sum(-1)


class PpoBaselineTrainer(ColaTrainer):
  """Shares the CoLA trainer's environment, episode statistics, iteration
  timing and success thresholds; replaces the policy, collection, PPO,
  evaluation and native state."""

  def __init__(self, cfg: PpoBaselineCfg, device: str, evaluate: bool = True):
    cfg.validate()
    self.cfg, self.device = cfg, device
    torch.manual_seed(cfg.seed)
    self.prior_info = None
    hidden = tuple(cfg.hidden)
    self.actor = GaussianActor(
      actor_dim(self.task_dim), O.ACTION_DIM, hidden, cfg.init_std, cfg.normalizer_eps
    ).to(device)
    critic_in = O.OBS_DIM + self.task_dim + self.privileged_dim
    self.critic = Critic(critic_in, hidden, cfg.normalizer_eps).to(device)
    self.params = list(self.actor.parameters()) + list(self.critic.parameters())
    self.lr = cfg.actor_lr
    self.opt = torch.optim.Adam(self.params, lr=self.lr)
    self.env = self.make_env(cfg.num_envs, cfg.seed + 2, evaluation=False)
    self.eval_env = self.make_env(cfg.eval_envs, cfg.eval_seed + 1, True) if evaluate else None
    self.sampler = torch.Generator(device=device).manual_seed(cfg.seed + 3)
    self.shuffle = torch.Generator(device=device).manual_seed(cfg.seed + 4)
    self.iteration = self.actor_steps = self.critic_steps = 0
    self.transitions = 0
    self.stats: dict[str, list[float]] = {}

  def make_env(self, num_envs: int, seed: int, evaluation: bool):
    return SteeringEnv(self.cfg, num_envs, self.device, seed)

  # --- inference -------------------------------------------------------------
  def actor_input(self, inp: dict) -> torch.Tensor:
    return torch.cat((inp["history"], inp["command"]), -1)

  def critic_input(self, inp: dict) -> torch.Tensor:
    return torch.cat((inp["clean"], inp["command"], inp["privileged"]), -1)

  # --- collection ------------------------------------------------------------
  @torch.no_grad()
  def collect(self) -> dict[str, torch.Tensor]:
    cfg, env = self.cfg, self.env
    rows: dict[str, list[torch.Tensor]] = {}
    sums: dict[str, torch.Tensor] = {}
    lengths, returns, ends = [], [], torch.zeros(3, device=self.device)
    inp = env.inputs()
    for _ in range(cfg.rollout_steps):
      a_in, c_in = self.actor_input(inp), self.critic_input(inp)
      self.actor.norm.update(a_in)
      self.critic.norm.update(c_in)
      mu, std = self.actor(a_in)
      raw = mu + std * torch.randn(mu.shape, device=self.device, generator=self.sampler)
      logp = torch.distributions.Normal(mu, std).log_prob(raw).sum(-1)
      action = raw.clamp(-cfg.action_clip, cfg.action_clip)
      value = self.critic(c_in)
      out = env.step(action)
      reward = self.step_reward(out)
      nxt = env.inputs()  # terminal inputs before any reset
      next_value = self.critic(self.critic_input(nxt))
      for k, v in dict(
        actor=a_in,
        critic=c_in,
        actions=raw,
        logp=logp,
        mu=mu,
        std=std,
        values=value,
        next_values=next_value,
        rewards=reward,
        terminated=out["terminated"],
        done=out["done"],
      ).items():
        rows.setdefault(k, []).append(v)
      diag = {k: v.nanmean() for k, v in out["info"].items()} | {
        "reward/task": reward.mean(),
        "policy/std_mean": std.mean(),
        "policy/action_clip_fraction": (raw.abs() > cfg.action_clip).float().mean(),
        "sim/max_nefc": out["max_nefc"].float(),
        "sim/nefc_overflow_fraction": out["nefc_overflow"],
      }
      for k, v in diag.items():
        sums[k] = sums[k] + v if k in sums else v.clone()
      ends += torch.stack(
        (out["done"].sum(), out["terminated"].sum(), out["timeout"].sum())
      ).float()
      finished = env.finish(out["done"])
      if finished:
        lengths.append(finished["length_s"])
        returns.append(finished["ret"])
      inp = nxt if not finished else env.inputs()
    batch = {k: torch.stack(v) for k, v in rows.items()}
    adv, ret = gae(
      batch["rewards"],
      batch["values"],
      batch["next_values"],
      batch["terminated"],
      batch["done"],
      cfg.gamma,
      cfg.gae_lambda,
    )
    batch["advantages"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    batch["returns"] = ret
    keys = list(sums)
    vals = torch.stack([sums[k] for k in keys] + list(ends)).tolist()
    T = cfg.rollout_steps
    self._record({k: v / T for k, v in zip(keys, vals[: len(keys)], strict=True)})
    self._record(
      dict(
        zip(
          ("episodes/finished", "episodes/terminated", "episodes/timeouts"),
          vals[len(keys) :],
          strict=True,
        )
      )
    )
    if lengths:
      self.stats.setdefault("episodes/length_s", []).extend(torch.cat(lengths).tolist())
      self.stats.setdefault("episodes/return", []).extend(torch.cat(returns).tolist())
    self._record(
      {
        "values/mean": batch["values"].mean(),
        "values/return_mean": ret.mean(),
        "values/explained_variance": 1 - (ret - batch["values"]).var() / ret.var().clamp_min(1e-8),
      }
    )
    self.transitions += T * cfg.num_envs
    return {k: v.flatten(0, 1) for k, v in batch.items()}

  # --- optimization ----------------------------------------------------------
  def optimize(self, batch: dict[str, torch.Tensor]) -> None:
    cfg = self.cfg
    total = len(batch["actions"])
    rows = []
    self.actor.train()
    self.critic.train()
    for _ in range(cfg.mini_epochs):
      order = torch.randperm(total, device=self.device, generator=self.shuffle)
      for ids in order.split(cfg.minibatch_size):
        mu, std = self.actor(batch["actor"][ids])
        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(batch["actions"][ids]).sum(-1)
        entropy = dist.entropy().sum(-1).mean()
        with torch.no_grad():  # adaptive schedule, applied before this step
          kl = gaussian_kl(batch["mu"][ids], batch["std"][ids], mu, std).mean()
          if kl > 2 * cfg.target_update_kl:
            self.lr = max(cfg.lr_min, self.lr / 1.5)
          elif 0 < kl < cfg.target_update_kl / 2:
            self.lr = min(cfg.lr_max, self.lr * 1.5)
          for group in self.opt.param_groups:
            group["lr"] = self.lr
        ratio = (logp - batch["logp"][ids]).exp()
        a = batch["advantages"][ids]
        surrogate = torch.maximum(
          -a * ratio, -a * ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio)
        ).mean()
        v = self.critic(batch["critic"][ids])
        v_old, r = batch["values"][ids], batch["returns"][ids]
        v_clipped = v_old + (v - v_old).clamp(-cfg.clip_ratio, cfg.clip_ratio)
        vloss = torch.maximum((v - r).square(), (v_clipped - r).square()).mean()
        loss = surrogate + cfg.value_loss_coefficient * vloss - cfg.entropy_coefficient * entropy
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(self.params, cfg.gradient_clip)
        self.opt.step()
        self.actor_steps += 1
        self.critic_steps += 1
        rows.append(
          {
            "actor/surrogate_loss": surrogate.detach(),
            "actor/entropy": entropy.detach(),
            "actor/approx_update_kl": kl,
            "actor/clip_fraction": ((ratio - 1).abs() > cfg.clip_ratio).float().mean(),
            "critic/loss": vloss.detach(),
            "optim/grad_norm": gn.detach(),
          }
        )
    self.actor.eval()
    self.critic.eval()
    for k in rows[0]:
      self._record({k: torch.stack([r[k] for r in rows]).float().mean()})
    self._record(
      {"actor/updates": len(rows), "optim/actor_lr": self.lr, "policy/std": self.actor.std.mean()}
    )

  # --- evaluation ------------------------------------------------------------
  def fingerprint(self) -> dict[str, str]:
    t = self.env.fingerprint_tensors() | {
      "rng_cpu": torch.get_rng_state(),
      "sampler": self.sampler.get_state(),
      "shuffle": self.shuffle.get_state(),
    }
    if self.device.startswith("cuda"):
      t["rng_cuda"] = torch.cuda.get_rng_state(self.device)
    out = {k: tensor_digest([v]) for k, v in t.items()}
    out["actor"] = tensor_digest(self.actor.state_dict().values())
    out["critic"] = tensor_digest(self.critic.state_dict().values())
    return out | {"next_episode_id": str(self.env.next_episode_id)}

  @torch.no_grad()
  def evaluate(self, base: bool = False) -> tuple[dict[str, float], dict, dict]:
    """Seeded deterministic (mean-action) rollouts in the separate evaluation
    environment; ``base`` labels the untrained policy at iteration 0."""
    cfg, env = self.cfg, self.eval_env
    before = self.fingerprint()
    devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
    totals: dict[str, torch.Tensor] = {}
    weights: dict[str, torch.Tensor] = {}
    with torch.random.fork_rng(devices=devices):
      torch.manual_seed(cfg.eval_seed)
      env.rng.manual_seed(cfg.eval_seed + 1)
      env.reset()
      n = env.num_envs
      alive = torch.ones(n, dtype=torch.bool, device=self.device)
      steps = torch.zeros(n, device=self.device)
      for _ in range(cfg.eval_steps):
        mu, _ = self.actor(self.actor_input(env.inputs()))
        out = env.step(mu.clamp(-cfg.action_clip, cfg.action_clip))
        w = alive.float()
        steps += w
        values = out["info"] | {"reward/task": out["reward"]}
        for k, v in values.items():  # idle/* metrics are NaN outside idle steps
          wk = w * v.isfinite()
          totals[k] = totals.get(k, 0.0) + (v.nan_to_num() * wk).sum()
          weights[k] = weights.get(k, 0.0) + wk.sum()
        alive &= ~out["terminated"]
      final = self.final_metrics(alive, out["info"])
    prefix = "eval_base" if base else "eval"
    metrics = {f"{prefix}/{k}": float(v / weights[k]) for k, v in totals.items()}
    metrics |= {f"{prefix}/{k}": v for k, v in final.items()}
    metrics |= {
      f"{prefix}/survival_rate": float(alive.float().mean()),
      f"{prefix}/survival_s": float(steps.mean() / 50),
    }
    after = self.fingerprint()
    metrics[f"{prefix}/training_state_preserved"] = float(before == after)
    return metrics, before, after

  # --- native state ----------------------------------------------------------
  def policy_state(self) -> dict:
    return {
      "stage": "joystick-ppo-baseline",
      "actor": {k: v.detach().cpu().clone() for k, v in self.actor.state_dict().items()},
      "prior_info": None,
      "iteration": self.iteration,
      "transitions": self.transitions,
      "cfg": self.cfg.to_dict(),
    }

  def resumable_state(self) -> dict:
    rng = {"cpu": torch.get_rng_state()}
    if self.device.startswith("cuda"):
      rng["cuda"] = torch.cuda.get_rng_state(self.device)
    return self.policy_state() | {
      "critic": self.critic.state_dict(),
      "opt": self.opt.state_dict(),
      "lr": self.lr,
      "actor_steps": self.actor_steps,
      "critic_steps": self.critic_steps,
      "rng": rng,
      "sampler": self.sampler.get_state(),
      "shuffle": self.shuffle.get_state(),
      "commands_rng": self.env.rng.get_state(),
      "next_episode_id": self.env.next_episode_id,
    }

  def load_resumable(self, state: dict) -> None:
    if state.get("stage") != "joystick-ppo-baseline":
      raise ValueError("resume state is not a joystick PPO baseline state")
    self.actor.load_state_dict(state["actor"])
    self.critic.load_state_dict(state["critic"])
    self.opt.load_state_dict(state["opt"])
    self.lr = state["lr"]
    self.iteration, self.transitions = state["iteration"], state["transitions"]
    self.actor_steps, self.critic_steps = state["actor_steps"], state["critic_steps"]
    torch.set_rng_state(state["rng"]["cpu"].cpu())
    if "cuda" in state["rng"] and self.device.startswith("cuda"):
      torch.cuda.set_rng_state(state["rng"]["cuda"].cpu(), self.device)
    self.sampler.set_state(state["sampler"].cpu())
    self.shuffle.set_state(state["shuffle"].cpu())
    self.env.rng.set_state(state["commands_rng"].cpu())
    self.env.next_episode_id = state["next_episode_id"]
    self.env.reset()


def actor_from_state(state: dict) -> GaussianActor:
  if state.get("stage") != "joystick-ppo-baseline":
    raise ValueError("not a joystick PPO baseline policy state")
  cfg = PpoBaselineCfg.from_dict(state["cfg"])
  actor = GaussianActor(
    actor_dim(cfg.command_dim), O.ACTION_DIM, tuple(cfg.hidden), cfg.init_std, cfg.normalizer_eps
  )
  actor.load_state_dict(state["actor"])
  return actor.eval()
