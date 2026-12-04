"""No-prior joystick PPO baseline run: the joystick CoLA run layout
(``cola_run``) with the baseline trainer, bundle and checks. Its
``miniverse.json`` binds no prior."""

from __future__ import annotations

import gc
import json
from pathlib import Path

from super_gpc.tasks.steering.rl import ppo_baseline_export as X
from super_gpc.tasks.steering.rl.cola_run import ColaRun
from super_gpc.tasks.steering.rl.ppo_baseline import (
  PpoBaselineCfg,
  PpoBaselineTrainer,
  actor_from_state,
)


def export_checkpoint(run_dir: str, bundle_id: str, state: dict, native: str, sha: str) -> dict:
  """Export, parity-check and closed-loop-check one saved policy state."""
  cfg = PpoBaselineCfg.from_dict(state["cfg"])
  graph = X.BaselinePolicyGraph(actor_from_state(state), cfg.action_clip)
  it = state["iteration"]
  out = Path(run_dir) / "exports" / f"iter_{it:07d}"
  info = X.build_bundle(
    out,
    graph,
    bundle_id,
    {"iteration": it, "native_sha256": sha},
    {"iteration": it},
    cfg.speed_max,
    embodiment_from=Path(run_dir) / "bundle" / "source" / "embodiment",
  )
  onnx = Path(info["onnx"])
  record = {
    "step": it,
    "label": f"iter-{it}",
    "models": {"policy": str(onnx)},
    "onnx": str(onnx),
    "onnx_sha256": info["onnx_sha256"],
    "native": native,
    "native_sha256": sha,
    "prior": None,
    "parity": X.parity(graph, onnx, X.parity_samples(it)),
    "latency": X.latency(onnx),
    "closed_loop": X.closed_loop_check(out, graph, cfg.fallen_height),
  }
  (out.parent / f"iter_{it:07d}.json").write_text(json.dumps(record, indent=2))
  gc.collect()  # release ONNX Runtime sessions held in reference cycles
  return record


def export_metrics(record: dict) -> dict:
  loop = record["closed_loop"]
  out = record["parity"] | record["latency"]
  out |= {
    "export/closed_loop_fell": float(loop["fell_at_step"] >= 0),
    "export/closed_loop_max_action_diff": loop["max_abs_action_diff"],
  }
  for i, seg in enumerate(loop["segments"]):
    out[f"export/closed_loop_seg{i}_forward_mps"] = seg["mean_body_velocity_second_half"][0]
    out[f"export/closed_loop_seg{i}_left_mps"] = seg["mean_body_velocity_second_half"][1]
  return out


class PpoBaselineRun(ColaRun):
  stage = "joystick-ppo-baseline"
  title = "super-gpc joystick PPO baseline (no prior)"
  run_prefix = "joyppo"
  export_fn = staticmethod(export_checkpoint)
  eval_keys = (
    "reward/task",
    "success_rate",
    "survival_rate",
    "task/velocity_error_mps",
    "task/facing_error_rad",
    "idle/pelvis_speed_mps",
    "idle/ankle_speed_mps",
    "task/nonfoot_contacts",
    "task/target_rate_rad_per_s",
    "training_state_preserved",
  )
  train_keys = (
    "reward/task",
    "task/velocity_error_mps",
    "task/facing_error_rad",
    "idle/pelvis_speed_mps",
    "episodes/length_s",
    "policy/std",
    "optim/actor_lr",
    "time/iteration_s",
  )

  def make_trainer(self) -> PpoBaselineTrainer:
    return PpoBaselineTrainer(self.cfg, self.device)

  def source_bundle(self, out: Path, bundle_id: str, provenance: dict, metadata: dict) -> dict:
    graph = X.BaselinePolicyGraph(self.trainer.actor, self.cfg.action_clip)
    return X.build_bundle(out, graph, bundle_id, provenance, metadata, self.cfg.speed_max)

  def export_metrics(self, record: dict) -> dict:
    return export_metrics(record)
