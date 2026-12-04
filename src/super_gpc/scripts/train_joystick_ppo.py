"""Train or resume the no-prior joystick PPO baseline.

The joystick CoLA task (same environment, reward, evaluation and budget)
with a Gaussian-MLP policy trained from scratch by PPO (MJLab's G1 velocity
recipe), as the control for the generative prior.

Example:
  gpc-train-joystick-ppo --run-dir runs/joystick-ppo --iterations 5086
Re-running the same command resumes ``<run-dir>/resume.pt`` and the same
Miniverse run; the stored configuration is authoritative.
View it with ``miniverse serve`` on the run directory's parent.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from super_gpc.tasks.steering.rl.ppo_baseline import PpoBaselineCfg
from super_gpc.tasks.steering.rl.ppo_baseline_run import PpoBaselineRun
from super_gpc.tasks.tracking.rl.stage1_run import env_device


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--iterations", type=int, required=True, help="stop after this iteration")
  p.add_argument("--device", default=env_device())
  p.add_argument("--set", nargs="*", default=[], help="PpoBaselineCfg overrides, key=json")
  args = p.parse_args()
  names = {f.name for f in fields(PpoBaselineCfg)}
  overrides = {}
  for pair in args.set:
    key, value = pair.split("=", 1)
    if key not in names:
      raise SystemExit(f"unknown PpoBaselineCfg field {key}")
    overrides[key] = json.loads(value)
  config_path = args.run_dir / "config.json"
  if config_path.exists():
    cfg = PpoBaselineCfg.from_dict(json.loads(config_path.read_text()))
    if any(getattr(cfg, k) != v for k, v in overrides.items()):
      raise SystemExit(f"overrides differ from stored config {config_path}")
  else:
    cfg = PpoBaselineCfg(**overrides)
    cfg.validate()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2))
  run = PpoBaselineRun(cfg, None, args.run_dir, args.device, args.run_dir.name)
  print(
    json.dumps({"miniverse_run": str(run.telemetry.run.dir), "bundle": run.binding["bundle_id"]}),
    flush=True,
  )
  run.run(args.iterations)


if __name__ == "__main__":
  main()
