"""Pack trained single-task CoLA policies into one multi-skill bundle.

Loads a joystick and a get-down checkpoint (same frozen prior and decoder),
builds the combined graph, writes the source bundle, then checks it: each
skill's branch must reproduce its single-task policy token for token, the ONNX
model must match the native graph, and the bundle's own controller must run a
skill sequence in native MuJoCo.

The run directory is a Miniverse run with one published checkpoint (the packed
model), so ``miniverse serve`` on its parent runs the bundle in the browser
and saves recordings into ``recordings/``. A pack is written once: a different
pack needs a new run directory.

  gpc-pack-skills --joystick runs/joy_main/checkpoints/policy_0007629.pt \\
    --get-down runs/gd_main/checkpoints/policy_0001500.pt \\
    --starts data/starts/joy7500.pt --run-dir runs/skills_pack
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from super_gpc.tasks.get_down.rl import get_down_export as G
from super_gpc.tasks.get_down.rl.get_down import load_bank
from super_gpc.tasks.skills import export as X
from super_gpc.tasks.steering.rl import cola_export as J
from super_gpc.tasks.steering.rl.cola_cfg import ColaCfg
from super_gpc.tasks.tracking.rl import export as E
from super_gpc.tasks.tracking.rl.stage1_run import provenance as run_provenance
from super_gpc.tasks.tracking.rl.telemetry import CheckpointPublisher, Telemetry


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--joystick", type=Path, required=True)
  parser.add_argument("--get-down", type=Path, required=True)
  parser.add_argument("--starts", type=Path, required=True, help="get-down start bank for samples")
  parser.add_argument("--run-dir", type=Path, required=True)
  parser.add_argument("--bundle-id", default="gpc-skills")
  parser.add_argument("--embodiment-from", type=Path)
  parser.add_argument("--samples", type=int, default=32)
  parser.add_argument("--closed-loop", action="store_true", help="run the native skill sequence")
  parser.add_argument("--no-closed-loop", dest="closed_loop", action="store_false")
  parser.set_defaults(closed_loop=True)
  args = parser.parse_args(argv)
  if (args.run_dir / "run.json").exists():
    raise SystemExit(f"{args.run_dir} already holds a pack; use a new run directory")
  out = args.run_dir / "bundle" / "source"

  joystick_state = torch.load(args.joystick, map_location="cpu", weights_only=False)
  get_down_state = torch.load(args.get_down, map_location="cpu", weights_only=False)
  joystick, get_down = X.policies_from_states(joystick_state, get_down_state)
  graph = X.SkillsPolicyGraph(joystick, get_down)
  bank = load_bank(args.starts)
  steps = {"joystick": joystick_state["iteration"], "get_down": get_down_state["iteration"]}
  inputs = {
    "joystick": {"path": str(args.joystick), "sha256": E.sha256(args.joystick)},
    "get_down": {"path": str(args.get_down), "sha256": E.sha256(args.get_down)},
    "starts": {"path": str(args.starts), "sha256": E.sha256(args.starts)},
  }
  info = X.build_bundle(
    out,
    graph,
    args.bundle_id,
    inputs,
    {"joystick_step": steps["joystick"], "get_down_step": steps["get_down"]},
    embodiment_from=args.embodiment_from,
  )
  onnx = Path(info["onnx"])
  samples = X.parity_samples(bank, int(steps["get_down"]), args.samples)
  record = info | {
    "provenance": inputs,
    "parity": X.parity(graph, onnx, samples),
    "reference": X.reference_parity(
      graph, J.ColaPolicyGraph(joystick), G.GetDownPolicyGraph(get_down), samples
    ),
    "latency": X.latency(onnx, samples[0]),
  }
  metrics = record["parity"] | record["reference"] | record["latency"]
  if args.closed_loop:
    record["closed_loop"] = loop = X.closed_loop_check(out, graph)
    metrics |= {
      "export/closed_loop_token_mismatch_steps": float(loop["token_mismatch_steps"]),
      "export/closed_loop_max_action_diff": loop["max_abs_action_diff"],
      "export/closed_loop_lay_down": float(loop["lay_down"]),
      "export/closed_loop_stood_up": float(loop["stood_up"]),
    }
  (args.run_dir / "pack.json").write_text(json.dumps(record, indent=2))
  print(json.dumps(record, indent=2))
  gc.collect()  # release ONNX Runtime sessions held in reference cycles
  if args.closed_loop and (loop["fell"] or not loop["lay_down"]):
    raise SystemExit(f"closed loop failed: fell={loop['fell']} lay_down={loop['lay_down']}")

  # Only a pack that passed becomes a Miniverse run with its one checkpoint.
  code = run_provenance(ColaCfg.from_dict(joystick_state["cfg"]), None, "cpu", [])
  binding = {
    "stage": "skills-pack",
    "bundle_id": args.bundle_id,
    "steps": steps,
    "inputs": inputs,
    "prior": joystick_state["prior_info"],
    **{k: code[k] for k in ("code", "dependencies", "robot", "hardware")},
  }
  (args.run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
  (args.run_dir / "miniverse.json").write_text(json.dumps(binding, indent=2))
  telemetry = Telemetry(args.run_dir, f"super-gpc multi-skill pack ({args.run_dir.name})")
  telemetry.log(metrics, steps["joystick"])
  CheckpointPublisher(args.run_dir, telemetry.run).submit(
    {
      "step": steps["joystick"],
      "label": f"joystick-{steps['joystick']}+get-down-{steps['get_down']}",
      "models": {"policy": str(onnx)},
      "onnx": str(onnx),
      "onnx_sha256": info["onnx_sha256"],
      "native": inputs,
    }
  )
  telemetry.close()


if __name__ == "__main__":
  main()
