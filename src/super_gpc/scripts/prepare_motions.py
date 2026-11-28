"""Convert the LAFAN1 G1 29-DoF retargets to 50 Hz prepared references.

``--source`` is a directory in the format of the sim2real/any4hdmi LAFAN1 G1
export: ``manifest.json`` (``qpos_names``, ``timestep``) and
``motions/<take>_subject<k>.npz`` with ``qpos`` (T, 36): pelvis position,
WXYZ quaternion and the 29 joints in Unitree SDK order. The joint names are
mapped to the action order explicitly. Clips are resampled to 50 Hz and their
velocities derived (``motion_library.resample_clip``).

Split: the takes of ``--val-subjects`` (default subject 5) are validation
clips, used by evaluation; every other clip trains. The category is the take
name without its index (``walk``, ``dance``, ...).

LAFAN1 is CC BY-NC-ND 4.0: keep the prepared data local and out of public
bundles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from super_gpc.asset_zoo.robots.unitree_g1_29 import g1_29_constants as G1
from super_gpc.tasks.tracking.mdp.motion_library import POLICY_HZ, resample_clip

ROOT_NAMES = ("root_tx", "root_ty", "root_tz", "root_qw", "root_qx", "root_qy", "root_qz")
TAKE = re.compile(r"^(?P<take>[A-Za-z]+?)(?P<index>\d+)_subject(?P<subject>\d+)$")


def sha256(path: Path) -> str:
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawTextHelpFormatter
  )
  parser.add_argument("--source", type=Path, required=True, help="LAFAN1 G1 export directory")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--val-subjects", type=int, nargs="*", default=[5])
  args = parser.parse_args()

  source_manifest = json.loads((args.source / "manifest.json").read_text())
  names = source_manifest["qpos_names"]
  if tuple(names[:7]) != ROOT_NAMES:
    raise ValueError(f"unexpected root layout {names[:7]}")
  joint_cols = np.array([names.index(n) for n in G1.ACTION_JOINT_NAMES])
  if len(names) != 7 + G1.NUM_ACTIONS:
    raise ValueError(f"expected {7 + G1.NUM_ACTIONS} qpos columns, got {len(names)}")
  source_hz = 1.0 / float(source_manifest["timestep"])

  files = sorted((args.source / source_manifest.get("motions_subdir", "motions")).glob("*.npz"))
  if not files:
    raise ValueError(f"no motions under {args.source}")
  args.output.mkdir(parents=True, exist_ok=True)
  qpos_all, qvel_all, clips, checksums = [], [], [], {}
  offset = 0
  for f in files:
    match = TAKE.match(f.stem)
    if match is None:
      raise ValueError(f"unexpected clip name {f.name}")
    raw = np.load(f)["qpos"].astype(np.float64)
    if raw.ndim != 2 or raw.shape[1] != len(names) or len(raw) < 2:
      raise ValueError(f"{f.name}: qpos shape {raw.shape}")
    quat = raw[:, 3:7]
    norm = np.linalg.norm(quat, axis=-1)
    if np.abs(norm - 1).max() > 1e-3:
      raise ValueError(f"{f.name}: quaternion norm off by {np.abs(norm - 1).max():.2e}")
    p, v = resample_clip(raw[:, 0:3], quat / norm[:, None], raw[:, joint_cols], source_hz)
    subject = int(match["subject"])
    clips.append(
      dict(
        name=f.stem,
        group=f.stem,
        split="val" if subject in args.val_subjects else "train",
        offset=offset,
        frames=len(p),
        category=match["take"],
        mirror=False,
        subject=subject,
        sourceFrames=len(raw),
      )
    )
    checksums[f.name] = sha256(f)
    offset += len(p)
    qpos_all.append(p)
    qvel_all.append(v)

  np.save(args.output / "qpos.npy", np.concatenate(qpos_all))
  np.save(args.output / "qvel.npy", np.concatenate(qvel_all))
  (args.output / "clips.json").write_text(json.dumps(clips))
  seconds, counts = Counter(), Counter()
  for c in clips:
    seconds[c["split"]] += (c["frames"] - 1) / POLICY_HZ
    counts[c["split"]] += 1
  out = dict(
    dataset=source_manifest.get("dataset_name", "lafan"),
    revision=f"sha256 of {len(checksums)} source files",
    sourceMjcf=source_manifest.get("mjcf"),
    sourceManifestSha256=sha256(args.source / "manifest.json"),
    sourceChecksums=checksums,
    sourceRate=source_hz,
    policyRate=POLICY_HZ,
    robot=G1.ROBOT_ID,
    jointOrder=list(G1.ACTION_JOINT_NAMES),
    stateLayout=(
      f"qpos: pelvis pos3, wxyz4, joints{G1.NUM_ACTIONS}; "
      f"qvel: lin3 world, ang3 body, joints{G1.NUM_ACTIONS}"
    ),
    splitRule=f"subject in {sorted(args.val_subjects)} -> val",
    license="LAFAN1: CC BY-NC-ND 4.0",
    clips=dict(counts),
    hours={k: s / 3600 for k, s in seconds.items()},
    qposSha256=sha256(args.output / "qpos.npy"),
    qvelSha256=sha256(args.output / "qvel.npy"),
    clipsSha256=sha256(args.output / "clips.json"),
  )
  (args.output / "manifest.json").write_text(json.dumps(out, indent=2))
  print(json.dumps({k: v for k, v in out.items() if k != "sourceChecksums"}, indent=2))


if __name__ == "__main__":
  main()
