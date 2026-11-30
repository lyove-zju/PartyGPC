"""Convert G1 29-DoF retargets in the any4hdmi export format to 50 Hz prepared references.

Each ``--source`` is ``KEY=DIR`` (or a bare ``DIR``, keyed by its manifest's
``dataset_name``): an any4hdmi export with ``manifest.json`` (``qpos_names``,
``timestep``) and ``motions/**/*.npz`` holding ``qpos`` (T, 36): pelvis
position, WXYZ quaternion and the 29 joints in Unitree SDK order. Several
sources build one union. Joint names are mapped to the action order
explicitly, clips are resampled to 50 Hz and their velocities derived
(``motion_library.resample_clip``).

Clips are named ``KEY/<path under motions/>``. The source group, which keeps
related clips in one split, is the take for LAFAN1 (``<take><n>_subject<k>``),
otherwise the directory of the file under ``motions/`` (AMASS
``<subset>/<subject>``, 100STYLE ``<style>``) or, for files directly under
``motions/``, the file name without its ``__<start>_<end>`` chunk suffix. The
category is ``KEY/<first directory>`` (LAFAN1: ``lafan/<take>``).

Split: LAFAN1 takes of ``--lafan-val-subjects`` (default subject 5) are
validation clips; for other sources a group is validation when
``sha256(KEY/group)[:8] mod 100 < --val-percent`` (default 5). Clips shorter
than ``--min-seconds`` or with non-finite or non-unit-quaternion rows are
excluded and listed in the manifest.

Licenses: LAFAN1 CC BY-NC-ND 4.0; 100STYLE CC BY 4.0; AMASS requires its own
registration and non-commercial research license. Keep prepared data local
and out of public bundles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from super_gpc.asset_zoo.robots.unitree_g1_29 import g1_29_constants as G1
from super_gpc.tasks.tracking.mdp.motion_library import POLICY_HZ, resample_clip, split_of

ROOT_NAMES = ("root_tx", "root_ty", "root_tz", "root_qw", "root_qx", "root_qy", "root_qz")
LAFAN_TAKE = re.compile(r"^(?P<take>[A-Za-z]+?)(?P<index>\d+)_subject(?P<subject>\d+)$")
CHUNK = re.compile(r"__\d+_\d+$")


def sha256(path: Path) -> str:
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def parse_source(spec: str) -> tuple[str, Path]:
  key, sep, path = spec.partition("=")
  if not sep:
    path = spec
    manifest = json.loads((Path(path) / "manifest.json").read_text())
    key = manifest.get("dataset_name", Path(path).name)
  return key, Path(path)


def group_and_category(key: str, rel: Path) -> tuple[str, str, int | None]:
  """Source group, category and (LAFAN1 only) subject of one clip."""
  match = LAFAN_TAKE.match(rel.stem) if len(rel.parts) == 1 else None
  if match is not None:
    return rel.stem, f"{key}/{match['take']}", int(match["subject"])
  if len(rel.parts) > 1:
    return "/".join(rel.parts[:-1]), f"{key}/{rel.parts[0]}", None
  return CHUNK.sub("", rel.stem), key, None


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawTextHelpFormatter
  )
  parser.add_argument("--source", nargs="+", required=True, help="KEY=DIR or DIR, repeatable")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--val-percent", type=int, default=5)
  parser.add_argument("--lafan-val-subjects", type=int, nargs="*", default=[5])
  parser.add_argument("--min-seconds", type=float, default=1.0)
  args = parser.parse_args()

  args.output.mkdir(parents=True, exist_ok=True)
  qpos_all, qvel_all, clips, sources, excluded = [], [], [], [], []
  offset = 0
  for key, root in map(parse_source, args.source):
    source_manifest = json.loads((root / "manifest.json").read_text())
    names = source_manifest["qpos_names"]
    if tuple(names[:7]) != ROOT_NAMES or len(names) != 7 + G1.NUM_ACTIONS:
      raise ValueError(f"{key}: unexpected qpos layout {names[:7]} ({len(names)} columns)")
    joint_cols = np.array([names.index(n) for n in G1.ACTION_JOINT_NAMES])
    source_hz = 1.0 / float(source_manifest["timestep"])
    motions = root / source_manifest.get("motions_subdir", "motions")
    files = sorted(motions.rglob("*.npz"))
    if not files:
      raise ValueError(f"{key}: no motions under {motions}")
    digests = []
    kept_s = 0.0
    for f in files:
      rel = f.relative_to(motions)
      digests.append(f"{rel.as_posix()} {sha256(f)}")
      raw = np.load(f)["qpos"].astype(np.float64)
      name = f"{key}/{rel.with_suffix('').as_posix()}"
      reason = None
      if raw.ndim != 2 or raw.shape[1] != len(names):
        reason = f"qpos shape {raw.shape}"
      elif len(raw) < max(2, round(args.min_seconds * source_hz)):
        reason = f"{len(raw)} frames"
      elif not np.isfinite(raw).all():
        reason = "non-finite"
      else:
        norm = np.linalg.norm(raw[:, 3:7], axis=-1)
        if np.abs(norm - 1).max() > 1e-3:
          reason = f"quaternion norm off by {np.abs(norm - 1).max():.2e}"
      if reason is not None:
        excluded.append({"name": name, "reason": reason})
        continue
      quat = raw[:, 3:7] / np.linalg.norm(raw[:, 3:7], axis=-1, keepdims=True)
      p, v = resample_clip(raw[:, 0:3], quat, raw[:, joint_cols], source_hz)
      group, category, subject = group_and_category(key, rel)
      if subject is not None:
        split = "val" if subject in args.lafan_val_subjects else "train"
      else:
        split = split_of(f"{key}/{group}", args.val_percent)
      clips.append(
        dict(
          name=name,
          group=f"{key}/{group}",
          split=split,
          offset=offset,
          frames=len(p),
          category=category,
          mirror=False,
          dataset=key,
          sourceFrames=len(raw),
        )
      )
      offset += len(p)
      kept_s += (len(p) - 1) / POLICY_HZ
      qpos_all.append(p)
      qvel_all.append(v)
    sources.append(
      dict(
        key=key,
        dataset=source_manifest.get("dataset_name", key),
        sourceMjcf=source_manifest.get("mjcf"),
        sourceRate=source_hz,
        sourceManifestSha256=sha256(root / "manifest.json"),
        sourceFiles=len(files),
        sourceFilesSha256=hashlib.sha256("\n".join(digests).encode()).hexdigest(),
        hours=kept_s / 3600,
      )
    )

  np.save(args.output / "qpos.npy", np.concatenate(qpos_all))
  np.save(args.output / "qvel.npy", np.concatenate(qvel_all))
  (args.output / "clips.json").write_text(json.dumps(clips))
  groups = defaultdict(set)
  for c in clips:
    groups[c["split"]].add(c["group"])
  if groups["train"] & groups["val"]:
    raise RuntimeError("train/validation source groups overlap")
  seconds, counts = Counter(), Counter()
  for c in clips:
    seconds[c["split"]] += (c["frames"] - 1) / POLICY_HZ
    counts[c["split"]] += 1
  out = dict(
    dataset="+".join(s["key"] for s in sources),
    revision="sha256 of each source's motion files (sources[].sourceFilesSha256)",
    sources=sources,
    sourceRate={s["key"]: s["sourceRate"] for s in sources},
    policyRate=POLICY_HZ,
    robot=G1.ROBOT_ID,
    jointOrder=list(G1.ACTION_JOINT_NAMES),
    stateLayout=(
      f"qpos: pelvis pos3, wxyz4, joints{G1.NUM_ACTIONS}; "
      f"qvel: lin3 world, ang3 body, joints{G1.NUM_ACTIONS}"
    ),
    splitRule=(
      f"lafan: subject in {sorted(args.lafan_val_subjects)} -> val; other sources: "
      f"sha256(KEY/group)[:8] mod 100 < {args.val_percent} -> val"
    ),
    minSeconds=args.min_seconds,
    licenses="LAFAN1 CC BY-NC-ND 4.0; 100STYLE CC BY 4.0; AMASS registration and research license",
    clips=dict(counts),
    hours={k: s / 3600 for k, s in seconds.items()},
    sourceGroups={k: len(v) for k, v in groups.items()},
    excludedClips=excluded,
    qposSha256=sha256(args.output / "qpos.npy"),
    qvelSha256=sha256(args.output / "qvel.npy"),
    clipsSha256=sha256(args.output / "clips.json"),
  )
  (args.output / "manifest.json").write_text(json.dumps(out, indent=2))
  summary = {k: v for k, v in out.items() if k not in ("jointOrder", "excludedClips")}
  summary["excludedClips"] = len(excluded)
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
