"""Reference-motion corpus preparation and GPU motion library.

Prepared format (one directory):
  qpos.npy  (T, 7 + NJ) float32: pelvis pos (3), WXYZ quat (4), NJ joints (action order)
  qvel.npy  (T, 6 + NJ) float32: pelvis lin vel world (3), ang vel body (3), NJ joint vel
  clips.json: per clip name, group, split, offset, frames, category and source ids
  manifest.json: corpus revision, checksums, rates, layout, split rule and totals

Sources store 30 Hz generalized coordinates (``scripts/prepare_motions.py``).
We resample them to the 50 Hz policy rate and derive all velocities and body
poses consistently from them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from super_gpc.tasks.tracking.mdp import kinematics as K

POLICY_HZ = 50
SOURCE_HZ = 30


def _slerp(q0: np.ndarray, q1: np.ndarray, a: np.ndarray) -> np.ndarray:
  dot = (q0 * q1).sum(-1, keepdims=True)
  q1 = np.where(dot < 0, -q1, q1)
  dot = np.abs(dot).clip(max=1.0)
  theta = np.arccos(dot)
  s = np.sin(theta)
  small = s < 1e-6
  w0 = np.where(small, 1 - a, np.sin((1 - a) * theta) / np.where(small, 1, s))
  w1 = np.where(small, a, np.sin(a * theta) / np.where(small, 1, s))
  q = w0 * q0 + w1 * q1
  return q / np.linalg.norm(q, axis=-1, keepdims=True)


def split_of(group: str, val_percent: int) -> str:
  h = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
  return "val" if h < val_percent else "train"


def resample_clip(
  root_p: np.ndarray, root_q: np.ndarray, joints: np.ndarray, source_hz: float = SOURCE_HZ
) -> tuple[np.ndarray, np.ndarray]:
  """One clip's generalized coordinates (pelvis position, WXYZ quaternion,
  joints in action order) resampled to 50 Hz: linear interpolation and slerp,
  then central-difference linear and joint velocities and body-frame
  quaternion-log angular velocity. Returns the prepared (qpos, qvel) rows."""
  n = len(root_p)
  duration = (n - 1) / source_hz
  m = int(np.floor(duration * POLICY_HZ + 1e-9)) + 1
  src = np.arange(m) * (source_hz / POLICY_HZ)
  i0 = np.minimum(np.floor(src).astype(np.int64), n - 2)
  a = (src - i0)[:, None]
  p = root_p[i0] * (1 - a) + root_p[i0 + 1] * a
  q = _slerp(root_q[i0], root_q[i0 + 1], a)
  j = joints[i0] * (1 - a) + joints[i0 + 1] * a
  dt = 1.0 / POLICY_HZ
  v = np.gradient(p, dt, axis=0)
  jd = np.gradient(j, dt, axis=0)
  qt = torch.from_numpy(q).double()
  rel = K.quat_to_rotvec(K.quat_mul(K.quat_conj(qt[:-1]), qt[1:])).numpy() / dt
  w = np.empty_like(p)
  w[0], w[-1] = rel[0], rel[-1]
  w[1:-1] = 0.5 * (rel[1:] + rel[:-1])
  qpos = np.concatenate([p, q, j], 1).astype(np.float32)
  qvel = np.concatenate([v, w, jd], 1).astype(np.float32)
  return qpos, qvel


def window(by_name: dict[str, dict], name: str) -> dict:
  """The clip record of ``name``, or of ``clip@start:stop``: frames
  [start, stop) of a longer clip as a clip of its own (switcher references)."""
  base, _, frames = name.partition("@")
  clip = by_name[base]
  if not frames:
    return clip
  start, stop = (int(v) for v in frames.split(":"))
  if not 0 <= start < stop - 1 < clip["frames"]:
    raise ValueError(f"window {name} outside {clip['frames']} frames")
  return clip | dict(name=name, offset=clip["offset"] + start, frames=stop - start)


class MotionLibrary:
  """Prepared clips on the training device."""

  def __init__(
    self,
    directory: Path,
    device: str,
    split: str | None = None,
    clip_names: list[str] | None = None,
  ):
    directory = Path(directory)
    self.manifest = json.loads((directory / "manifest.json").read_text())
    clips = json.loads((directory / "clips.json").read_text())
    if clip_names is not None:
      by_name = {c["name"]: c for c in clips}
      clips = [window(by_name, n) for n in clip_names]
    elif split is not None:
      clips = [c for c in clips if c["split"] == split]
    qpos = np.load(directory / "qpos.npy", mmap_mode="r")
    qvel = np.load(directory / "qvel.npy", mmap_mode="r")
    rows = np.concatenate([np.arange(c["offset"], c["offset"] + c["frames"]) for c in clips])
    self.clips = clips
    self.device = device
    self.qpos = torch.from_numpy(np.ascontiguousarray(qpos[rows])).to(device)
    self.qvel = torch.from_numpy(np.ascontiguousarray(qvel[rows])).to(device)
    lengths = torch.tensor([c["frames"] for c in clips], dtype=torch.long)
    self.lengths = lengths.to(device)
    self.offsets = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1]]).to(device)
    self.num_clips = len(clips)
    # One-second sampling bins (50 frames). A bin is a valid start if it has a
    # frame that is not the final clip frame.
    nb = ((lengths - 1 + POLICY_HZ - 1) // POLICY_HZ).clamp_min(1)
    self.bin_clip = torch.repeat_interleave(torch.arange(len(clips)), nb).to(device)
    first = torch.cat([torch.zeros(1, dtype=torch.long), nb.cumsum(0)[:-1]])
    self.bin_first = first.to(device)
    self.bin_index = (torch.arange(int(nb.sum())) - torch.repeat_interleave(first, nb)).to(device)
    self.num_bins = int(nb.sum())

  def state(self, clip: torch.Tensor, frame: torch.Tensor, pad_zero_velocity: bool = True):
    """Generalized reference state; frames past clip end hold the final pose
    with zero velocities (encoder lookups only)."""
    last = self.lengths[clip] - 1
    past = frame > last
    row = self.offsets[clip] + torch.minimum(frame, last)
    qp, qv = self.qpos[row], self.qvel[row]
    if pad_zero_velocity:
      qv = torch.where(past[..., None], torch.zeros_like(qv), qv)
    root_v, root_w, jd = qv[..., 0:3], qv[..., 3:6], qv[..., 6 : 6 + K.NJ]
    return torch.cat([qp[..., 0:7], root_v, root_w, qp[..., 7 : 7 + K.NJ], jd], -1)

  def bin_features(self) -> torch.Tensor:
    """PartyMimic ``MotionLib.bin_features``, (num_bins, 5) per one-second bin:
    pelvis height mean and std, log(1 + horizontal pelvis speed), |yaw rate|
    and log(1 + joint speed norm)."""
    clip = torch.repeat_interleave(torch.arange(self.num_clips, device=self.device), self.lengths)
    frame = torch.arange(len(clip), device=self.device) - self.offsets[clip]
    last = torch.cat((self.bin_first[1:], self.bin_first.new_tensor([self.num_bins]))) - 1
    fb = torch.minimum(self.bin_first[clip] + frame // POLICY_HZ, last[clip])
    count = torch.zeros(self.num_bins, device=self.device).index_add_(
      0, fb, torch.ones(len(fb), device=self.device)
    )

    def mean(x: torch.Tensor) -> torch.Tensor:
      return torch.zeros(self.num_bins, device=self.device).index_add_(0, fb, x) / count

    z = self.qpos[:, 2]
    mz = mean(z)
    sz = (mean(z * z) - mz**2).clamp_min(0).sqrt()
    # qvel angular velocity is in the pelvis frame; the yaw rate is its world z.
    q = self.qpos[:, 3:7]
    yaw_rate = K.quat_rotate(q, self.qvel[:, 3:6])[:, 2]
    return torch.stack(
      (
        mz,
        sz,
        torch.log1p(mean(self.qvel[:, :2].norm(dim=-1))),
        mean(yaw_rate.abs()),
        torch.log1p(mean(self.qvel[:, 6 : 6 + K.NJ].norm(dim=-1))),
      ),
      -1,
    )

  def cluster_balanced_bins(self, k: int, iters: int = 50, seed: int = 0) -> torch.Tensor:
    """PartyMimic ``--div_k`` (``--div_tau`` 0): bin probabilities with equal
    mass per k-means cluster of the standardized ``bin_features`` and uniform
    inside a cluster, so resets follow motion diversity instead of duration."""
    x = self.bin_features()
    x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6) if len(x) > 1 else x * 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
      lab = torch.cdist(x, c).argmin(1)
      for j in range(len(c)):
        m = lab == j
        if m.any():
          c[j] = x[m].mean(0)
    lab = torch.cdist(x, c).argmin(1)
    n = torch.bincount(lab, minlength=len(c)).float()
    return (1.0 / (n > 0).sum() / n.clamp_min(1))[lab]

  def sample_start(self, bins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    clip = self.bin_clip[bins]
    lo = self.bin_index[bins] * POLICY_HZ
    hi = torch.minimum(lo + POLICY_HZ, self.lengths[clip] - 1)  # exclusive
    frame = lo + (torch.rand(bins.shape, device=self.device) * (hi - lo)).long()
    return clip, torch.minimum(frame, hi - 1)
