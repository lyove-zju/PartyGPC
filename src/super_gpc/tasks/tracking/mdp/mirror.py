"""Left-right mirror of states, actions and physics context (world-model augmentation).

Adapted from PartyMimic's ``src/partymimic/mirror.py`` at
https://github.com/Roboparty/PartyMimic/tree/0c17a63 (MIT, Copyright (c) 2026
PartyMimic authors) for this repository's 67-channel generalized state.

The mirror reflects the world y axis, M = diag(1, -1, 1): positions and linear
velocities map to M x, rotations to M R M (quaternion (w, -x, y, -z)), angular
velocities (pseudo-vectors, world or pelvis frame) to -M w, and joints to
their left/right partner with the sign flipped for roll, yaw and pan joints.
"""

from __future__ import annotations

import torch

from super_gpc.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from super_gpc.tasks.tracking.mdp.events import RANGES

_FLIP = ("_roll_", "_yaw_", "_pan_")


class Mirror:
  def __init__(self, device: str):
    names = list(G1.ACTION_JOINT_NAMES)
    partner = [
      n.replace("left_", "@").replace("right_", "left_").replace("@", "right_") for n in names
    ]
    self.perm = torch.tensor([names.index(p) for p in partner], device=device)
    self.sign = torch.tensor(
      [-1.0 if any(f in n for f in _FLIP) else 1.0 for n in names], device=device
    )
    n = len(names)
    self.vec = torch.tensor([1.0, -1.0, 1.0], device=device)
    self.quat = torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)
    self.state_sign = torch.cat((self.vec, self.quat, self.vec, -self.vec, self.sign, self.sign))
    self.state_perm = torch.cat(
      (torch.arange(13, device=device), 13 + self.perm, 13 + n + self.perm)
    )
    # Context: friction | added mass | COM offset | bias | strength | gain | armature.
    perm, sign, at = [], [], 0
    for key, ranges in RANGES.items():
      width = len(ranges)
      if width == n:
        perm.append(at + self.perm)
        sign.append(self.sign if key == "bias" else torch.ones(n, device=device))
      else:
        perm.append(at + torch.arange(width, device=device))
        sign.append(self.vec if key == "com" else torch.ones(width, device=device))
      at += width
    self.context_perm, self.context_sign = torch.cat(perm), torch.cat(sign)

  def joints(self, x: torch.Tensor) -> torch.Tensor:
    return x[..., self.perm] * self.sign

  def state(self, s: torch.Tensor) -> torch.Tensor:
    return s[..., self.state_perm] * self.state_sign

  def context(self, ctx: torch.Tensor) -> torch.Tensor:
    return ctx[..., self.context_perm] * self.context_sign

  def windows(self, w: dict[str, torch.Tensor], n: int) -> dict[str, torch.Tensor]:
    """Replace the first ``n`` replay windows by their mirror images."""
    fns = {
      "state": self.state,
      "next_state": self.state,
      "action": self.joints,
      "context": self.context,
    }
    return {k: torch.cat((fns[k](v[:n]), v[n:])) for k, v in w.items()}
