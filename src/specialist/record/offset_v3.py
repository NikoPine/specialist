"""Decode Insta360's factory ``offset``: both lenses' intrinsics and body_T_lens.

Two generations share this entry point: the 40-float ``offset_v3`` (X3) and
the 56-float ``offset_v6`` (X4/X5/X6 bodies, which leave ``offset_v3`` empty).
The v6 block is v3 with the distortion table widened from 5 Brown-Conrady
terms to a 13-term RadtanPro block; the first three radial and first two
decentering terms sit in the same basis, so they map straight onto
``LensOffset`` and the remaining higher-order terms are dropped.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import gtsam
import numpy as np
import numpy.typing as npt

__all__ = ["LensOffset", "OffsetV3", "parse_offset_v3", "parse_offset_v6"]

_BLOCK_SIZE = 19
_TOTAL_SIZE = 1 + 2 * _BLOCK_SIZE + 1
_V6_BLOCK_SIZE = 27
_V6_TOTAL_SIZE = 1 + 2 * _V6_BLOCK_SIZE + 1


@dataclass(frozen=True)
class LensOffset:
  """One lens's ``offset_v3`` block; ``fx``..``cy`` in stitched-frame pixels, ``cx``
  from the stitched left edge."""

  xi: float
  fx: float
  fy: float
  cx: float
  cy: float
  yaw: float
  pitch: float
  roll: float
  tx: float
  ty: float
  tz: float
  k1: float
  k2: float
  k3: float
  p1: float
  p2: float
  frame_width: int
  frame_height: int

  def to_pose3(self) -> gtsam.Pose3:
    """``body_T_lens``, with ``(tx, ty, tz)`` the body origin in the lens frame."""
    body_R_lens = gtsam.Rot3.Ypr(self.yaw, self.pitch, self.roll)
    lens_t_body = gtsam.Point3(self.tx, self.ty, self.tz)
    return gtsam.Pose3(body_R_lens, -body_R_lens.rotate(lens_t_body))


@dataclass(frozen=True)
class OffsetV3:
  """Both lenses; the front lens's rotation gains a 180° turn about body z."""

  front: LensOffset
  rear: LensOffset

  @property
  def body_T_front_lens(self) -> gtsam.Pose3:
    raw = self.front.to_pose3()
    flip_z = gtsam.Rot3.Rz(math.pi)
    return gtsam.Pose3(flip_z.compose(raw.rotation()), raw.translation())

  @property
  def body_T_rear_lens(self) -> gtsam.Pose3:
    return self.rear.to_pose3()


def _decode_block(block: npt.NDArray[np.float64]) -> LensOffset:
  values = block[:16].tolist()
  values[5:8] = map(math.radians, values[5:8])
  return LensOffset(*values, *map(int, block[16:18]))


def _decode_v6_block(block: npt.NDArray[np.float64]) -> LensOffset:
  """One 27-float v6 block: the first 11 fields match v3; then 13 distortion
  terms (5 radial, 4 decentering, 4 thin-prism), frame size and lens type."""
  values = block[:11].tolist()
  values[5:8] = map(math.radians, values[5:8])
  # RadtanPro d0..d4 are the radial terms of r^2..r^10 and d5..d8 the
  # decentering ones; k1..k3 and p1..p2 sit in that same basis, so the
  # pipeline's five Brown-Conrady terms are d0, d1, d2, d5, d6.
  distortion = block[11:24]
  values += [distortion[0], distortion[1], distortion[2], distortion[5], distortion[6]]
  return LensOffset(*values, *map(int, block[24:26]))


def _decode_both(
  arr: npt.NDArray[np.float64],
  block_size: int,
  total_size: int,
  decode: Callable[[npt.NDArray[np.float64]], LensOffset],
) -> OffsetV3:
  if arr.shape != (total_size,):
    raise ValueError(f"offset must have shape ({total_size},); got {arr.shape}")
  if int(arr[0]) != 2:
    raise ValueError(f"offset lens count must be 2; got {arr[0]}")
  front = decode(arr[1 : 1 + block_size])
  rear = decode(arr[1 + block_size : 1 + 2 * block_size])
  return OffsetV3(front=front, rear=rear)


def parse_offset_v3(arr: npt.NDArray[np.float64]) -> OffsetV3:
  """Decode the factory offset array into both lenses' blocks.

  Dispatches on the array length: 40 floats is ``offset_v3`` (X3), 56 floats
  is ``offset_v6`` (X4/X5/X6, whose ``offset_v3`` field arrives empty).
  """
  if arr.shape == (_V6_TOTAL_SIZE,):
    return parse_offset_v6(arr)
  return _decode_both(arr, _BLOCK_SIZE, _TOTAL_SIZE, _decode_block)


def parse_offset_v6(arr: npt.NDArray[np.float64]) -> OffsetV3:
  """Decode the 56-float ``offset_v6`` array into both lenses' blocks."""
  return _decode_both(arr, _V6_BLOCK_SIZE, _V6_TOTAL_SIZE, _decode_v6_block)
