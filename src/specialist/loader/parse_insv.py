"""Parse an Insta360 ``.insv`` file via ``telemetry-parser``."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import telemetry_parser

__all__ = ["InsvData", "load_insv"]


@dataclass(frozen=True)
class InsvData:
  """Parsed ``.insv`` data in SI units on the video clock."""

  imu_timestamps: npt.NDArray[np.float64]
  gyro: npt.NDArray[np.float64]
  accel: npt.NDArray[np.float64]
  rolling_shutter_readout: float
  offset_v3: npt.NDArray[np.float64]
  gyro_calib_numbers: npt.NDArray[np.float64]
  # Every other metadata field the recording keeps.
  capture: dict[str, Any]
  exposure_timestamps: npt.NDArray[np.float64]
  exposure_durations: npt.NDArray[np.float64]
  ae_timestamps: npt.NDArray[np.float64]
  ae_stats: dict[str, npt.NDArray[np.float64]]


_PARSED_FIELDS = frozenset({"offset_v3", "offset_v6", "gyro_calib"})
_SUPERSEDED = frozenset(
  {
    "offset",
    "offset_v2",
    "original_offset",
    "original_offset_v2",
    "original_offset_v3",
    "original_offset_v6",
    "original_offset_3d",
    "rolling_shutter_time",
  }
)
_CONTAINER_DERIVED = frozenset(
  {
    "dimension",
    "resolution_size",
    "frame_rate",
    "total_time",
    "total_frames",
    "file_size",
  }
)
_ZERO_MEANS_UNSET = frozenset({"creation_time", "export_time"})


def _rolling_shutter_readout(meta: dict[str, Any], default_meta: dict[str, Any]) -> float:
  """Frame readout time in seconds. X3 states it in ``Lens.Data``; X4/X5/X6
  drop that section and state ``rolling_shutter_time`` (ms) in the metadata."""
  lens_data = meta.get("Lens", {}).get("Data")
  if isinstance(lens_data, dict) and lens_data.get("frame_readout_time"):
    return float(lens_data["frame_readout_time"]) * 1e-3
  if default_meta.get("rolling_shutter_time"):
    return float(default_meta["rolling_shutter_time"]) * 1e-3
  raise ValueError("no frame readout time in metadata")


def _factory_offset(default_meta: dict[str, Any]) -> npt.NDArray[np.float64]:
  """The raw factory calibration array: ``offset_v3`` (40 floats, X3) or
  ``offset_v6`` (56 floats, X4/X5/X6, whose ``offset_v3`` arrives empty)."""
  for key in ("offset_v3", "offset_v6"):
    value = default_meta.get(key)
    if isinstance(value, (list, tuple)) and len(value) > 1:
      return np.asarray(value, dtype=np.float64)
  raise ValueError("no offset_v3/offset_v6 calibration in metadata")


def _windowed_offset(arr: npt.NDArray[np.float64], crop: Any) -> npt.NDArray[np.float64]:
  """Resolve a v6 array's sensor-window crop onto the picture's coverage.

  The v6 string is measured on the sensor's window and the coded picture is a
  crop of it (``window_crop_info``). The crop moves the principal point but
  keeps the pixel pitch, so the focal only follows the window's scale; the
  result is stated in the frame the picture covers, which is what
  ``specialist_camera.rescale`` expects. Mirrors telemetry-parser's
  ``WindowCrop.windowed``. X3's v3 strings are already stated on the coded
  frame and pass through untouched.
  """
  if arr.shape != (56,) or not isinstance(crop, dict):
    return arr
  src_w, src_h = float(crop.get("src_width") or 0), float(crop.get("src_height") or 0)
  dst_w, dst_h = float(crop.get("dst_width") or 0), float(crop.get("dst_height") or 0)
  off_x, off_y = float(crop.get("crop_offset_x") or 0), float(crop.get("crop_offset_y") or 0)
  if min(src_w, src_h, dst_w, dst_h) <= 0:
    return arr
  block, n_dist = 27, 13
  num = int(arr[0])
  lens_w, lens_h = arr[1 + 11 + n_dist] / num, arr[1 + 11 + n_dist + 1]
  if lens_w * src_h != lens_h * src_w:
    return arr
  scale = src_w / lens_w
  out = arr.copy()
  for i in range(num):
    b = 1 + i * block
    cx, cy = out[b + 3], out[b + 4]
    out[b + 1] *= scale
    out[b + 2] *= scale
    out[b + 3] = (
      scale * (cx + 0.5) - 0.5 - (src_w - dst_w) * 0.5 - off_x - lens_w * i + dst_w * i
    )
    out[b + 4] = scale * (cy + 0.5) - 0.5 - (src_h - dst_h) * 0.5 - off_y
    out[b + 11 + n_dist] = dst_w * num
    out[b + 12 + n_dist] = dst_h
  return out


def capture_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
  """The kept metadata, flattened to scalars, strings and float arrays."""
  kept: dict[str, Any] = {}

  def put(key: str, value: Any) -> None:
    if value is None or value == "" or value == [] or value == {}:
      return
    if isinstance(value, dict):
      for sub, nested in value.items():
        put(f"{key}_{sub}", nested)
      return
    if isinstance(value, (list, tuple)):
      arr = np.asarray(value)
      if arr.dtype.kind in "if":
        kept[key] = arr.astype(np.float64)
      else:
        kept[key] = str(value)
      return
    kept[key] = value if isinstance(value, (bool, int, float)) else str(value)

  for key, value in metadata.items():
    if key in _PARSED_FIELDS or key in _SUPERSEDED or key in _CONTAINER_DERIVED:
      continue
    if key in _ZERO_MEANS_UNSET and not value:
      continue
    put(key, value)
  return kept


def load_insv(path: Path) -> InsvData:
  if not path.is_file():
    raise FileNotFoundError(f"insv not found: {path}")

  parser = telemetry_parser.Parser(str(path))
  raw = parser.telemetry()
  if not isinstance(raw, list) or not raw:
    raise ValueError(f"telemetry-parser returned empty telemetry for {path}")
  meta = raw[0]

  imu_samples = parser.normalized_imu()
  if not imu_samples:
    raise ValueError(f"no IMU samples in {path}")
  ts = np.array([s["timestamp_ms"] for s in imu_samples], dtype=np.float64) * 1e-3
  gyro = np.array([s["gyro"] for s in imu_samples], dtype=np.float64)
  accel = np.array([s["accl"] for s in imu_samples], dtype=np.float64)

  default_meta = meta["Default"]["Metadata"]
  exposure = meta.get("Exposure", {}).get("Data", [])
  expo_t = np.array([e["t"] for e in exposure], dtype=np.float64)
  expo_v = np.array([e["v"] for e in exposure], dtype=np.float64)
  expo_order = np.argsort(expo_t, kind="stable")

  # The first frame's boot time moves AE reports from the boot to the video clock.
  reports = meta["Default"].get("AAAData", [])
  first_frame = float(default_meta.get("first_frame_timestamp") or 0.0) * 1e-6
  ae_t = np.empty(0)
  ae_stats: dict[str, npt.NDArray[np.float64]] = {}
  if reports and first_frame > 0.0:
    ae_t = np.array([r["t"] for r in reports], dtype=np.float64) * 1e-3 - first_frame
    ae_order = np.argsort(ae_t, kind="stable")
    ae_t = ae_t[ae_order]
    ae_stats = {
      name: np.array([float(r["v"][name]) for r in reports], dtype=np.float64)[ae_order]
      for name in sorted(reports[0]["v"])
    }

  return InsvData(
    imu_timestamps=ts,
    gyro=np.radians(gyro),
    accel=accel,
    rolling_shutter_readout=_rolling_shutter_readout(meta, default_meta),
    offset_v3=_windowed_offset(
      _factory_offset(default_meta), default_meta.get("window_crop_info")
    ),
    gyro_calib_numbers=np.asarray(
      (default_meta.get("gyro_calib") or {}).get("numbers", [0.0] * 6),
      dtype=np.float64,
    ),
    capture=capture_metadata(default_meta),
    exposure_timestamps=expo_t[expo_order],
    exposure_durations=expo_v[expo_order],
    ae_timestamps=ae_t,
    ae_stats=ae_stats,
  )
