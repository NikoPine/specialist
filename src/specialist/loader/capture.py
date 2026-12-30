"""Probe a capture: a square ``_00_`` master ``.insv`` and its ``_10_`` rear sibling.

X4/X5/X6 bodies record both lenses into one file (two video tracks, no sibling).
Those files are handled too: the pair falls back to the master's two streams,
in the body's reversed track order (``Track0Stream10``: stream 0 is the
observation lens, stream 1 the anchor-facing one).
"""

from dataclasses import dataclass
from pathlib import Path

import av
import cv2

__all__ = ["CaptureInfo", "probe_capture"]


@dataclass(frozen=True)
class CaptureInfo:
  """A capture pair's probe; ``duration`` is the seconds both lens files cover.

  ``front_stream``/``rear_stream`` index the video track to read from
  ``master``/``rear_path`` respectively; a two-file pair uses track 0 of each.
  """

  rear_path: Path
  front_stream: int
  rear_stream: int
  fps: float
  duration: float


def _video_props(path: Path, *props: int) -> list[float]:
  cap = cv2.VideoCapture(str(path))
  if not cap.isOpened():
    raise RuntimeError(f"OpenCV cannot open {path}")
  values = [float(cap.get(prop)) for prop in props]
  cap.release()
  return values


def _video_stream_count(path: Path) -> int:
  with av.open(str(path)) as container:
    return len(container.streams.video)


def probe_capture(video_path: Path) -> CaptureInfo:
  """Probe both lens files; raises RuntimeError on a non-square master or no sibling."""
  raw_w, raw_h, fps, front_frames = _video_props(
    video_path,
    cv2.CAP_PROP_FRAME_WIDTH,
    cv2.CAP_PROP_FRAME_HEIGHT,
    cv2.CAP_PROP_FPS,
    cv2.CAP_PROP_FRAME_COUNT,
  )
  width, height = int(raw_w), int(raw_h)
  if width != height:
    raise RuntimeError(
      f"{video_path.name} ({width}x{height}) is not a square per-lens master"
    )
  rear_path = video_path.with_name(video_path.name.replace("_00_", "_10_", 1))
  if rear_path != video_path and rear_path.is_file():
    rear_frames = _video_props(rear_path, cv2.CAP_PROP_FRAME_COUNT)[0]
    return CaptureInfo(
      rear_path=rear_path,
      front_stream=0,
      rear_stream=0,
      fps=fps,
      duration=min(int(front_frames), int(rear_frames)) / fps,
    )
  if _video_stream_count(video_path) == 2:
    return CaptureInfo(
      rear_path=video_path,
      front_stream=1,
      rear_stream=0,
      fps=fps,
      duration=int(front_frames) / fps,
    )
  raise RuntimeError(
    f"{video_path.name} ({width}x{height}) is not a square per-lens master "
    f"with sibling {rear_path.name}"
  )
