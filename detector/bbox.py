"""
Coordinate-space utilities.

The single most dangerous silent bug class in this pipeline is applying a bbox
computed in one tier's pixel space to another tier without scaling.  Every
cross-tier bbox operation must pass through one of these functions — never
multiply by a hardcoded constant in calling code.

Coordinate spaces in play:
  model  — square, VEHICLE_MODEL_INPUT_SIZE × VEHICLE_MODEL_INPUT_SIZE (e.g. 640×640)
  sub    — SUB_WIDTH × SUB_HEIGHT (default 1920×1080)
  main   — MAIN_WIDTH × MAIN_HEIGHT (default 4096×2160)
  norm   — [0.0, 1.0] in both axes; tier-independent

Typical call chain for a crossing event:
  detection bbox (model) → scale_bbox → sub bbox → scale_bbox → main bbox → crop
"""

from typing import Tuple


BBox = Tuple[float, float, float, float]   # x1, y1, x2, y2


def scale_bbox(
    bbox: BBox,
    src_w: int, src_h: int,
    dst_w: int, dst_h: int,
) -> Tuple[int, int, int, int]:
    """Scale bbox from src pixel space to dst pixel space."""
    x1, y1, x2, y2 = bbox
    sx = dst_w / src_w
    sy = dst_h / src_h
    return (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))


def pad_bbox(
    bbox: Tuple[int, int, int, int],
    padding: float,
    frame_w: int,
    frame_h: int,
) -> Tuple[int, int, int, int]:
    """Add proportional margin, clamped to frame bounds.  padding=0.20 adds 20%."""
    x1, y1, x2, y2 = bbox
    pw = int((x2 - x1) * padding)
    ph = int((y2 - y1) * padding)
    return (
        max(0, x1 - pw),
        max(0, y1 - ph),
        min(frame_w, x2 + pw),
        min(frame_h, y2 + ph),
    )


def normalize_bbox(bbox: BBox, frame_w: int, frame_h: int) -> BBox:
    x1, y1, x2, y2 = bbox
    return (x1 / frame_w, y1 / frame_h, x2 / frame_w, y2 / frame_h)


def denormalize_bbox(bbox: BBox, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    return (int(x1 * frame_w), int(y1 * frame_h), int(x2 * frame_w), int(y2 * frame_h))
