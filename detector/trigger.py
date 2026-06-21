"""
Trigger line / ROI evaluation.

All coordinates are normalized [0.0, 1.0] — stored that way in lines.json and
used that way during evaluation.  This is the single-source-of-truth for line
geometry: the same values work across all frame tiers without a parallel
pixel-coordinate config that could drift out of sync (spec §3.3).

Two-stage gate (ROI-first, line-second):
  1. Latest centroid must be inside the configured ROI polygon.
     Skipping this would false-trigger on vehicles in adjacent lanes.
  2. The trajectory segment (prev_centroid → curr_centroid) must cross the
     line segment.  Direction is derived from the sign of the cross-product.

Per-track, per-line crossing state prevents a slow-crossing vehicle from
generating duplicate events as it dwells near the line.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Geometry primitives                                                   #
# ------------------------------------------------------------------ #

def _cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Ray-casting algorithm.  polygon is Nx2 float array of normalized points."""
    x, y = float(point[0]), float(point[1])
    n = len(polygon)
    inside = False
    px, py = float(polygon[-1, 0]), float(polygon[-1, 1])
    for i in range(n):
        nx_, ny_ = float(polygon[i, 0]), float(polygon[i, 1])
        if ((ny_ > y) != (py > y)) and (x < (px - nx_) * (y - ny_) / (py - ny_) + nx_):
            inside = not inside
        px, py = nx_, ny_
    return inside


def segments_cross(
    p1: np.ndarray, p2: np.ndarray,
    q1: np.ndarray, q2: np.ndarray,
) -> Optional[str]:
    """
    Returns 'positive' or 'negative' if p1→p2 crosses q1→q2, else None.
    Direction sign: positive means the trajectory crosses the line from
    left-to-right when standing at q1 looking toward q2.
    """
    q = q2 - q1
    d1 = _cross2d(q, p1 - q1)
    d2 = _cross2d(q, p2 - q1)
    p = p2 - p1
    d3 = _cross2d(p, q1 - p1)
    d4 = _cross2d(p, q2 - p1)
    if (d1 * d2 < 0) and (d3 * d4 < 0):
        return 'positive' if d2 > 0 else 'negative'
    return None


# ------------------------------------------------------------------ #
# Evaluator                                                             #
# ------------------------------------------------------------------ #

class TriggerLineEvaluator:
    def __init__(self, lines_config: List[Dict]):
        self._lines = lines_config
        # (track_id, line_id) → True once a crossing has been emitted
        self._crossed: Dict[Tuple[int, str], bool] = {}

    def check_crossings(self, track) -> List[Dict[str, Any]]:
        """
        Returns zero or more crossing-event dicts for the track's latest
        centroid update.  Requires at least 2 centroid history entries.
        """
        if len(track.centroids) < 2:
            return []

        prev_c = track.centroids[-2]
        curr_c = track.centroids[-1]
        crossings = []

        for line_cfg in self._lines:
            if not line_cfg.get('enabled', True):
                continue

            line_id: str = line_cfg['id']
            key = (track.track_id, line_id)
            if self._crossed.get(key):
                continue

            roi = np.array(line_cfg['roi'], dtype=np.float64)
            if not point_in_polygon(curr_c, roi):
                continue

            ls = np.array(line_cfg['line']['start'], dtype=np.float64)
            le = np.array(line_cfg['line']['end'],   dtype=np.float64)
            direction_raw = segments_cross(prev_c, curr_c, ls, le)
            if direction_raw is None:
                continue

            direction_label = self._resolve_direction(
                direction_raw, line_cfg.get('direction_semantics'))

            self._crossed[key] = True
            crossings.append({
                'line_cfg': line_cfg,
                'direction': direction_label,
                'direction_raw': direction_raw,
            })

        return crossings

    def remove_track(self, track_id: int) -> None:
        """Called when a track is deleted — frees per-track state."""
        for key in [k for k in self._crossed if k[0] == track_id]:
            del self._crossed[key]

    @staticmethod
    def _resolve_direction(raw: str, semantics: Optional[Dict]) -> str:
        if semantics:
            return semantics.get(raw, raw)
        return 'in' if raw == 'positive' else 'out'
