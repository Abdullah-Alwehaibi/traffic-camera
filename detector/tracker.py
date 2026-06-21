"""
ByteTrack-inspired IOU tracker.

CPU/GPU split
-------------
Tracking runs entirely on CPU.  The detection output (post-NMS) is a handful of
boxes per frame — not a workload that benefits from GPU parallelism.  Keeping it
on CPU avoids CUDA synchronisation overhead for a task where NumPy+SciPy is
already fast enough to comfortably stay under one SUB-frame budget (66 ms at
15 fps).

ByteTrack two-pass matching
----------------------------
1. High-confidence detections (≥ HIGH_CONF) matched against all active tracks
   using Hungarian algorithm on IoU cost.
2. Low-confidence detections matched against tracks that went unmatched in step 1
   and are currently in 'lost' state — recovers temporarily occluded vehicles.

Centroid history
----------------
Each confirmed track stores the last MAX_CENTROID_HISTORY normalized centroids
(values in [0,1] relative to the model input frame).  These are used by the
trigger evaluator to detect line crossings; normalized storage means the same
history works for any frame-tier evaluation without rescaling.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

try:
    from scipy.optimize import linear_sum_assignment
    _SCIPY = True
except ImportError:
    _SCIPY = False
    log.warning('scipy not available — falling back to greedy IoU matching')

HIGH_CONF = 0.50
LOW_CONF_MIN = 0.10
MAX_AGE = 30        # frames before a lost track is deleted
MIN_HITS = 3        # confirmed after this many consecutive detections
MAX_CENTROID_HISTORY = 30


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray           # [x1, y1, x2, y2] in model pixel space
    class_name: str
    confidence: float
    state: str                 # 'tentative' | 'confirmed' | 'lost' | 'deleted'
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    centroids: List[np.ndarray] = field(default_factory=list)   # normalized [0,1]
    pts_ns_history: List[int] = field(default_factory=list)

    @property
    def centroid_norm(self) -> Optional[np.ndarray]:
        return self.centroids[-1] if self.centroids else None


class IouTracker:
    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_age: int = MAX_AGE,
        min_hits: int = MIN_HITS,
    ):
        self._iou_threshold = iou_threshold
        self._max_age = max_age
        self._min_hits = min_hits
        self._next_id = 1
        self._tracks: List[Track] = []

    # ------------------------------------------------------------------ #
    # Public API                                                            #
    # ------------------------------------------------------------------ #

    def update(
        self,
        detections: List[dict],
        pts_ns: int,
        frame_w: int,
        frame_h: int,
    ) -> List[Track]:
        """Process one frame's detections; returns confirmed tracks."""
        for t in self._tracks:
            t.time_since_update += 1
            t.age += 1

        high = [d for d in detections if d['confidence'] >= HIGH_CONF]
        low  = [d for d in detections if LOW_CONF_MIN <= d['confidence'] < HIGH_CONF]

        active = [t for t in self._tracks if t.time_since_update <= 1]
        matched_h, unmatched_h_dets, unmatched_h_trks = self._match(
            high, active, self._iou_threshold)

        lost = [self._tracks[i] for i in unmatched_h_trks
                if self._tracks[i].state == 'lost']
        matched_l, _, _ = self._match(low, lost, 0.50)

        for det_i, trk_i in matched_h:
            self._update_track(active[trk_i], high[det_i], pts_ns, frame_w, frame_h)

        for det_i, trk_i in matched_l:
            self._update_track(lost[trk_i], low[det_i], pts_ns, frame_w, frame_h)

        for i in unmatched_h_dets:
            self._create_track(high[i], pts_ns, frame_w, frame_h)

        for t in self._tracks:
            if t.time_since_update > 0 and t.state == 'confirmed':
                t.state = 'lost'
            if t.time_since_update > self._max_age:
                t.state = 'deleted'
            if t.state == 'tentative' and t.hits >= self._min_hits:
                t.state = 'confirmed'

        self._tracks = [t for t in self._tracks if t.state != 'deleted']
        return [t for t in self._tracks if t.state == 'confirmed']

    def remove(self, track_id: int) -> None:
        self._tracks = [t for t in self._tracks if t.track_id != track_id]

    # ------------------------------------------------------------------ #
    # Internal helpers                                                      #
    # ------------------------------------------------------------------ #

    def _match(
        self,
        dets: List[dict],
        tracks: List[Track],
        iou_thresh: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not dets or not tracks:
            return [], list(range(len(dets))), list(range(len(tracks)))

        iou_mat = self._iou_matrix(dets, tracks)

        if _SCIPY:
            row_idx, col_idx = linear_sum_assignment(-iou_mat)
            pairs = [(int(r), int(c)) for r, c in zip(row_idx, col_idx)
                     if iou_mat[r, c] >= iou_thresh]
        else:
            pairs = self._greedy_match(iou_mat, iou_thresh)

        matched_d = {d for d, _ in pairs}
        matched_t = {t for _, t in pairs}
        unmatched_d = [i for i in range(len(dets))   if i not in matched_d]
        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        return pairs, unmatched_d, unmatched_t

    def _greedy_match(
        self,
        iou_mat: np.ndarray,
        thresh: float,
    ) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        used_d, used_t = set(), set()
        for d, t in sorted(np.ndindex(*iou_mat.shape),
                           key=lambda rc: -iou_mat[rc[0], rc[1]]):
            if iou_mat[d, t] < thresh:
                break
            if d not in used_d and t not in used_t:
                pairs.append((d, t))
                used_d.add(d)
                used_t.add(t)
        return pairs

    def _iou_matrix(self, dets: List[dict], tracks: List[Track]) -> np.ndarray:
        mat = np.zeros((len(dets), len(tracks)), dtype=np.float32)
        for i, det in enumerate(dets):
            for j, trk in enumerate(tracks):
                mat[i, j] = self._iou(det['bbox'], trk.bbox.tolist())
        return mat

    @staticmethod
    def _iou(b1, b2) -> float:
        xi1 = max(b1[0], b2[0]); yi1 = max(b1[1], b2[1])
        xi2 = min(b1[2], b2[2]); yi2 = min(b1[3], b2[3])
        inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        return inter / (a1 + a2 - inter + 1e-7)

    def _update_track(
        self,
        track: Track,
        det: dict,
        pts_ns: int,
        frame_w: int,
        frame_h: int,
    ) -> None:
        track.bbox = np.array(det['bbox'])
        track.confidence = det['confidence']
        track.class_name = det['class_name']
        track.time_since_update = 0
        track.hits += 1
        self._append_centroid(track, det['bbox'], pts_ns, frame_w, frame_h)

    def _create_track(
        self,
        det: dict,
        pts_ns: int,
        frame_w: int,
        frame_h: int,
    ) -> None:
        t = Track(
            track_id=self._next_id,
            bbox=np.array(det['bbox']),
            class_name=det['class_name'],
            confidence=det['confidence'],
            state='tentative',
        )
        self._next_id += 1
        self._append_centroid(t, det['bbox'], pts_ns, frame_w, frame_h)
        self._tracks.append(t)

    @staticmethod
    def _append_centroid(
        track: Track,
        bbox,
        pts_ns: int,
        frame_w: int,
        frame_h: int,
    ) -> None:
        cx = ((bbox[0] + bbox[2]) / 2) / frame_w
        cy = ((bbox[1] + bbox[3]) / 2) / frame_h
        track.centroids.append(np.array([cx, cy]))
        track.pts_ns_history.append(pts_ns)
        if len(track.centroids) > MAX_CENTROID_HISTORY:
            track.centroids = track.centroids[-MAX_CENTROID_HISTORY:]
            track.pts_ns_history = track.pts_ns_history[-MAX_CENTROID_HISTORY:]
