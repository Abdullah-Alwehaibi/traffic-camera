"""
Evidence generation: snapshot (thumbnail + full frame) from the MAIN tier.

Coordinate-space contract (spec §4.2)
--------------------------------------
  1. Detection bbox arrives in model pixel space (e.g. 640×640).
  2. Caller scales it to SUB pixel space before calling generate_snapshot()
     so the bbox stored in the event is in SUB space (source='sub').
  3. Here we scale it again from SUB → MAIN before cropping.

Using two explicit scale steps (model→sub then sub→main) makes the chain
auditable and matches the spec's stated requirement.  The alternative of
scaling directly from model→main would produce identical values but obscures
the SUB-space intermediate that the event schema carries.

PTS matching
-------------
MAIN runs at 5 fps; SUB at 15 fps.  An exact pts_ns match is unlikely.
We take the closest MAIN frame within MAIN_PTS_TOLERANCE_NS (default 100 ms).
Mismatches beyond tolerance are logged as warnings — persistent warnings
indicate a config problem (e.g. clock drift between tiers) that should be
fixed by raising FRAME_RATE_MAIN or investigating the shared-memory timing.

Frame format
------------
Production: MAIN frames in the buffer are BGR numpy arrays (converted from
NV12 by nvvidconv in the GStreamer pipeline at 5 fps — bounded CPU cost).
Test harness: stores BGR arrays directly from the decoded video file.
Both paths use the same API here.
"""

import logging
import os
import uuid
from typing import Optional, Tuple

import cv2
import numpy as np

from . import bbox as bbox_utils

log = logging.getLogger(__name__)

CROP_PADDING = 0.20   # 20% padding each side around the bbox crop
JPEG_QUALITY = 92


class EvidenceManager:
    def __init__(self, cfg, main_buffer):
        """
        cfg: Config instance
        main_buffer: collections.deque of (pts_ns: int, bgr: np.ndarray)
                     populated by the frame source's MAIN pipeline callback.
        """
        self._cfg = cfg
        self._main_buffer = main_buffer

    def generate_snapshot(
        self,
        pts_ns: int,
        sub_bbox: Tuple[int, int, int, int],
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Returns (thumbnail_path, image_path) or (None, None) on failure.

        thumbnail_path — JPEG crop of the vehicle with padding, at MAIN resolution.
        image_path     — JPEG of the full MAIN frame.

        Both paths are written to /tmp before the event is sent; events_adapter.py
        moves (not copies) them into VIOLATIONS_STORAGE_DIR, per existing behaviour.
        """
        frame_data = self._find_main_frame(pts_ns)
        if frame_data is None:
            return None, None

        _actual_pts, bgr = frame_data
        cfg = self._cfg

        # Scale bbox from SUB → MAIN (spec §4.2 — explicit two-step, not direct)
        main_bbox = bbox_utils.scale_bbox(
            sub_bbox,
            cfg.SUB_WIDTH, cfg.SUB_HEIGHT,
            cfg.MAIN_WIDTH, cfg.MAIN_HEIGHT,
        )
        crop_bbox = bbox_utils.pad_bbox(main_bbox, CROP_PADDING, cfg.MAIN_WIDTH, cfg.MAIN_HEIGHT)

        uid = uuid.uuid4().hex[:12]
        thumb_path = f'/tmp/evt_thumb_{uid}.jpg'
        img_path   = f'/tmp/evt_full_{uid}.jpg'

        x1, y1, x2, y2 = crop_bbox
        crop = bgr[y1:y2, x1:x2]

        cv2.imwrite(thumb_path, crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        cv2.imwrite(img_path,   bgr,  [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

        return thumb_path, img_path

    def _find_main_frame(
        self,
        pts_ns: int,
    ) -> Optional[Tuple[int, np.ndarray]]:
        # Snapshot the deque so we're not racing with the background append thread.
        buffer = list(self._main_buffer)
        if not buffer:
            log.error('MAIN frame buffer is empty — cannot generate evidence')
            return None

        best_pts, best_bgr = min(buffer, key=lambda x: abs(x[0] - pts_ns))
        delta_ns = abs(best_pts - pts_ns)

        if delta_ns > self._cfg.MAIN_PTS_TOLERANCE_NS:
            log.warning(
                f'MAIN frame pts mismatch: requested {pts_ns}, '
                f'best={best_pts}, delta={delta_ns / 1e6:.1f} ms '
                f'(limit {self._cfg.MAIN_PTS_TOLERANCE_NS / 1e6:.0f} ms). '
                f'Consider raising FRAME_RATE_MAIN in stream.conf.'
            )
            return None

        return best_pts, best_bgr
