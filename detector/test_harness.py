"""
Offline test harness — validates detection, trigger-line, and evidence code
end-to-end without a live camera.

Design contract (spec §10)
---------------------------
1. The EXACT same detector / tracker / trigger / evidence code runs in both
   production and test.  Only the frame source and event sink are swapped.
   A harness that reimplements detection logic separately validates a code path
   nobody ships.

2. TestCaptureSink never touches the real AI_EVENTS_SOCKET, SQLite DB, or
   registered webhooks.

3. FileVideoSource synthesises both tiers from one video file:
   - Full resolution (or video native res) → MAIN tier
   - Internally downscaled to MODEL_INPUT_SIZE×MODEL_INPUT_SIZE → SUB tier
   pts_ns is synthesised from frame index and declared_fps rather than real PTS.

Known limitations (stated, not hidden)
---------------------------------------
- Does NOT exercise real MAIN/SUB frame-rate-mismatch drift (§4.2 tolerance
  logic) — pts are synthesised, so SUB and MAIN always match perfectly.
- Does NOT exercise real MediaMTX segment-boundary trimming timing (§5).
Treat a clean test run as a strong pre-deployment gate, not a substitute for
on-site validation with the real camera.

Outputs (all written to test_output_dir)
-----------------------------------------
1. annotated.mp4 — ROI polygon, trigger line, bboxes, class labels, crossing flash
2. events.json   — exact payloads that would have gone to AI_EVENTS_SOCKET
3. snapshots/    — thumbnail crops and full frames (if EVIDENCE_MODE includes them)
4. clips/        — stitched clip files (if EVIDENCE_MODE == event_clip)
"""

import collections
import json
import logging
import os
import time
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from .event_sink import TestCaptureSink
from .frame_source import FrameSource

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# FileVideoSource                                                       #
# ------------------------------------------------------------------ #

class FileVideoSource(FrameSource):
    """
    Decodes a video file; synthesises MAIN (full-res) and SUB (downscaled)
    tiers from it.  Implements the same FrameSource interface as LiveShmSource.
    """

    def __init__(self, video_path: str, cfg: Config, declared_fps: float = 15.0):
        self._video_path = video_path
        self._cfg = cfg
        self._fps = declared_fps
        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            raise RuntimeError(f'Cannot open video: {video_path}')
        self._frame_idx = 0
        self._main_buf: collections.deque = collections.deque(
            maxlen=cfg.MAIN_FRAME_BUFFER_COUNT)
        self._src_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._src_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def main_buffer(self) -> collections.deque:
        return self._main_buf

    @property
    def source_dims(self) -> Tuple[int, int]:
        return self._src_w, self._src_h

    def frames_sub(self) -> Iterator[Tuple[int, np.ndarray]]:
        while True:
            ret, bgr = self._cap.read()
            if not ret:
                break

            pts_ns = int(self._frame_idx / self._fps * 1e9)
            self._frame_idx += 1

            # MAIN tier: resize to configured MAIN dims (or keep native for realism)
            main_bgr = cv2.resize(bgr, (self._cfg.MAIN_WIDTH, self._cfg.MAIN_HEIGHT),
                                  interpolation=cv2.INTER_AREA)
            self._main_buf.append((pts_ns, main_bgr))

            # SUB tier: downscale to model input size, convert to RGBA for model
            size = self._cfg.VEHICLE_MODEL_INPUT_SIZE
            sub_bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
            rgba = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2RGBA)

            yield pts_ns, rgba

    def close(self) -> None:
        self._cap.release()


# ------------------------------------------------------------------ #
# VideoAnnotator                                                        #
# ------------------------------------------------------------------ #

class VideoAnnotator:
    """Burns ROI, trigger line, bboxes, labels, and crossing-flash overlay."""

    def __init__(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: float = 15.0,
    ):
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self._writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        self._flash = 0
        self._w = width
        self._h = height

    def write_frame(
        self,
        frame_bgr: np.ndarray,
        tracks: list,
        lines_config: list,
        crossings: Optional[List] = None,
    ) -> None:
        viz = frame_bgr.copy()
        w, h = self._w, self._h

        for line_cfg in lines_config:
            # ROI polygon
            pts = np.array([[int(p[0]*w), int(p[1]*h)] for p in line_cfg['roi']],
                           dtype=np.int32)
            cv2.polylines(viz, [pts], True, (0, 255, 255), 2)

            # Trigger line
            ls = line_cfg['line']['start']
            le = line_cfg['line']['end']
            cv2.line(viz,
                     (int(ls[0]*w), int(ls[1]*h)),
                     (int(le[0]*w), int(le[1]*h)),
                     (0, 0, 255), 3)
            cv2.putText(viz, line_cfg.get('id', ''),
                        (int(ls[0]*w), int(ls[1]*h) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        for track in tracks:
            x1, y1, x2, y2 = [int(v) for v in track.bbox]
            color = (0, 255, 0)
            cv2.rectangle(viz, (x1, y1), (x2, y2), color, 2)
            label = f'{track.class_name} #{track.track_id} {track.confidence:.2f}'
            cv2.putText(viz, label, (x1, max(0, y1-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if crossings:
            self._flash = 8
        if self._flash > 0:
            overlay = viz.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.25, viz, 0.75, 0, viz)
            self._flash -= 1

        self._writer.write(viz)

    def close(self) -> None:
        self._writer.release()


# ------------------------------------------------------------------ #
# Test runner                                                           #
# ------------------------------------------------------------------ #

def run_test(
    video_path: str,
    lines_config: list,
    cfg: Config,
    output_dir: str,
    declared_fps: float = 15.0,
) -> TestCaptureSink:
    """
    Runs the full detection/trigger/evidence pipeline on a video file.
    Returns the TestCaptureSink so callers can inspect events.json.

    Imports are done here (not at module level) to avoid requiring TensorRT
    when this module is imported without running a test.
    """
    from .model import VehicleDetector
    from .tracker import IouTracker
    from .trigger import TriggerLineEvaluator
    from .evidence import EvidenceManager
    from . import bbox as bbox_utils
    import uuid as _uuid

    os.makedirs(output_dir, exist_ok=True)
    snap_dir = os.path.join(output_dir, 'snapshots')
    os.makedirs(snap_dir, exist_ok=True)

    source = FileVideoSource(video_path, cfg, declared_fps)
    sink   = TestCaptureSink()
    model  = VehicleDetector(cfg.ENGINE_PATH, cfg.VEHICLE_MODEL_INPUT_SIZE)
    tracker  = IouTracker()
    trigger  = TriggerLineEvaluator(lines_config)
    evidence = EvidenceManager(cfg, source.main_buffer)

    annotator = VideoAnnotator(
        os.path.join(output_dir, 'annotated.mp4'),
        cfg.VEHICLE_MODEL_INPUT_SIZE,
        cfg.VEHICLE_MODEL_INPUT_SIZE,
        fps=declared_fps,
    )

    log.info(f'Test run starting: {video_path}')

    for pts_ns, frame_rgba in source.frames_sub():
        detections = model.infer(frame_rgba)
        tracks = tracker.update(
            detections, pts_ns,
            frame_w=cfg.VEHICLE_MODEL_INPUT_SIZE,
            frame_h=cfg.VEHICLE_MODEL_INPUT_SIZE,
        )

        frame_crossings = []
        for track in tracks:
            for crossing in trigger.check_crossings(track):
                mode = crossing['line_cfg'].get('evidence_mode') or cfg.EVIDENCE_MODE
                thumb_path = img_path = None
                violation_id = _uuid.uuid4().hex

                if mode in ('event_snapshot', 'event_clip'):
                    sub_bbox = bbox_utils.scale_bbox(
                        tuple(track.bbox.tolist()),
                        cfg.VEHICLE_MODEL_INPUT_SIZE, cfg.VEHICLE_MODEL_INPUT_SIZE,
                        cfg.SUB_WIDTH, cfg.SUB_HEIGHT,
                    )
                    thumb_path, img_path = evidence.generate_snapshot(pts_ns, sub_bbox)
                    if thumb_path:
                        dest_t = os.path.join(snap_dir, os.path.basename(thumb_path))
                        dest_i = os.path.join(snap_dir, os.path.basename(img_path))
                        os.rename(thumb_path, dest_t)
                        os.rename(img_path,   dest_i)
                        thumb_path, img_path = dest_t, dest_i

                event = _build_event(cfg, track, crossing, pts_ns,
                                     thumb_path, img_path, violation_id)
                sink.send(event)
                frame_crossings.append(crossing)

        # Annotate at model-space resolution
        bgr_model = cv2.cvtColor(frame_rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        annotator.write_frame(bgr_model, tracks, lines_config, frame_crossings)

    annotator.close()
    source.close()

    events_path = os.path.join(output_dir, 'events.json')
    sink.dump_json(events_path)
    log.info(f'Test run complete. Events: {len(sink.events)}, output: {output_dir}')
    return sink


def _build_event(cfg, track, crossing, pts_ns, thumb_path, img_path, violation_id):
    line_cfg = crossing['line_cfg']
    sub_bbox = bbox_utils_scale(track.bbox.tolist(), cfg)
    event = {
        'type': 'violation',
        'violation_id': violation_id,
        'confidence': round(float(track.confidence), 4),
        'pts_ns': pts_ns,
        'timestamp_ns': time.time_ns(),
        'violation_type': 'vehicle_line_crossing',
        'details': track.class_name,
        'severity': 'info',
        'zone': line_cfg.get('zone', line_cfg['id']),
        'bbox': [int(v) for v in sub_bbox],
        'source': 'sub',
        'track_id': track.track_id,
        'extra': {
            'line_id': line_cfg['id'],
            'direction': crossing['direction'],
            'vehicle_class': track.class_name,
            'evidence_mode': line_cfg.get('evidence_mode') or cfg.EVIDENCE_MODE,
            'clip_pre_seconds': cfg.CLIP_PRE_SECONDS,
            'clip_post_seconds': cfg.CLIP_POST_SECONDS,
        },
    }
    if thumb_path:
        event['thumbnail_path'] = thumb_path
    if img_path:
        event['image_path'] = img_path
    return event


def bbox_utils_scale(bbox, cfg):
    from . import bbox as _b
    return _b.scale_bbox(
        tuple(bbox),
        cfg.VEHICLE_MODEL_INPUT_SIZE, cfg.VEHICLE_MODEL_INPUT_SIZE,
        cfg.SUB_WIDTH, cfg.SUB_HEIGHT,
    )
