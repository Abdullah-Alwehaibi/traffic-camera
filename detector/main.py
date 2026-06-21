"""
Vehicle trigger-line detector — main entry point.

Run as: python -m detector.main
       (or via the vehicle-detector.service systemd unit)

Design
------
- Separate supervised service: a detector crash does NOT take down RTSP/ONVIF
  (spec §9).  systemd Restart=on-failure brings it back within a few seconds.
- No debounce: send every detection to AI_EVENTS_SOCKET and let events_adapter.py
  own cooldown (spec §7).
- Passthrough mode: if TRIGGER_LINES_CONFIG is missing or empty the detector
  starts, consumes frames, but evaluates nothing — clearly logged so the operator
  knows what is and isn't active (spec §9 trigger-line check).
"""

import json
import logging
import os
import signal
import sys
import time
import uuid
from typing import List, Optional

from .config import Config
from . import bbox as bbox_utils

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    stream=sys.stderr,
)
log = logging.getLogger('vehicle-detector')


def load_lines_config(path: str) -> List[dict]:
    if not os.path.exists(path):
        log.warning(
            f'Trigger line config not found: {path} — running in passthrough/log-only mode. '
            f'Place a valid lines.json at {path} and restart the service.'
        )
        return []
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    lines = data.get('lines', [])
    if not lines:
        log.warning(f'{path} has no lines defined — detector is in passthrough mode.')
    return lines


def build_event(
    cfg: Config,
    track,
    crossing: dict,
    pts_ns: int,
    violation_id: str,
    thumb_path: Optional[str] = None,
    img_path: Optional[str] = None,
) -> dict:
    line_cfg = crossing['line_cfg']

    # Bbox in SUB pixel space — scale from model space (spec §4.1 source='sub')
    sub_bbox = bbox_utils.scale_bbox(
        tuple(track.bbox.tolist()),
        cfg.VEHICLE_MODEL_INPUT_SIZE, cfg.VEHICLE_MODEL_INPUT_SIZE,
        cfg.SUB_WIDTH, cfg.SUB_HEIGHT,
    )

    event = {
        'type':           'violation',
        'violation_id':   violation_id,
        'confidence':     round(float(track.confidence), 4),
        'pts_ns':         pts_ns,
        'timestamp_ns':   time.time_ns(),
        'violation_type': 'vehicle_line_crossing',
        'details':        track.class_name,
        'severity':       'info',
        'zone':           line_cfg.get('zone', line_cfg['id']),
        'bbox':           [int(v) for v in sub_bbox],
        'source':         'sub',
        'track_id':       track.track_id,
        'extra': {
            'line_id':          line_cfg['id'],
            'direction':        crossing['direction'],
            'vehicle_class':    track.class_name,
            'evidence_mode':    line_cfg.get('evidence_mode') or cfg.EVIDENCE_MODE,
            'clip_pre_seconds': cfg.CLIP_PRE_SECONDS,
            'clip_post_seconds': cfg.CLIP_POST_SECONDS,
        },
    }

    if thumb_path:
        event['thumbnail_path'] = thumb_path
    if img_path:
        event['image_path'] = img_path

    return event


def run() -> None:
    cfg = Config.from_env()
    lines_config = load_lines_config(cfg.TRIGGER_LINES_CONFIG)

    # Deferred imports so missing packages (TensorRT, GStreamer) produce a clear
    # error message from the check script rather than an import-time traceback.
    from .frame_source import LiveShmSource, wait_for_socket
    from .event_sink import LiveEventsSocketSink
    from .model import VehicleDetector
    from .tracker import IouTracker
    from .trigger import TriggerLineEvaluator
    from .evidence import EvidenceManager
    from .clip_worker import ClipWorker, ClipJob

    # Startup ordering: events socket must be up before we connect (spec §9)
    wait_for_socket(cfg.AI_EVENTS_SOCKET)

    sink    = LiveEventsSocketSink(cfg.AI_EVENTS_SOCKET)
    source  = LiveShmSource(cfg)
    model   = VehicleDetector(cfg.ENGINE_PATH, cfg.VEHICLE_MODEL_INPUT_SIZE)
    tracker = IouTracker()
    trigger = TriggerLineEvaluator(lines_config)
    evidence = EvidenceManager(cfg, source.main_buffer)

    clip_worker: Optional[ClipWorker] = None
    if cfg.EVIDENCE_MODE == 'event_clip' and cfg.CLIP_SOURCE == 'local':
        clip_worker = ClipWorker(cfg, cfg.ROLLING_BUFFER_DIR)

    def _shutdown(signum, frame):
        log.info(f'Received signal {signum} — shutting down')
        source.close()
        sink.close()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT,  _shutdown)

    log.info(
        f'Vehicle detector started | '
        f'evidence_mode={cfg.EVIDENCE_MODE} | '
        f'clip_source={cfg.CLIP_SOURCE} | '
        f'trigger_lines={len(lines_config)}'
    )

    for pts_ns, frame_rgba in source.frames_sub():
        detections = model.infer(frame_rgba)

        tracks = tracker.update(
            detections,
            pts_ns,
            frame_w=cfg.VEHICLE_MODEL_INPUT_SIZE,
            frame_h=cfg.VEHICLE_MODEL_INPUT_SIZE,
        )

        if not lines_config:
            continue

        for track in tracks:
            for crossing in trigger.check_crossings(track):
                mode = crossing['line_cfg'].get('evidence_mode') or cfg.EVIDENCE_MODE
                thumb_path = img_path = None
                violation_id = uuid.uuid4().hex
                wall_ns = time.time_ns()

                if mode in ('event_snapshot', 'event_clip'):
                    sub_bbox = bbox_utils.scale_bbox(
                        tuple(track.bbox.tolist()),
                        cfg.VEHICLE_MODEL_INPUT_SIZE, cfg.VEHICLE_MODEL_INPUT_SIZE,
                        cfg.SUB_WIDTH, cfg.SUB_HEIGHT,
                    )
                    thumb_path, img_path = evidence.generate_snapshot(pts_ns, sub_bbox)

                # Event must be sent AFTER snapshot files are written (adapter
                # moves, not copies, these files — spec §4.2)
                event = build_event(
                    cfg, track, crossing, pts_ns, violation_id, thumb_path, img_path)
                sink.send(event)

                log.info(
                    f'Crossing: track={track.track_id} class={track.class_name} '
                    f'line={crossing["line_cfg"]["id"]} dir={crossing["direction"]} '
                    f'conf={track.confidence:.2f}'
                )

                if mode == 'event_clip' and clip_worker:
                    clip_worker.queue(ClipJob(
                        violation_id=violation_id,
                        pts_ns=pts_ns,
                        wall_time_ns=wall_ns,
                        pre_seconds=cfg.CLIP_PRE_SECONDS,
                        post_seconds=cfg.CLIP_POST_SECONDS,
                        output_dir=cfg.VIOLATIONS_STORAGE_DIR,
                    ))


if __name__ == '__main__':
    run()
