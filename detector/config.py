"""
Config loader — reads from environment variables that are set by the existing
stream.conf / system.conf EnvironmentFile= mechanism in systemd units.
All defaults match Section 6 of the spec.
"""

import os
from dataclasses import dataclass


@dataclass
class Config:
    # Existing IPC sockets (read-only from our perspective)
    AI_EVENTS_SOCKET: str = '/tmp/ai_events.sock'
    FRAME_SOCKET_SUB: str = '/tmp/frame_sub.sock'
    FRAME_SOCKET_MAIN: str = '/tmp/frame_main.sock'

    # Tier dimensions — resolved at runtime so a stream.conf resolution change
    # is automatically reflected without touching any detector code.
    SUB_WIDTH: int = 1920
    SUB_HEIGHT: int = 1080
    MAIN_WIDTH: int = 4096
    MAIN_HEIGHT: int = 2160

    # Model
    ENGINE_PATH: str = '/etc/jetson-vehicle/vehicle.engine'
    ONNX_PATH: str = '/etc/jetson-vehicle/vehicle.onnx'
    VEHICLE_MODEL_INPUT_SIZE: int = 640   # YOLO input square side

    # Evidence (stream.conf — operator-tunable via UI)
    EVIDENCE_MODE: str = 'event_snapshot'  # event_only | event_snapshot | event_clip
    CLIP_PRE_SECONDS: int = 10
    CLIP_POST_SECONDS: int = 10

    # Deployment-architecture (system.conf — not exposed in casual UI)
    CLIP_SOURCE: str = 'local'             # local | nvr
    MAIN_ROLLING_BUFFER_SECONDS: int = 120
    TRIGGER_LINES_CONFIG: str = '/etc/jetson-vehicle/lines.json'

    # Storage paths
    VIOLATIONS_STORAGE_DIR: str = '/var/lib/jetson-vehicle/violations'
    ROLLING_BUFFER_DIR: str = '/var/lib/jetson-vehicle/rolling'

    # REST API (existing)
    REST_API_PORT: int = 8080

    # Internal tuning
    MAIN_FRAME_BUFFER_COUNT: int = 10     # ~2 s at 5 fps; enough for pts matching
    MAIN_PTS_TOLERANCE_NS: int = 100_000_000  # 100 ms

    @classmethod
    def from_env(cls) -> 'Config':
        e = os.environ.get
        return cls(
            AI_EVENTS_SOCKET=e('AI_EVENTS_SOCKET', '/tmp/ai_events.sock'),
            FRAME_SOCKET_SUB=e('FRAME_SOCKET_SUB', '/tmp/frame_sub.sock'),
            FRAME_SOCKET_MAIN=e('FRAME_SOCKET_MAIN', '/tmp/frame_main.sock'),
            SUB_WIDTH=int(e('SUB_WIDTH', 1920)),
            SUB_HEIGHT=int(e('SUB_HEIGHT', 1080)),
            MAIN_WIDTH=int(e('MAIN_WIDTH', 4096)),
            MAIN_HEIGHT=int(e('MAIN_HEIGHT', 2160)),
            ENGINE_PATH=e('ENGINE_PATH', '/etc/jetson-vehicle/vehicle.engine'),
            ONNX_PATH=e('ONNX_PATH', '/etc/jetson-vehicle/vehicle.onnx'),
            VEHICLE_MODEL_INPUT_SIZE=int(e('VEHICLE_MODEL_INPUT_SIZE', 640)),
            EVIDENCE_MODE=e('EVIDENCE_MODE', 'event_snapshot'),
            CLIP_PRE_SECONDS=int(e('CLIP_PRE_SECONDS', 10)),
            CLIP_POST_SECONDS=int(e('CLIP_POST_SECONDS', 10)),
            CLIP_SOURCE=e('CLIP_SOURCE', 'local'),
            MAIN_ROLLING_BUFFER_SECONDS=int(e('MAIN_ROLLING_BUFFER_SECONDS', 120)),
            TRIGGER_LINES_CONFIG=e('TRIGGER_LINES_CONFIG', '/etc/jetson-vehicle/lines.json'),
            VIOLATIONS_STORAGE_DIR=e('VIOLATIONS_STORAGE_DIR', '/var/lib/jetson-vehicle/violations'),
            ROLLING_BUFFER_DIR=e('ROLLING_BUFFER_DIR', '/var/lib/jetson-vehicle/rolling'),
            REST_API_PORT=int(e('REST_API_PORT', 8080)),
        )
