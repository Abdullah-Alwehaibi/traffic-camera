"""
Frame source abstraction.

Production: LiveShmSource
  - SUB pipeline: shmsrc → nvvidconv (resize+convert) → appsink
      Yields 640×640 RGBA frames for YOLO inference.
      nvvidconv does hardware-accelerated NV12→RGBA + resize in one pass on the
      Jetson VIC/GPU block — no CPU color conversion.
  - MAIN pipeline: shmsrc → nvvidconv (format-only) → appsink
      Buffers up to MAIN_FRAME_BUFFER_COUNT BGR frames for pts-matched evidence.
      Only started when EVIDENCE_MODE != 'event_only'.

Testing: FileVideoSource (see test_harness.py)
  Decodes a video file and synthesises both tiers from the single file so the
  exact same detection / trigger / evidence code paths run offline.

Reconnect contract (spec §7): both pipelines watch the GStreamer bus for ERROR /
EOS and rebuild after a short back-off.  This lets the detector survive
send_stream.sh restarting independently.
"""

import abc
import collections
import logging
import threading
import time
import os
from typing import Iterator, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

try:
    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst
    Gst.init(None)
    _GST_AVAILABLE = True
except Exception:
    _GST_AVAILABLE = False
    log.warning('GStreamer Python bindings not available — LiveShmSource will not work')


def wait_for_socket(path: str, interval: float = 1.0, timeout: float = 300.0) -> None:
    """Block until the AF_UNIX socket file exists.  Matches the existing reconnect
    pattern from the README sample."""
    deadline = time.monotonic() + timeout
    while not os.path.exists(path):
        if time.monotonic() > deadline:
            raise RuntimeError(f'Socket {path} not available after {timeout:.0f}s')
        log.info(f'Waiting for socket: {path}')
        time.sleep(interval)


class FrameSource(abc.ABC):
    """Yields (pts_ns, frame_rgba_or_ndarray) for the SUB tier and provides
    on-demand MAIN frame lookup by pts_ns."""

    @property
    @abc.abstractmethod
    def main_buffer(self) -> collections.deque:
        """Ring buffer of (pts_ns, bgr_ndarray) MAIN frames."""
        ...

    @abc.abstractmethod
    def frames_sub(self) -> Iterator[Tuple[int, np.ndarray]]:
        """Yields (pts_ns, rgba_640x640_uint8) continuously."""
        ...

    @abc.abstractmethod
    def close(self) -> None:
        ...


class LiveShmSource(FrameSource):
    """Reads from the existing shmsrc frame sockets using GStreamer appsink."""

    def __init__(self, cfg):
        if not _GST_AVAILABLE:
            raise RuntimeError('GStreamer not available')
        self._cfg = cfg
        self._sub_lock = threading.Condition()
        self._sub_latest: Optional[Tuple[int, np.ndarray]] = None
        self._main_lock = threading.Lock()
        self._main_buf: collections.deque = collections.deque(
            maxlen=cfg.MAIN_FRAME_BUFFER_COUNT)

        self._sub_pipe = None
        self._main_pipe = None
        self._stopped = threading.Event()

        self._build_sub_pipeline()
        if cfg.EVIDENCE_MODE != 'event_only':
            self._build_main_pipeline()

    @property
    def main_buffer(self) -> collections.deque:
        return self._main_buf

    # ------------------------------------------------------------------ #
    # Pipeline construction                                                 #
    # ------------------------------------------------------------------ #

    def _sub_pipeline_desc(self) -> str:
        c = self._cfg
        # nvvidconv handles NV12→RGBA + resize in hardware on Jetson VIC/GPU.
        # Two nvvidconv steps: first into NVMM for hardware resize, then out to
        # system memory for appsink.  drop=true keeps us on the newest frame.
        return (
            f'shmsrc socket-path={c.FRAME_SOCKET_SUB} do-timestamp=true '
            f'! video/x-raw,format=NV12,width={c.SUB_WIDTH},height={c.SUB_HEIGHT} '
            f'! nvvidconv '
            f'! video/x-raw(memory:NVMM),format=RGBA,width={c.VEHICLE_MODEL_INPUT_SIZE},'
            f'height={c.VEHICLE_MODEL_INPUT_SIZE} '
            f'! nvvidconv '
            f'! video/x-raw,format=RGBA,width={c.VEHICLE_MODEL_INPUT_SIZE},'
            f'height={c.VEHICLE_MODEL_INPUT_SIZE} '
            f'! appsink name=sink emit-signals=true max-buffers=2 drop=true sync=false'
        )

    def _main_pipeline_desc(self) -> str:
        c = self._cfg
        # Keep MAIN at native resolution; only convert NV12→BGRx (hardware).
        # drop=false so we never silently lose a frame from the sparse 5-fps stream.
        return (
            f'shmsrc socket-path={c.FRAME_SOCKET_MAIN} do-timestamp=true '
            f'! video/x-raw,format=NV12,width={c.MAIN_WIDTH},height={c.MAIN_HEIGHT} '
            f'! nvvidconv '
            f'! video/x-raw,format=BGRx,width={c.MAIN_WIDTH},height={c.MAIN_HEIGHT} '
            f'! appsink name=sink emit-signals=true max-buffers=10 drop=false sync=false'
        )

    def _build_sub_pipeline(self) -> None:
        wait_for_socket(self._cfg.FRAME_SOCKET_SUB)
        pipe = Gst.parse_launch(self._sub_pipeline_desc())
        sink = pipe.get_by_name('sink')
        sink.connect('new-sample', self._on_sub_sample)
        pipe.set_state(Gst.State.PLAYING)
        self._sub_pipe = pipe
        threading.Thread(target=self._watch_bus, args=(pipe, 'sub'), daemon=True).start()

    def _build_main_pipeline(self) -> None:
        wait_for_socket(self._cfg.FRAME_SOCKET_MAIN)
        pipe = Gst.parse_launch(self._main_pipeline_desc())
        sink = pipe.get_by_name('sink')
        sink.connect('new-sample', self._on_main_sample)
        pipe.set_state(Gst.State.PLAYING)
        self._main_pipe = pipe
        threading.Thread(target=self._watch_bus, args=(pipe, 'main'), daemon=True).start()

    # ------------------------------------------------------------------ #
    # GStreamer callbacks (called from GStreamer streaming threads)         #
    # ------------------------------------------------------------------ #

    def _on_sub_sample(self, sink):
        sample = sink.emit('pull-sample')
        if sample is None:
            return Gst.FlowReturn.ERROR
        buf = sample.get_buffer()
        pts_ns = buf.pts
        s = sample.get_caps().get_structure(0)
        w, h = s.get_value('width'), s.get_value('height')
        ok, mi = buf.map(Gst.MapFlags.READ)
        if ok:
            frame = np.frombuffer(bytes(mi.data), dtype=np.uint8).reshape(h, w, 4).copy()
            buf.unmap(mi)
            with self._sub_lock:
                self._sub_latest = (pts_ns, frame)
                self._sub_lock.notify()
        return Gst.FlowReturn.OK

    def _on_main_sample(self, sink):
        sample = sink.emit('pull-sample')
        if sample is None:
            return Gst.FlowReturn.ERROR
        buf = sample.get_buffer()
        pts_ns = buf.pts
        s = sample.get_caps().get_structure(0)
        w, h = s.get_value('width'), s.get_value('height')
        ok, mi = buf.map(Gst.MapFlags.READ)
        if ok:
            # BGRx → drop the X channel to get BGR
            bgrx = np.frombuffer(bytes(mi.data), dtype=np.uint8).reshape(h, w, 4)
            bgr = bgrx[:, :, :3].copy()
            buf.unmap(mi)
            with self._main_lock:
                self._main_buf.append((pts_ns, bgr))
        return Gst.FlowReturn.OK

    # ------------------------------------------------------------------ #
    # Bus watcher — handles reconnect when send_stream.sh restarts         #
    # ------------------------------------------------------------------ #

    def _watch_bus(self, pipe, name: str) -> None:
        bus = pipe.get_bus()
        while not self._stopped.is_set():
            msg = bus.timed_pop_filtered(
                500_000_000,  # 500 ms poll timeout
                Gst.MessageType.ERROR | Gst.MessageType.EOS,
            )
            if msg is None:
                continue
            if msg.type == Gst.MessageType.ERROR:
                err, dbg = msg.parse_error()
                log.error(f'{name} pipeline error: {err}; debug: {dbg}')
            else:
                log.warning(f'{name} pipeline EOS')
            pipe.set_state(Gst.State.NULL)
            time.sleep(3)
            if self._stopped.is_set():
                return
            log.info(f'Rebuilding {name} pipeline')
            if name == 'sub':
                self._build_sub_pipeline()
                pipe = self._sub_pipe
            else:
                self._build_main_pipeline()
                pipe = self._main_pipe
            bus = pipe.get_bus()

    # ------------------------------------------------------------------ #
    # Public interface                                                       #
    # ------------------------------------------------------------------ #

    def frames_sub(self) -> Iterator[Tuple[int, np.ndarray]]:
        """Blocks until a new SUB frame is available, then yields it."""
        while not self._stopped.is_set():
            with self._sub_lock:
                while self._sub_latest is None and not self._stopped.is_set():
                    self._sub_lock.wait(timeout=1.0)
                if self._sub_latest is None:
                    continue
                item = self._sub_latest
                self._sub_latest = None
            yield item

    def close(self) -> None:
        self._stopped.set()
        for pipe in (self._sub_pipe, self._main_pipe):
            if pipe:
                pipe.set_state(Gst.State.NULL)
