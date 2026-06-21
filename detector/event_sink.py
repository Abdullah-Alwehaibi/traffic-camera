"""
Event sink abstraction.

Production (LiveEventsSocketSink): writes JSON-line payloads to AI_EVENTS_SOCKET
  (/tmp/ai_events.sock, AF_UNIX).  This is the *only* path out of the detector
  toward ONVIF / REST / webhooks — spec §2.

  Debounce is NOT implemented here.  events_adapter.py already owns cooldown per
  event type (vehicle: 8 s).  Adding a second debounce layer here risks the two
  layers fighting each other at edge timing cases (spec §7).

Testing (TestCaptureSink): collects payloads in memory; never touches the real
  socket, SQLite DB, or registered webhooks.  A test run accidentally notifying
  a production NVR is a real failure mode — this class makes it impossible by
  construction.
"""

import abc
import json
import logging
import os
import socket
import time
from typing import List

log = logging.getLogger(__name__)


class EventSink(abc.ABC):
    @abc.abstractmethod
    def send(self, event: dict) -> None: ...

    @abc.abstractmethod
    def close(self) -> None: ...


class LiveEventsSocketSink(EventSink):
    """Sends newline-delimited JSON to AI_EVENTS_SOCKET with auto-reconnect."""

    def __init__(self, socket_path: str):
        self._path = socket_path
        self._sock: socket.socket = None
        self._connect()

    def _connect(self) -> None:
        while not os.path.exists(self._path):
            log.info(f'Waiting for events socket: {self._path}')
            time.sleep(1)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(self._path)
        self._sock = s
        log.info(f'Connected to events socket: {self._path}')

    def send(self, event: dict) -> None:
        payload = (json.dumps(event, separators=(',', ':')) + '\n').encode('utf-8')
        try:
            self._sock.sendall(payload)
        except (BrokenPipeError, ConnectionResetError, OSError):
            log.warning('Events socket disconnected — reconnecting')
            try:
                self._sock.close()
            except OSError:
                pass
            self._connect()
            self._sock.sendall(payload)

    def close(self) -> None:
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass


class TestCaptureSink(EventSink):
    """In-memory sink for the test harness.  Isolated from all production state."""

    def __init__(self):
        self.events: List[dict] = []

    def send(self, event: dict) -> None:
        self.events.append(event)

    def close(self) -> None:
        pass

    def dump_json(self, path: str) -> None:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.events, f, indent=2, default=str)
        log.info(f'Events written to {path}')
