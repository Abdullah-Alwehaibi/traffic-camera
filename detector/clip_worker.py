"""
Async clip stitching worker — Option A (local rolling buffer).

Why async
----------
Post-roll forces asynchrony: we cannot stitch a clip the instant the crossing
fires because the trailing 10 s of footage doesn't exist yet.  The worker queues
a ClipJob and waits out the post-roll window before touching the filesystem.
asyncio.sleep frees the thread for other jobs while waiting — no busy-polling.

ffmpeg strategy
---------------
Stream copy (-c copy) is the default: no re-encode, no quality loss, and orders
of magnitude faster than re-encoding 4 K H.265.  The downside is that trim
boundaries align to the nearest keyframe rather than the exact PTS.  If the
operator needs frame-accurate edges they can set CLIP_REENC=1 in system.conf to
fall back to re-encode — this is a rare requirement, so it is opt-in rather than
the default.

Segment discovery
-----------------
MediaMTX names segments by wall-clock timestamp in ISO format:
  <ROLLING_BUFFER_DIR>/<path>/<YYYY-MM-DD_HH-MM-SS-ffffff>.ts
We parse the filename timestamp as segment start time (UTC).  Segment end time
is start + measured duration (ffprobe).  Only segments that overlap the target
window are included in the concat list.

REST update
-----------
Once the clip file is written we PATCH /api/violations/{id} with the clip_path.
This makes the existing /api/violations/{id}/clip endpoint (currently 501) serve
the real file.  We do not write to SQLite directly — that's the adapter's job.
"""

import asyncio
import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional
import threading

log = logging.getLogger(__name__)

_TS_PATTERN = re.compile(
    r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}-\d{6})\.ts$'
)


@dataclass
class ClipJob:
    violation_id: str
    pts_ns: int         # crossing PTS (camera clock, nanoseconds)
    wall_time_ns: int   # wall-clock time of crossing (time.time_ns())
    pre_seconds: int
    post_seconds: int
    output_dir: str


class ClipWorker:
    def __init__(self, cfg, segment_dir: str):
        self._cfg = cfg
        self._segment_dir = segment_dir
        self._loop = asyncio.new_event_loop()
        self._queue: asyncio.Queue = asyncio.Queue()
        t = threading.Thread(target=self._run_loop, daemon=True, name='clip-worker')
        t.start()

    def queue(self, job: ClipJob) -> None:
        self._loop.call_soon_threadsafe(self._queue.put_nowait, job)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._dispatcher())

    async def _dispatcher(self) -> None:
        while True:
            job = await self._queue.get()
            asyncio.ensure_future(self._handle(job))
            self._queue.task_done()

    async def _handle(self, job: ClipJob) -> None:
        end_wall_ns = job.wall_time_ns + job.post_seconds * 1_000_000_000
        wait_s = max(0.0, (end_wall_ns - _wall_ns()) / 1e9 + 2.0)
        log.info(f'[clip {job.violation_id}] waiting {wait_s:.1f}s for post-roll')
        await asyncio.sleep(wait_s)

        try:
            clip_path = await asyncio.get_event_loop().run_in_executor(
                None, self._stitch, job)
            if clip_path:
                await self._patch_violation(job.violation_id, clip_path)
        except Exception:
            log.exception(f'[clip {job.violation_id}] failed')

    def _stitch(self, job: ClipJob) -> Optional[str]:
        start_wall_ns = job.wall_time_ns - job.pre_seconds * 1_000_000_000
        end_wall_ns   = job.wall_time_ns + job.post_seconds * 1_000_000_000

        segments = self._find_segments(start_wall_ns, end_wall_ns)
        if not segments:
            log.error(f'[clip {job.violation_id}] no segments found in window')
            return None

        concat_txt = f'/tmp/clip_concat_{job.violation_id}.txt'
        with open(concat_txt, 'w') as f:
            for seg in segments:
                f.write(f"file '{seg}'\n")

        out_path = os.path.join(job.output_dir, f'clip_{job.violation_id}.mp4')

        # Trim offset within the first segment
        first_seg_start = self._segment_start_ns(segments[0])
        ss = max(0.0, (start_wall_ns - first_seg_start) / 1e9)
        duration = job.pre_seconds + job.post_seconds

        reenc = os.environ.get('CLIP_REENC', '0') == '1'
        video_args = ['-c:v', 'libx265'] if reenc else ['-c', 'copy']

        cmd = [
            'ffmpeg', '-y',
            '-f', 'concat', '-safe', '0',
            '-i', concat_txt,
            '-ss', f'{ss:.3f}',
            '-t', str(duration),
            *video_args,
            '-movflags', '+faststart',
            out_path,
        ]
        log.info(f'[clip {job.violation_id}] running: {" ".join(cmd)}')
        result = subprocess.run(cmd, capture_output=True)
        os.unlink(concat_txt)

        if result.returncode != 0:
            log.error(f'[clip {job.violation_id}] ffmpeg error: '
                      f'{result.stderr.decode(errors="replace")}')
            return None

        log.info(f'[clip {job.violation_id}] ready: {out_path}')
        return out_path

    def _find_segments(self, start_ns: int, end_ns: int) -> List[str]:
        try:
            all_segs = sorted(
                f for f in os.listdir(self._segment_dir) if f.endswith('.ts')
            )
        except FileNotFoundError:
            log.error(f'Segment dir not found: {self._segment_dir}')
            return []

        relevant = []
        for name in all_segs:
            path = os.path.join(self._segment_dir, name)
            seg_start = self._segment_start_ns(path)
            seg_dur   = self._probe_duration_ns(path)
            seg_end   = seg_start + seg_dur
            if seg_start <= end_ns and seg_end >= start_ns:
                relevant.append(path)
        return relevant

    @staticmethod
    def _segment_start_ns(path: str) -> int:
        name = os.path.basename(path)
        m = _TS_PATTERN.search(name)
        if m:
            dt = datetime.strptime(m.group(1), '%Y-%m-%d_%H-%M-%S-%f')
            dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1e9)
        # Fallback: use mtime minus probed duration
        mtime_ns = int(os.path.getmtime(path) * 1e9)
        return mtime_ns - ClipWorker._probe_duration_ns(path)

    @staticmethod
    def _probe_duration_ns(path: str) -> int:
        try:
            result = subprocess.run(
                ['ffprobe', '-v', 'quiet', '-print_format', 'json',
                 '-show_format', path],
                capture_output=True, text=True, timeout=5,
            )
            info = json.loads(result.stdout)
            return int(float(info['format']['duration']) * 1e9)
        except Exception:
            return 4_000_000_000  # assume 4-s segments as configured

    async def _patch_violation(self, violation_id: str, clip_path: str) -> None:
        try:
            import aiohttp
        except ImportError:
            log.warning('aiohttp not installed — cannot update violation clip_path via REST')
            return

        url = f'http://127.0.0.1:{self._cfg.REST_API_PORT}/api/violations/{violation_id}'
        try:
            async with aiohttp.ClientSession() as session:
                async with session.patch(url, json={'clip_path': clip_path}) as resp:
                    if resp.status not in (200, 204):
                        log.error(
                            f'[clip {violation_id}] PATCH {url} → {resp.status}')
        except Exception as exc:
            log.error(f'[clip {violation_id}] REST update failed: {exc}')


def _wall_ns() -> int:
    import time
    return time.time_ns()
