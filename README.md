# Vehicle Trigger-Line Detection Module

AI consumer process for the Jetson camera pipeline (Basler a2A4096-30ucPRO,
GStreamer, NVENC, ONVIF, MediaMTX RTSP).  Built against the existing
`send_stream.sh` / ONVIF / AI-interface codebase without modifying any of it.

---

## Architecture Overview

```
send_stream.sh
  pylonsrc ──► nvvidconv ──► tee ──► NVENC ──► MediaMTX ──► RTSP (MAIN H.265 / SUB H.264)
                                     │
                              shmsrc sockets (multi-consumer, read-only)
                              ┌──────┴───────────────────────────┐
                              │  FRAME_SOCKET_SUB (1920×1080)    │  ← inference
                              │  FRAME_SOCKET_MAIN (4096×2160)   │  ← evidence only
                              └──────────────────────────────────┘
                                              │
                                  detector/main.py (this module)
                                              │
                                  AI_EVENTS_SOCKET (/tmp/ai_events.sock)
                                              │
                              ┌───────────────┴───────────────┐
                        events_adapter.py              (existing)
                              │               │
                       ONVIF push        REST API /api/violations/*
                       SQLite WAL        Webhook fan-out
```

The detector is a **separate supervised systemd service**.  A crash in the
detector does not affect RTSP streaming or ONVIF events; `Restart=on-failure`
brings it back within seconds.

---

## Step 1 — Frame Source Strategy

**Why SUB for inference, MAIN for evidence only**

Running YOLO at 4K (4096×2160) would consume the entire GPU for a single
inference pass.  Instead:

| Tier | Socket | Rate | Purpose |
|---|---|---|---|
| SUB | `FRAME_SOCKET_SUB` | 15 fps | Continuous inference input |
| MAIN | `FRAME_SOCKET_MAIN` | 5 fps | Evidence snapshot/clip only |

SUB frames are further downscaled to `VEHICLE_MODEL_INPUT_SIZE×VEHICLE_MODEL_INPUT_SIZE`
(default 640×640) by the GStreamer pipeline using `nvvidconv` — a hardware
accelerated color-conversion + resize on the Jetson VIC block with zero CPU cost.

MAIN frames are only consumed when a crossing event fires in
`event_snapshot` or `event_clip` mode.  In `event_only` mode the MAIN
pipeline is never started.

**How the SUB GStreamer pipeline is built**

```
shmsrc socket-path=FRAME_SOCKET_SUB
  → video/x-raw,format=NV12,width=1920,height=1080
  → nvvidconv                    ← hardware NV12→RGBA + resize (one VIC pass)
  → video/x-raw(memory:NVMM),format=RGBA,width=640,height=640
  → nvvidconv                    ← NVMM→system memory for appsink
  → video/x-raw,format=RGBA,width=640,height=640
  → appsink max-buffers=2 drop=true   ← always delivers the newest frame
```

`drop=true` means that if inference takes longer than 66 ms (1/15 fps), older
frames are silently discarded and the detector always processes the most recent
one.  This prevents a backlog from accumulating without any extra CPU work.

**Socket reconnect**

Both GStreamer pipelines watch the bus for `ERROR` and `EOS` messages and
rebuild after a 3-second back-off.  The detector survives `send_stream.sh`
restarting independently, matching the reconnect contract in the existing
README sample.

---

## Step 2 — TensorRT FP16 YOLO Model

**File:** `detector/model.py`

### Why TensorRT FP16

| Approach | Inference time (640 px, Jetson Orin) | Notes |
|---|---|---|
| PyTorch FP32 | ~35 ms | 28 fps headroom |
| TensorRT FP16 | ~8 ms | 125 fps headroom; **chosen** |
| TensorRT INT8 | ~5 ms | Requires accuracy validation vs fine-tuned classes |

FP16 is the baseline.  INT8 is only activated after validating accuracy on
your `van` / `motorcycle` fine-tuned checkpoint; those classes are
commonly misclassified and INT8 quantization error can amplify that.

### CPU/GPU split in the inference path

| Step | Where | Why |
|---|---|---|
| NV12→RGBA + resize (640×640) | GPU (nvvidconv in GStreamer) | One hardware pass; no CPU involvement |
| RGBA→RGB float CHW normalise | CPU (NumPy copy-to pinned mem) | Single memcpy; <1 ms |
| H2D transfer | CUDA async | Overlaps with next frame preparation |
| TRT inference | GPU async stream | FP16, non-blocking |
| D2H transfer | CUDA async | Overlaps; synchronize only once |
| NMS | CPU (NumPy) | Post-NMS tensor is ~20 boxes; GPU overhead exceeds benefit |

Using **pinned (page-locked) host memory** for the input/output buffers
eliminates one DMA copy compared to pageable memory.

### Engine rebuild on stale engine

TensorRT engines are GPU/JetPack-version specific.  An engine built on one
Orin module will not load on another, or after a JetPack point-release
update.  `check_vehicle.sh --autofix` detects this by **actually trying to
deserialize the engine** (not just checking the file exists) and rebuilds
from the ONNX checkpoint if it fails.  This is explicitly safe to autofix
(unlike `.serial`) because the rebuild is deterministic.

### Vehicle classes

`car`, `truck`, `bus`, `motorcycle`, `van`

`van` is its own class because it is commonly misclassified as car-or-truck.
If `details` / `extra.vehicle_class` is meant to be trustworthy for traffic
analytics, that ambiguity matters.

---

## Step 3 — ByteTrack-Inspired IOU Tracker

**File:** `detector/tracker.py`

Tracking is entirely **CPU-side**.  Post-NMS detection tensors are a handful
of boxes per frame — not a workload that benefits from CUDA parallelism.
NumPy + SciPy Hungarian matching comfortably fits in the 66 ms per-frame
budget.

### Two-pass matching

```
Frame N detections
  │
  ├─ High confidence (≥ 0.50) ──┐
  │                              ├─ Hungarian on IoU → match to active tracks
  │                              │
  └─ Low confidence (0.10–0.50) ─┴─ match to unmatched 'lost' tracks
                                       (recovers briefly occluded vehicles)
```

Track states: `tentative` → `confirmed` (after 3 hits) → `lost` → `deleted`
(after 30 frames without a match).

### Centroid history

Each confirmed track stores the last 30 **normalized centroids**
(`cx/frame_w`, `cy/frame_h`).  Storing normalized (0–1) values means:
- The same history drives trigger-line evaluation in any frame tier.
- Direction is computed from the trajectory, not a single-frame heuristic.

---

## Step 4 — Trigger Line Logic

**File:** `detector/trigger.py`

### Coordinate storage

All line and ROI coordinates are **normalized (0.0–1.0)** in `lines.json`.
Evaluation happens in normalized centroid space.  This eliminates two parallel
pixel-coordinate configs that could drift when a tier resolution changes in
`stream.conf`.

### Two-stage gate

```
For each crossing candidate:
  1. Is the current centroid inside the ROI polygon?
       Yes → proceed   No → skip (cross-traffic, adjacent lane)
  2. Does the trajectory segment (prev → curr centroid) cross the line?
       Yes → fire crossing event with direction
       No  → continue
```

ROI-first filtering is critical.  A line alone without an ROI will false-trigger
on any vehicle that happens to cross the line's geometric extension across the
full frame.

### Direction detection

The sign of the 2D cross-product `cross(line_vector, trajectory_vector)`
determines `positive` / `negative` crossing.  These are mapped to human-readable
`in` / `out` (or whatever the operator configures in `direction_semantics`).

### Multiple independent lines

Each line entry in `lines.json` has its own `id`, `roi`, `line`, `enabled`,
and optional `evidence_mode` override.  Multiple lines are evaluated
independently per track per frame.

Per-track, per-line crossing state (`_crossed[(track_id, line_id)]`) prevents
a slowly-drifting vehicle from generating duplicate events as it dwells near
the line.

---

## Step 5 — Evidence Modes

**Configured via:** `EVIDENCE_MODE` in `stream.conf`

| Mode | Output | MAIN pipeline started? |
|---|---|---|
| `event_only` | timestamp + class only | No |
| `event_snapshot` | + 4K JPEG crop + full frame | Yes (5 fps ring buffer) |
| `event_clip` | + 4K video clip | Yes + clip worker |

Each line in `lines.json` can override `evidence_mode` independently (set
`"evidence_mode": "event_only"` on a counting-only line).

> **Open question for operator (spec §8.2):** Is `EVIDENCE_MODE` a single
> global setting, or should each line independently control output mode?  The
> event schema already carries `extra.evidence_mode` per crossing, and
> `lines.json` already has an `evidence_mode` field per line, so per-line
> config is a small extension requiring only a web-UI change — not a schema
> change.  Flag this before deploying multiple heterogeneous lines.

---

## Step 6 — Snapshot Generation & Coordinate Scaling

**File:** `detector/evidence.py` and `detector/bbox.py`

This is the most critical correctness requirement in the entire pipeline
(spec §2, §4.2).

### Coordinate-space chain

```
Model bbox (640×640)
  │
  ├─ scale_bbox(model→sub)  ← stored in event JSON, source='sub'
  │     (4096/1920 × 2160/1080 not hardcoded — read from config at runtime)
  │
  └─ scale_bbox(sub→main)   ← used for MAIN frame crop
        pad_bbox(20% margin, clamped to MAIN bounds)
        cv2.imwrite thumbnail + full frame
```

The SUB→MAIN scale factors are computed from `SUB_WIDTH/MAIN_WIDTH`,
`SUB_HEIGHT/MAIN_HEIGHT` at runtime.  If a future `stream.conf` change
modifies the tier resolutions the scale factors update automatically — no
hardcoded `4096/1920` ratios anywhere in the code.

### PTS matching

MAIN runs at 5 fps and SUB at 15 fps, so an exact pts_ns match is unlikely.
The evidence manager selects the MAIN frame with the smallest `|pts - target|`
and rejects matches beyond `MAIN_PTS_TOLERANCE_NS` (default 100 ms).

Rejections are **logged as warnings**, not silent failures.  Persistent
warnings indicate a configuration problem (e.g. MAIN rate too low for
fast-moving vehicles) that should be fixed by raising `FRAME_RATE_MAIN` in
`stream.conf` — an intentionally cheap lever on this architecture.

### File ordering

Snapshot files are written to `/tmp` **before** the event JSON is sent to
`AI_EVENTS_SOCKET`.  `events_adapter.py` **moves** (not copies) these files
into `VIOLATIONS_STORAGE_DIR`.  If the event is sent before the files exist
the adapter's file-move step will fail silently.

---

## Step 7 — Clip Generation (Option A)

**Files:** `detector/clip_worker.py`, `systemd/vehicle-detector.service`

### Why asynchronous

Post-roll forces asynchrony: the 10 s of footage after the crossing doesn't
exist yet when the event fires.  The worker queues a `ClipJob` and uses
`asyncio.sleep` to yield the thread during the wait — no busy-polling, no
blocked threads.

### Segment discovery

MediaMTX records segments named by wall-clock timestamp:
```
ROLLING_BUFFER_DIR/main/2024-01-15_14-32-07-123456.ts
```
The worker parses the filename timestamp as segment start.  Segment end =
start + ffprobe duration.  Only segments overlapping
`[crossing_time - pre_seconds, crossing_time + post_seconds]` are included.

### FFmpeg strategy

```
ffmpeg -f concat -safe 0 -i concat.txt
       -ss <offset_in_first_segment>
       -t <pre+post seconds>
       -c copy          ← stream copy (no re-encode) by default
       -movflags +faststart
       clip_<id>.mp4
```

Stream copy is orders of magnitude faster than re-encoding 4K H.265 and
preserves quality exactly.  The only downside is that trim boundaries align
to the nearest keyframe.  Set `CLIP_REENC=1` in `system.conf` to fall back
to `libx265` re-encode if frame-accurate edges are required — this is an
opt-in rather than the default because re-encoding 4K is expensive.

### Enabling MediaMTX recording

`check_vehicle.sh --autofix` patches `mediamtx.yml` to enable path-level
recording with 4-second segments and automatic deletion after
`MAIN_ROLLING_BUFFER_SECONDS`.  This closes the documented README gap:
"Local recording — not wired up."

### Rolling buffer vs evidence storage

These are **two separate directories** with **two separate retention policies**:

| Store | Directory | Retention | Purpose |
|---|---|---|---|
| Rolling buffer | `ROLLING_BUFFER_DIR` | `MAIN_ROLLING_BUFFER_SECONDS` | Pre-roll footage for stitching |
| Evidence | `VIOLATIONS_STORAGE_DIR` | operator-configured per-violation cap | Permanent clip/snapshot archive |

Cleanup logic for one must never touch the other (spec §7).

### REST endpoint

Once the async clip job completes, the worker PATCHes
`/api/violations/{id}` with `clip_path`.  The existing `/api/violations/{id}/clip`
endpoint (currently 501) can then serve the real file.  While the job is
pending the violation record has no `clip_path` field — the REST handler
should return `202 Accepted` with a `clip_status: pending` field rather than
silently holding the 501.

---

## Step 8 — Event Schema (additive extension)

**Socket:** `AI_EVENTS_SOCKET` (`/tmp/ai_events.sock`, AF_UNIX, JSON-line)

Every trigger-line crossing emits a `type: "violation"` event reusing the
existing schema — no new IPC, no new storage layer.

```json
{
  "type":             "violation",
  "violation_id":     "a3f8c1d2e4b7...",
  "confidence":       0.93,
  "pts_ns":           1234567890,
  "timestamp_ns":     1705315200500000000,
  "violation_type":   "vehicle_line_crossing",
  "details":          "car",
  "severity":         "info",
  "zone":             "line_north_inbound",
  "bbox":             [412, 88, 1180, 640],
  "source":           "sub",
  "track_id":         14,
  "thumbnail_path":   "/tmp/evt_thumb_a3f8c1d2.jpg",
  "image_path":       "/tmp/evt_full_a3f8c1d2.jpg",
  "extra": {
    "line_id":           "line_north",
    "direction":         "in",
    "vehicle_class":     "car",
    "evidence_mode":     "event_clip",
    "clip_pre_seconds":  10,
    "clip_post_seconds": 10
  }
}
```

**Additive extension notes** (why this won't break existing consumers):
- `violation_type: "vehicle_line_crossing"` — new value on an open string field;
  `events_adapter.py`, REST API, and webhooks treat unknown values as pass-through.
- `extra.*` — documented as open/free-form; new keys are transparent to existing readers.
- `thumbnail_path` / `image_path` omitted entirely in `event_only` mode (not
  empty strings) — the adapter's file-move step should only run when paths are present.
- `pts_ns_end` is **not** overloaded for clip window padding; that field retains
  its existing semantic (measured end of a multi-frame event).  Clip window uses
  explicit `clip_pre_seconds` / `clip_post_seconds` in `extra`.

> **Open question for operator (spec §8.1):** Is reusing `type: "violation"` for
> line-crossing telemetry acceptable?  If trigger-line counting is conceptually
> "telemetry" rather than "a violation", consider a `type: "detection"` class.
> Reuse is cheaper and works architecturally — it is a naming/semantics question,
> not an engineering blocker.  Proceeding with reuse unless told otherwise.

---

## Step 9 — Configuration

### New keys (additive to existing files)

**`stream.conf`** (operator-tunable via web UI):

| Key | Default | Description |
|---|---|---|
| `EVIDENCE_MODE` | `event_snapshot` | `event_only` / `event_snapshot` / `event_clip` |
| `CLIP_PRE_SECONDS` | `10` | Pre-roll window |
| `CLIP_POST_SECONDS` | `10` | Post-roll window |

**`system.conf`** (deployment-architecture decisions, not in casual UI):

| Key | Default | Description |
|---|---|---|
| `TRIGGER_LINES_CONFIG` | `/etc/jetson-vehicle/lines.json` | Path to normalized line/ROI definitions |
| `CLIP_SOURCE` | `local` | `local` (Option A) or `nvr` (Option B) |
| `MAIN_ROLLING_BUFFER_SECONDS` | `120` | Rolling-buffer retention |
| `VEHICLE_MODEL_INPUT_SIZE` | `640` | YOLO input resolution |
| `ENGINE_PATH` | `/etc/jetson-vehicle/vehicle.engine` | TensorRT engine |
| `ONNX_PATH` | `/etc/jetson-vehicle/vehicle.onnx` | ONNX source for engine rebuild |
| `CLIP_REENC` | `0` | Set to `1` to re-encode clips with libx265 for frame-accurate trim |

The two-file split (`stream.conf` for UI-tunable, `system.conf` for
hardware/storage decisions) follows the existing repo's own stated rationale.

### `lines.json` schema

```json
{
  "lines": [{
    "id":         "line_north",
    "zone":       "line_north_inbound",
    "enabled":    true,
    "roi":        [[0.05,0.10],[0.95,0.10],[0.95,0.90],[0.05,0.90]],
    "line":       {"start":[0.05,0.50],"end":[0.95,0.50]},
    "direction_semantics": {"positive":"in","negative":"out"},
    "evidence_mode": null
  }]
}
```

All coordinates are **normalized 0.0–1.0**.  `evidence_mode: null` means
"use the global `EVIDENCE_MODE`."

---

## Step 10 — System Pre-flight Checks

**File:** `check_vehicle.sh`  
**Usage:** `./check_vehicle.sh [--autofix]`  
**Integration:** Added as `ExecStartPre=` in the systemd unit.

| Check | Autofix? | Rationale |
|---|---|---|
| TensorRT engine loads on this GPU | Yes — rebuild from ONNX | Engines are GPU/JetPack-specific; rebuild is deterministic (unlike `.serial`) |
| `VIOLATIONS_STORAGE_DIR` + rolling buffer dir writable | Yes — `mkdir` | Same as existing ONVIF log-permission autofix |
| `ffmpeg` present | Yes if root (`apt install`), else warn | Matches `lighttpd` framing in existing README |
| MediaMTX `record:yes` on `main` path (CLIP_SOURCE=local) | Yes — patches `mediamtx.yml` | Closes the documented "Local recording — not wired up" gap |
| Disk capacity for rolling buffer | No — warn only | Cannot manufacture disk; let operator size storage |
| Trigger line config present and schema-valid | No — warn only | Line placement is a per-deployment decision; wrong default is worse than no config |

The detector starts in **passthrough mode** (frames consumed, no lines evaluated,
clearly logged) if the trigger line config is missing.  It does not crash-loop,
keeping `check_system.sh` informative and the service available during initial
site setup.

---

## Step 11 — Test Harness

**File:** `detector/test_harness.py`

### The invariant

The test harness runs the **exact same** detection / tracker / trigger / evidence
code as production.  Only two interfaces are swapped:

| Interface | Production | Test |
|---|---|---|
| `FrameSource` | `LiveShmSource` (shmsrc sockets) | `FileVideoSource` (OpenCV video decode) |
| `EventSink` | `LiveEventsSocketSink` (AF_UNIX socket) | `TestCaptureSink` (in-memory list) |

`TestCaptureSink` never touches the real socket, SQLite DB, or registered
webhooks.  A test run cannot accidentally notify a production NVR.

### FileVideoSource tier synthesis

One video file → two tiers:
- **MAIN**: resized to `MAIN_WIDTH × MAIN_HEIGHT`; stored in the MAIN ring buffer.
- **SUB**: resized to `VEHICLE_MODEL_INPUT_SIZE × VEHICLE_MODEL_INPUT_SIZE`; converted BGR→RGBA; fed to the model.

`pts_ns` is synthesised from frame index and `declared_fps`.

### Known limitation (stated, not hidden)

- Does **not** exercise real MAIN/SUB frame-rate-mismatch drift (pts are
  synthesised, so MAIN and SUB always match).
- Does **not** exercise MediaMTX segment-boundary timing.

Treat a clean test run as a **pre-deployment gate**, not a substitute for
on-site validation with the real camera.

### Test outputs (written to `output_dir`)

| File | Contents |
|---|---|
| `annotated.mp4` | ROI polygon, trigger line, bboxes, labels, crossing-flash overlay |
| `events.json` | Exact payloads that would have gone to `AI_EVENTS_SOCKET`; diffable |
| `snapshots/` | Actual thumbnail crops and full frames (validates bbox scaling math) |

---

## Open Questions for Operator

Before final deployment, confirm:

1. **`type: "violation"` reuse** — Is line-crossing telemetry semantically a
   "violation"?  If not, a `type: "detection"` class avoids naming confusion
   but duplicates REST/SQLite/webhook infrastructure.  Proceeding with reuse
   unless told otherwise.

2. **Per-line `evidence_mode`** — Should all lines share one global
   `EVIDENCE_MODE`, or should e.g. one line count silently while another
   captures full clips?  The schema already supports per-event `evidence_mode`
   in `extra`; the extension point is in `lines.json` and the web UI, not the
   event protocol.  Affects the `TRIGGER_LINES_CONFIG` schema if yes.

3. **`CLIP_SOURCE=nvr`** — Which NVR model(s) are in the field?  Does it
   expose a timestamp-based clip extraction API?  Option B (NVR-side) avoids
   local rolling-buffer storage cost entirely but is vendor-dependent and
   requires clock-sync verification against the specific NVR before relying on
   it.

---

## Installation

```bash
# 1. Copy detector package
cp -r detector/ /opt/jetson-vehicle/

# 2. Append new config keys
cat configs/stream.conf.additions >> /etc/jetson-vehicle/stream.conf
cat configs/system.conf.additions >> /etc/jetson-vehicle/system.conf

# 3. Install dependencies
pip3 install numpy scipy opencv-python-headless pycuda aiohttp
# TensorRT is pre-installed on Jetson via JetPack

# 4. Place trigger line config (via web UI) or copy the example
cp configs/lines.json /etc/jetson-vehicle/lines.json

# 5. Run pre-flight checks (rebuilds engine, creates dirs, patches mediamtx)
bash check_vehicle.sh --autofix

# 6. Install and start the service
cp systemd/vehicle-detector.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now vehicle-detector

# 7. Verify
systemctl status vehicle-detector
journalctl -u vehicle-detector -f
```

### Running the test harness

```bash
python3 -c "
from detector.test_harness import run_test
from detector.config import Config
import json

cfg = Config.from_env()
with open('/etc/jetson-vehicle/lines.json') as f:
    lines = json.load(f)['lines']

run_test(
    video_path='/path/to/sample.mp4',
    lines_config=lines,
    cfg=cfg,
    output_dir='/tmp/test_output',
)
"
# Outputs: /tmp/test_output/annotated.mp4
#          /tmp/test_output/events.json
#          /tmp/test_output/snapshots/
```

---

## CPU/GPU Resource Budget (Jetson Orin)

| Component | Resource | Cost |
|---|---|---|
| GStreamer SUB pipeline (NV12→RGBA 640×640) | VIC (hardware) | ~0% CPU/GPU |
| GStreamer MAIN pipeline (NV12→BGRx 4K, 5 fps) | VIC | ~0% CPU/GPU |
| TensorRT FP16 inference (640×640) | GPU | ~6–10% at 15 fps |
| IOU tracker + trigger logic | CPU | <1% (single core) |
| JPEG encode for snapshot (4K, on-demand) | CPU | <1% (event-driven) |
| FFmpeg stream-copy clip stitch (async) | CPU | <5% (background) |
| RTSP pipeline (untouched) | NVENC + GPU | unchanged |

Total GPU overhead from the detector: **~8–12%** of Jetson Orin DLA/iGPU.
RTSP encoding is completely unaffected — the detector reads `shmsrc` as a
second consumer, which is explicitly designed for this in the existing
architecture.
