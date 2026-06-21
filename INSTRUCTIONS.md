# Vehicle Trigger-Line Detector — Operator Instructions

Complete reference for installation, configuration, operation, and
troubleshooting on the Jetson lab unit.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [File and Component Map](#2-file-and-component-map)
3. [Component Reference](#3-component-reference)
4. [Installation — Step by Step](#4-installation--step-by-step)
5. [Configuration Reference](#5-configuration-reference)
6. [Trigger Line Setup](#6-trigger-line-setup)
7. [Pre-Flight Checks](#7-pre-flight-checks)
8. [Running in Production](#8-running-in-production)
9. [Evidence Modes](#9-evidence-modes)
10. [Clip Generation](#10-clip-generation)
11. [Test Harness](#11-test-harness)
12. [Monitoring and Logs](#12-monitoring-and-logs)
13. [Troubleshooting](#13-troubleshooting)
14. [Quick-Reference Cheat Sheet](#14-quick-reference-cheat-sheet)

---

## 1. Prerequisites

### Hardware

- NVIDIA Jetson Orin (or AGX Xavier / NX with JetPack 5+)
- Basler a2A4096-30ucPRO camera connected and recognized by `pylonsrc`
- Sufficient NVMe/SSD storage — minimum recommendation:
  - 300 MB for the rolling clip buffer (120 s × 20 Mbps ÷ 8)
  - Additional space for violation evidence archive

### Software already installed on the Jetson (existing pipeline)

| Software | Purpose |
|---|---|
| GStreamer + NVMM plugins | Frame pipeline (`send_stream.sh`) |
| MediaMTX | RTSP server |
| ONVIF simple server | Camera events over ONVIF |
| `events_adapter.py` | Bridges AI events → ONVIF/REST/webhooks |
| Python 3.8+ | Runtime |
| JetPack 5.x | Includes CUDA, cuDNN, TensorRT |

### New dependencies (installed during Step 4)

```
numpy
scipy
opencv-python-headless
pycuda
aiohttp
pyyaml
ffmpeg          (system package)
```

### Files you must provide before going live

| File | What it is |
|---|---|
| `/etc/jetson-vehicle/vehicle.onnx` | Your fine-tuned YOLO ONNX checkpoint |
| `/etc/jetson-vehicle/lines.json` | Trigger line / ROI definitions (can be created via web UI) |

The TensorRT `.engine` file is built automatically from the ONNX during the
pre-flight autofix step — you do not create it manually.

---

## 2. File and Component Map

```
traffic-camera/
│
├── detector/                   ← Python package (the AI process)
│   ├── __init__.py             ← Makes detector/ a Python package
│   ├── main.py                 ← Entry point; main detection loop
│   ├── config.py               ← Reads all settings from environment variables
│   ├── frame_source.py         ← Reads frames from GStreamer shmsrc sockets
│   ├── model.py                ← TensorRT FP16 YOLO inference
│   ├── tracker.py              ← IOU/ByteTrack vehicle tracker
│   ├── trigger.py              ← Trigger line crossing detection
│   ├── evidence.py             ← Snapshot generation (4K crops)
│   ├── clip_worker.py          ← Async clip stitching with ffmpeg
│   ├── event_sink.py           ← Sends events to AI_EVENTS_SOCKET
│   ├── bbox.py                 ← Coordinate scaling utilities
│   └── test_harness.py         ← Offline validation (video file instead of camera)
│
├── configs/
│   ├── lines.json              ← Example trigger line definitions
│   ├── stream.conf.additions   ← New keys to append to /etc/jetson-vehicle/stream.conf
│   └── system.conf.additions   ← New keys to append to /etc/jetson-vehicle/system.conf
│
├── check_vehicle.sh            ← Pre-flight check script (run before every start)
├── systemd/
│   └── vehicle-detector.service ← systemd unit file
│
├── README.md                   ← Developer/architecture reference
└── INSTRUCTIONS.md             ← This file
```

---

## 3. Component Reference

This section explains exactly what each component does, what it reads, and
what it produces.

---

### 3.1 `detector/config.py` — Configuration Loader

**What it does:** Reads all settings from environment variables.  The systemd
unit loads `/etc/jetson-vehicle/stream.conf` and `/etc/jetson-vehicle/system.conf`
as `EnvironmentFile=` entries, so every setting in those files becomes an
environment variable before the Python process starts.

**You never call this directly.**  Every other module does `Config.from_env()`
at startup.

**Important:** If you change a value in `stream.conf` or `system.conf`, you
must restart the `vehicle-detector` service for it to take effect.

```bash
sudo systemctl restart vehicle-detector
```

---

### 3.2 `detector/frame_source.py` — Frame Reader

**What it does:** Connects to the two existing GStreamer shared-memory sockets
and delivers frames to the rest of the pipeline.

**Two sockets it reads:**

| Socket | Env var | Default path | Content | Rate |
|---|---|---|---|---|
| SUB tier | `FRAME_SOCKET_SUB` | `/tmp/frame_sub.sock` | 1920×1080 NV12 | 15 fps |
| MAIN tier | `FRAME_SOCKET_MAIN` | `/tmp/frame_main.sock` | 4096×2160 NV12 | 5 fps |

**SUB tier** is read continuously for inference.  GStreamer's `nvvidconv`
hardware block converts and resizes frames to 640×640 RGBA on the way in —
zero CPU work.

**MAIN tier** is only connected when `EVIDENCE_MODE` is `event_snapshot` or
`event_clip`.  In `event_only` mode the MAIN socket is never opened.

**Reconnect behavior:** If `send_stream.sh` restarts, both pipelines watch the
GStreamer bus for errors and automatically rebuild after 3 seconds.  The
detector does not need to be restarted.

---

### 3.3 `detector/model.py` — TensorRT YOLO Inference

**What it does:** Loads the TensorRT FP16 engine and runs vehicle detection on
each 640×640 frame.

**Vehicle classes detected:** `car`, `truck`, `bus`, `motorcycle`, `van`

**Input:** 640×640 RGBA frame from the frame source.

**Output:** List of detections, each with:
- `bbox` — bounding box `[x1, y1, x2, y2]` in model pixel space (0–640)
- `confidence` — detection confidence 0.0–1.0
- `class_name` — one of the five vehicle classes

**Engine file:** Loaded from `ENGINE_PATH` (default `/etc/jetson-vehicle/vehicle.engine`).
This file is GPU and JetPack-version specific.  If it fails to load (e.g. after
a JetPack upgrade), `check_vehicle.sh --autofix` rebuilds it from the ONNX
file automatically.

**If TensorRT is not available** (e.g. during development), the model returns
empty detections and logs a warning rather than crashing.

---

### 3.4 `detector/tracker.py` — Vehicle Tracker

**What it does:** Links detections across frames so the same physical vehicle
has the same ID throughout its crossing, and provides a trajectory history
for direction detection.

**Why it is needed:**
- Without tracking, one vehicle crossing the line would generate one event
  per frame it appears in (up to 15 events for a slow vehicle).
- Direction (`in` / `out`) cannot be determined from a single frame —
  it requires at least two consecutive centroid positions.

**How it works (ByteTrack-style two-pass matching):**
1. High-confidence detections (≥ 0.50) are matched to existing active tracks
   using the Hungarian algorithm on IoU overlap.
2. Low-confidence detections (0.10–0.50) are matched to tracks that were
   recently lost — this recovers vehicles that were briefly occluded.
3. Unmatched high-confidence detections start new tracks.

**Track lifecycle:**

```
New detection → [tentative] → (3 confirmed hits) → [confirmed] → [lost] → [deleted]
                                                                   ↑
                                                      no match for 30 frames
```

Only **confirmed** tracks trigger crossing events.  This prevents
false-positives from fleeting shadow or reflection detections.

---

### 3.5 `detector/trigger.py` — Line Crossing Evaluator

**What it does:** Determines whether a tracked vehicle has crossed a configured
trigger line.

**Two-stage gate — both must pass:**

```
Stage 1: Is the vehicle's current position inside the ROI polygon?
           No  → skip (vehicle is outside the lane of interest)
           Yes → proceed to stage 2

Stage 2: Did the vehicle's trajectory cross the trigger line?
           No  → not yet
           Yes → fire crossing event
```

The ROI filter is critical.  Without it, vehicles driving parallel to the
line in an adjacent lane would false-trigger.

**Direction:** Determined from the sign of the vector cross-product between the
line direction and the vehicle's movement direction.  Mapped to `in` / `out`
(or custom labels) via `direction_semantics` in `lines.json`.

**Duplicate prevention:** Once a track has crossed a specific line, it is
flagged and will not fire that line again, even if the vehicle reverses.  The
flag clears only when the track is deleted (vehicle leaves the scene).

---

### 3.6 `detector/evidence.py` — Snapshot Generator

**What it does:** When a crossing event fires in `event_snapshot` or
`event_clip` mode, pulls the closest MAIN-tier (4K) frame and writes two JPEG
files:
- **Thumbnail** — cropped and padded to the vehicle bounding box
- **Full frame** — the complete 4K frame at that moment

**Coordinate scaling (critical correctness step):**

```
Detection bbox (640×640 model space)
     ↓  scale by (1920/640, 1080/640)
SUB pixel space (1920×1080)  ← stored in the event JSON
     ↓  scale by (4096/1920, 2160/1080)
MAIN pixel space (4096×2160) ← used for cropping the JPEG
```

The scale factors are read from config at runtime — not hardcoded.

**PTS matching:** MAIN runs at 5 fps and SUB at 15 fps.  The evidence manager
finds the MAIN frame whose timestamp is closest to the crossing timestamp,
within a 100 ms tolerance (`MAIN_PTS_TOLERANCE_NS`).  If no frame is within
tolerance a warning is logged and the snapshot is skipped for that event.

**File location:** Files are written to `/tmp/evt_thumb_<id>.jpg` and
`/tmp/evt_full_<id>.jpg` **before** the event JSON is sent.  The existing
`events_adapter.py` then moves (not copies) these files into
`VIOLATIONS_STORAGE_DIR`.

---

### 3.7 `detector/clip_worker.py` — Async Clip Stitcher

**What it does:** In `event_clip` mode, waits for the post-roll window to
elapse after each crossing, then stitches together the corresponding MediaMTX
recording segments into a single MP4 clip.

**Why asynchronous:** The post-roll footage (default 10 seconds after the
crossing) does not exist yet when the event fires.  The worker queues the job,
sleeps until the window has elapsed, then stitches.  This does not block the
detection loop.

**Stitching process:**
1. Find all `.ts` segment files in `ROLLING_BUFFER_DIR` that overlap the
   target window `[crossing − pre_seconds, crossing + post_seconds]`.
2. Write a ffmpeg concat list.
3. Run ffmpeg with `-c copy` (stream copy — no re-encode, no quality loss,
   very fast).
4. Write the output `.mp4` to `VIOLATIONS_STORAGE_DIR`.
5. PATCH `/api/violations/{id}` with the clip path so the REST endpoint
   stops returning 501 and serves the real file.

**Re-encode option:** Set `CLIP_REENC=1` in `system.conf` if you need
frame-accurate trim boundaries.  This uses `libx265` and is significantly
slower.  Leave at `0` unless specifically required.

---

### 3.8 `detector/event_sink.py` — Event Sender

**What it does:** Sends the crossing event JSON to `AI_EVENTS_SOCKET`
(`/tmp/ai_events.sock`), which is the existing AF_UNIX socket read by
`events_adapter.py`.

**Format:** One JSON object per line (newline-delimited).

**Auto-reconnect:** If the socket drops (e.g. `events_adapter.py` restarted),
the next `send()` call automatically reconnects.

**What happens downstream (existing infrastructure, not modified):**

```
AI_EVENTS_SOCKET
      ↓
events_adapter.py
      ├── SQLite violations.db  (persistent record)
      ├── REST API /api/violations/*  (queryable)
      ├── ONVIF ViolationDetected push  (NVR notification)
      └── Webhook fan-out  (registered subscribers)
```

The detector does **not** implement debounce.  `events_adapter.py` owns
cooldown (8 seconds for vehicle events by default) — sending every raw
detection is correct behavior.

---

### 3.9 `detector/bbox.py` — Coordinate Utilities

**What it does:** Provides the `scale_bbox()` and `pad_bbox()` functions used
everywhere a bounding box moves between coordinate spaces.

**Never hardcode scale ratios** like `4096/1920` in calling code — always use
these functions, which read dimensions from the config object at runtime.

---

### 3.10 `detector/main.py` — Main Loop

**What it does:** Ties all components together and runs the detection loop.

**Loop sequence (per frame):**
```
1. Receive 640×640 RGBA frame from frame_source (blocks until new frame)
2. Run TensorRT inference → list of detections
3. Update tracker with detections → list of confirmed tracks
4. For each confirmed track:
     a. Check all trigger lines → list of crossings (usually empty)
     b. For each crossing:
          i.  Generate snapshot (if mode requires it)
          ii. Build event JSON
          iii.Send event to AI_EVENTS_SOCKET
          iv. Queue clip job (if mode requires it)
```

**Passthrough mode:** If `lines.json` is missing or empty, steps 4a–4b are
skipped.  The detector still runs and consumes frames, but emits no events.
This is the expected state during initial site setup — clearly logged:
```
WARNING vehicle-detector: running in passthrough/log-only mode
```

**Shutdown:** `SIGTERM` (from `systemctl stop`) or `Ctrl+C` closes the frame
source and event socket cleanly.

---

### 3.11 `check_vehicle.sh` — Pre-flight Check Script

**What it does:** Runs six checks before the detector starts.  Called
automatically by the systemd unit as `ExecStartPre=`.  Can also be run
manually at any time.

**Usage:**
```bash
# Check only — report problems without fixing anything
bash /opt/jetson-vehicle/check_vehicle.sh

# Check and fix what can be fixed automatically
sudo bash /opt/jetson-vehicle/check_vehicle.sh --autofix
```

| Check | Auto-fixed? | What happens if it fails |
|---|---|---|
| TensorRT engine loads | Yes — rebuilds from ONNX | Detector won't start without a working engine |
| Storage directories writable | Yes — creates them | Snapshots and clips cannot be saved |
| ffmpeg installed | Yes if root | Clip stitching fails silently at runtime |
| MediaMTX recording configured | Yes — patches mediamtx.yml | No pre-roll footage for clips |
| Disk space for rolling buffer | No — warns only | Buffer fills up; oldest segments deleted early |
| lines.json present and valid | No — warns only | Detector starts in passthrough mode |

---

### 3.12 `systemd/vehicle-detector.service` — Service Unit

**What it does:** Manages the detector as a supervised Linux service.

Key behaviors:
- **Does not start** until `send-stream.service` and `events-adapter.service`
  are up (dependency ordering).
- **Auto-restarts** on crash after 5 seconds (up to 5 times per minute).
- **Runs pre-flight checks** automatically on every start.
- **Does NOT take down RTSP** if the detector crashes — it is a separate unit.

---

### 3.13 `detector/test_harness.py` — Offline Validator

**What it does:** Runs the complete detection → trigger → evidence pipeline
against a recorded video file instead of the live camera, with all events
captured to a file instead of sent to the real socket.

Use this to:
- Validate trigger line placement before connecting to the live camera
- Confirm that the YOLO model detects your vehicle classes correctly
- Verify that bbox scaling produces correct snapshot crops
- Get a diffable `events.json` to compare across model or config changes

See [Section 11](#11-test-harness) for usage.

---

## 4. Installation — Step by Step

Run all commands on the Jetson as the `jetson` user unless `sudo` is shown.

### Step 4.1 — Copy the detector package

```bash
sudo cp -r /path/to/traffic-camera/detector  /opt/jetson-vehicle/
sudo cp /path/to/traffic-camera/check_vehicle.sh  /opt/jetson-vehicle/
sudo chown -R jetson:jetson /opt/jetson-vehicle/detector
sudo chmod +x /opt/jetson-vehicle/check_vehicle.sh
```

### Step 4.2 — Install Python dependencies

```bash
pip3 install numpy scipy opencv-python-headless pycuda aiohttp pyyaml
```

`pycuda` requires CUDA headers — on JetPack these are pre-installed.  If the
install fails:
```bash
sudo apt install python3-dev
pip3 install pycuda --no-cache-dir
```

### Step 4.3 — Install ffmpeg

```bash
sudo apt update && sudo apt install -y ffmpeg
ffmpeg -version   # confirm installation
```

### Step 4.4 — Place your ONNX model

```bash
sudo mkdir -p /etc/jetson-vehicle
sudo cp /path/to/your/vehicle_yolo.onnx /etc/jetson-vehicle/vehicle.onnx
sudo chown jetson:jetson /etc/jetson-vehicle/vehicle.onnx
```

The `.engine` file does not need to be copied — it will be built from this
ONNX in the next step.

### Step 4.5 — Add new config keys

```bash
# Append to stream.conf (operator-tunable settings)
cat /path/to/traffic-camera/configs/stream.conf.additions \
    >> /etc/jetson-vehicle/stream.conf

# Append to system.conf (deployment-architecture settings)
cat /path/to/traffic-camera/configs/system.conf.additions \
    >> /etc/jetson-vehicle/system.conf
```

Open both files and review the new keys.  Change any defaults that don't match
your deployment (e.g. storage paths, evidence mode).

### Step 4.6 — Run pre-flight checks with autofix

This step builds the TensorRT engine, creates directories, and patches MediaMTX.
It takes several minutes the first time (engine build).

```bash
sudo bash /opt/jetson-vehicle/check_vehicle.sh --autofix
```

Expected output (all green):
```
Vehicle detector pre-flight checks (autofix=--autofix)
============================================================

=== TensorRT engine ===
  [autofix] Rebuilding engine from ONNX (this may take several minutes)...
[  OK  ] TensorRT engine rebuilt from /etc/jetson-vehicle/vehicle.onnx

=== Storage directories ===
[  OK  ] Created: /var/lib/jetson-vehicle/violations
[  OK  ] Created: /var/lib/jetson-vehicle/rolling

=== ffmpeg (clip stitching) ===
[  OK  ] ffmpeg found: /usr/bin/ffmpeg

=== MediaMTX recording (CLIP_SOURCE=local) ===
  [autofix] Patching /etc/mediamtx.yml with record settings...
[  OK  ] MediaMTX recording configured (restart mediamtx to apply)

=== Disk capacity for rolling buffer ===
[  OK  ] Disk OK: 48234 MB available, 300 MB required

=== Trigger line config ===
[ WARN ] No trigger line config at /etc/jetson-vehicle/lines.json.
         Detector will start in passthrough mode.

============================================================
Vehicle checks: PASS=5  WARN=1  FAIL=0
```

The `WARN` on trigger lines is expected at this point — you will add lines in
Step 4.7.  A `FAIL` on any other check must be resolved before proceeding.

### Step 4.7 — Set up trigger lines

See [Section 6](#6-trigger-line-setup) for the full guide.

Minimum viable lines.json to start:
```bash
sudo cp /path/to/traffic-camera/configs/lines.json \
        /etc/jetson-vehicle/lines.json
```
Edit the coordinates to match your camera's actual field of view.

### Step 4.8 — Restart MediaMTX (required for clip recording)

If you are using `EVIDENCE_MODE=event_clip`:
```bash
sudo systemctl restart mediamtx
```

### Step 4.9 — Install and start the systemd service

```bash
sudo cp /path/to/traffic-camera/systemd/vehicle-detector.service \
        /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable vehicle-detector
sudo systemctl start vehicle-detector
```

### Step 4.10 — Confirm it is running

```bash
sudo systemctl status vehicle-detector
```

Expected:
```
● vehicle-detector.service - Vehicle Trigger-Line Detector
     Loaded: loaded (/etc/systemd/system/vehicle-detector.service; enabled)
     Active: active (running) since ...
```

```bash
# Watch live logs
journalctl -u vehicle-detector -f
```

Expected startup log:
```
INFO vehicle-detector: Vehicle detector started | evidence_mode=event_snapshot | trigger_lines=1
```

---

## 5. Configuration Reference

### `stream.conf` — Operator settings (web UI tunable)

These affect what the detector outputs on each crossing event.

| Key | Values | Default | When to change |
|---|---|---|---|
| `EVIDENCE_MODE` | `event_only` / `event_snapshot` / `event_clip` | `event_snapshot` | Change per deployment requirement |
| `CLIP_PRE_SECONDS` | integer | `10` | Extend if vehicles approach slowly |
| `CLIP_POST_SECONDS` | integer | `10` | Extend to capture slow exits |

### `system.conf` — Deployment settings (hardware decisions)

These are set once per physical installation and not exposed in the web UI.

| Key | Default | When to change |
|---|---|---|
| `TRIGGER_LINES_CONFIG` | `/etc/jetson-vehicle/lines.json` | Rarely — if you move the file |
| `CLIP_SOURCE` | `local` | Set to `nvr` if the NVR can cut its own clips |
| `MAIN_ROLLING_BUFFER_SECONDS` | `120` | Increase if you need longer pre-roll; check disk space first |
| `VEHICLE_MODEL_INPUT_SIZE` | `640` | Increase to `960` for better accuracy on small/distant vehicles; reduces inference throughput |
| `ENGINE_PATH` | `/etc/jetson-vehicle/vehicle.engine` | Rarely |
| `ONNX_PATH` | `/etc/jetson-vehicle/vehicle.onnx` | When you update the model |
| `ROLLING_BUFFER_DIR` | `/var/lib/jetson-vehicle/rolling` | If you move storage to a different mount point |
| `VIOLATIONS_STORAGE_DIR` | `/var/lib/jetson-vehicle/violations` | If you move storage to a different mount point |
| `CLIP_REENC` | `0` | Set to `1` only if frame-accurate clip edges are required |

**After any change to either file:**
```bash
sudo systemctl restart vehicle-detector
```

---

## 6. Trigger Line Setup

Trigger lines tell the detector where to count vehicles and which direction is
`in` vs `out`.

### 6.1 Coordinate system

All coordinates are **normalized** — values between 0.0 and 1.0, where:
- `[0.0, 0.0]` = top-left corner of the frame
- `[1.0, 1.0]` = bottom-right corner of the frame

This means the same `lines.json` works regardless of resolution changes in
`stream.conf`.

### 6.2 lines.json structure

```json
{
  "lines": [
    {
      "id": "line_north",
      "zone": "line_north_inbound",
      "enabled": true,
      "roi": [
        [0.05, 0.10],
        [0.95, 0.10],
        [0.95, 0.90],
        [0.05, 0.90]
      ],
      "line": {
        "start": [0.05, 0.50],
        "end":   [0.95, 0.50]
      },
      "direction_semantics": {
        "positive": "in",
        "negative": "out"
      },
      "evidence_mode": null
    }
  ]
}
```

**Field descriptions:**

| Field | Required | Description |
|---|---|---|
| `id` | Yes | Unique identifier for this line. Used in event JSON `extra.line_id` |
| `zone` | No | Human-readable zone name. Appears in event JSON `zone` field. Defaults to `id` |
| `enabled` | No | `true` / `false`. Default: `true`. Set to `false` to disable without deleting |
| `roi` | Yes | List of `[x, y]` points defining the Region of Interest polygon. Vehicles outside this polygon are ignored even if they cross the line |
| `line.start` | Yes | `[x, y]` start point of the trigger line |
| `line.end` | Yes | `[x, y]` end point of the trigger line |
| `direction_semantics` | No | Maps `"positive"` and `"negative"` crossing directions to your labels. Default: positive=`in`, negative=`out` |
| `evidence_mode` | No | Override for this line only. `null` = use global `EVIDENCE_MODE` |

### 6.3 Determining coordinates from the camera image

**Method 1 — Use the web UI** (recommended): The existing web UI has a line
drawing tool that writes directly to `lines.json`.

**Method 2 — Manual calculation**: Take a screenshot from the RTSP stream:
```bash
ffmpeg -i rtsp://localhost:8554/sub -frames:v 1 /tmp/frame.jpg
```
Open the image (1920×1080).  If a vehicle lane center is at pixel (960, 540):
- Normalized x = 960 / 1920 = **0.50**
- Normalized y = 540 / 1080 = **0.50**

### 6.4 ROI polygon guidelines

The ROI should tightly bound the **lane(s) you want to count**.

```
Frame:  ┌─────────────────────────────────┐
        │     Lane 1    │    Lane 2        │
        │               │                  │
        │   ┌───────┐   │                  │
        │   │  ROI  │   │                  │
        │   │       │   │                  │
        │   │─ LINE ─   │                  │
        │   │       │   │                  │
        │   └───────┘   │                  │
        └─────────────────────────────────┘
```

If the ROI covers both lanes, vehicles in Lane 2 will also trigger the line.

### 6.5 Direction semantics

The trigger line divides the frame into two sides.  A vehicle moving from one
side to the other generates either a `positive` or `negative` crossing:

```
           LINE (from start → end)

  Side A                    Side B
  (negative crossing        (positive crossing
   = moving from B→A)        = moving from A→B)
```

Set `direction_semantics` to label these appropriately:
```json
"direction_semantics": {
  "positive": "inbound",
  "negative": "outbound"
}
```

### 6.6 Multiple lines

Add additional objects to the `"lines"` array.  Each line is independent.
A single vehicle crossing two lines in one pass fires two separate events.

```json
{
  "lines": [
    { "id": "entry_gate", "enabled": true, ... },
    { "id": "exit_gate",  "enabled": true, "evidence_mode": "event_only", ... }
  ]
}
```

### 6.7 Applying changes

`lines.json` is read once at startup.  After editing:
```bash
sudo systemctl restart vehicle-detector
```

---

## 7. Pre-Flight Checks

Run this any time you are unsure whether the system is correctly configured:

```bash
# Read-only check (no changes made)
bash /opt/jetson-vehicle/check_vehicle.sh

# Check and auto-fix infrastructure issues
sudo bash /opt/jetson-vehicle/check_vehicle.sh --autofix
```

### When to run with `--autofix`

| Situation | Command |
|---|---|
| First installation | `sudo bash check_vehicle.sh --autofix` |
| After JetPack upgrade (engine stale) | `sudo bash check_vehicle.sh --autofix` |
| After updating the ONNX model | `sudo bash check_vehicle.sh --autofix` |
| After moving storage to a new disk | `sudo bash check_vehicle.sh --autofix` |
| Routine health check | `bash check_vehicle.sh` (no autofix) |

### Reading the output

```
[  OK  ] — Check passed
[ WARN ] — Issue found but cannot be auto-fixed; human action required
[ FAIL ] — Issue found; service will not start correctly until resolved
```

A `WARN` on disk space or trigger lines does not prevent the service from
starting — but it should be resolved before the site is considered live.

---

## 8. Running in Production

### 8.1 Start the service

```bash
sudo systemctl start vehicle-detector
```

### 8.2 Stop the service

```bash
sudo systemctl stop vehicle-detector
```

Sends `SIGTERM`.  The detector finishes the current frame, closes the frame
socket and event socket cleanly, then exits.

### 8.3 Restart the service (after config change)

```bash
sudo systemctl restart vehicle-detector
```

### 8.4 Enable automatic start on boot

```bash
sudo systemctl enable vehicle-detector
```

### 8.5 Disable automatic start on boot

```bash
sudo systemctl disable vehicle-detector
```

### 8.6 Check service status

```bash
sudo systemctl status vehicle-detector
```

### 8.7 Startup sequence

When the service starts, it runs in this order:

```
1. check_vehicle.sh --autofix  (ExecStartPre)
     └─ rebuilds engine if needed, creates dirs, patches mediamtx
2. Python process starts
3. lines.json is loaded
4. Waits for AI_EVENTS_SOCKET to appear
5. Waits for FRAME_SOCKET_SUB to appear
6. GStreamer SUB pipeline starts
7. If EVIDENCE_MODE != event_only: GStreamer MAIN pipeline starts
8. TensorRT engine is loaded into GPU memory
9. Detection loop begins
```

If `send_stream.sh` is not yet running when the detector starts, the detector
waits at step 5 (polling every 1 second) until the socket appears.

### 8.8 Service dependencies

The service depends on:
- `send-stream.service` — provides the frame sockets
- `events-adapter.service` — provides the AI events socket

If either dependency is not running, the service will not start.  Check:
```bash
sudo systemctl status send-stream
sudo systemctl status events-adapter
```

---

## 9. Evidence Modes

Set `EVIDENCE_MODE` in `/etc/jetson-vehicle/stream.conf`.

### Mode: `event_only`

**Output:** Event JSON only — no media files.

**Use when:** You need vehicle counts or direction statistics but do not need
photographic evidence.  This is the lowest resource usage mode.

**MAIN tier:** Not connected.  Zero MAIN frame processing overhead.

Example event:
```json
{
  "type": "violation",
  "violation_type": "vehicle_line_crossing",
  "details": "car",
  "zone": "line_north_inbound",
  "extra": { "direction": "in", "vehicle_class": "car", "evidence_mode": "event_only" }
}
```

---

### Mode: `event_snapshot`  ← default

**Output:** Event JSON + one 4K crop (thumbnail) + one full 4K frame (image).

**Use when:** You need visual confirmation of each crossing.  Good balance of
evidence quality and storage cost.

**Storage per event:** ~500 KB (thumbnail crop) + ~3 MB (full 4K JPEG).

**Files generated:**
- `/tmp/evt_thumb_<id>.jpg` — cropped vehicle with 20% padding
- `/tmp/evt_full_<id>.jpg` — complete 4K frame

These are immediately moved to `VIOLATIONS_STORAGE_DIR` by `events_adapter.py`.

---

### Mode: `event_clip`

**Output:** Event JSON + snapshot (same as above) + 4K video clip.

**Use when:** You need full video context (vehicle approach, crossing, departure).

**Clip window:** `CLIP_PRE_SECONDS` before the crossing to `CLIP_POST_SECONDS`
after.  Default: 10 s pre + 10 s post = 20-second clip.

**Storage per event:** ~50 MB per clip at 20 Mbps (varies by scene complexity).

**Requirements:**
- MediaMTX recording must be enabled (done by `check_vehicle.sh --autofix`)
- `ROLLING_BUFFER_DIR` must have at least `MAIN_ROLLING_BUFFER_SECONDS` worth
  of space (see disk check in `check_vehicle.sh`)
- ffmpeg must be installed

**Clip availability:** The clip is not immediately available when the event
fires.  The detector waits for post-roll to elapse, then stitches the clip
asynchronously.  The REST endpoint `/api/violations/{id}/clip` will return
a pending status until the clip is ready, then serve the file.

**Retrieving a clip:**
```bash
curl http://localhost:8080/api/violations/<id>/clip -o clip.mp4
```

---

## 10. Clip Generation

This section covers `EVIDENCE_MODE=event_clip` in detail.

### 10.1 How MediaMTX segments work

When `check_vehicle.sh --autofix` patches `mediamtx.yml`, it adds:
```yaml
paths:
  main:
    record: true
    recordPath: /var/lib/jetson-vehicle/rolling/main/%Y-%m-%d_%H-%M-%S-%f.ts
    recordSegmentDuration: 4s
    recordDeleteAfter: 120s
```

MediaMTX continuously writes 4-second `.ts` segments from the MAIN RTSP stream.
Segments older than `MAIN_ROLLING_BUFFER_SECONDS` (120 s) are automatically deleted.
This is a circular buffer that costs ~300 MB of disk space continuously.

### 10.2 What the clip worker does

When a crossing event fires:
1. The clip worker records: violation ID, crossing wall-clock time, pre/post seconds.
2. It waits `CLIP_POST_SECONDS + 2` seconds (letting the trailing footage accumulate).
3. It finds all `.ts` segments overlapping `[crossing_time − 10s, crossing_time + 10s]`.
4. Runs: `ffmpeg -f concat -i list.txt -ss <offset> -t 20 -c copy output.mp4`
5. Writes the clip to `VIOLATIONS_STORAGE_DIR/clip_<id>.mp4`.
6. Updates the violation record via `PATCH /api/violations/<id>`.

### 10.3 Verifying clip generation

```bash
# Watch the clip worker log entries
journalctl -u vehicle-detector -f | grep clip

# Expected output after a crossing:
# INFO clip-worker: [clip abc123] waiting 12.0s for post-roll
# INFO clip-worker: [clip abc123] running: ffmpeg -f concat ...
# INFO clip-worker: [clip abc123] ready: /var/lib/jetson-vehicle/violations/clip_abc123.mp4
```

### 10.4 Storage isolation

The rolling buffer (`ROLLING_BUFFER_DIR`) and the violation evidence store
(`VIOLATIONS_STORAGE_DIR`) are **two separate directories** with **two separate
retention policies**:

| Directory | Managed by | Retention |
|---|---|---|
| `ROLLING_BUFFER_DIR` | MediaMTX `recordDeleteAfter` | `MAIN_ROLLING_BUFFER_SECONDS` |
| `VIOLATIONS_STORAGE_DIR` | Existing violations pipeline | Operator-configured per-violation cap |

Do not point them at the same directory or share cleanup scripts between them.

---

## 11. Test Harness

Use the test harness to validate line placement and model accuracy **before**
connecting to the live camera on a new installation.

### 11.1 What it validates

- Vehicle detection accuracy on your specific vehicle classes
- Trigger line placement — does it fire at the right position?
- Bounding box scaling — are snapshot crops correctly aligned to the vehicle?
- Direction detection — is `in` / `out` assigned correctly?
- Evidence generation — do thumbnails and full frames look correct?

### 11.2 What it does NOT validate

- Real MAIN/SUB timestamp drift (pts are synthesized from frame index)
- MediaMTX segment boundary timing for clip stitching
- Socket reconnect behavior

### 11.3 Running a test

```bash
cd /opt/jetson-vehicle

python3 -c "
from detector.test_harness import run_test
from detector.config import Config
import json, os

# Load config from environment (or set manually for testing)
cfg = Config.from_env()

# Load your lines config
with open('/etc/jetson-vehicle/lines.json') as f:
    lines = json.load(f)['lines']

# Run the test
run_test(
    video_path='/path/to/sample_video.mp4',
    lines_config=lines,
    cfg=cfg,
    output_dir='/tmp/test_output',
    declared_fps=15.0,
)
print('Done. Check /tmp/test_output/')
"
```

### 11.4 Reviewing test outputs

```
/tmp/test_output/
├── annotated.mp4   ← watch this first
├── events.json     ← check for correct crossings
└── snapshots/
    ├── evt_thumb_<id>.jpg   ← verify crop alignment
    └── evt_full_<id>.jpg    ← verify full frame
```

**`annotated.mp4`**: Play this in VLC or any MP4 player.  You will see:
- Yellow polygon = ROI boundary
- Red line = trigger line
- Green rectangles = tracked vehicles with class labels and track IDs
- Red screen flash = a crossing event fired

**`events.json`**: Each entry is the exact JSON that would have been sent to
`AI_EVENTS_SOCKET`.  Verify:
- `details` and `extra.vehicle_class` match the actual vehicle type
- `extra.direction` is correct
- `extra.line_id` matches your expected line
- `bbox` coordinates look reasonable

**`snapshots/`**: Open the thumbnail crops.  The vehicle should be centered
with a visible margin.  If the crop is offset or misaligned the trigger line
coordinates may be wrong or the model is detecting at the wrong position.

### 11.5 Acceptance criteria before going live

A clean test run means:
- All expected crossings appear in `events.json`
- No unexpected crossings (false positives from adjacent traffic)
- Snapshot crops correctly frame the vehicle
- `annotated.mp4` shows the trigger line crossing the lane at the right position

---

## 12. Monitoring and Logs

### 12.1 Real-time log stream

```bash
journalctl -u vehicle-detector -f
```

### 12.2 Log entries to watch for

| Log entry | Meaning | Action |
|---|---|---|
| `Vehicle detector started \| ... \| trigger_lines=N` | Normal startup | None |
| `running in passthrough/log-only mode` | No lines.json or it is empty | Add trigger lines |
| `Crossing: track=N class=car line=... dir=in conf=0.87` | A crossing event fired | Normal |
| `MAIN frame buffer is empty` | MAIN pipeline not started | Check `EVIDENCE_MODE` setting |
| `MAIN frame pts mismatch: ... delta=120.3ms` | MAIN frame too far from event PTS | Consider raising `FRAME_RATE_MAIN` |
| `sub pipeline error: ...` | GStreamer SUB pipeline crashed | send_stream.sh may have restarted; pipeline will auto-rebuild |
| `Events socket disconnected — reconnecting` | events_adapter.py restarted | Auto-recovers; normal during restarts |
| `[clip abc123] waiting 12.0s for post-roll` | Clip job queued | Normal for event_clip mode |
| `[clip abc123] no segments found in window` | Rolling buffer empty | MediaMTX recording may not be running |
| `ffmpeg error: ...` | Clip stitch failed | Check ffmpeg installation and segment files |

### 12.3 View recent crossings

```bash
# Query the existing REST API
curl http://localhost:8080/api/violations | python3 -m json.tool

# Filter by violation type
curl 'http://localhost:8080/api/violations?type=vehicle_line_crossing' | python3 -m json.tool
```

### 12.4 View recent log entries (not live)

```bash
# Last 100 lines
journalctl -u vehicle-detector -n 100

# Since last boot
journalctl -u vehicle-detector -b

# From a specific time
journalctl -u vehicle-detector --since "2024-01-15 14:00:00"
```

### 12.5 Check service resource usage

```bash
# CPU and memory
systemctl status vehicle-detector

# GPU usage
tegrastats

# Disk usage
df -h /var/lib/jetson-vehicle/
du -sh /var/lib/jetson-vehicle/rolling/
du -sh /var/lib/jetson-vehicle/violations/
```

---

## 13. Troubleshooting

### Problem: Service fails to start — "engine failed to load"

```
FAIL TensorRT engine failed to load: /etc/jetson-vehicle/vehicle.engine
```

**Cause:** Engine file is missing, corrupt, or was built for a different JetPack version.

**Fix:**
```bash
# Ensure ONNX is in place
ls -lh /etc/jetson-vehicle/vehicle.onnx

# Rebuild the engine
sudo bash /opt/jetson-vehicle/check_vehicle.sh --autofix

# Restart
sudo systemctl start vehicle-detector
```

---

### Problem: Service starts but stays in passthrough mode

```
WARNING vehicle-detector: running in passthrough/log-only mode
```

**Cause:** `lines.json` is missing or has no enabled lines.

**Fix:**
```bash
# Check the file
cat /etc/jetson-vehicle/lines.json

# Validate it
python3 -c "import json; d=json.load(open('/etc/jetson-vehicle/lines.json')); print(len(d['lines']), 'lines')"

# After fixing the file, restart
sudo systemctl restart vehicle-detector
```

---

### Problem: No crossings detected even though vehicles are present

Possible causes (check in order):

1. **Model not detecting vehicles** — Run the test harness with a sample video.
   If `events.json` is empty, the model is the problem (wrong ONNX, class mismatch).

2. **ROI too small** — The vehicle centroid is outside the ROI polygon.
   Check `annotated.mp4` from a test run: if bounding boxes appear outside the
   yellow ROI region, expand the ROI.

3. **Trigger line is in the wrong position** — The line does not intersect the
   vehicle path.  Adjust `line.start` and `line.end` in `lines.json`.

4. **Line in wrong direction** — The vehicle is crossing the line the other way.
   Check `annotated.mp4` for crossing flashes in the wrong direction; swap
   `positive` and `negative` in `direction_semantics`.

5. **Tracker not confirming tracks** — Vehicles appear too briefly.  Lower
   `min_hits` in `tracker.py` from 3 to 2 (edit the `MIN_HITS` constant).

---

### Problem: Snapshot crops are misaligned or offset

**Cause:** Bbox scaling bug, or MAIN and SUB have non-default resolutions that
don't match `SUB_WIDTH`/`SUB_HEIGHT`/`MAIN_WIDTH`/`MAIN_HEIGHT` in `system.conf`.

**Check:**
```bash
grep -E 'SUB_WIDTH|SUB_HEIGHT|MAIN_WIDTH|MAIN_HEIGHT' /etc/jetson-vehicle/system.conf
grep -E 'SUB_WIDTH|SUB_HEIGHT|MAIN_WIDTH|MAIN_HEIGHT' /etc/jetson-vehicle/stream.conf
```

Values must match the actual resolution configured in `send_stream.sh`.

---

### Problem: Clips are not generated / `events.json` missing `clip_path`

Check in order:

```bash
# 1. Is clip mode enabled?
grep EVIDENCE_MODE /etc/jetson-vehicle/stream.conf

# 2. Is mediamtx recording?
systemctl status mediamtx
ls -lh /var/lib/jetson-vehicle/rolling/main/

# 3. Is the clip worker running?
journalctl -u vehicle-detector | grep clip

# 4. Did ffmpeg fail?
journalctl -u vehicle-detector | grep "ffmpeg error"
```

If `/var/lib/jetson-vehicle/rolling/main/` is empty after a vehicle crossing:
```bash
# Restart mediamtx with the patched config
sudo systemctl restart mediamtx
# Wait 10 seconds, then check again
ls -lh /var/lib/jetson-vehicle/rolling/main/
```

---

### Problem: "MAIN frame pts mismatch" warnings in logs

```
WARNING MAIN frame pts mismatch: delta=210.3ms (limit 100ms)
```

**Cause:** The MAIN tier (5 fps) is not producing frames fast enough to match
crossing events from the SUB tier (15 fps).

**Fix:** Raise the MAIN frame rate in `stream.conf`:
```
FRAME_RATE_MAIN=10
```
Restart: `sudo systemctl restart vehicle-detector`

Raising MAIN rate is cheap on this architecture — it uses the existing NVMM
copy path, not an additional camera connection.

---

### Problem: Events socket keeps disconnecting

```
WARNING Events socket disconnected — reconnecting
```

**Cause:** `events_adapter.py` is restarting repeatedly.

**Fix:**
```bash
sudo systemctl status events-adapter
journalctl -u events-adapter -n 50
```

The detector auto-reconnects after each disconnect so events are not permanently
lost, but fix the upstream service to prevent event gaps.

---

### Problem: Service restarts repeatedly (crash loop)

```bash
# Check restart count
sudo systemctl status vehicle-detector

# Check the last crash reason
journalctl -u vehicle-detector -n 100 | grep -E 'ERROR|Exception|Traceback'
```

Common causes:
- TensorRT engine incompatible with current JetPack → run `--autofix`
- Frame socket path wrong → check `FRAME_SOCKET_SUB` in `system.conf`
- Python dependency missing → `pip3 install <package>`

---

## 14. Quick-Reference Cheat Sheet

```bash
# ── Service management ───────────────────────────────────────────
sudo systemctl start   vehicle-detector
sudo systemctl stop    vehicle-detector
sudo systemctl restart vehicle-detector
sudo systemctl status  vehicle-detector

# ── Logs ─────────────────────────────────────────────────────────
journalctl -u vehicle-detector -f          # live
journalctl -u vehicle-detector -n 200      # last 200 lines

# ── Pre-flight checks ────────────────────────────────────────────
bash /opt/jetson-vehicle/check_vehicle.sh              # check only
sudo bash /opt/jetson-vehicle/check_vehicle.sh --autofix  # check + fix

# ── Config files ─────────────────────────────────────────────────
sudo nano /etc/jetson-vehicle/stream.conf   # EVIDENCE_MODE, clip seconds
sudo nano /etc/jetson-vehicle/system.conf   # storage paths, CLIP_SOURCE
sudo nano /etc/jetson-vehicle/lines.json    # trigger line definitions

# ── After any config change ──────────────────────────────────────
sudo systemctl restart vehicle-detector

# ── Test harness ─────────────────────────────────────────────────
cd /opt/jetson-vehicle
python3 -c "
from detector.test_harness import run_test
from detector.config import Config
import json
cfg = Config.from_env()
lines = json.load(open('/etc/jetson-vehicle/lines.json'))['lines']
run_test('/path/to/video.mp4', lines, cfg, '/tmp/test_out')
"

# ── Query violations ─────────────────────────────────────────────
curl http://localhost:8080/api/violations | python3 -m json.tool
curl http://localhost:8080/api/violations/<id>/clip -o clip.mp4

# ── Storage usage ────────────────────────────────────────────────
du -sh /var/lib/jetson-vehicle/rolling/
du -sh /var/lib/jetson-vehicle/violations/
df -h /var/lib/jetson-vehicle/

# ── GPU health ───────────────────────────────────────────────────
tegrastats
```
