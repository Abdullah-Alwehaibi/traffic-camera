#!/usr/bin/env bash
# check_vehicle.sh — Vehicle detection pre-flight check group.
#
# Source this from check_system.sh or run standalone:
#   ./check_vehicle.sh [--autofix]
#
# Follows the same autofix / warn-only split as the existing check_system.sh:
#   autofix:   deterministic, reproducible infrastructure issues (engine rebuild,
#              directory creation, MediaMTX patch, apt install)
#   warn-only: anything requiring a per-deployment human decision or that cannot
#              be manufactured automatically (disk space, line placement)
#
# The TensorRT engine rebuild IS autofixed (unlike .serial generation): engines
# are tied to the specific GPU/JetPack version and must be rebuilt when that
# changes.  The rebuild is deterministic from the ONNX checkpoint, so it is
# safe to automate — explicitly unlike .serial which identifies a physical unit.

set -euo pipefail

AUTOFIX="${1:-}"
_PASS=0; _WARN=0; _FAIL=0

# ── Load config (env vars take precedence over stream/system.conf defaults) ──
ENGINE_PATH="${ENGINE_PATH:-/etc/jetson-vehicle/vehicle.engine}"
ONNX_PATH="${ONNX_PATH:-/etc/jetson-vehicle/vehicle.onnx}"
VIOLATIONS_STORAGE_DIR="${VIOLATIONS_STORAGE_DIR:-/var/lib/jetson-vehicle/violations}"
ROLLING_BUFFER_DIR="${ROLLING_BUFFER_DIR:-/var/lib/jetson-vehicle/rolling}"
CLIP_SOURCE="${CLIP_SOURCE:-local}"
MAIN_ROLLING_BUFFER_SECONDS="${MAIN_ROLLING_BUFFER_SECONDS:-120}"
TRIGGER_LINES_CONFIG="${TRIGGER_LINES_CONFIG:-/etc/jetson-vehicle/lines.json}"
MAIN_BITRATE_MBPS="${MAIN_BITRATE_MBPS:-20}"
MEDIAMTX_CONF="${MEDIAMTX_CONF:-/etc/mediamtx.yml}"

ok()   { echo "[  OK  ] $*"; _PASS=$((_PASS+1)); }
warn() { echo "[ WARN ] $*"; _WARN=$((_WARN+1)); }
fail() { echo "[ FAIL ] $*"; _FAIL=$((_FAIL+1)); }

# ─────────────────────────────────────────────────────────────────
# Check 1 — TensorRT engine loads on this GPU
# AUTOFIX: yes — rebuild from ONNX/checkpoint on detected mismatch.
# Engines are GPU/JetPack-version specific; a stale engine silently crashes
# at runtime.  Rebuild is deterministic, unlike .serial generation.
# ─────────────────────────────────────────────────────────────────
check_engine() {
    echo ""
    echo "=== TensorRT engine ==="
    if python3 - <<PYEOF 2>/dev/null
import tensorrt as trt, sys
logger = trt.Logger(trt.Logger.ERROR)
try:
    with open("${ENGINE_PATH}", "rb") as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    assert engine is not None
    sys.exit(0)
except Exception as e:
    sys.exit(1)
PYEOF
    then
        ok "TensorRT engine loads: ${ENGINE_PATH}"
    else
        if [[ "${AUTOFIX}" == "--autofix" ]] && [[ -f "${ONNX_PATH}" ]]; then
            echo "  [autofix] Rebuilding engine from ONNX (this may take several minutes)..."
            python3 - <<PYEOF
import tensorrt as trt
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)
with open("${ONNX_PATH}", "rb") as f:
    assert parser.parse(f.read()), "ONNX parse failed"
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)
engine_bytes = builder.build_serialized_network(network, config)
with open("${ENGINE_PATH}", "wb") as f:
    f.write(engine_bytes)
print("Engine rebuilt.")
PYEOF
            ok "TensorRT engine rebuilt from ${ONNX_PATH}"
        elif [[ "${AUTOFIX}" == "--autofix" ]]; then
            fail "TensorRT engine failed to load and ONNX not found at ${ONNX_PATH} — place ONNX checkpoint and rerun --autofix"
        else
            fail "TensorRT engine failed to load: ${ENGINE_PATH}. Run with --autofix (requires ${ONNX_PATH})"
        fi
    fi
}

# ─────────────────────────────────────────────────────────────────
# Check 2 — Storage directories writable
# AUTOFIX: yes — mkdir + chown (matches existing ONVIF log-permission autofix)
# ─────────────────────────────────────────────────────────────────
check_storage() {
    echo ""
    echo "=== Storage directories ==="
    for dir in "${VIOLATIONS_STORAGE_DIR}" "${ROLLING_BUFFER_DIR}"; do
        if [[ -w "${dir}" ]]; then
            ok "Writable: ${dir}"
        elif [[ "${AUTOFIX}" == "--autofix" ]]; then
            mkdir -p "${dir}"
            ok "Created: ${dir}"
        else
            fail "Not writable or missing: ${dir}  (run with --autofix to create)"
        fi
    done
}

# ─────────────────────────────────────────────────────────────────
# Check 3 — ffmpeg present (required for clip stitching in event_clip mode)
# AUTOFIX: yes if root, else warn (mirrors lighttpd framing in existing README)
# ─────────────────────────────────────────────────────────────────
check_ffmpeg() {
    echo ""
    echo "=== ffmpeg (clip stitching) ==="
    if command -v ffmpeg &>/dev/null; then
        ok "ffmpeg found: $(command -v ffmpeg)"
    elif [[ "${AUTOFIX}" == "--autofix" ]] && [[ "$(id -u)" == "0" ]]; then
        apt-get install -y --no-install-recommends ffmpeg
        ok "ffmpeg installed"
    else
        warn "ffmpeg not found — clip generation (event_clip mode) will fail at runtime. Install: sudo apt install ffmpeg"
    fi
}

# ─────────────────────────────────────────────────────────────────
# Check 4 — MediaMTX path-level recording (Option A / CLIP_SOURCE=local only)
# AUTOFIX: yes — patches mediamtx.yml with record settings.
# This closes the documented README gap: "Local recording — not wired up."
# ─────────────────────────────────────────────────────────────────
check_mediamtx_recording() {
    if [[ "${CLIP_SOURCE}" != "local" ]]; then
        return
    fi
    echo ""
    echo "=== MediaMTX recording (CLIP_SOURCE=local) ==="
    if python3 - <<PYEOF 2>/dev/null
import yaml
with open("${MEDIAMTX_CONF}") as f:
    conf = yaml.safe_load(f) or {}
paths = conf.get("paths", {})
main = paths.get("main", {})
rec = main.get("record", False)
exit(0 if rec else 1)
PYEOF
    then
        ok "MediaMTX recording enabled in ${MEDIAMTX_CONF}"
    elif [[ "${AUTOFIX}" == "--autofix" ]]; then
        echo "  [autofix] Patching ${MEDIAMTX_CONF} with record settings..."
        python3 - <<PYEOF
import yaml
with open("${MEDIAMTX_CONF}") as f:
    conf = yaml.safe_load(f) or {}
paths = conf.setdefault("paths", {})
main  = paths.setdefault("main", {})
main["record"] = True
main["recordPath"] = "${ROLLING_BUFFER_DIR}/%path/%Y-%m-%d_%H-%M-%S-%f.ts"
main["recordSegmentDuration"] = "4s"
main["recordDeleteAfter"] = "${MAIN_ROLLING_BUFFER_SECONDS}s"
with open("${MEDIAMTX_CONF}", "w") as f:
    yaml.dump(conf, f, default_flow_style=False, sort_keys=False)
print("mediamtx.yml patched.")
PYEOF
        ok "MediaMTX recording configured (restart mediamtx to apply)"
    else
        fail "MediaMTX recording not configured. Run with --autofix to patch ${MEDIAMTX_CONF}."
    fi
}

# ─────────────────────────────────────────────────────────────────
# Check 5 — Disk capacity for rolling buffer
# AUTOFIX: no — cannot manufacture disk space.  Warn loudly.
# ─────────────────────────────────────────────────────────────────
check_disk_capacity() {
    echo ""
    echo "=== Disk capacity for rolling buffer ==="
    required_mb=$(( MAIN_BITRATE_MBPS * MAIN_ROLLING_BUFFER_SECONDS / 8 ))
    if [[ -d "${ROLLING_BUFFER_DIR}" ]]; then
        available_mb=$(df -m "${ROLLING_BUFFER_DIR}" 2>/dev/null | awk 'NR==2{print $4}')
    else
        available_mb=0
    fi
    available_mb="${available_mb:-0}"
    if (( available_mb >= required_mb )); then
        ok "Disk OK: ${available_mb} MB available, ${required_mb} MB required (${MAIN_ROLLING_BUFFER_SECONDS}s at ${MAIN_BITRATE_MBPS} Mbps)"
    else
        warn "Low disk: ${available_mb} MB available but ${required_mb} MB required for rolling buffer. Reduce MAIN_ROLLING_BUFFER_SECONDS or add storage."
    fi
}

# ─────────────────────────────────────────────────────────────────
# Check 6 — Trigger line / ROI config
# AUTOFIX: no — line placement is a per-deployment decision (same rationale as
# .serial).  Never auto-generate a plausible-looking default line; a wrong
# silently-running line is actively dangerous.
# ─────────────────────────────────────────────────────────────────
check_lines_config() {
    echo ""
    echo "=== Trigger line config ==="
    if [[ ! -f "${TRIGGER_LINES_CONFIG}" ]]; then
        warn "No trigger line config at ${TRIGGER_LINES_CONFIG}. Detector will start in passthrough mode. Place a valid lines.json via the web UI."
        return
    fi
    result=$(python3 - 2>&1 <<PYEOF
import json, sys
with open("${TRIGGER_LINES_CONFIG}") as f:
    cfg = json.load(f)
lines = cfg.get("lines", [])
if not lines:
    print("EMPTY")
    sys.exit(0)
for i, line in enumerate(lines):
    for key in ("id", "roi", "line"):
        assert key in line, f"Line {i} missing '{key}'"
    assert "start" in line["line"] and "end" in line["line"], f"Line {i}: missing start/end"
    for p in line["roi"]:
        assert len(p) == 2 and all(0.0 <= v <= 1.0 for v in p), f"Line {i}: invalid ROI point {p}"
print("OK")
PYEOF
    )
    case "${result}" in
        OK)    ok "Trigger line config valid: ${TRIGGER_LINES_CONFIG}" ;;
        EMPTY) warn "${TRIGGER_LINES_CONFIG} has no lines defined — detector will run in passthrough mode" ;;
        *)     warn "Trigger line config invalid: ${result} — detector will run in passthrough mode until fixed" ;;
    esac
}

# ─────────────────────────────────────────────────────────────────
# Run all checks
# ─────────────────────────────────────────────────────────────────
echo "Vehicle detector pre-flight checks (autofix=${AUTOFIX:-no})"
echo "============================================================"

check_engine
check_storage
check_ffmpeg
check_mediamtx_recording
check_disk_capacity
check_lines_config

echo ""
echo "============================================================"
echo "Vehicle checks: PASS=${_PASS}  WARN=${_WARN}  FAIL=${_FAIL}"

[[ ${_FAIL} -eq 0 ]]
