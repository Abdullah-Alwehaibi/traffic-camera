"""
TensorRT FP16 YOLO vehicle detector.

GPU/CPU optimization decisions
--------------------------------
- TensorRT FP16: roughly 2× throughput vs FP32 on Jetson Orin with negligible
  accuracy loss on detection tasks.  INT8 is not assumed — accuracy must be
  validated on your fine-tuned checkpoint before enabling.
- Pinned (page-locked) host memory: avoids an extra DMA copy on H2D transfer.
- CUDA streams: inference and H2D/D2H transfers are async, so the CPU is not
  blocked waiting for the GPU — the main loop can prepare the next batch while
  the previous one finishes.
- NMS on CPU: the post-NMS tensor is small (tens of boxes), so CUDA NMS overhead
  exceeds the compute savings at this scale.  Pure NumPy is faster here.
- Engine rebuild: if the engine file is missing or fails to deserialize (e.g.
  after a JetPack upgrade), the check_vehicle.sh autofix rebuilds from ONNX
  rather than crashing silently at runtime.

Output format assumed: YOLO v5/v8 style, shape [1, num_anchors, 5+num_classes]
where each row is [cx, cy, w, h, obj_conf, class_scores...] in model input
pixel space (0..VEHICLE_MODEL_INPUT_SIZE).
"""

import logging
from typing import List, Dict, Any

import numpy as np

log = logging.getLogger(__name__)

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401 — initialises the CUDA context
    _TRT_AVAILABLE = True
except ImportError:
    _TRT_AVAILABLE = False
    log.warning('TensorRT / PyCUDA not available — model inference will be skipped')


CLASSES = ['car', 'truck', 'bus', 'motorcycle', 'van']


def build_engine_from_onnx(onnx_path: str, engine_path: str) -> None:
    """Build a FP16 TensorRT engine from an ONNX file and write it to disk.
    Called by check_vehicle.sh --autofix when the on-disk engine is stale or
    missing — deterministic and safe to rerun."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                log.error(parser.get_error(i))
            raise RuntimeError(f'ONNX parse failed: {onnx_path}')
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    engine_bytes = builder.build_serialized_network(network, config)
    with open(engine_path, 'wb') as f:
        f.write(engine_bytes)
    log.info(f'Engine written to {engine_path}')


class _TrtBuffer:
    """Holds a matched pair of pinned host mem + device mem for one binding."""
    __slots__ = ('host', 'device', 'nbytes')

    def __init__(self, size: int, dtype):
        self.host = cuda.pagelocked_empty(size, dtype)
        self.device = cuda.mem_alloc(self.host.nbytes)
        self.nbytes = self.host.nbytes


class VehicleDetector:
    """TensorRT FP16 YOLO inference wrapper."""

    def __init__(
        self,
        engine_path: str,
        input_size: int = 640,
        conf_thresh: float = 0.50,
        nms_iou_thresh: float = 0.45,
    ):
        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.nms_iou_thresh = nms_iou_thresh

        if not _TRT_AVAILABLE:
            self._dummy = True
            return
        self._dummy = False

        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(logger)
            self._engine = runtime.deserialize_cuda_engine(f.read())
        self._ctx = self._engine.create_execution_context()
        self._stream = cuda.Stream()
        self._inputs: List[_TrtBuffer] = []
        self._outputs: List[_TrtBuffer] = []
        self._bindings: List[int] = []
        self._alloc_buffers()

    def _alloc_buffers(self) -> None:
        for binding in self._engine:
            shape = self._engine.get_binding_shape(binding)
            size = trt.volume(shape)
            dtype = trt.nptype(self._engine.get_binding_dtype(binding))
            buf = _TrtBuffer(size, dtype)
            self._bindings.append(int(buf.device))
            if self._engine.binding_is_input(binding):
                self._inputs.append(buf)
            else:
                self._outputs.append(buf)

    def infer(self, frame_rgba: np.ndarray) -> List[Dict[str, Any]]:
        """
        frame_rgba: uint8 [input_size, input_size, 4] RGBA from GStreamer appsink.
        Returns list of dicts: {bbox, confidence, class_id, class_name}
        bbox is in model pixel space (0..input_size).
        """
        if self._dummy:
            return []

        # Preprocessing: RGBA → RGB float32 CHW normalised to [0,1]
        rgb = frame_rgba[:, :, :3]  # drop alpha
        tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        np.copyto(self._inputs[0].host, tensor.ravel())

        # Async H2D → inference → D2H
        cuda.memcpy_htod_async(self._inputs[0].device, self._inputs[0].host, self._stream)
        self._ctx.execute_async_v2(bindings=self._bindings, stream_handle=self._stream.handle)
        cuda.memcpy_dtoh_async(self._outputs[0].host, self._outputs[0].device, self._stream)
        self._stream.synchronize()

        return self._postprocess(self._outputs[0].host)

    def _postprocess(self, raw: np.ndarray) -> List[Dict[str, Any]]:
        nc = len(CLASSES)
        output = raw.reshape(-1, 5 + nc)

        obj_conf = output[:, 4]
        mask = obj_conf > self.conf_thresh
        output = output[mask]
        if len(output) == 0:
            return []

        class_scores = output[:, 5:] * output[:, 4:5]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(output)), class_ids]

        mask2 = confidences > self.conf_thresh
        boxes_cxcywh = output[mask2, :4]
        confidences = confidences[mask2]
        class_ids = class_ids[mask2]

        if len(boxes_cxcywh) == 0:
            return []

        boxes_xyxy = self._cxcywh_to_xyxy(boxes_cxcywh)
        keep = self._nms(boxes_xyxy, confidences)

        return [
            {
                'bbox': boxes_xyxy[i].tolist(),
                'confidence': float(confidences[i]),
                'class_id': int(class_ids[i]),
                'class_name': CLASSES[int(class_ids[i])],
            }
            for i in keep
        ]

    @staticmethod
    def _cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
        result = np.empty_like(boxes)
        result[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        result[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        result[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        result[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
        return result

    def _nms(self, boxes: np.ndarray, scores: np.ndarray) -> List[int]:
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep: List[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)
            order = order[1:][iou <= self.nms_iou_thresh]
        return keep
