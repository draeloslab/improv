"""ObjectTracker: objects (snacks) in 3D with one stable label each, next to the hand pipeline.

Fed from Generator{slot}.q_out like VideoSaver (scripts/fes_graph.py wires it when the graph has an ObjectTracker), so
ProcessorBatch3D -> SenderUDP is untouched and runs in parallel. Per step: the newest frame of every camera (the gather of
ProcessorBatch3D, align_frames for replay), ONE batched YOLO ONNX call (scripts/trt/export_yolo_onnx.py), NMS per class
(dlc_rtmpose_onnx.yolo_nms), points rescaled to the calibration size, then actors/object_track3d.ObjectTracker3D.

Graph kwargs: model_onnx, classes ({name: {role: track | anchor, score, ...object_track3d params}}), score (default
detector threshold), providers, align_frames, gather_wait_ms, config_overrides (calibration_toml, fps); num_cameras /
camera_nums come from fes_graph.
Output (q_out, if wired; VideoScreen3D.objects_in draws it): {frame_num, frame_nums {camera_num: frame},
objects {class: [{label, p3, n_views, err_px, uv}] or anchor {p3, uv} / None}, counts {class: {visible, hidden, eaten}},
events [(class, frame, label, new / stitched / hidden / eaten)] of this step},
uv = {slot: (x, y)} the 3D point projected into every camera, frame px. Saved in the run folder (objects_meta.json names the columns and codes):
  objects_3d.npy      one row per labeled object seen in a step (anchor: label -1): step, frame, class, label, x, y, z, n_views, err_px
  objects_events.npy  step, frame, class, label, event (new / stitched / hidden / eaten)
  objects_2d.npy      one row per detection: step, slot, class, x, y, score (frame px: association can be redone offline)
  objects_frame_nums.npy  per step the frame number of every slot (-1 = no frame)
"""
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml
from improv.actor import Actor

from . import cpu_affinity, frame_ring
from .chunk_log import ChunkLog
from .dlc_rtmpose_onnx import yolo_nms
from .hand_onnx import prepare_providers
from .object_track3d import ObjectTracker3D
from .processor_batch3d import ProcessorBatch3D
from .run_paths import get_logger, run_folder

logger = get_logger(__name__, "object_tracker.log")
EVENTS = ('new', 'stitched', 'hidden', 'eaten')


class ObjectTracker(Actor):
    # the same frame gathering and calibration rows as the hand pipeline
    _gather_frames = ProcessorBatch3D._gather_frames
    _gather_newest = ProcessorBatch3D._gather_newest
    _gather_aligned = ProcessorBatch3D._gather_aligned
    _gather_synced = ProcessorBatch3D._gather_synced
    _setup_calibration = ProcessorBatch3D._setup_calibration

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_cameras = kwargs.get('num_cameras', 1)
        self.camera_nums = kwargs.get('camera_nums', list(range(self.num_cameras)))
        self.model_onnx = Path(kwargs['model_onnx']).expanduser()
        self.classes = {c: dict(p or {}) for c, p in kwargs['classes'].items()}
        self.score = {c: float(p.pop('score', kwargs.get('score', 0.3))) for c, p in self.classes.items()}
        self.providers = kwargs.get('providers') or ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.align_frames = bool(kwargs.get('align_frames', False))
        self.sync_by_time = kwargs.get('sync_by_time')       # None = on when camera_config.yaml trigger is enabled
        self.gather_wait_ms = kwargs.get('gather_wait_ms')
        self.config_overrides = kwargs.get('config_overrides') or {}
        self._fbuf, self._fseen, self._last_target, self._last_pulse_time = {}, {}, -1, -1.0

    def setup(self):
        cpu_affinity.pin_actor(cpu_affinity.BACKGROUND, label="ObjectTracker")   # E-cores: the P-cores stay with the hands
        source = Path(__file__).resolve().parent.parent
        camera_params = yaml.safe_load((source / 'config' / 'camera_config.yaml').read_text())['camera_params']
        num, _, den = str(camera_params['fps']).partition('/')
        self.frame_period_s = float(den or 1) / float(num)
        if self.sync_by_time is None:
            self.sync_by_time = bool((camera_params.get('trigger') or {}).get('enabled', False))
        config = yaml.safe_load((source / 'config' / 'config.yaml').read_text()) | self.config_overrides
        fps = float(config.get('fps', 30))
        self.gather_wait_ms = float(1100.0 / fps if self.gather_wait_ms is None else self.gather_wait_ms)
        if not self.model_onnx.is_absolute():
            self.model_onnx = source / self.model_onnx
        self._getStoreInterface()
        self._setup_calibration(config, source)
        if self.cgroup is None:
            raise ValueError("ObjectTracker needs the calibration (config calibration_toml)")
        self.net = ort.InferenceSession(str(self.model_onnx),
                                        providers=prepare_providers(self.providers, self.model_onnx.parent / 'trt_cache'))
        b, h, w, _ = self.net.get_inputs()[0].shape
        self.batch, self.frame_size = int(b), (int(w), int(h))
        names = json.loads(self.model_onnx.with_suffix('.json').read_text())['names']
        self.class_id = {c: names.index(c) for c in self.classes}
        self.tracker = ObjectTracker3D(self.cgroup, self.classes, fps)
        self.out_folder = run_folder()
        self.logs = {n: ChunkLog(self.out_folder, f'objects_{n}') for n in ('3d', 'events', '2d', 'frame_nums')}
        self.step, self.t_log, self.infer_s = 0, time.perf_counter(), []
        (self.out_folder / 'objects_meta.json').write_text(json.dumps(dict(
            model_onnx=str(self.model_onnx), classes=list(self.classes), class_ids=self.class_id, params=self.classes,
            score=self.score, events=list(EVENTS), camera_nums=self.camera_nums,
            columns={'3d': 'step frame class label x y z n_views err_px', 'events': 'step frame class label event',
                     '2d': 'step slot class x y score'}), indent=1))
        logger.info(f"ObjectTracker: {self.model_onnx.name} batch {self.batch} {self.frame_size}, classes {self.class_id}, "
                    f"cameras {self.camera_nums}, calibration rows {self.calib_row}")

    def runStep(self):
        frame_ids, _, fnums, present, _ = self._gather_frames()
        if not present:
            return
        fetched = frame_ring.get_many([frame_ids[s] for s in present])
        slots = [s for s, f in zip(present, fetched) if f is not None]
        if not slots:
            return
        frames = [f for f in fetched if f is not None]
        frame = max(fnums[s] for s in slots)
        n_rows = len(self.cgroup.cameras)
        dets = {c: [np.empty((0, 3))] * n_rows for c in self.classes}
        t0 = time.perf_counter()
        detected = self._detect(frames)
        self.infer_s.append(time.perf_counter() - t0)
        for s, per_class in zip(slots, detected):
            for c, d in per_class.items():
                for x, y, sc in d:
                    self.logs['2d'].append(np.array([self.step, s, self.class_id[c], x, y, sc]))
                row = self.calib_row[s]
                if row is not None:
                    d = d.copy()
                    d[:, :2] *= np.asarray(self.calib_sizes[row], float) / self.frame_size   # into calibration pixels
                    dets[c][row] = d
        out = self.tracker.step(dets, frame)
        events = [(c, f, label, e) for c, tr in self.tracker.trackers.items() for f, label, e in tr.events]
        self._log(out, frame, fnums)
        if self.q_out is not None:
            objects = {c: (None if v is None else dict(p3=v, uv=self._uv(v))) if c in self.tracker.anchors else
                       [dict(label=t.label, p3=t.p3, n_views=len(t.views), err_px=t.err, uv=self._uv(t.p3)) for t in v]
                       for c, v in out.items()}
            counts = {c: {s: sum(t.state == s for t in tr.tracks if t.label is not None) for s in ('visible', 'hidden', 'eaten')}
                      for c, tr in self.tracker.trackers.items()}
            self.q_out.put({'frame_num': frame, 'frame_nums': {self.camera_nums[s]: int(fnums[s]) for s in slots},
                            'objects': objects, 'counts': counts, 'events': events})
        self.step += 1
        if self.step % 300 == 0:
            now = time.perf_counter()
            logger.info(f"step {self.step}: {300 / (now - self.t_log):.1f} steps/s, {len(slots)} cams, "
                        f"YOLO + NMS {1e3 * np.median(self.infer_s):.1f} ms, labels {[t.next_label for t in self.tracker.trackers.values()]}")
            self.t_log, self.infer_s = now, []

    def _uv(self, p3):
        """{slot: (x, y)}: a 3D point projected into every calibrated camera, in frame px (for display)."""
        uv = self.tracker.v.project(np.asarray(p3, float)[None])[:, 0]
        return {s: tuple(uv[r] * self.frame_size / np.asarray(self.calib_sizes[r], float))
                for s, r in enumerate(self.calib_row) if r is not None}

    def _detect(self, frames):
        """RGB frames -> per frame {class: (n, 3) box centre x, y, score} in frame px, one ONNX call per `batch` frames."""
        for f in frames:
            if f.shape[1::-1] != self.frame_size:
                raise ValueError(f"frame {f.shape[1::-1]} != the model's {self.frame_size}")
        out = []
        for s in range(0, len(frames), self.batch):
            chunk = frames[s:s + self.batch]
            raw = self.net.run(None, {'x': np.stack(chunk + [chunk[0]] * (self.batch - len(chunk)))})[0]
            for d in raw[:len(chunk)]:
                per_class = {}
                for c, k in self.class_id.items():
                    boxes, scores = yolo_nms(d[[0, 1, 2, 3, 4 + k]], self.frame_size, score=self.score[c], max_det=50)
                    per_class[c] = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2, scores])
                out.append(per_class)
        return out

    def _log(self, out, frame, fnums):
        for c, v in out.items():
            k = self.class_id[c]
            if c in self.tracker.anchors:
                if v is not None:
                    self.logs['3d'].append(np.array([self.step, frame, k, -1, *v, np.nan, np.nan]))
                continue
            for t in v:
                self.logs['3d'].append(np.array([self.step, frame, k, t.label, *t.p3, len(t.views), t.err]))
        for c, tr in self.tracker.trackers.items():
            for f, label, event in tr.events:
                self.logs['events'].append(np.array([self.step, f, self.class_id[c], label, EVENTS.index(event)]))
            tr.events.clear()
        self.logs['frame_nums'].append(np.asarray(fnums, float))

    def stop(self):
        for log in self.logs.values():
            np.save(self.out_folder / f"{log.dir.name}.npy", log.array())
            log.drop_parts()
        n = {c: t.next_label for c, t in self.tracker.trackers.items()}
        logger.info(f"ObjectTracker stopped after {self.step} steps; labels given: {n}")
