"""Single batched processor: N cameras -> one pose-estimation step -> 3D -> joint angles.

Replaces the one-Processor-per-camera design (old_rig/processor.py, still used by the 2D xPC graphs).
Four independent processes submitting to the same GPU queue each waited for the whole queue to drain,
so the earliest submitter reported the *longest* time (corr(submission phase, inference time) = -0.999).
One process handling all N cameras has no cross-process queue to wait on.

The pipeline per step is:

    frames{0..N-1}_in  ->  ONE pose-estimation step, all N cameras  (_infer)
                       ->  per-camera 2D keypoints + likelihood
                       ->  likelihood gate -> NaN
                       ->  confidence-weighted DLT (actors/triangulate.py) -> (K, 3) mm
                       ->  joint angles (bone-to-bone angle)   -> {joint: deg}
                       ->  q_out

`batch3d_backend` in config.yaml picks the pose estimator, and an engine picks how it runs:

  - "mediapipe": Google's HandLandmarker, one per camera, run concurrently on a thread pool.
      mediapipe_engine "mediapipe" -> MediaPipe's own Python wrapper (TFLite on CPU, ~34 ms / 2 cameras)
      mediapipe_engine "onnx"      -> actors/hand_onnx.py, the same two networks on onnxruntime
                                      (12.6 ms CPU, 2.4 ms TensorRT for 2 cameras)
  - "dlc": a DeepLabCut top-down model (detector + pose net), all cameras in one batch.
      dlc_engine "pytorch" -> DeepLabCut's inference runners (~26 ms / 2 cameras)
      dlc_engine "onnx"    -> actors/dlc_onnx.py on onnxruntime (~5-7 ms / 2 cameras)

Both backends produce the same per-camera (x, y, score) rows, so everything after `_infer` is shared.

Triangulation uses the aniposelib calibration with a confidence-weighted DLT (see _triangulate()).
Joint angles are the same bone-to-bone angle dlc2kinematics computes, vectorised
(see _joint_angles()).
"""

import json
import os
import faulthandler
import queue
from collections import deque
# Limit numpy/BLAS threading to avoid contention with PyTorch in multiprocessing
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import time
import traceback
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

from improv.actor import Actor
from improv.store import ObjectNotFoundError

# Only needed for triangulation. Tolerated as missing so a `triangulate: false`
# (2D-only) run works in an env without it; the actor raises in setup if 3D is
# requested and it is absent.
try:
    from aniposelib.cameras import CameraGroup
    _HAVE_3D_DEPS = True
except ImportError:
    CameraGroup = None
    _HAVE_3D_DEPS = False

# torch/deeplabcut (the "dlc" backend) and mediapipe (the "mediapipe" backend)
# are imported lazily inside _setup_dlc/_setup_mediapipe -- a machine running
# only one backend doesn't need the other's dependencies installed.

from . import cpu_affinity
from .kalmanfilter import KalmanHandSmoother
from .hand_assoc3d import HandTracker3D, glove_mask
from .held_hand3d import HeldHandTracker
from .continuity import ContinuousPose
from .kalman3d import KalmanPose3D
from .triangulate import triangulator
from .kinematic_hand import KinematicHand, mirror_model
from .run_paths import get_logger, run_folder, run_id
from .chunk_log import ChunkLog

logger = get_logger(__name__, "processor_batch3d.log")


def _onnx_result(hands, shape):
    """OnnxHandTracker output as the MediaPipe HandLandmarkerResult fields _infer_mediapipe reads
    (hand_landmarks[i][k].x/.y normalised; handedness[i][0].category_name/.score)."""
    h, w = shape[:2]
    lm = lambda x, y: SimpleNamespace(x=x / w, y=y / h)
    right = [hd['right'] >= 0.5 for hd in hands]
    return SimpleNamespace(
        hand_landmarks=[[lm(x, y) for x, y in hd['xy']] for hd in hands],
        handedness=[[SimpleNamespace(category_name='Right' if r else 'Left',
                                     score=hd['right'] if r else 1.0 - hd['right'])] for hd, r in zip(hands, right)])


# Joint angle definitions for the 21-keypoint MediaPipe hand layout
# (humanWristMP21). Each entry is (proximal, vertex, distal); the angle is
# measured AT the vertex. dlc2kinematics' convention is deviation from straight:
# a fully extended (collinear) joint reads 0 deg, a right angle reads 90 deg.
#
# Used only when the model's bodyparts match these names. Any other model falls
# back to _auto_joints(), so this actor is not hardcoded to one model.
MP21_JOINTS = {
    "THUMB_CMC":  ("WRIST", "THUMB_CMC", "THUMB_MCP"),
    "THUMB_MCP":  ("THUMB_CMC", "THUMB_MCP", "THUMB_IP"),
    "THUMB_IP":   ("THUMB_MCP", "THUMB_IP", "THUMB_TIP"),
    "INDEX_MCP":  ("WRIST", "INDEX_FINGER_MCP", "INDEX_FINGER_PIP"),
    "INDEX_PIP":  ("INDEX_FINGER_MCP", "INDEX_FINGER_PIP", "INDEX_FINGER_DIP"),
    "INDEX_DIP":  ("INDEX_FINGER_PIP", "INDEX_FINGER_DIP", "INDEX_FINGER_TIP"),
    "MIDDLE_MCP": ("WRIST", "MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP"),
    "MIDDLE_PIP": ("MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP"),
    "MIDDLE_DIP": ("MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP", "MIDDLE_FINGER_TIP"),
    "RING_MCP":   ("WRIST", "RING_FINGER_MCP", "RING_FINGER_PIP"),
    "RING_PIP":   ("RING_FINGER_MCP", "RING_FINGER_PIP", "RING_FINGER_DIP"),
    "RING_DIP":   ("RING_FINGER_PIP", "RING_FINGER_DIP", "RING_FINGER_TIP"),
    "PINKY_MCP":  ("WRIST", "PINKY_MCP", "PINKY_PIP"),
    "PINKY_PIP":  ("PINKY_MCP", "PINKY_PIP", "PINKY_DIP"),
    "PINKY_DIP":  ("PINKY_PIP", "PINKY_DIP", "PINKY_TIP"),
}

# Bones for the 3D skeleton the GUI draws. Same layout assumption as
# MP21_JOINTS; _auto_skeleton() covers everything else.
MP21_SKELETON = [
    ("WRIST", "THUMB_CMC"), ("THUMB_CMC", "THUMB_MCP"),
    ("THUMB_MCP", "THUMB_IP"), ("THUMB_IP", "THUMB_TIP"),
    ("WRIST", "INDEX_FINGER_MCP"), ("INDEX_FINGER_MCP", "INDEX_FINGER_PIP"),
    ("INDEX_FINGER_PIP", "INDEX_FINGER_DIP"), ("INDEX_FINGER_DIP", "INDEX_FINGER_TIP"),
    ("WRIST", "MIDDLE_FINGER_MCP"), ("MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP"),
    ("MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP"), ("MIDDLE_FINGER_DIP", "MIDDLE_FINGER_TIP"),
    ("WRIST", "RING_FINGER_MCP"), ("RING_FINGER_MCP", "RING_FINGER_PIP"),
    ("RING_FINGER_PIP", "RING_FINGER_DIP"), ("RING_FINGER_DIP", "RING_FINGER_TIP"),
    ("WRIST", "PINKY_MCP"), ("PINKY_MCP", "PINKY_PIP"),
    ("PINKY_PIP", "PINKY_DIP"), ("PINKY_DIP", "PINKY_TIP"),
    # palm arch, so the MCPs read as a hand rather than five loose chains
    ("INDEX_FINGER_MCP", "MIDDLE_FINGER_MCP"), ("MIDDLE_FINGER_MCP", "RING_FINGER_MCP"),
    ("RING_FINGER_MCP", "PINKY_MCP"),
]


def _auto_joints(bodyparts):
    """Fallback joint set for a model whose bodyparts aren't the MP21 layout.

    Chains consecutive bodyparts into (i-1, i, i+1) triplets. Crude, but it
    means a 4- or 5-keypoint single-finger model still produces angles instead
    of the actor refusing to start.
    """
    return {bodyparts[i]: (bodyparts[i - 1], bodyparts[i], bodyparts[i + 1])
            for i in range(1, len(bodyparts) - 1)}


def _auto_skeleton(bodyparts):
    """Fallback skeleton: chain consecutive bodyparts in list order."""
    return [(bodyparts[i], bodyparts[i + 1]) for i in range(len(bodyparts) - 1)]


# MediaPipe HandLandmarker's fixed output order (indices 0-20). The DLC hand models
# use the same 21 bodyparts (their labels were bootstrapped from MediaPipe), so
# MP21_JOINTS/MP21_SKELETON above apply unchanged to either backend.
MEDIAPIPE_LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_FINGER_MCP", "INDEX_FINGER_PIP", "INDEX_FINGER_DIP", "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP", "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP", "RING_FINGER_PIP", "RING_FINGER_DIP", "RING_FINGER_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
]


def _prefixed_hand_names(prefix):
    """MP21 landmark name -> bodypart name for a lowercase `{prefix}_wrist`,
    `{prefix}_index_mcp`... layout (the two-hand DLC models)."""
    out = {}
    for n in MEDIAPIPE_LANDMARK_NAMES:
        out[n] = prefix + "_" + n.lower().replace("_finger", "")
    return out


def _hand_layouts(bodyparts):
    """Joint/skeleton definitions for every MP21-shaped hand found in bodyparts.

    Handles the bare uppercase layout (humanWristMP21) and one or two prefixed
    hands (right_*/left_*). Joint names are prefixed with the hand when there is
    more than one. Returns (joints, skeleton), or (None, None) if nothing fits.
    """
    have = set(bodyparts)
    maps = []
    if all(n in have for n in MEDIAPIPE_LANDMARK_NAMES):
        maps.append(("", {n: n for n in MEDIAPIPE_LANDMARK_NAMES}))
    for prefix in ("right", "left"):
        m = _prefixed_hand_names(prefix)
        if all(v in have for v in m.values()):
            maps.append((prefix, m))
    if not maps:
        return None, None
    joints, skeleton = {}, []
    for prefix, m in maps:
        for jn, trip in MP21_JOINTS.items():
            key = f"{prefix}_{jn}" if prefix else jn
            joints[key] = tuple(m[t] for t in trip)
        skeleton += [(m[a], m[b]) for a, b in MP21_SKELETON]
    return joints, skeleton


class ProcessorBatch3D(Actor):
    """One actor for N cameras: pose estimation on every camera each step, then 3D keypoints and joint angles.

    Inputs: frames{i}_in for camera slot i ([store id, camera_start, frame_num, capture_time] messages).
    Output (q_out): one dict per step with joint_angles, joint_names, points_3d (K, 3) mm, points_2d
    (num_cameras, K, 3), skeleton_idx, bodyparts, camera_start (earliest camera in the step), frame_num.
    """

    def __init__(self, *args, **kwargs):
        """Graph kwargs: num_cameras, camera_nums, pred_active, triangulate, align_frames (replay),
        gather_wait_ms, max_frame_skew_ms, compute_cores, config_overrides (dict merged over config.yaml)."""
        super().__init__(*args, **kwargs)
        self.num_cameras = kwargs.get('num_cameras', 4)
        # Physical camera_num for each frames{i}_in slot, in slot order. Slot
        # index is just wiring order in the yaml and is NOT a camera identity --
        # this list is what maps a slot to the camera it actually carries, and
        # therefore to the right calibration entry.
        self.camera_nums = kwargs.get('camera_nums', list(range(self.num_cameras)))
        self.pred_active = kwargs.get('pred_active', True)
        # A camera whose frame was captured more than this many ms before the newest
        # frame in the step is left out of that step's triangulation (its 2D keypoints
        # are still shown). None = never drop. Uses the cameras' driver capture
        # timestamps, so it does nothing for a camera that sends none (e.g. Generator).
        self.max_frame_skew_ms = kwargs.get('max_frame_skew_ms', None)
        # Replay only: process the newest frame NUMBER every camera has reached,
        # instead of each camera's newest frame, so all views are the same instant
        # even when this actor can't keep up (it then skips the same frames on
        # every camera). Needs sources whose frame_num counts the same video frame
        # (actors.generator); free-running cameras' counters are not comparable.
        self.align_frames = bool(kwargs.get('align_frames', False))
        # Live, hardware-triggered cameras: a step takes the frames of ONE trigger pulse (see _gather_synced).
        # None = on when camera_config.yaml camera_params.trigger is enabled.
        self.sync_by_time = kwargs.get('sync_by_time')
        # Live cameras: how long a step waits, after its first frame, for the other cameras' frames (ms). The
        # cameras free-run up to a whole frame out of phase, so the wait must cover a
        # frame period: with 12 ms and the fast ONNX engine, steps alternated between one camera and the other (36-55%
        # of steps single-camera, so no 3D). A camera silent for 0.5 s is not waited for. 0 = take whatever arrived.
        self.gather_wait_ms = kwargs.get('gather_wait_ms')     # None = 1.1 frame periods at config `fps` (see setup)
        self.config_overrides = kwargs.get('config_overrides') or {}
        self._fbuf = {}
        self._fseen = {}     # slot -> wall time its last message arrived
        self._last_target = -1
        self._last_pulse_time = -1.0
        # P-cores to claim (default: one per camera). More helps mediapipe a little
        # (4 cams: 31.7 ms on 4 cores, 29.2 on 7); E-cores make it slower.
        self.compute_cores = kwargs.get('compute_cores', None)
        # False = 2D-only: run pose estimation and hand the per-camera keypoints
        # to the GUI, but skip calibration, triangulation and joint angles. For
        # runs without a usable calibration.
        self.triangulate = kwargs.get('triangulate', True)

    # ------------------------------------------------------------------ setup

    def setup(self):
        """Read config.yaml (+ the graph's config_overrides), pin CPU cores, build the pose estimator,
        calibration, hand association, joint definitions and the per-step logs."""
        source_folder = Path(__file__).resolve().parent.parent
        with open(source_folder / 'config' / 'camera_config.yaml') as file:
            camera_params = yaml.safe_load(file)['camera_params']
        num, _, den = str(camera_params['fps']).partition('/')
        self.frame_period_s = float(den or 1) / float(num)
        if self.sync_by_time is None:
            self.sync_by_time = bool((camera_params.get('trigger') or {}).get('enabled', False))
        with open(f'{source_folder}/config/config.yaml', 'r') as file:
            config = yaml.safe_load(file)
        # A graph can override config.yaml keys for this actor only (e.g. backend, calibration_toml,
        # hand_association), so one config.yaml serves several graphs.
        overrides = self.config_overrides or {}
        config.update(overrides)
        if overrides:
            logger.info(f"config overrides from the graph: {overrides}")
        self.config = config
        if self.gather_wait_ms is None:
            self.gather_wait_ms = 1100.0 / float(config.get('fps', 30))      # 36.7 ms at 30 fps, 18.3 ms at 60
        self.gather_wait_ms = float(self.gather_wait_ms)

        # Claim P-cores before anything spins up CUDA/TFLite helper threads (affinity is only inherited
        # by threads created afterwards). mediapipe runs one landmarker per camera on a thread pool and
        # starves on a single core (57 ms vs 32.6 ms for 4 cameras), so it gets cpu_affinity.compute_slots
        # physical P-cores; dlc is GPU-bound and gets one. The compute_cores kwarg overrides both.
        backend = config.get('batch3d_backend', 'mediapipe')
        compute_slots = int((config.get('cpu_affinity') or {}).get('compute_slots', 4))
        n_slots = min(self.num_cameras, compute_slots) if (self.pred_active and backend == 'mediapipe') else 1
        if self.compute_cores:
            n_slots = int(self.compute_cores)
        cpu_affinity.pin_actor(cpu_affinity.COMPUTE, slot=0, label="ProcessorBatch3D",
                               n_slots=n_slots)

        self._getStoreInterface()

        if not self.pred_active:
            logger.info("ProcessorBatch3D: pred_active=False, no pose estimation; forwarding frame numbers only")
            self.out_folder = run_folder()
            self._wd_file = None
            self.joint_names, self.skeleton_idx, self.bodyparts = [], [], []
            self.frame_num = 0
            self.queue_put_latencies, self.total_latencies = [], []
            return

        self.resize = config['resize']
        self.camera_prescaled = config.get('camera_prescaled', False)
        self._wd_file = None
        self.out_folder = run_folder()
        self._write_run_meta()
        L = lambda name: ChunkLog(self.out_folder, name)      # bounded memory, blocks written as the run goes
        self.kalman_on = bool(config.get('kalman_enabled', False))
        self.threshold = float(config['threshold'])
        self.assoc_errors = []
        self.det_xy, self.det_label, self.det_score = L('det_xy'), L('det_label'), L('det_score')
        self._kalman = {}
        self._kalman_cfg = dict(
            fps=config.get('fps', 30),
            lik_thresh=float(config['threshold']),
            coast_lik=0.0,
            max_coast=int(config.get('kalman_max_coast_frames', 15)),
            nderiv=int(config.get('kalman_nderiv', 1)),
            priors=tuple(config.get('kalman_priors', [1])),
            initial_var=float(config.get('kalman_initial_var', 10)),
            process_var=float(config.get('kalman_process_var', 1)),
            dlc_var=float(config.get('kalman_measurement_var', 10)))
        self.points_2d_raw_log = L('batch3d_points_2d_raw')
        # Keypoints below `threshold` are set to NaN before triangulation, so a camera that cannot see a
        # joint adds no ray for it (aniposelib needs >= 2 surviving views per keypoint). With mediapipe the
        # score is per hand, so this is a whole-hand gate. With the 2D Kalman filter on, sub-threshold
        # keypoints were already replaced by estimates (likelihood 0), so the gate must not drop them again.
        self.likelihood_threshold = -1.0 if self.kalman_on else float(config['threshold'])
        self.min_cameras = int(config.get('triangulation_min_cameras', 2))

        # ---------------- pose estimator ----------------
        self.backend = config.get('batch3d_backend', 'mediapipe')
        if self.backend == 'mediapipe':
            self._setup_mediapipe(config)
        elif self.backend == 'dlc':
            self._setup_dlc(config)
        else:
            raise ValueError(f"unknown batch3d_backend {self.backend!r}, expected "
                             f"'mediapipe' or 'dlc'")

        self.bp_index = {name: i for i, name in enumerate(self.bodyparts)}
        logger.info(f"backend={self.backend}, {self.n_keypoints} keypoints, "
                    f"bodyparts: {self.bodyparts}")

        # ---------------- calibration ----------------
        if self.triangulate:
            if not _HAVE_3D_DEPS:
                raise ImportError("aniposelib is not installed in this env "
                                  "(pip install aniposelib, or set triangulate: false)")
            self._setup_calibration(config, source_folder)
        else:
            self.cgroup = None
        self.tri_method = str(config.get('triangulation_method', 'weighted_dlt')).lower()
        self.tri_min_weight = float(config.get('triangulation_min_weight', 0.05))
        self.tri = (triangulator(self.cgroup, self.tri_method, self.tri_min_weight)
                    if self.cgroup is not None else None)
        # Reprojection check (geometric association): a keypoint's worst view is dropped while it is more than this many
        # px off and >= 3 views remain; a keypoint still off with 2 views is not reported. null = off.
        self.reproj_check_px = config.get('reprojection_check_px')
        if self.cgroup is not None:
            logger.info(f"triangulation: {self.tri_method}"
                        + (f", weights floored at {self.tri_min_weight}" if self.tri_method == 'weighted_dlt' else ""))
        else:
            logger.info("triangulate=False: 2D keypoints only, no 3D / joint angles")

        # ---------------- cross-camera hand association ----------------
        # "label": match hands across cameras by MediaPipe's handedness label
        # (old behaviour, + optional 2D Kalman). "geometric": actors/hand_assoc3d.py
        # -- a hand exists in 3D only where cameras agree geometrically.
        # 3D smoothing of the final points: "kalman" (actors/kalman3d.py: little lag, predicts short gaps, timed from
        # the real step times), "one_euro" (geometric_association.smooth + continuity, the previous chain) or "none".
        sm3 = dict(config.get('smoothing_3d') or {'method': 'one_euro'})
        self.smoothing_method = str(sm3.get('method', 'one_euro')).lower()
        self.association = str(config.get('hand_association', 'label')).lower()
        self.hand_tracker = None
        if self.association == 'geometric':
            if self.cgroup is None:
                logger.warning("hand_association: geometric needs a calibration -- falling back to label association")
                self.association = 'label'
            else:
                g = config.get('geometric_association') or {}
                # dlc: each camera's right_* / left_* blocks are two candidate hands, keypoints below `threshold` NaN
                self.dlc_min_keypoints = int(g.get('dlc_min_keypoints', 8))
                smooth = g.get('smooth', {'min_cutoff': 1.0, 'beta': 0.05}) if self.smoothing_method == 'one_euro' else False
                self.hand_tracker = HandTracker3D(
                    self.cgroup, tol_px=float(g.get('tol_px', 15.0)),
                    size_mm=tuple(g.get('hand_size_mm', [20, 200])),
                    gate_mm=float(g.get('gate_mm', 100.0)), max_miss=int(g.get('max_miss', 10)),
                    smooth=smooth if smooth else False, fps=float(config.get('fps', 30)),
                    hold_tol_px=g.get('hold_tol_px'), join_tol_px=g.get('join_tol_px'),
                    keypoint_tol_px=g.get('keypoint_tol_px'), triangulate=self.tri,
                    side_rule=self._side_rule(config))
                gl = g.get('reject_gloves') or {}
                self.glove_teal = tuple(gl['teal']) if gl.get('teal') else None
                self.glove_white = tuple(gl['white']) if gl.get('white') else None
                logger.info(f"hand association: geometric, {g}")
        self.held_tracker = None
        if self.association == 'region':
            if self.backend != 'dlc' or self.cgroup is None:
                logger.warning("hand_association: region needs the dlc backend and a calibration -- falling back to label")
                self.association = 'label'
            else:
                h = dict(config.get('held_hand') or {})
                order_cam = h.pop('order_camera', None)
                side = h.pop('side', 'left')
                order_row = None
                if order_cam is not None and order_cam in self.camera_nums:
                    order_row = self.calib_row[self.camera_nums.index(order_cam)]
                self.held_tracker = HeldHandTracker(self.cgroup, order_row=order_row, fps=float(config.get('fps', 30)), **h)
                self.held_offset = 0 if side == 'right' else 21
                logger.info(f"hand association: region (one held hand -> {side} block), {config.get('held_hand')}")
        if self.association in ('geometric', 'region') and self.kalman_on:
            logger.info("kalman_enabled ignored: geometric association smooths in 3D instead")

        # ---------------- joint angles ----------------
        self.joints, self.skeleton = _hand_layouts(self.bodyparts)
        if self.joints:
            logger.info("using the MP21 hand joint/skeleton definitions")
        else:
            self.joints = _auto_joints(self.bodyparts)
            self.skeleton = _auto_skeleton(self.bodyparts)
            logger.warning(f"bodyparts are not the MP21 hand layout; falling back to "
                           f"a consecutive-triplet joint set ({len(self.joints)} joints)")
        self.joint_names = list(self.joints)
        # Resolve names to indices once -- doing it per frame would be a dict
        # lookup per joint per frame for no reason.
        self.joint_idx = [tuple(self.bp_index[b] for b in self.joints[j])
                          for j in self.joint_names]
        self._ja = np.array(self.joint_idx, dtype=int).reshape(-1, 3)
        self.skeleton_idx = [(self.bp_index[a], self.bp_index[b])
                             for a, b in self.skeleton
                             if a in self.bp_index and b in self.bp_index]
        logger.info(f"{len(self.joint_names)} joint angles: {self.joint_names}")

        # ---------------- bookkeeping ----------------
        self.frame_num = 0
        self.frames_log = 200
        self.time_start = time.perf_counter()

        self.points_2d_log = L('batch3d_points_2d')
        self.points_3d_log = L('batch3d_points_3d')
        self.points_3d_raw_log = L('batch3d_points_3d_raw')
        cont = config.get('continuity')
        self.continuity = ContinuousPose(self.n_keypoints, **cont) if (cont and self.smoothing_method == 'one_euro') else None
        self.kalman3d = (KalmanPose3D(self.n_keypoints, **(sm3.get('kalman') or {}))
                         if self.smoothing_method == 'kalman' else None)
        logger.info(f"3D smoothing: {self.smoothing_method}"
                    + (f" {sm3.get('kalman') or {}}" if self.kalman3d else f", continuity {cont}" if self.continuity else ""))
        self.angles_log = L('batch3d_joint_angles')
        self._setup_kinematic_fit(config, source_folder)
        self.timestamps = []
        self.frame_nums_received = L('batch3d_frame_nums')
        self.frame_skew = []           # max-min frame_num across cameras, per step
        # Real time spread of the frames in each step (ms, from the cameras' capture
        # timestamps; NaN if <2 cameras stamped). Unlike frame_skew, this is not
        # affected by when each camera actor happened to start counting.
        self.time_skew_ms = []
        self.stale_cameras = []        # slots left out of triangulation by max_frame_skew_ms, per step
        self.cameras_present = []      # how many cameras contributed each step

        self.queue_wait_latencies = []
        self.store_get_latencies = []
        self.inference_latencies = []
        self.triangulate_latencies = []
        self.angle_latencies = []
        self.queue_put_latencies = []
        self.total_latencies = []

        logger.info(f"Output folder set to {self.out_folder}")
        logger.info(f"likelihood threshold {self.likelihood_threshold}, "
                    f"min cameras per keypoint {self.min_cameras}")
        logger.info("Completed setup for ProcessorBatch3D")

    def _setup_kinematic_fit(self, config, source_folder):
        """config `kinematic_fit`: fit each 21-keypoint hand block to the fixed skeleton of a hand model file
        (actors/kinematic_hand.py, built by scripts/build_hand_model.py). Off unless enabled and the model exists."""
        import json
        kf = dict(config.get('kinematic_fit') or {})
        self.kin, self.kin_rms, self.kin_ms = {}, [], []
        if not kf.get('enabled'):
            return
        path = Path(kf.get('model') or '')
        path = path if path.is_absolute() else source_folder / path
        if not path.is_file():
            logger.error(f"kinematic_fit: hand model {path} not found -- fit off (build one: scripts/build_hand_model.py)")
            return
        model = json.loads(path.read_text())
        params = dict(temporal_weight=float(kf.get('temporal_weight', 2.0)), max_rms_mm=float(kf.get('max_rms_mm', 15.0)),
                      min_keypoints=int(kf.get('min_keypoints', 8)), max_iter=int(kf.get('max_iter', 15)))
        self.kin_on_fail = str(kf.get('on_fail', 'raw')).lower()
        offsets = {'right': 0, 'left': 21} if self.n_keypoints == 42 else {'right': 0}
        for side, off in offsets.items():
            other = 'left' if side == 'right' else 'right'
            m = model.get(side) or (mirror_model(model[other]) if model.get(other) else None)
            if m is not None:
                self.kin[off] = KinematicHand(m, **params)
        logger.info(f"kinematic_fit: {path.name}, blocks {sorted(self.kin)}, {params}, on_fail {self.kin_on_fail}")

    def _kinematic(self, points_3d):
        """Replace each fitted hand block by the skeleton's closest pose; on a failed fit keep the raw points
        (on_fail: raw) or blank the hand (on_fail: nan)."""
        out = points_3d.copy()
        rms, ms = [np.nan] * 2, 0.0
        for j, (off, fit) in enumerate(sorted(self.kin.items())):
            hand, info = fit.step(points_3d[off:off + 21])
            ms += info.get('ms', 0.0)
            rms[j] = info.get('rms_mm', np.nan)
            if hand is not None:
                out[off:off + 21] = hand
            elif self.kin_on_fail == 'nan':
                out[off:off + 21] = np.nan
        self.kin_rms.append(rms); self.kin_ms.append(ms)
        return out

    def _side_rule(self, config):
        """config `hand_side`: how a tracked hand gets its right_* / left_* block. "chirality" (3D anatomy, any detector; the
        best method on 699 hand-labelled hands: hand_training/identity_eval.py), "votes" (default; MediaPipe's handedness) or
        "position": the hand further left in `camera`'s image gets the `leftmost` block, the other the other one, and a lone hand
        keeps the block it had (a new one is placed by which half of that image it is in). axis: y compares top to bottom instead
        ("leftmost" = highest). rtmpose_onnx has no handedness, so it
        uses "position" unless config says otherwise. Which block is "leftmost" depends on how that camera faces the subject."""
        hs = dict(config.get('hand_side') or {})
        mode = str(hs.get('mode') or ('position' if getattr(self, 'dlc_engine', '') == 'rtmpose_onnx' else 'votes')).lower()
        if mode == 'chirality':                   # 3D anatomy (hand_assoc3d.chirality), accumulated along each track
            rule = {'mode': 'chirality', 'clip_mm': float(hs.get('clip_mm', 20.0)),
                    'match_mm': hs.get('match_mm'), 'match_votes': float(hs.get('match_votes', 100.0)),
                    'reassign': bool(hs.get('reassign', False))}   # match_mm: hand_assoc3d._chir_conflict
            logger.info(f"hand_side: chirality of each 3D hand, summed along its track (clip {rule['clip_mm']} mm)")
            return rule
        if mode != 'position':
            return None
        cam = hs.get('camera', self.camera_nums[0])
        row = self.calib_row[self.camera_nums.index(cam)] if cam in self.camera_nums else None
        if row is None:
            logger.warning(f"hand_side: camera {cam} is not a calibrated wired camera -- falling back to handedness votes")
            return None
        size = self.calib_sizes[row]
        axis = 1 if str(hs.get('axis', 'x')).lower() == 'y' else 0
        rule = dict(row=row, axis=axis, center_x=(size[axis] / 2) if size is not None else (480.0, 360.0)[axis],
                    leftmost_side=0 if str(hs.get('leftmost', 'right')).lower() == 'right' else 1)
        logger.info(f"hand_side: position in camera {cam}'s image; the {'highest' if axis else 'leftmost'} hand is "
                    f"{'right' if rule['leftmost_side'] == 0 else 'left'}_*")
        return rule

    def _setup_mediapipe(self, config):
        """One HandLandmarker instance per camera, run concurrently.

        MediaPipe's Python Tasks API has no batched/tensor-batch call -- a
        single HandLandmarker.detect() takes one image. The concurrency trick
        that gets this to real-time is that TFLite's C++ inference releases the
        GIL, so N landmarker instances called from N threads run genuinely in
        parallel on CPU: measured 32.6 ms for 4 cameras via a ThreadPoolExecutor
        vs 138 ms calling one instance 4 times sequentially. One instance per
        camera (rather than sharing one across threads) sidesteps needing
        HandLandmarker to be thread-safe for concurrent .detect() calls on the
        same object, which is not documented as supported.
        """
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        self._mp = mp

        model_path = config['mediapipe_model_path']
        num_hands = int(config.get('mediapipe_num_hands', 1))
        # Both hands: 42 keypoints, right_* rows then left_* rows (the same
        # layout as the two-hand DLC models, so joint/skeleton setup and the GUI
        # need nothing special). Each row block is filled from the detection
        # MediaPipe labels with that handedness.
        self.mp_both_hands = bool(config.get('mediapipe_both_hands', False))
        self.mp_swap_handedness = bool(config.get('mediapipe_swap_handedness', False))
        # num_hands is how many hands MediaPipe tracks per camera, independent of the
        # 42-keypoint two-hand layout (both_hands): with geometric association a single
        # tracked hand per camera still fills either block. Not forced to >= 2 any more,
        # so num_hands: 1 really runs 1 (20 ms vs 30 ms per step for 4 cameras).
        min_conf = float(config.get('mediapipe_min_hand_detection_confidence', 0.5))
        # VIDEO mode carries a tracker between frames, so a hand found once is
        # followed instead of re-detected from scratch every frame (IMAGE mode).
        # It needs strictly increasing timestamps per landmarker (see detect_one).
        self.mp_video_mode = str(config.get('mediapipe_running_mode', 'image')).lower() == 'video'
        self._mp_ts_ms = 0
        self._mp_step_ms = max(1, int(round(1000.0 / float(config.get('fps', 30)))))
        track_conf = float(config.get('mediapipe_min_tracking_confidence', 0.5))
        presence_conf = float(config.get('mediapipe_min_hand_presence_confidence', 0.5))
        delegate_name = str(config.get('mediapipe_delegate', 'CPU')).upper()
        delegate = getattr(mp_python.BaseOptions.Delegate, delegate_name)

        # mediapipe_engine: "onnx" swaps MediaPipe's Python wrapper for actors/hand_onnx.py (the same two networks as ONNX,
        # same ROI/tracking logic): 2.5x faster per step on CPU in scripts/trt/bench_onnx_tracker.py. Everything downstream
        # (handedness routing, association, triangulation) is unchanged: the tracker returns MediaPipe-shaped results.
        self.mp_engine = str(config.get('mediapipe_engine', 'mediapipe')).lower()
        self.landmarkers = []
        if self.mp_engine == 'onnx':
            from .hand_onnx import OnnxHandTracker
            models = Path(config.get('onnx_models_dir', Path(__file__).resolve().parents[1] / 'models' / 'hand_trt')).expanduser()
            providers = config.get('onnx_providers')
            # MediaPipe's wrapper rejects junk hands (landmark presence ~0.04) that pass a 0.02 presence threshold; the
            # ONNX tracker keeps its own, higher gate (real hands score 0.96-0.99).
            presence_conf = max(presence_conf, float(config.get('onnx_min_presence', 0.5)))
            self.landmarkers = [OnnxHandTracker(models, num_hands=num_hands, det_conf=min_conf, presence_conf=presence_conf,
                                                providers=providers) for _ in range(self.num_cameras)]
            logger.info(f"mediapipe engine: onnx ({models}), providers={providers or 'CPU'}, {num_hands} hands, "
                        f"det/presence conf {min_conf}/{presence_conf}")
        for _ in range(0 if self.mp_engine == 'onnx' else self.num_cameras):
            base_options = mp_python.BaseOptions(model_asset_path=model_path, delegate=delegate)
            options = mp_vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=(mp_vision.RunningMode.VIDEO if self.mp_video_mode
                              else mp_vision.RunningMode.IMAGE),
                num_hands=num_hands,
                min_hand_detection_confidence=min_conf,
                min_hand_presence_confidence=presence_conf,
                min_tracking_confidence=track_conf,
            )
            self.landmarkers.append(mp_vision.HandLandmarker.create_from_options(options))

        self.mp_executor = ThreadPoolExecutor(max_workers=self.num_cameras,
                                              thread_name_prefix="mediapipe")
        if self.mp_both_hands:
            self.bodyparts = ([_prefixed_hand_names("right")[n] for n in MEDIAPIPE_LANDMARK_NAMES]
                              + [_prefixed_hand_names("left")[n] for n in MEDIAPIPE_LANDMARK_NAMES])
        else:
            self.bodyparts = list(MEDIAPIPE_LANDMARK_NAMES)
        self.n_keypoints = len(self.bodyparts)
        logger.info(f"mediapipe: both_hands={self.mp_both_hands}, "
                    f"swap_handedness={self.mp_swap_handedness}, mediapipe: {model_path}, delegate={delegate_name}, "
                    f"{self.num_cameras} landmarker instances, min_hand_detection_confidence={min_conf}")

    def _setup_dlc(self, config):
        """One DLC model, batched across all cameras in a single forward pass.

        batch_size == num_cameras is the whole point: inference() fills a batch
        and only flushes when it is full, so anything smaller would split one
        step's frames across several forward passes.
        """
        # dlc_engine: "onnx" runs the same detector + pose net through actors/dlc_onnx.py (onnxruntime, no torch/deeplabcut at run
        # time): 5.2 ms vs 25.9 ms per 2-camera step in scripts/trt/validate_dlc_onnx.py, keypoints within 0.03 px (median) of DLC's.
        # Needs models/dlc_trt/*.onnx from scripts/trt/export_dlc_onnx.py, exported for the live frame size (dlc_onnx_frame_size).
        self.dlc_engine = str(config.get('dlc_engine', 'pytorch')).lower()
        # dlc_engine: "rtmpose_onnx" is a one-hand-per-crop DLC model (SSDLite + RTMPose-m, 21 keypoints per hand,
        # chirality-free): up to dlc_rtmpose_max_hands boxes per camera, each a hand candidate for the geometric association (the
        # same route MediaPipe's hands take). Needs models/dlc_rtmpose from scripts/trt/export_dlc_rtmpose_onnx.py.
        if self.dlc_engine == 'rtmpose_onnx':
            from .dlc_rtmpose_onnx import RTMPoseHands
            models = Path(config.get('dlc_rtmpose_models_dir') or Path(__file__).resolve().parents[1] / 'models' / 'dlc_rtmpose').expanduser()
            fs = config.get('dlc_onnx_frame_size')
            self.rtm = RTMPoseHands(models, frame_size=tuple(fs) if fs else None, det_providers=config.get('dlc_onnx_det_providers'),
                                    pose_providers=config.get('dlc_onnx_pose_providers'), det_score=float(config.get('dlc_rtmpose_det_score', 0.3)),
                                    max_hands=int(config.get('dlc_rtmpose_max_hands', 2)),
                                    pad_batch=int(config.get('dlc_rtmpose_max_hands', 2)) * self.num_cameras,
                                    track=bool(config.get('dlc_rtmpose_track', True)),
                                    redetect_every=int(config.get('dlc_rtmpose_redetect_every', 15)),
                                    refresh_every=int(config.get('dlc_rtmpose_refresh_every', 0)),
                                    track_pad=float(config.get('dlc_rtmpose_track_pad', 0.1)),
                                    min_keypoints=int((config.get('geometric_association') or {}).get('dlc_min_keypoints', 8)),
                                    min_likelihood=float(config.get('dlc_rtmpose_keypoint_min_likelihood', 0.3)),
                                    detector_onnx=config.get('dlc_rtmpose_detector_onnx'))   # YOLO11 box detector instead of SSDLite
            self.rtm_min_lik = float(config.get('dlc_rtmpose_keypoint_min_likelihood', 0.3))
            # Detector box score a hand needs to enter the geometric association. Not `threshold` (0.7, a per-hand score
            # for MediaPipe), which would cut hands this model reports at 0.35-0.54 on a new subject; the geometry (reprojection agreement across cameras) is the real filter, so by default the box score only has to
            # clear the detector gate dlc_rtmpose_det_score.
            self.hand_gate = float(config.get('dlc_rtmpose_hand_score') or self.rtm.det_score)
            self.bodyparts = ([_prefixed_hand_names("right")[n] for n in MEDIAPIPE_LANDMARK_NAMES]
                              + [_prefixed_hand_names("left")[n] for n in MEDIAPIPE_LANDMARK_NAMES])
            self.n_keypoints = len(self.bodyparts)
            self.pose_runner = self.detector_runner = None
            logger.info(f"dlc engine: rtmpose_onnx ({models}; {self.rtm.meta['pose_snapshot']} + {self.rtm.meta['detector_snapshot']}), "
                        f"det_score {self.rtm.det_score}, max_hands {self.rtm.max_hands}, keypoint likelihood >= {self.rtm_min_lik}, "
                        f"tracking {'on (redetect every %d, refresh every %d, pad %.2f)' % (self.rtm.redetect_every, self.rtm.refresh_every, self.rtm.track_pad) if self.rtm.track else 'off'}, "
                        f"detector {'YOLO ' + str(config.get('dlc_rtmpose_detector_onnx')) + ' x%d' % self.rtm.det_batch if self.rtm.yolo is not None else 'batched x%d' % self.rtm.det_batch if self.rtm.det_b is not None else 'one frame per call'}")
            return
        if self.dlc_engine == 'onnx':
            import yaml as _yaml
            from .dlc_onnx import DlcOnnxTopDown
            train_dir = Path(config['batch3d_model_path'])
            with open(train_dir / 'pytorch_config.yaml') as f:
                self.bodyparts = list(_yaml.safe_load(f)['metadata']['bodyparts'])
            self.n_keypoints = len(self.bodyparts)
            models = Path(config.get('dlc_onnx_models_dir', Path(__file__).resolve().parents[1] / 'models' / 'dlc_trt')).expanduser()
            self.dlc_onnx = DlcOnnxTopDown(models, frame_size=tuple(config.get('dlc_onnx_frame_size', [960, 720])),
                                           det_providers=config.get('dlc_onnx_det_providers'), pose_providers=config.get('dlc_onnx_pose_providers'))
            self.pose_runner = self.detector_runner = None
            logger.info(f"dlc engine: onnx ({models}), {self.n_keypoints} keypoints")
            return
        import torch
        from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict
        from deeplabcut.pose_estimation_pytorch.apis.utils import get_inference_runners
        torch.set_num_threads(1)

        train_dir = Path(config['batch3d_model_path'])
        snapshot_path = train_dir / config['batch3d_model_snapshot']
        # Top-down models (method: td) need their detector to find the crop the
        # pose net runs on; bottom-up models leave batch3d_detector_snapshot unset.
        det_snap = config.get('batch3d_detector_snapshot')
        detector_path = train_dir / det_snap if det_snap else None
        model_cfg = read_config_as_dict(train_dir / "pytorch_config.yaml")

        # PAF -> HeatmapPredictor override, same as processor.py. These models
        # are single-animal, so PAF's grouping step has no job to do and is the
        # sole source of blanked-out (NaN) keypoints; HeatmapPredictor argmaxes
        # per bodypart and always returns a coordinate + score. Critically for
        # 3D: a NaN here is indistinguishable from "below threshold" downstream,
        # so PAF would silently starve the triangulation.
        if config.get('single_animal_predictor', True):
            try:
                head_cfg = model_cfg['model']['heads']['bodypart']
                old_pred = head_cfg.get('predictor', {})
                if old_pred.get('type') != 'HeatmapPredictor':
                    locref_std = old_pred.get('locref_stdev', old_pred.get('locref_std', 7.2801))
                    head_cfg['predictor'] = {
                        'type': 'HeatmapPredictor',
                        'apply_sigmoid': old_pred.get('apply_sigmoid', True),
                        'clip_scores': old_pred.get('clip_scores', False),
                        'location_refinement': True,
                        'locref_std': locref_std,
                    }
                    logger.info(f"predictor {old_pred.get('type')} -> HeatmapPredictor")
            except (KeyError, TypeError) as e:
                logger.warning(f"could not override predictor ({e}); keeping the model's own")

        # Configs written by a newer DLC carry unset (null) detector options the
        # installed one does not know (SSDLite has no `variant` here) -- drop
        # them so the constructor falls back to its own defaults.
        det_model = (model_cfg.get('detector') or {}).get('model')
        if isinstance(det_model, dict):
            for k in [k for k, v in det_model.items() if v is None]:
                del det_model[k]

        self.bodyparts = list(model_cfg['metadata']['bodyparts'])
        self.n_keypoints = len(self.bodyparts)

        self.pose_runner, self.detector_runner = get_inference_runners(
            model_config=model_cfg,
            snapshot_path=snapshot_path,
            max_individuals=1,
            batch_size=self.num_cameras,
            detector_batch_size=self.num_cameras if detector_path else 1,
            detector_path=detector_path,
        )
        logger.info(f"dlc model {train_dir.name} / {config['batch3d_model_snapshot']}, "
                    f"batch_size={self.num_cameras}")

    def _setup_calibration(self, config, source_folder):
        """Load the anipose calibration and work out which row is which camera.

        The toml stores cameras by *name* (cam0, cam2, ...), and the order they
        appear in is the order aniposelib expects points in. A run can wire
        cameras the calibration does not contain (e.g. today's calibration only
        solved cam0+cam2) -- those slots are still processed for 2D but simply
        never contribute a ray, which is why self.calib_row can hold None.
        """
        self.cgroup = None
        self.calib_row = [None] * self.num_cameras
        # Set here, not only on the success path: every early return below would
        # otherwise leave the attribute undefined.
        self.calib_sizes = [None] * self.num_cameras
        self._scale_logged = set()

        toml_path = config.get('calibration_toml')
        if not toml_path:
            logger.error("no `calibration_toml` in config.yaml -- 3D output will be all-NaN")
            return

        toml_path = Path(toml_path)
        if not toml_path.is_absolute():
            toml_path = source_folder / toml_path
        if not toml_path.exists():
            logger.error(f"calibration file {toml_path} not found -- 3D output will be all-NaN")
            return

        try:
            self.cgroup = CameraGroup.load(str(toml_path))
        except Exception as e:
            logger.error(f"could not load calibration {toml_path}: {e}")
            return

        calib_names = list(self.cgroup.get_names())
        # camera_num -> name in the toml. Defaults to "cam{N}"; overridable for a
        # calibration that uses other names (top, back_left, ...).
        name_map = config.get('calibration_camera_names') or {}
        for slot, cam_num in enumerate(self.camera_nums):
            name = str(name_map.get(cam_num, f"cam{cam_num}"))
            if name in calib_names:
                self.calib_row[slot] = calib_names.index(name)
            else:
                logger.warning(f"camera_num {cam_num} (slot {slot}) maps to calibration "
                               f"name {name!r}, which is not in {calib_names} -- this "
                               f"camera will not contribute to triangulation")

        n_linked = sum(r is not None for r in self.calib_row)
        logger.info(f"calibration {toml_path.name}: cameras {calib_names}; "
                    f"{n_linked}/{self.num_cameras} wired cameras are calibrated")
        if n_linked < 2:
            logger.error(f"only {n_linked} calibrated camera(s) among the wired ones -- "
                         f"triangulation needs at least 2 and will return all-NaN")

        # Each camera was calibrated at the frame size stored in the toml; live 2D points are rescaled
        # into it per camera from the actual frame size (see _run_step).
        self.calib_sizes = [cam.get_size() for cam in self.cgroup.cameras]

    def _write_run_meta(self):
        """run_meta.json in the run folder: the run id (also sent in every UDP packet) and the cameras in slot order, the column
        order of batch3d_frame_nums, with the camera_num, name and serial of each. Written at setup so it survives a crash."""
        with open(Path(__file__).resolve().parent.parent / 'config' / 'camera_config.yaml') as f:
            active = yaml.safe_load(f)['active_cameras']
        cameras = [{'slot': slot, 'camera_num': num, 'name': active[num]['camera']['name'],
                    'serial_id': active[num]['camera']['serial_id']} for slot, num in enumerate(self.camera_nums)]
        with open(self.out_folder / 'run_meta.json', 'w') as f:
            json.dump({'run_id': run_id(), 'setup_wall_time': time.time(), 'cameras': cameras}, f, indent=1)

    # ------------------------------------------------------------------- step

    def _gather_frames(self):
        """One frame per camera for this step: (frame_ids, starts, frame_nums, present_slots, capture_times)."""
        if self.align_frames:
            return self._gather_aligned()
        if self.sync_by_time:
            return self._gather_synced()
        return self._gather_newest()

    def _gather_aligned(self):
        """align_frames: buffer every camera's messages and return, for each, the
        frame whose frame_num is the newest one ALL cameras have reached."""
        from collections import deque
        frame_ids = [None] * self.num_cameras
        starts = [None] * self.num_cameras
        fnums = [-1] * self.num_cameras
        caps = [None] * self.num_cameras
        wired = []
        for slot in range(self.num_cameras):
            link = self.links.get(f"frames{slot}_in")
            if link is None:
                continue
            wired.append(slot)
            buf = self._fbuf.setdefault(slot, deque(maxlen=60))
            got = 0
            if not buf or buf[-1][2] <= self._last_target:
                try:
                    buf.append(link.get(timeout=0.002)); got += 1
                except Exception:
                    pass
            while True:
                try:
                    buf.append(link.get_nowait()); got += 1
                except Exception:
                    break
            if got:
                self._fseen[slot] = time.time()
        live = [s for s in wired if self._fbuf.get(s)]
        if not live:
            return frame_ids, starts, fnums, [], caps
        # Wait for every camera that is still sending: a camera whose next frame just hasn't
        # arrived yet must not be skipped (when this actor is faster than the cameras that
        # happens every few steps). Only a camera silent for > 0.5 s is left out.
        now = time.time()
        sending = [s for s in wired if now - self._fseen.get(s, -1e9) < 0.5]
        if getattr(self, '_align_started', False) and any(
                not self._fbuf.get(s) or self._fbuf[s][-1][2] <= self._last_target for s in sending):
            return frame_ids, starts, fnums, [], caps
        live = [s for s in sending if self._fbuf.get(s)]
        # Start only once every wired camera has produced a frame -- or 2 s after
        # the first one did, so a dead source can't block the others forever.
        if not hasattr(self, '_align_t0'):
            self._align_t0 = time.time()
            self._align_started = False
        if not self._align_started:
            if len(live) < len(wired) and time.time() - self._align_t0 < 2.0:
                return frame_ids, starts, fnums, [], caps
            self._align_started = True
            if len(live) < len(wired):
                logger.warning(f"align_frames: slots {sorted(set(wired) - set(live))} produced "
                               f"nothing in 2 s -- continuing without them")
        target = min(self._fbuf[s][-1][2] for s in live)
        if target <= self._last_target:
            return frame_ids, starts, fnums, [], caps       # nothing new on every camera yet
        self._last_target = target
        for slot in live:
            buf = self._fbuf[slot]
            # only the exact frame: a camera that skipped it sits this step out
            # rather than contributing a view from a different instant
            best = next((m for m in buf if m[2] == target), None)
            while buf and buf[0][2] <= target:
                buf.popleft()
            if best is None:
                continue
            frame_ids[slot], starts[slot], fnums[slot] = best[:3]
            if len(best) >= 4:
                caps[slot] = best[3]
        present = [i for i, fid in enumerate(frame_ids) if fid is not None]
        return frame_ids, starts, fnums, present, caps

    def _gather_synced(self):
        """Hardware-triggered cameras: for each, the frame of the newest trigger pulse that every sending camera has
        delivered. Capture times are the camera clocks moved onto the host clock (actors/TIS.py), so one pulse's frames
        lie within a fraction of a period of each other. A camera that lost that pulse sits the step out rather than
        contributing another instant; one silent for 0.5 s is not waited for."""
        frame_ids = [None] * self.num_cameras
        starts = [None] * self.num_cameras
        fnums = [-1] * self.num_cameras
        caps = [None] * self.num_cameras
        wired = [(s, self.links[f"frames{s}_in"]) for s in range(self.num_cameras) if f"frames{s}_in" in self.links]
        half = 0.5 * self.frame_period_s

        def drain():
            for slot, link in wired:
                while True:
                    try:
                        msg = link.get_nowait()
                    except queue.Empty:
                        break
                    if len(msg) >= 4 and msg[3] is not None and np.isfinite(msg[3]):
                        self._fbuf.setdefault(slot, deque(maxlen=60)).append(msg)
                        self._fseen[slot] = time.time()

        deadline = time.perf_counter() + max(self.gather_wait_ms, 5.0) / 1e3
        while True:
            drain()
            now = time.time()
            sending = [s for s, _ in wired if self._fbuf.get(s) and now - self._fseen[s] < 0.5]
            target = min((self._fbuf[s][-1][3] for s in sending), default=None)
            if target is not None and target > self._last_pulse_time + half:
                break
            if time.perf_counter() >= deadline:
                return frame_ids, starts, fnums, [], caps     # no pulse that is new on every camera yet
            time.sleep(0.001)
        self._last_pulse_time = target
        for slot in sending:
            buf = self._fbuf[slot]
            best = min(buf, key=lambda m: abs(m[3] - target))
            while buf and buf[0][3] <= target + half:
                buf.popleft()
            if abs(best[3] - target) < half:
                frame_ids[slot], starts[slot], fnums[slot], caps[slot] = best[:4]
        present = [i for i, fid in enumerate(frame_ids) if fid is not None]
        return frame_ids, starts, fnums, present, caps

    def _gather_newest(self):
        """Take the newest frame from every camera slot.

        Each slot is drained to its most recent message: a stale frame is worse
        than a missing one here, because all N frames are triangulated as if
        they were simultaneous. Returns (frames, meta, present) where `present`
        marks the slots that actually produced a frame this step.
        """
        frame_ids = [None] * self.num_cameras
        starts = [None] * self.num_cameras
        fnums = [-1] * self.num_cameras
        caps = [None] * self.num_cameras     # wall-clock capture time (driver timestamp), if the camera sent one

        # Drain every camera without waiting. If none had a frame, sleep once (5 ms) and look again. Then, so
        # one step holds ALL the cameras and not whichever arrived first (a 1-camera step cannot triangulate),
        # wait up to gather_wait_ms more for the cameras that were sending a moment ago. A camera silent for
        # 0.5 s does not hold the step up.
        wired = [(slot, self.links[f"frames{slot}_in"]) for slot in range(self.num_cameras)
                 if f"frames{slot}_in" in self.links]
        newest = {}

        def drain():
            """Empty every camera queue, keeping only the newest message per camera."""
            for slot, link in wired:
                while True:
                    try:
                        newest[slot] = link.get_nowait()
                    except Exception:
                        break
                    self._fseen[slot] = time.time()

        drain()
        if not newest:
            time.sleep(0.005)
            drain()
        if newest and self.gather_wait_ms > 0:
            deadline = time.perf_counter() + self.gather_wait_ms / 1e3
            now = time.time()
            expect = {s for s, _ in wired if now - self._fseen.get(s, -1e9) < 0.5}
            while not expect <= newest.keys() and time.perf_counter() < deadline:
                time.sleep(0.001)
                drain()
        for slot, msg in newest.items():
            if len(msg) >= 3:
                frame_ids[slot], starts[slot], fnums[slot] = msg[:3]
                if len(msg) >= 4: caps[slot] = msg[3]
            elif len(msg) == 2:
                frame_ids[slot], starts[slot] = msg

        present = [i for i, fid in enumerate(frame_ids) if fid is not None]
        return frame_ids, starts, fnums, present, caps

    def runStep(self):
        """improv's per-step hook: one processing step under a hang watchdog.

        If a step takes > 10 s (a hang, not a slow frame) every thread's stack is dumped to
        logs/batch3d_watchdog.log so the stall can be located.
        """
        if self._wd_file is None:
            self._wd_file = open(self.out_folder / "logs" / "batch3d_watchdog.log", "a")
        faulthandler.dump_traceback_later(10, repeat=True, file=self._wd_file)
        try:
            self._run_step()
        finally:
            faulthandler.cancel_dump_traceback_later()

    def _run_step(self):
        """Gather -> store get -> pose estimation -> (association) -> triangulation -> _finish_step."""
        if not self.pred_active:
            # frame-number passthrough: same message as triangulate=False, with no keypoints or angles
            step_start = time.perf_counter()
            _, starts, fnums, present, _ = self._gather_frames()
            if present:
                self._emit(None, {}, starts, fnums, present, None, step_start)
            return

        step_start = time.perf_counter()

        # --- 1. one newest frame per camera ---
        t0 = time.perf_counter()
        frame_ids, starts, fnums, present, caps = self._gather_frames()
        self.queue_wait_latencies.append(time.perf_counter() - t0)

        if not present:
            return

        # --- 2. pull the frames out of the store ---
        t0 = time.perf_counter()
        # One MGET for every present camera instead of a GET per camera. Results
        # come back aligned with "present"; a missing camera is None and is
        # skipped on its own without dropping the rest of the batch.
        frames = {}
        try:
            fetched = self.client.get_many([frame_ids[slot] for slot in present])
        except Exception as e:
            logger.error(f"slots {present}: store get_many failed: {e}")
            fetched = [None] * len(present)
        for slot, frame in zip(present, fetched):
            if frame is None:
                logger.debug(f"slot {slot}: frame gone from store, skipping this camera")
                continue
            try:
                if not (isinstance(frame, np.ndarray) and frame.ndim == 3):
                    frame = cv2.imdecode(frame, cv2.IMREAD_COLOR)
                if not self.camera_prescaled:
                    frame = cv2.resize(
                        frame,
                        (int(frame.shape[1] * self.resize), int(frame.shape[0] * self.resize)))
                frames[slot] = frame
            except Exception as e:
                logger.error(f"slot {slot}: frame decode/resize failed: {e}")
        self.store_get_latencies.append(time.perf_counter() - t0)

        if not frames:
            return

        batch_slots = sorted(frames)
        self.frame_num += 1
        self.timestamps.append(time.time())
        self.frame_nums_received.append([fnums[s] for s in batch_slots] + [-1] * (self.num_cameras - len(batch_slots)))
        self.cameras_present.append(len(batch_slots))

        # The cameras free-run, so "the same step" is not "the same instant".
        # Record the spread so a run can be judged after the fact -- at 30 fps a
        # skew of 1 frame is 33 ms, which is ~8 mm of 3D error on a fingertip
        # moving 0.25 m/s. This is the number that justifies hardware sync.
        valid_fnums = [fnums[s] for s in batch_slots if fnums[s] >= 0]
        self.frame_skew.append(max(valid_fnums) - min(valid_fnums) if len(valid_fnums) > 1 else 0)

        stamped = {s: caps[s] for s in batch_slots if caps[s] is not None and np.isfinite(caps[s])}
        self.time_skew_ms.append((max(stamped.values()) - min(stamped.values())) * 1e3
                                 if len(stamped) > 1 else float('nan'))
        stale = set()
        if self.max_frame_skew_ms is not None and len(stamped) > 1:
            newest = max(stamped.values())
            stale = {s for s, t in stamped.items() if (newest - t) * 1e3 > self.max_frame_skew_ms}
        self.stale_cameras.append(sorted(stale))

        # --- 3. pose estimation: N cameras through ONE model, ONE step ---
        # DLC: a literal batched tensor forward pass. mediapipe: N landmarker
        # instances run concurrently on a thread pool (see _infer_mediapipe) --
        # its Python API has no tensor-batch call, so this is the closest
        # equivalent. Either way, exactly one q_in-to-q_out step per output.
        t0 = time.perf_counter()
        try:
            raw_2d = self._infer(frames, batch_slots)
        except Exception as e:
            logger.error(f"inference failed: {e}")
            logger.error(traceback.format_exc())
            self.inference_latencies.append(time.perf_counter() - t0)
            return
        self.inference_latencies.append(time.perf_counter() - t0)

        if not self.triangulate:
            self.points_2d_log.append(raw_2d)
            self._emit(None, {}, starts, fnums, batch_slots, raw_2d, step_start)
            return

        if self.association in ('geometric', 'region'):
            t0 = time.perf_counter()
            if self.association == 'geometric':
                points_3d, raw_2d = self._geometric_3d(frames, batch_slots, stale, raw_2d)
            else:
                points_3d, raw_2d = self._region_3d(raw_2d, frames, batch_slots, stale)
            self.triangulate_latencies.append(time.perf_counter() - t0)
            self._finish_step(points_3d, raw_2d, starts, fnums, batch_slots, step_start)
            return

        # --- 4. per-camera 2D keypoints, in calibration camera order ---
        # points_2d rows are indexed by the CALIBRATION's camera order, not by
        # wiring slot; anything the calibration doesn't know about stays NaN and
        # is thus ignored by triangulate().
        n_calib = len(self.cgroup.cameras) if self.cgroup is not None else 0
        points_2d = np.full((max(n_calib, 1), self.n_keypoints, 2), np.nan)
        weights = np.zeros((max(n_calib, 1), self.n_keypoints))

        for slot in batch_slots:
            row = self.calib_row[slot]
            if row is None or self.cgroup is None or slot in stale:
                continue

            pred = raw_2d[slot]
            xy = pred[:, :2].copy()
            lik = pred[:, 2]
            # The likelihood gate. -1/-2 are DLC's "no detection" sentinels and
            # are not coordinates; NaN is already unusable. Everything else is
            # kept only if the model is confident enough about it. (mediapipe:
            # `lik` is the same handedness score repeated across all 21 rows --
            # see _infer_mediapipe -- so this gate is whole-hand there, not
            # per-keypoint.)
            bad = (~np.isfinite(xy).all(axis=1)) | (lik < self.likelihood_threshold) \
                  | (xy[:, 0] < -1.5) | (xy[:, 1] < -1.5)
            xy[bad] = np.nan
            size = self.calib_sizes[row]
            fh, fw = frames[slot].shape[:2]
            if size is not None and (abs(size[0] - fw) > 1 or abs(size[1] - fh) > 1):
                if (slot, fw, fh) not in self._scale_logged:
                    self._scale_logged.add((slot, fw, fh))
                    logger.info(f"slot {slot}: {fw}x{fh} frames, calibration {size[0]}x{size[1]} -- rescaling")
                xy[:, 0] *= size[0] / fw
                xy[:, 1] *= size[1] / fh
            points_2d[row] = xy
            weights[row] = np.where(bad, 0.0, np.nan_to_num(lik, nan=0.0))

        # --- 5. triangulate ---
        t0 = time.perf_counter()
        points_3d = self._triangulate(points_2d, weights)
        self.triangulate_latencies.append(time.perf_counter() - t0)

        self._finish_step(points_3d, raw_2d, starts, fnums, batch_slots, step_start)

    def _dlc_dets(self, raw_2d, batch_slots):
        """dlc backend: slot -> [(xy (21, 2) frame px, label 0/1, score, weights (21,))], one candidate hand per
        right_*/left_* block. Keypoints below `threshold` are NaN; a block needs dlc_min_keypoints of them.
        score = median likelihood of the kept keypoints, weights = their likelihoods."""
        out = {}
        for slot in batch_slots:
            dets = []
            for side in (0, 1):
                blk = raw_2d[slot, side * 21:side * 21 + 21]
                lik = np.nan_to_num(blk[:, 2], nan=0.0)
                keep = np.isfinite(blk[:, :2]).all(1) & (lik >= self.threshold)
                if keep.sum() < self.dlc_min_keypoints:
                    continue
                xy = np.where(keep[:, None], blk[:, :2], np.nan)
                dets.append((xy, side, float(np.median(lik[keep])), np.where(keep, lik, 0.0)))
            out[slot] = dets
        return out

    def _geometric_3d(self, frames, batch_slots, stale, raw_2d=None):
        """Steps 4-5 for hand_association: geometric. Returns (points_3d (42, 3),
        raw_2d for the GUI: each camera's detections that went into the 3D hand,
        placed in its right/left block)."""
        if self.backend == 'dlc':
            self.points_2d_raw_log.append(raw_2d.copy())          # every keypoint, before the likelihood gate
            if self.dlc_engine != 'rtmpose_onnx':                  # rtmpose_onnx filled self._mp_dets in _infer_dlc
                self._mp_dets = self._dlc_dets(raw_2d, batch_slots)
        dets, origin = [], []
        for slot in batch_slots:
            row = self.calib_row[slot]
            if row is None or slot in stale:
                continue
            fh, fw = frames[slot].shape[:2]
            size = self.calib_sizes[row]
            sx, sy = (size[0] / fw, size[1] / fh) if size is not None else (1.0, 1.0)
            hsv = None
            for det in getattr(self, '_mp_dets', {}).get(slot, []):
                xy, label, score = det[:3]
                # weights: dlc = per-keypoint likelihoods; mediapipe = its one per-hand score on every keypoint
                w = det[3] if len(det) > 3 else np.full(21, score)
                if score < getattr(self, 'hand_gate', self.threshold):       # hand_gate: rtmpose_onnx's own, see _setup_dlc
                    continue
                if self.glove_teal or self.glove_white:
                    if hsv is None:
                        hsv = cv2.cvtColor(frames[slot], cv2.COLOR_RGB2HSV)   # store frames are RGB
                    if glove_mask(hsv, xy, self.glove_teal, self.glove_white):
                        continue
                dets.append((row, xy * [sx, sy], label, score, w))
                origin.append((slot, xy, w))
        # every detection the tracker saw this step (calibration pixels), so a run
        # can be replayed offline through hand_assoc3d exactly
        H = 4
        dx = np.full((self.num_cameras, H, 21, 2), np.nan); dl = np.full((self.num_cameras, H), -1)
        ds = np.zeros((self.num_cameras, H))
        k_of = {}
        for (row, xy, label, score, _), (slot, _, _) in zip(dets, origin):
            k = k_of.get(slot, 0)
            if k < H:
                dx[slot, k], dl[slot, k], ds[slot, k] = xy, label, score
            k_of[slot] = k + 1
        self.det_xy.append(dx); self.det_label.append(dl); self.det_score.append(ds)
        points_3d, side_of_det = self.hand_tracker.step(dets)
        raw_2d = np.full((self.num_cameras, self.n_keypoints, 3), np.nan)
        for (slot, xy, w), side in zip(origin, side_of_det):
            if side is not None:
                raw_2d[slot, side * 21:side * 21 + 21, :2] = xy
                raw_2d[slot, side * 21:side * 21 + 21, 2] = w
        self.assoc_errors.append(np.median(self.hand_tracker.last_errors)
                                 if self.hand_tracker.last_errors else np.nan)
        if self.reproj_check_px and points_3d is not None and np.isfinite(raw_2d[..., 0]).any():
            points_3d, raw_2d = self._reprojection_check(points_3d, raw_2d, frames)
        return points_3d, raw_2d

    def _reprojection_check(self, points_3d, raw_2d, frames):
        """Re-triangulate this step's keypoints from the views that went into them, without the views that disagree
        (actors.triangulate.reprojection_refine, the offline analysis's check). Returns the checked points and raw_2d
        with the dropped views removed."""
        from .triangulate import reprojection_refine
        slots = [s for s in range(self.num_cameras) if self.calib_row[s] is not None and s in frames]
        a2 = np.full((1, len(slots), self.n_keypoints, 3), np.nan)
        for i, slot in enumerate(slots):
            fh, fw = frames[slot].shape[:2]
            size = self.calib_sizes[self.calib_row[slot]]
            sx, sy = (size[0] / fw, size[1] / fh) if size is not None else (1.0, 1.0)
            a2[0, i] = raw_2d[slot] * [sx, sy, 1.0]
        rows = [self.calib_row[s] for s in slots]
        out, _, _, _, dropped = reprojection_refine(a2, self.cgroup, rows, self.tri, float(self.reproj_check_px))
        raw_2d = raw_2d.copy()
        for i, slot in enumerate(slots):
            raw_2d[slot][dropped[0, :, rows[i]]] = np.nan
        return out[0].astype(points_3d.dtype), raw_2d

    def _region_3d(self, raw_2d, frames, batch_slots, stale):
        """Steps 4-5 for hand_association: region (dlc backend): the one held hand.
        Returns (points_3d (K, 3) with the hand in its block, raw_2d for the GUI = the 3D hand
        projected back into each camera)."""
        views, scale = {}, {}
        for slot in batch_slots:
            row = self.calib_row[slot]
            if row is None or slot in stale:
                continue
            fh, fw = frames[slot].shape[:2]
            size = self.calib_sizes[row]
            sx, sy = (size[0] / fw, size[1] / fh) if size is not None else (1.0, 1.0)
            v = raw_2d[slot].copy()
            v[:, 0] *= sx
            v[:, 1] *= sy
            views[row] = v
            scale[slot] = (sx, sy)
        hand = self.held_tracker.step(time.time(), views)
        points_3d = np.full((self.n_keypoints, 3), np.nan)
        gui = np.full((self.num_cameras, self.n_keypoints, 3), np.nan)
        if hand is not None:
            o = self.held_offset
            points_3d[o:o + 21] = hand
            proj = self.cgroup.project(hand)
            for slot, (sx, sy) in scale.items():
                xy = proj[self.calib_row[slot]]
                gui[slot, o:o + 21, 0] = xy[:, 0] / sx
                gui[slot, o:o + 21, 1] = xy[:, 1] / sy
                gui[slot, o:o + 21, 2] = np.where(np.isfinite(xy[:, 0]), 1.0, np.nan)
        return points_3d, gui

    def _finish_step(self, points_3d, raw_2d, starts, fnums, batch_slots, step_start):
        """Continuity (hold/glide), joint angles, logging and the output message for one step."""
        # --- 5b. continuity: hold through gaps, glide back (config `continuity`) ---
        if points_3d is not None and (self.kalman3d is not None or self.continuity is not None or self.kin):
            self.points_3d_raw_log.append(points_3d.copy())
        if points_3d is not None and self.kin:
            points_3d = self._kinematic(points_3d)        # skeleton fit before the smoothing
        if points_3d is not None and (self.kalman3d is not None or self.continuity is not None):
            if self.kalman3d is not None:
                points_3d = self.kalman3d.step(points_3d, self.timestamps[-1])
            else:
                points_3d = self.continuity.step(points_3d)
        # --- 6. joint angles ---
        t0 = time.perf_counter()
        angles = self._joint_angles(points_3d)
        self.angle_latencies.append(time.perf_counter() - t0)

        self.points_2d_log.append(raw_2d)
        self.points_3d_log.append(points_3d)
        self.angles_log.append([angles[j] for j in self.joint_names])

        self._emit(points_3d, angles, starts, fnums, batch_slots, raw_2d, step_start)

        if self.frame_num % self.frames_log == 0:
            elapsed = time.perf_counter() - self.time_start
            n3d = int(np.sum(np.isfinite(points_3d[:, 0]))) if points_3d is not None else 0
            skew = np.asarray(self.time_skew_ms[-self.frames_log:], float)
            skew = f"{np.nanmedian(skew):.1f} ms" if np.isfinite(skew).any() else "n/a"     # replay has no capture times
            logger.info(f"frame {self.frame_num}: {round(self.frames_log / elapsed, 2)} fps, "
                        f"{len(batch_slots)} cams, {n3d}/{self.n_keypoints} keypoints in 3D, "
                        f"frame skew {self.frame_skew[-1]}, time skew {skew}, "
                        f"infer {np.median(self.inference_latencies[-self.frames_log:])*1000:.1f} ms, "
                        f"tri {np.median(self.triangulate_latencies[-self.frames_log:])*1000:.2f} ms, "
                        f"ang {np.median(self.angle_latencies[-self.frames_log:])*1000:.2f} ms")
            self.time_start = time.perf_counter()

    def _emit(self, points_3d, angles, starts, fnums, batch_slots, raw_2d, step_start):
        """Step 7: publish one message covering every camera (points_3d None in
        2D-only mode)."""
        valid_fnums = [fnums[s] for s in batch_slots if fnums[s] >= 0]
        # camera_start is taken from the earliest contributing camera so the
        # end-to-end latency the sender computes is the worst case over the
        # batch, not a flattering pick.
        valid_starts = [starts[s] for s in batch_slots if starts[s] is not None]
        camera_start = min(valid_starts) if valid_starts else time.time()
        gen_frame_num = max(valid_fnums) if valid_fnums else self.frame_num

        t0 = time.perf_counter()
        try:
            msg = {
                'joint_angles': angles,
                'joint_names': self.joint_names,
                'points_3d': points_3d,
                'points_2d': raw_2d,
                'skeleton_idx': self.skeleton_idx,
                'bodyparts': self.bodyparts,
                'camera_start': camera_start,
                'frame_num': gen_frame_num,
                'camera_slots': batch_slots,
                'camera_nums': [self.camera_nums[s] for s in batch_slots],
                'frame_nums': {self.camera_nums[s]: int(fnums[s]) for s in batch_slots},    # every camera's own frame number
            }
            self.q_out.put(msg)
        except Exception as e:
            logger.error(f"q_out.put failed: {e}")
            logger.error(traceback.format_exc())
        self.queue_put_latencies.append(time.perf_counter() - t0)

        self.total_latencies.append(time.perf_counter() - step_start)


    # -------------------------------------------------------------- inference

    def _infer(self, frames, batch_slots):
        """Dispatch to the configured backend. Returns (num_cameras, K, 3) --
        x, y, likelihood per camera slot, NaN for any slot not in batch_slots."""
        if self.backend == 'mediapipe':
            raw = self._infer_mediapipe(frames, batch_slots)
        else:
            raw = self._infer_dlc(frames, batch_slots)
        if not self.kalman_on or self.association != 'label':
            return raw
        # One Kalman filter per camera slot: measured keypoints are smoothed,
        # missing / low-confidence ones are estimated, so everything downstream
        # (2D overlay, triangulation, joint angles) sees a continuous stream.
        self.points_2d_raw_log.append(raw.copy())
        for slot in batch_slots:
            self._kalman.setdefault(slot, KalmanHandSmoother(**self._kalman_cfg))
        # Dense 168x168 matrix maths per camera: ~4 ms each, so run them in
        # parallel (BLAS releases the GIL) instead of adding 4x to the step.
        work = lambda sl: (sl, self._kalman[sl].process(raw[sl]))
        pool = self.mp_executor.map if self.backend == 'mediapipe' else map
        for slot, out in list(pool(work, batch_slots)):
            raw[slot] = out
        return raw

    def _infer_rtmpose(self, frames, batch_slots):
        """rtmpose_onnx: every hand box in every camera -> (num_cameras, 42, 3) for the GUI (first two hands, right/left block) and
        self._mp_dets[slot] = [(xy (21, 2) with NaN below the likelihood cut, -1 = handedness unknown, box score, per-keypoint likelihood)]."""
        raw_2d = np.full((self.num_cameras, self.n_keypoints, 3), np.nan)
        self._mp_dets = {}
        min_kp = getattr(self, 'dlc_min_keypoints', 8)
        for slot, hands in zip(batch_slots, self.rtm.inference([frames[s] for s in batch_slots], keys=batch_slots)):
            dets = []
            for h in hands:
                keep = np.isfinite(h['xy']).all(1) & (h['lik'] >= self.rtm_min_lik)
                if keep.sum() < min_kp:
                    continue
                xy = np.where(keep[:, None], h['xy'], np.nan)
                dets.append((xy, -1, h['det_score'], np.where(keep, h['lik'], 0.0)))
                k = len(dets) - 1
                if k < 2:
                    raw_2d[slot, k * 21:k * 21 + 21, :2] = xy
                    raw_2d[slot, k * 21:k * 21 + 21, 2] = h['lik']
            self._mp_dets[slot] = dets
        return raw_2d

    def _infer_dlc(self, frames, batch_slots):
        if self.dlc_engine == 'rtmpose_onnx':
            return self._infer_rtmpose(frames, batch_slots)
        """DLC pose estimation for the cameras in batch_slots -> (num_cameras, K, 3) x, y, likelihood."""
        batch = [frames[s] for s in batch_slots]
        if self.dlc_engine == 'onnx':
            raw_2d = np.full((self.num_cameras, self.n_keypoints, 3), np.nan)
            for slot, pred in zip(batch_slots, self.dlc_onnx.inference(batch)):
                if pred is not None:
                    raw_2d[slot] = pred
            return raw_2d
        if self.detector_runner is not None:
            # Top-down: detector finds the box(es), pose net runs on each crop.
            ctx = self.detector_runner.inference(batch)
            batch = list(zip(batch, ctx))
        raw = self.pose_runner.inference(batch)
        raw_2d = np.full((self.num_cameras, self.n_keypoints, 3), np.nan)
        for out_i, slot in enumerate(batch_slots):
            try:
                pred = np.asarray(raw[out_i]['bodyparts'][0], dtype=float)
            except Exception as e:
                logger.error(f"slot {slot}: could not read prediction: {e}")
                continue
            # DLCRNet emits offset columns 3/4; heatmap-only models emit x,y,score.
            if pred.shape[1] >= 5:
                pred[:, 0] += pred[:, 3]
                pred[:, 1] += pred[:, 4]
            raw_2d[slot] = pred[:, :3]
        return raw_2d

    def _infer_mediapipe(self, frames, batch_slots):
        """Run every camera's landmarker concurrently; assemble into the same
        (num_cameras, K, 3) shape the DLC path produces.

        MediaPipe gives no per-keypoint confidence (visibility/presence are
        always 0 for HandLandmarker), only a per-HAND handedness score. That
        score is broadcast across all 21 rows' likelihood column, so the
        existing per-keypoint likelihood gate in runStep becomes, for this
        backend, a whole-hand accept/reject per camera -- which is the correct
        adaptation: mediapipe either finds the whole hand or it doesn't.
        """
        mp = self._mp

        def detect_one(slot):
            """Run one camera's landmarker -> (slot, MediaPipe-shaped result or None).

            Store frames are already RGB (TIS opens the camera as RGB, Generator converts), so no
            colour conversion here.
            """
            if self.mp_engine == 'onnx':
                try:
                    return slot, _onnx_result(self.landmarkers[slot].step(frames[slot]), frames[slot].shape)
                except Exception as e:
                    logger.warning(f"slot {slot}: onnx hand tracker failed ({e!r}); no hand this frame")
                    return slot, None
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frames[slot])
            # mediapipe occasionally raises while unpacking a result (seen:
            # AttributeError: Landmark from world-landmark conversion); treat that
            # frame as "no hand" rather than failing the whole batch.
            try:
                if self.mp_video_mode:
                    return slot, self.landmarkers[slot].detect_for_video(mp_image, ts_ms)
                return slot, self.landmarkers[slot].detect(mp_image)
            except Exception as e:
                logger.warning(f"slot {slot}: mediapipe detect failed ({e!r}); no hand this frame")
                return slot, None

        # Live: the real time since start (MediaPipe's tracker and smoothing use it), not 1000/fps per step, so a
        # wrong `fps` in config.yaml cannot distort it. Must strictly increase.
        if not self.align_frames:
            self._mp_t0 = getattr(self, '_mp_t0', None) or time.monotonic()
            self._mp_ts_ms = max(self._mp_ts_ms + 1, int((time.monotonic() - self._mp_t0) * 1000))
        else:
            self._mp_ts_ms += self._mp_step_ms
        if self.align_frames and self._last_target >= 0:
            # skipped frames: give mediapipe the real frame time, so its tracker
            # and landmark smoothing see the true gap
            self._mp_ts_ms = max(self._mp_ts_ms, self._last_target * self._mp_step_ms)
        ts_ms = self._mp_ts_ms

        raw_2d = np.full((self.num_cameras, self.n_keypoints, 3), np.nan)
        self._mp_dets = {}      # slot -> [(xy (21, 2) frame px, label 0/1, score)], every hand
        for slot, result in self.mp_executor.map(detect_one, batch_slots):
            if result is None or not result.hand_landmarks:
                continue
            h, w = frames[slot].shape[:2]
            dets = []
            for i, hand in enumerate(result.hand_landmarks):
                cat = result.handedness[i][0] if result.handedness else None
                label = 1 if (cat is not None and cat.category_name.lower() == 'left') else 0
                if self.mp_swap_handedness:
                    label = 1 - label
                dets.append((np.array([[lm.x * w, lm.y * h] for lm in hand]), label,
                             cat.score if cat is not None else 1.0))
            self._mp_dets[slot] = dets

            def hand_rows(i):
                """Detection i as a (21, 3) [x px, y px, handedness score] block, plus the score."""
                hand = result.hand_landmarks[i]
                score = (result.handedness[i][0].score if result.handedness else 1.0)
                pred = np.empty((len(hand), 3), dtype=float)
                pred[:, 0] = [lm.x * w for lm in hand]
                pred[:, 1] = [lm.y * h for lm in hand]
                pred[:, 2] = score
                return pred, score

            if not self.mp_both_hands:
                raw_2d[slot] = hand_rows(0)[0]
                continue

            # Route each detection into its handedness block; if two detections
            # claim the same side, the more confident one wins.
            best = {}
            for i in range(len(result.hand_landmarks)):
                label = result.handedness[i][0].category_name.lower() if result.handedness else "right"
                if self.mp_swap_handedness:
                    label = "left" if label == "right" else "right"
                pred, score = hand_rows(i)
                if label not in best or score > best[label][1]:
                    best[label] = (pred, score)
            for label, (pred, _) in best.items():
                off = 0 if label == "right" else 21
                raw_2d[slot, off:off + 21] = pred
        return raw_2d

    # ------------------------------------------------------------------- math

    def _triangulate(self, points_2d, weights=None):
        """DLT over every camera that kept a given keypoint, each view weighted by its confidence
        (triangulation_method: weighted_dlt; 'dlt' = aniposelib's unweighted solve).

        NaN means "not seen": a keypoint is solved from whichever cameras still have it and comes back NaN if
        fewer than two do, which is the likelihood-gate semantics we want. Kalman-estimated 2D points carry
        likelihood 0 and count with weight triangulation_min_weight. `triangulate_ransac` would be more robust to
        a confidently wrong keypoint but measured 387 ms per call against 0.55 ms, too slow for a frame budget.
        """
        if self.cgroup is None:
            return np.full((self.n_keypoints, 3), np.nan)

        # Enforce min_cameras before the solve when it is stricter than
        # aniposelib's built-in >=2, so the knob means what it says.
        if self.min_cameras > 2:
            seen = np.isfinite(points_2d[:, :, 0]).sum(axis=0)
            points_2d = points_2d.copy()
            points_2d[:, seen < self.min_cameras, :] = np.nan

        try:
            return self.tri(points_2d, weights)
        except Exception as e:
            logger.error(f"triangulation failed: {e}")
            return np.full((self.n_keypoints, 3), np.nan)

    def _joint_angles(self, points_3d):
        """Joint angles, degrees, deviation from straight (0 = fully extended): the angle between the
        proximal bone (vertex - proximal) and the distal bone (distal - vertex). Identical to dlc2kinematics'
        jointangle_calc (shortest-rotation quaternion angle; checked 0.0 deg apart on 500 random triplets),
        vectorised: ~0.05 ms for all joints instead of ~0.1 ms per joint through a pandas Series.
        """
        P = points_3d[self._ja]                                   # (J, 3 points, 3)
        v1, v2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 1]
        with np.errstate(all='ignore'):
            c = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
            ang = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
        return {name: float(a) for name, a in zip(self.joint_names, ang)}

    # ------------------------------------------------------------------- stop

    def stop(self):
        """Close the pose estimator and save every per-step log of the run to the run folder."""
        if not self.pred_active:
            logger.info("ProcessorBatch3D stopped (inactive)")
            return

        if getattr(self, 'backend', None) == 'mediapipe':
            try:
                self.mp_executor.shutdown(wait=False, cancel_futures=True)
                for lm in self.landmarkers:
                    if hasattr(lm, 'close'):        # MediaPipe landmarkers; the ONNX tracker has nothing to close
                        lm.close()
            except Exception:
                logger.error(f"error closing mediapipe landmarkers: {traceback.format_exc()}")

        if getattr(self, 'rtm', None) is not None:
            st = self.rtm.stats
            logger.info(f"rtmpose: {st['steps']} steps, detector ran on {st['detector_frames']} of {st['frames']} camera-frames "
                        f"({st['detector_calls']} calls), {st['tracked_crops']} crops from tracks / {st['detected_crops']} from boxes, "
                        f"{st['lost_tracks']} tracks lost")

        try:
            always = (self.points_2d_log, self.points_3d_log, self.angles_log, self.frame_nums_received)
            optional = (self.points_2d_raw_log, self.points_3d_raw_log)   # raw = before Kalman / continuity
            for log in always + tuple(l for l in optional if l):
                np.save(self.out_folder / f"{log.dir.name}.npy", log.array())
            if self.det_xy:
                np.savez_compressed(self.out_folder / "batch3d_detections.npz", xy=self.det_xy.array(),
                                    label=self.det_label.array(), score=self.det_score.array())
            for log in always + optional + (self.det_xy, self.det_label, self.det_score):
                log.drop_parts()
            if self.kin_rms:
                np.save(self.out_folder / "batch3d_kin_rms_mm.npy", np.asarray(self.kin_rms))
                np.save(self.out_folder / "batch3d_lat_kinematic.npy", np.asarray(self.kin_ms) / 1e3)
            if self.assoc_errors:
                np.save(self.out_folder / "batch3d_assoc_reproj_px.npy", np.asarray(self.assoc_errors))
            np.save(self.out_folder / "batch3d_joint_names.npy", np.asarray(self.joint_names))
            np.save(self.out_folder / "batch3d_bodyparts.npy", np.asarray(self.bodyparts))
            np.save(self.out_folder / "batch3d_timestamps.npy", np.asarray(self.timestamps))
            np.save(self.out_folder / "batch3d_frame_skew.npy", np.asarray(self.frame_skew))
            np.save(self.out_folder / "batch3d_time_skew_ms.npy", np.asarray(self.time_skew_ms))
            np.save(self.out_folder / "batch3d_stale_cameras.npy", np.asarray(self.stale_cameras, dtype=object), allow_pickle=True)
            np.save(self.out_folder / "batch3d_cameras_present.npy", np.asarray(self.cameras_present))

            np.save(self.out_folder / "batch3d_lat_queue_wait.npy", np.asarray(self.queue_wait_latencies))
            np.save(self.out_folder / "batch3d_lat_store_get.npy", np.asarray(self.store_get_latencies))
            np.save(self.out_folder / "batch3d_lat_inference.npy", np.asarray(self.inference_latencies))
            np.save(self.out_folder / "batch3d_lat_triangulate.npy", np.asarray(self.triangulate_latencies))
            np.save(self.out_folder / "batch3d_lat_angles.npy", np.asarray(self.angle_latencies))
            np.save(self.out_folder / "batch3d_lat_queue_put.npy", np.asarray(self.queue_put_latencies))
            np.save(self.out_folder / "batch3d_lat_total.npy", np.asarray(self.total_latencies))

            if self.inference_latencies:
                logger.info(f"median batched inference: {np.median(self.inference_latencies)*1000:.1f} ms "
                            f"over {len(self.inference_latencies)} steps")
            if self.frame_skew:
                logger.info(f"frame skew across cameras: median {np.median(self.frame_skew):.1f}, "
                            f"max {np.max(self.frame_skew)} frames")
            logger.info(f"ProcessorBatch3D: saved {self.frame_num} frames to {self.out_folder}")
        except Exception:
            logger.error(f"could not save logs: {traceback.format_exc()}")
        logger.info("ProcessorBatch3D stopped")
