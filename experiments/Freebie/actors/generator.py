"""Generator: plays a recorded video into a shared-memory frame ring (actors/frame_ring.py) as if it were a live camera (replay
graphs, no hardware)."""
import re
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from improv.actor import Actor

from . import cpu_affinity
from .frame_ring import FrameRing
from .run_paths import get_logger, run_folder, run_id

logger = get_logger(__name__, "generator.log")


def session_video(session, camera_num, subfolder=None):
    """Recorded mp4 of one camera from a session name: '2026-10-07/111100' (or '2026-10-07 111100' / '_') ->
    ~/<raw_chunks_path>/2026-10-07/111100[/<subfolder>]/camera_video_<N>_1007_1111.mp4, the converter's naming.
    Falls back to the only camera_video_<N>_*.mp4 in the folder when the name's time differs."""
    m = re.fullmatch(r'(\d{4})-(\d{2})-(\d{2})[/ _](\d{6})', str(session).strip())
    if not m:
        raise ValueError(f"session {session!r}: expected 'YYYY-MM-DD/HHMMSS'")
    y, mo, d, hms = m.groups()
    with open(Path(__file__).resolve().parent.parent / 'config' / 'video_config.yaml') as f:
        root = Path.home() / yaml.safe_load(f).get('raw_chunks_path', 'camera_video')
    folder = root / f'{y}-{mo}-{d}' / hms
    if subfolder:
        folder = folder / subfolder
    path = folder / f'camera_video_{camera_num}_{mo}{d}_{hms[:4]}.mp4'
    if not path.exists():
        found = sorted(folder.glob(f'camera_video_{camera_num}_*.mp4'))
        if len(found) == 1:
            path = found[0]
    return str(path)


def frame_count(path):
    """Frames in a video by its header (no decoding)."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    cap.release()
    return n


class Generator(Actor):
    """Reads a video at its own frame rate (config `fps` if it has none), converts BGR -> RGB and sends [frame ref, time, frame_num] on q_out.

    Graph kwargs, first match wins:
      session + camera_num   a recorded session, 'YYYY-MM-DD/HHMMSS' (session_video); subfolder: e.g. 'raw'
      video_path             any file
      camera_num             config.yaml video_paths[camera_num]
      (none)                 config.yaml video_path
    frame_map + camera_num: npz from hand_training/sync_offsets.py (cams, map (T, n_cams)). Step t then plays this camera's
      own frame map[t, camera] (the one captured at that instant) and announces it as frame_num t, so the processor's
      align_frames pairs frames across cameras by capture time, not by each video's own count. A step with no frame for
      this camera (-1) sends nothing; a repeated number sends the same frame again.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.camera_num = kwargs.get('camera_num')
        self.video_path_kw = kwargs.get('video_path')     # graph-level override of config.yaml's video_paths
        self.session = kwargs.get('session')               # 'YYYY-MM-DD/HHMMSS': path filled in from camera_num
        self.subfolder = kwargs.get('subfolder')
        self.frame_map_path = kwargs.get('frame_map')

    def setup(self):
        """Pick the video, open it and set up the timing logs."""
        with open(Path(__file__).resolve().parent.parent / 'config' / 'config.yaml') as f:
            config = yaml.safe_load(f)
        if self.session:
            if self.camera_num is None:
                raise ValueError(f"{self.name}: session needs camera_num")
            self.video_path = session_video(self.session, self.camera_num, self.subfolder)
        elif self.video_path_kw:
            self.video_path = self.video_path_kw
        elif self.camera_num is not None:
            self.video_path = config['video_paths'][self.camera_num]
        else:
            self.video_path = config['video_path']

        # Replay actor: keep it off the processor's P-cores (and off the excluded cores).
        cpu_affinity.pin_actor(cpu_affinity.BACKGROUND, label=f"Generator {self.name}")
        self.cap = None
        self.frame_interval = 1.0 / config['fps']     # replaced by the video's own rate below when it has one
        self.next_due = None
        self.frame_num = 0

        # Timing logs (seconds)
        self.timestamps = []        # time.time() when each frame was produced
        self.work_latencies = []    # read + cvtColor + store put + q_out put
        self.full_latencies = []    # the same plus the pacing sleep
        self.read_latencies = []    # cv2 read
        self.cvt_latencies = []     # cvtColor
        self.store_put_latencies = []  # frame -> shared-memory ring (gen_store_put_*: the name the latency notebooks read)
        self.queue_put_latencies = []  # q_out.put

        self.own_map, self.own_at, self.last_rgb = None, -1, None
        self.ring = None             # created with the first frame (its size comes from the video)
        if self.frame_map_path:
            m = np.load(Path(self.frame_map_path).expanduser())
            self.own_map = m['map'][:, list(m['cams']).index(self.camera_num)].astype(int)
        self.done = True    # stays True unless the video opens below
        self.out_folder = run_folder()
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            logger.error(f"Error opening video file: {self.video_path}")
            return
        video_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if video_fps and 1 <= video_fps <= 500:
            self.frame_interval = 1.0 / video_fps     # play at the recording's speed, whatever config `fps` says
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"{self.name}: {self.video_path}, {n} frames at {1 / self.frame_interval:.1f} fps")
        # A camera's video cut short (e.g. an interrupted conversion) silently turns an N-camera replay into N-1.
        others = [frame_count(p) for p in Path(self.video_path).parent.glob('camera_video_*.mp4')
                  if p.name != Path(self.video_path).name]
        if others and n < 0.99 * max(others):
            logger.warning(f"{self.name}: {n} frames, but other cameras in {Path(self.video_path).parent} have up to "
                           f"{max(others)} -- this video is incomplete; re-convert it")
        self.done = False

    def stop(self):
        """Release the video and save the timing logs (gen_*.npy)."""
        if self.cap:
            self.cap.release()
        if self.ring is not None:
            self.ring.close()
        
        np.save(self.out_folder / "gen_timestamps.npy", self.timestamps)
        np.save(self.out_folder / "gen_work_latencies.npy", self.work_latencies)
        np.save(self.out_folder / "gen_full_latencies.npy", self.full_latencies)
        np.save(self.out_folder / "gen_read_latencies.npy", self.read_latencies)
        np.save(self.out_folder / "gen_cvt_latencies.npy", self.cvt_latencies)
        np.save(self.out_folder / "gen_store_put_latencies.npy", self.store_put_latencies)
        np.save(self.out_folder / "gen_queue_put_latencies.npy", self.queue_put_latencies)
        return 0

    def runStep(self):
        """Send the next frame, then sleep until it is due (paced against a deadline, not a fixed sleep)."""
        if self.done:
            return

        if self.cap and self.cap.isOpened():
            frame_start = time.time()
            perf_start = time.perf_counter()

            # 1. read (with a frame map: this camera's own frame for common frame self.frame_num)
            t0 = time.perf_counter()
            skip = False
            if self.own_map is not None:
                if self.frame_num >= len(self.own_map):
                    logger.info("End of the frame map")
                    self.done = True
                    return
                want = int(self.own_map[self.frame_num])
                skip = want < 0
                ret = True
                while not skip and self.own_at < want:
                    ret = self.cap.grab() if self.own_at < want - 1 else None
                    if ret is None:
                        ret, bgr = self.cap.read()
                        if ret:
                            self.last_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if not ret:
                        break
                    self.own_at += 1
                if not ret:
                    logger.info("End of video")
                    self.done = True
                    return
                skip = skip or self.last_rgb is None
                self.frame = self.last_rgb
                self.read_latencies.append(time.perf_counter() - t0)
                self.cvt_latencies.append(0.0)
            else:
                ret, self.frame = self.cap.read()
                if not ret:
                    logger.info("End of video")
                    self.done = True
                    return
                self.read_latencies.append(time.perf_counter() - t0)

                # 2. BGR -> RGB (the store holds RGB, like the cameras)
                t0 = time.perf_counter()
                self.frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
                self.cvt_latencies.append(time.perf_counter() - t0)
            if skip:                                   # no frame of this camera at this instant: nothing is sent
                self.frame_num += 1
                now = time.perf_counter()
                self.next_due = (now if self.next_due is None else self.next_due) + self.frame_interval
                if self.next_due > now:
                    time.sleep(self.next_due - now)
                else:
                    self.next_due = now
                return

            # 3. into the shared-memory ring
            t0 = time.perf_counter()
            if self.ring is None:
                self.ring = FrameRing.create(f'{run_id()}_{self.name}', self.frame.shape)
            data_id = self.ring.put(self.frame)
            self.store_put_latencies.append(time.perf_counter() - t0)

            # 4. announce it (frame_num lets align_frames match the same instant across cameras)
            t0 = time.perf_counter()
            self.q_out.put([data_id, frame_start, self.frame_num])
            self.queue_put_latencies.append(time.perf_counter() - t0)

            self.timestamps.append(frame_start)
            self.frame_num += 1
            self.work_latencies.append(time.perf_counter() - perf_start)

            # A fixed sleep on top of the work played at 27.5 fps instead of 30.
            now = time.perf_counter()
            self.next_due = (now if self.next_due is None else self.next_due) + self.frame_interval
            if self.next_due > now:
                time.sleep(self.next_due - now)
            else:
                self.next_due = now          # fell behind: don't try to catch up in a burst
            self.full_latencies.append(time.perf_counter() - perf_start)