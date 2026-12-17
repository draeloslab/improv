"""VideoSaver: records one camera to raw buffer files during a run (converted to mp4 afterwards by VideoConverter)."""
import os
import threading
import time
from pathlib import Path
from queue import Empty, Queue

import numpy as np
import yaml
from improv.actor import ManagedActor

from . import cpu_affinity, frame_ring
from .run_paths import get_logger, run_folder, run_id, video_session_folder
from .video_converter import VideoConverter

logger = get_logger(__name__, "camera_video_saver.log")

#: A camera silent this long is reported once (and again when it comes back): a USB camera that drops out
#: mid-run otherwise just stops producing frames without any error anywhere.
SILENCE_WARNING_S = 2.0


def _shared_t0(t):
    """Capture time of the first frame any saver of this run saw (the first caller's t; every later caller gets the same
    value). It is the pulse all savers count from, so save_every keeps the same pulses on every camera."""
    path = Path('/dev/shm') / f'fes_{run_id()}_pulse0'
    tmp = path.with_name(f'{path.name}.{os.getpid()}')
    tmp.write_text(repr(float(t)))
    try:
        os.link(tmp, path)            # atomic: only the first saver's file becomes the shared one
    except FileExistsError:
        pass
    tmp.unlink()
    return float(path.read_text())


class VideoSaver(ManagedActor):
    """Streams one camera's frames to buffer_NNNNN.bin files (buffer_length s each, length-prefixed raw
    frames) for VideoConverter to turn into an mp4 afterwards.

    Each frame is copied out of the camera's shared-memory ring (actors/frame_ring.py) as soon as its ref arrives and handed
    to a writer thread. The ring reuses a slot after frame_ring.SLOTS frames, so the reader must not fall further behind.
    """

    def __init__(self, *args, **kwargs):
        """Graph kwargs: camera_num (index into camera_config.yaml active_cameras); save_every: record the frames of every
        Nth trigger pulse only (2 at 60 fps = a 30 fps recording; the processor still gets every frame)."""
        super().__init__(*args, **kwargs)
        self.camera_num = kwargs['camera_num']
        self.save_every = int(kwargs.get('save_every', 1))
        self._pulse = self._t_prev = None

    def _keep(self, msg):
        """save_every: True for the frames of every Nth pulse, the same pulses on every camera. Pulses are counted on the
        camera's own clock (exact gaps: a dropped frame skips a number instead of shifting the count), from the pulse number
        of this camera's first frame relative to _shared_t0. Without the camera clock (no tcam statistics; free-running
        cameras have no common pulses anyway) it is every Nth frame of this camera: host stamps jitter too much to count."""
        if self.save_every == 1:
            return True
        cap = msg[3] if len(msg) > 3 else None
        t = msg[4] if len(msg) > 4 else np.nan
        if cap is None or not np.isfinite(t):
            return msg[2] % self.save_every == 0
        if self._pulse is None:
            self._pulse = round((cap - _shared_t0(cap)) / self.period)
        else:
            self._pulse += max(1, round((t - self._t_prev) / self.period))
        self._t_prev = t
        return self._pulse % self.save_every == 0

    # ------------------------------------------------------------------ threads
    def read_frames_process(self):
        """q_in -> frame ring -> writer queue, one frame at a time."""
        last_frame, silent = time.time(), False
        while not self.stop_program:
            try:
                msg = self.q_in.get(timeout=0.5)
            except Empty:
                if not silent and time.time() - last_frame > SILENCE_WARNING_S:
                    silent = True
                    logger.warning(f"[Camera {self.camera_name}] no frames for {SILENCE_WARNING_S:.0f} s "
                                   f"(camera disconnected or stalled?)")
                continue
            if not self._keep(msg):
                continue
            self.start_times.append(time.time())
            t0 = time.perf_counter()
            if silent:
                logger.warning(f"[Camera {self.camera_name}] frames again after {time.time() - last_frame:.1f} s")
                silent = False
            last_frame = time.time()
            frame_id = msg[0] if msg else None
            if frame_id is None:
                continue
            frame = frame_ring.get(frame_id)
            if frame is None:       # the camera reused the slot first: this saver is more than frame_ring.SLOTS frames behind
                self.frames_lost += 1
                logger.error(f"[Camera {self.camera_name}] frame {self.total_frames} not saved: overwritten before it was read")
                continue
            self.write_queue.put(frame)
            # camera capture time of THIS video frame (msg = [id, camera_start, frame_num, capture_time]); row k = mp4 frame k
            self.capture_times.append(msg[3] if len(msg) > 3 and msg[3] is not None else np.nan)
            self.camera_times.append(msg[4] if len(msg) > 4 else np.nan)     # camera clock: the trigger pulse of this frame
            self.total_frames += 1
            self.frame_count += 1
            if self.frame_count % 900 == 0:
                logger.info(f"[Camera {self.camera_name}] writer FPS: "
                            f"{round(self.frame_count / (time.perf_counter() - self.time_start), 2)}")
                self.frame_count, self.time_start = 0, time.perf_counter()
            self.latencies.append(time.perf_counter() - t0)

    def write_frames_process(self):
        """Writer queue -> buffer_NNNNN.bin, a new file every buffer_length s of frames. None ends it."""
        num_buf_frames = self.fps * self.buffer_length
        f, n_in_file, num_buffer = None, 0, 0
        try:
            while True:
                frame = self.write_queue.get()
                if frame is None:
                    break
                if f is None:
                    f = open(os.path.join(self.out_folder_buffer, f'buffer_{num_buffer:05d}.bin'), 'wb')
                data = frame.tobytes()
                f.write(len(data).to_bytes(4, byteorder='little'))
                f.write(data)
                n_in_file += 1
                if n_in_file == num_buf_frames:
                    f.close()
                    f, n_in_file, num_buffer = None, 0, num_buffer + 1
        except OSError as e:          # e.g. disk full: log it rather than lose the thread silently
            logger.error(f"[Camera {self.camera_name}] writing buffer {num_buffer}: {e}")
        finally:
            if f is not None:
                f.close()

    # ------------------------------------------------------------------ lifecycle
    def setup(self):
        """Pin to the E-cores, create the session's buffer folder and the reader/writer/converter threads."""
        # Disk writing is throughput work, not latency work -- keeping it (and its ffmpeg children, which
        # inherit this affinity) on the E-cores leaves the P-cores for the processor and camera readers.
        cpu_affinity.pin_actor(cpu_affinity.BACKGROUND, label=f"VideoSaver cam{self.camera_num}")


        source_folder = Path(__file__).resolve().parent.parent
        with open(f'{source_folder}/config/camera_config.yaml', 'r') as file:
            camera_config = yaml.safe_load(file)

        camera_params = camera_config['camera_params']
        # Frames in the ring are at stream_resolution (TIS scales in GStreamer); falls back to `resolution`.
        stream_res = camera_params.get('stream_resolution', camera_params['resolution'])
        self.frame_w = stream_res['width']
        self.frame_h = stream_res['height']
        num, _, den = str(camera_params['fps']).partition('/')
        self.period = float(den or 1) / float(num)            # trigger / camera frame period
        self.fps = round(1 / self.period / self.save_every)   # the recording's rate
        logger.info(f"[cam {self.camera_num}] recording every {self.save_every} frame(s): {self.fps} fps")

        camera_config = camera_config['active_cameras'][self.camera_num]['camera']
        self.camera_name = camera_config['name']

        with open(f'{source_folder}/config/video_config.yaml', 'r') as file:
            video_config = yaml.safe_load(file)
        self.buffer_length = video_config['buffer_length']
        self.encoding = video_config.get('encoding')

        # One session folder for all of this run's savers, from the shared run id (see run_paths).
        session_folder = video_session_folder(video_config['raw_chunks_path'])
        self.out_folder_buffer = f"{session_folder}/camera_{self.camera_num}/"
        self.out_folder_video = f"{session_folder}/"
        Path(self.out_folder_buffer).mkdir(parents=True, exist_ok=True)
        timestamp_hhmm = session_folder.name[:4]
        self.output_video = os.path.join(self.out_folder_video, f"camera_video_{self.camera_num+1}_{timestamp_hhmm}.mp4")

        self.latencies = []           # per frame: ring copy + hand-off to the writer (s)
        self.start_times = []         # per frame: wall time it was taken off q_in
        self.capture_times = []       # per WRITTEN frame: capture time (wall clock, see actors/TIS.py)
        self.camera_times = []        # per WRITTEN frame: the camera's own clock, s
        self.out_folder = run_folder()
        logger.info(f"Latency Output folder set to {self.out_folder}")

        self.video_converter = VideoConverter(
            encoding=self.encoding,
            video_params={'frame_w': self.frame_w, 'frame_h': self.frame_h, 'fps': self.fps},
            output_video=self.output_video,
            out_folder_buffer=self.out_folder_buffer,
            log_progress=True)

        self.stop_program = False
        self.start_program = False
        self.conversion_started = False
        self.total_frames = self.frame_count = self.frames_lost = 0
        self.time_start = time.perf_counter()

        self.write_queue = Queue()
        self.writer_thread = threading.Thread(target=self.write_frames_process, daemon=True)
        self.reader_thread = threading.Thread(target=self.read_frames_process)
        self.convert_saved_frames_proc = threading.Thread(target=self.convert_saved_frames)
        logger.info(f"[Camera {self.camera_name}] saver setup completed")

    def runStep(self):
        """The first step drops frames queued before the run and starts the reader and writer threads."""
        if not self.start_program:
            while not self.q_in.empty():          # drop frames queued before the run started
                self.q_in.get_nowait()
            self.start_program = True
            self.frame_count, self.time_start = 0, time.perf_counter()     # writer FPS counts from here, not from setup
            self.writer_thread.start()
            self.reader_thread.start()
            logger.info(f"[Camera {self.camera_name}] recording started")
            return
        time.sleep(0.05)

    def stop(self):
        """Finish writing, save the saver's timing logs and, if the GUI asked for it, convert the buffers to mp4."""
        self.stop_program = True
        logger.info(f"[Camera {self.camera_name}] waiting for the saver threads to finish")
        if self.reader_thread.is_alive():
            self.reader_thread.join()
        self.write_queue.put(None)
        if self.writer_thread.is_alive():
            self.writer_thread.join()

        logger.info(f"[Camera {self.camera_name}] total frames saved: {self.total_frames}"
                    + (f", {self.frames_lost} lost (overwritten in the ring first)" if self.frames_lost else ""))
        np.save(self.out_folder / f"saverlatencies_cam_{self.camera_num}.npy", self.latencies)
        np.save(self.out_folder / f"saverstarts_cam_{self.camera_num}.npy", self.start_times)
        np.save(self.out_folder / f"saver_capture_cam_{self.camera_num}.npy", np.asarray(self.capture_times, float))
        np.save(self.out_folder / f"saver_camtime_cam_{self.camera_num}.npy", np.asarray(self.camera_times, float))
        logger.info(f"[Camera {self.camera_name}] Latencies saved to {self.out_folder}")

        self.wait_conversion_process()
        if self.conversion_started:
            self.convert_saved_frames_proc.join()
            logger.info(f"[Camera {self.camera_name}] video conversion completed")

    def wait_conversion_process(self):
        """Wait for the GUI's video_conversion message on msg_in. Graphs that don't wire msg_in (the 3D
        graphs) convert offline, so return at once."""
        link = self.links.get("msg_in")
        if link is None:
            logger.info(f"[Camera {self.camera_name}] no msg_in link: buffers left for offline conversion")
            return
        while not self.conversion_started:
            try:
                msg = link.get(timeout=0.5)
            except KeyboardInterrupt:
                return
            except Empty:
                msg = None
            if msg is not None:
                logger.info(f"[Camera {self.camera_name}] received message: {msg}")
                if msg.get('type') == 'video_conversion':
                    if not msg.get('value'):
                        return
                    self.conversion_started = True
                    logger.info(f"[Camera {self.camera_name}] video conversion started")
                    self.convert_saved_frames_proc.start()
            time.sleep(0.5)

    def convert_saved_frames(self):
        """Thread target: turn this camera's buffer files into the mp4."""
        self.video_converter.convert_saved_frames()
