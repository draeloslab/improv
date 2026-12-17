"""TIS: a GStreamer pipeline for one The Imaging Source camera (tiscamera's tcambin), feeding the improv store.

Pipeline: tcambin ! videoconvert ! capsfilter (native size, RGB) ! videoscale ! capsfilter (stream size) ! queue ! appsink.
Every frame that reaches appsink is copied out of the GStreamer buffer into a numpy array (no encode), put in the store and announced on q_out
as [store id, camera_start, frame_num, capture_time, camera_time]:
  camera_start  time.time() when the Python callback got the frame (start of the reported end-to-end latency)
  frame_num     this camera's frame counter
  capture_time  wall-clock time of the frame: the camera's own clock moved onto the host clock (tcam statistics);
                without them, the buffer's GStreamer timestamp (when the frame reached the driver)
  camera_time   the camera's own clock, s (which trigger pulse the frame belongs to); NaN without tcam statistics

Needs tiscamera, GStreamer and its Python bindings (python3-gst-1.0, pycairo, PyGObject).
"""
import threading
import time
from collections import deque
from enum import Enum

import gi
import numpy as np

gi.require_version("Gst", "1.0")
gi.require_version("Tcam", "1.0")
from gi.repository import GLib, Gst, Tcam  # noqa: E402,F401  (Tcam registers tcambin's properties)

from . import tcam_stats  # noqa: E402
from .run_paths import get_logger, run_folder  # noqa: E402

logger = get_logger(__name__, "camera_reader.log")


class SinkFormats(Enum):
    """Pixel formats the appsink can be negotiated to."""
    GRAY8 = "GRAY8"
    GRAY16_LE = "GRAY16_LE"
    BGRx = "BGRx"
    RGB = "RGB"

class TIS:
    """One camera: open, configure, start/stop the pipeline, and publish frames from the appsink callback."""

    def __init__(self, camera_name, client, q_out):
        """camera_name labels logs and output files; client is the improv store client; q_out the frame queue."""
        try:
            if not Gst.is_initialized():
                Gst.init(())  # Usually better to call in the main function.
        except gi.overrides.Gst.NotInitialized:
            # Older gst-python overrides seem to have a bug where Gst needs to
            # already be initialized to call Gst.is_initialized
            Gst.init(())

        self.camera_name = camera_name
        self.client = client
        self.q_out = q_out
        self.sharing_on = False
        self.pipeline = self.source = self.appsink = None
        self.frame_num = 0
        self.total_frame_count = 0

        # Per-frame timing logs, saved by stop_pipeline (durations in seconds)
        self.camera_latencies = []       # callback start -> frame announced on q_out (TISlatencies_*)
        self.camera_latenciesFull = []   # the whole callback, including frames dropped before the run started
        self.cameraStarts = []           # camera_start per frame (TISstarts_*)
        self.captureTimes = []           # host capture_time per frame, NaN without a buffer timestamp (TIScapture_*)
        self.cameraTimes = []            # the camera's own clock per frame, s (TIScamtime_*); NaN without tcam statistics
        self.hwFrameCounts = []          # tcam frame counter per frame (TIShwframe_*)
        self._clock_diffs = deque(maxlen=600)   # host - camera clock over the last 10 s
        self.frameNums = []              # frame_num this frame was given (TISframe_*): row i of TISstarts/TIScapture/TISsent
        self.frameSent = []              # True once the frame was announced on q_out; False if the store put failed (TISsent_*)
        self.convert_latencies = []      # GStreamer buffer -> numpy view
        self.store_put_latencies = []    # client.put
        self.queue_put_latencies = []    # q_out.put
        self.out_folder = run_folder()
        self._vertically_flipped_cameras = {
            "front_left",
            "front_right",
            "back_left",
            "back_right",
        }

    def open_device(self, serial,
                    width, height,
                    framerate,
                    sinkformat: SinkFormats,
                    showvideo: bool,
                    conversion: str = "",
                    out_width: int = None,
                    out_height: int = None,
                    max_buffers: int = 5):
        ''' Initialize a camera.
        :param serial: Serial number of the camera to be used.
        :param width: Width of the wanted video format (native capture)
        :param height: Height of the wanted video format (native capture)
        :param framerate: Frame rate of the wanted video format
        :param sinkformat: Color format to use for the sink
        :param showvideo: Whether to always open a live video preview
        :param conversion: Optional pipeline string to add a conversion before the appsink
        :param out_width: If given, GStreamer downscales to this width before appsink
            (defaults to `width`, i.e. no scaling)
        :param out_height: If given, GStreamer downscales to this height before appsink
            (defaults to `height`, i.e. no scaling)
        :param max_buffers: appsink queue depth. 5 tolerates a briefly stalled reader (use it
            when recording, so no frame is lost). 1 delivers only the newest frame, which keeps
            the per-camera latency the same across cameras (use it for live tracking).
        :return: none
        '''
        if serial is None:
            raise RuntimeError("No serial number given on device initialization")

        self.serialnumber = serial
        self.width = width
        self.height = height
        self.framerate = framerate
        self.sinkformat = sinkformat
        # Output dimensions delivered to __on_new_buffer / the numpy array.
        # Cached once here instead of being re-queried from GObject caps on
        # every single frame (see __convert_to_numpy).
        self.out_width = out_width if out_width is not None else width
        self.out_height = out_height if out_height is not None else height
        self.max_buffers = int(max_buffers)

        if self.sinkformat == SinkFormats.GRAY8:
            self.bpp = 1
        elif self.sinkformat == SinkFormats.RGB:
            self.bpp = 3
        elif self.sinkformat == SinkFormats.BGRx:
            self.bpp = 4

        self._create_pipeline(conversion, showvideo)
        self.source.set_property("serial", self.serialnumber)
        self.pipeline.set_state(Gst.State.READY)
        self.pipeline.get_state(40000000)

    def _create_pipeline(self, conversion: str, showvideo: bool):
        """Build the GStreamer pipeline (downscaling happens here, in C, not in Python) and hook up the appsink."""
        if conversion and not conversion.strip().endswith("!"):
            conversion += " !"
        p = 'tcambin name=source ! videoconvert ! capsfilter name=caps'
        # Downscale in GStreamer (C, off the Python critical path) instead of
        # decoding a full-res JPEG and cv2.resize-ing it in the processor.
        # When out_width/out_height == width/height this is a same-size
        # negotiation and effectively a no-op.
        p += ' ! videoscale ! capsfilter name=caps_out'

        if showvideo:
            p += " ! tee name=t"
            p += " t. ! queue ! videoconvert ! ximagesink"
            p += f" t. ! queue ! appsink name=sink"
        else:
            p += f" ! queue ! appsink name=sink"

        logger.info(f'\tPipeline starting command: {p}')

        try:
            self.pipeline = Gst.parse_launch(p)
        except GLib.Error as error:
            logger.info("Error creating pipeline: {0}".format(error))
            raise

        # Quere the source module.
        self.source = self.pipeline.get_by_name("source")

        # The camera statistics ride on tcambin's output buffer and are dropped by videoconvert / videoscale, so they are read
        # there and looked up by the buffer timestamp (which the converters keep) when the frame reaches the appsink.
        self._stats_by_pts = {}
        self.source.get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER, self._keep_stats)

        # Query a pointer to the appsink, so we can assign the callback function.
        appsink = self.pipeline.get_by_name("sink")
        appsink.set_property("max-buffers", self.max_buffers)
        appsink.set_property("drop", True)
        appsink.set_property("emit-signals", True)
        appsink.set_property("enable-last-sample", True)
        appsink.connect('new-sample', self.__on_new_buffer)
        self.appsink = appsink

    def _keep_stats(self, _pad, info):
        buf = info.get_buffer()
        stats = tcam_stats.read(buf)
        if stats:
            self._stats_by_pts[buf.pts] = stats
            if len(self._stats_by_pts) > 120:               # frames the appsink dropped are never looked up
                del self._stats_by_pts[next(iter(self._stats_by_pts))]
        return Gst.PadProbeReturn.OK

    def _setcaps(self):
        """
        Set pixel and sink format and frame rate (native capture), plus the
        downscaled format requested of the videoscale element before appsink.
        """
        caps = Gst.Caps.from_string('video/x-raw,format=%s,width=%d,height=%d,framerate=%s' % (self.sinkformat.value, self.width, self.height, self.framerate))

        logger.info(f"\tcaps command: {caps.to_string()}")

        capsfilter = self.pipeline.get_by_name("caps")
        capsfilter.set_property("caps", caps)

        caps_out = Gst.Caps.from_string('video/x-raw,format=%s,width=%d,height=%d' % (self.sinkformat.value, self.out_width, self.out_height))

        logger.info(f"\tcaps_out command: {caps_out.to_string()}")

        capsfilter_out = self.pipeline.get_by_name("caps_out")
        capsfilter_out.set_property("caps", caps_out)

    def start_pipeline(self):
        """Set the caps and start the pipeline. Returns False if the camera did not reach PLAYING (e.g. unplugged)."""
        self.start_time = time.perf_counter()
        self.total_frame_count = 0
        self.frame_count = 0
        self.total_delay = 0
        self.max_delay = 0

        self._setcaps()
        self.pipeline.set_state(Gst.State.PLAYING)

        cam_state = self.pipeline.get_state(5000000000)

        if cam_state[1] != Gst.State.PLAYING:
            logger.info("Error starting pipeline. {0}".format(cam_state[1]))
            return False

        # Map GStreamer buffer timestamps to wall-clock time. A buffer's PTS is
        # relative to the pipeline's base time, so absolute clock time is
        # base_time + PTS; the offset between that clock and time.time() is
        # sampled once, here. This is the time the frame reached the driver, which
        # is far closer to the exposure than time.time() at the moment Python pulls
        # the frame (that one includes the appsink queue wait).
        try:
            clock = self.pipeline.get_clock()
            self._clock_offset = time.time() - clock.get_time() / 1e9
            self._base_time = self.pipeline.get_base_time()
        except Exception as error:
            logger.warning(f"[Camera {self.camera_name}] no pipeline clock, capture times disabled: {error}")
            self._clock_offset = None

        self._last_frame_wall = time.time()
        self._watch_stop = threading.Event()
        threading.Thread(target=self._watch, daemon=True, name=f"tis-watch-{self.camera_name}").start()
        return True

    #: A camera that delivers nothing for this long is reported (once, and again when it recovers).
    STALL_S = 2.0

    def _watch(self):
        """Report pipeline errors (a USB camera dropping out posts one) and cameras that stop delivering
        frames. Nothing else listens to the bus, so without this a disconnect leaves a silent, frameless actor."""
        bus = self.pipeline.get_bus()
        kinds = Gst.MessageType.ERROR | Gst.MessageType.EOS | Gst.MessageType.WARNING
        stalled = False
        while not self._watch_stop.is_set():
            msg = bus.timed_pop_filtered(500 * Gst.MSECOND, kinds)
            if msg is not None:
                if msg.type == Gst.MessageType.ERROR:
                    err, dbg = msg.parse_error()
                    logger.error(f"[Camera {self.camera_name}] pipeline ERROR: {err.message} ({dbg})")
                elif msg.type == Gst.MessageType.WARNING:
                    err, dbg = msg.parse_warning()
                    logger.warning(f"[Camera {self.camera_name}] pipeline warning: {err.message}")
                else:
                    logger.error(f"[Camera {self.camera_name}] pipeline end-of-stream: camera gone?")
            if not self.sharing_on:
                continue
            idle = time.time() - self._last_frame_wall
            if not stalled and idle > self.STALL_S:
                stalled = True
                why = ("hardware trigger is on - is the pulse source running and wired to this camera's TRIGGER_IN?"
                       if getattr(self, 'hw_trigger_on', False) else "camera disconnected or stalled?")
                logger.error(f"[Camera {self.camera_name}] no frames for {idle:.1f} s (frame {self.frame_num}): {why}")
            elif stalled and idle < 0.5:
                stalled = False
                logger.warning(f"[Camera {self.camera_name}] frames again (frame {self.frame_num})")

    def _capture_time(self, buf):
        """Wall-clock time this buffer was captured, or None if the buffer has no timestamp."""
        if getattr(self, "_clock_offset", None) is None:
            return None
        pts = buf.pts
        if pts is None or pts == Gst.CLOCK_TIME_NONE:
            return None
        return (self._base_time + pts) / 1e9 + self._clock_offset

    def apply_settings(self, settings):
        """Set camera properties (tcam names -> values), in order, and log what the camera took.

        Order matters: put the *Auto entries before their manual values. A property the
        camera rejects is logged and skipped, not fatal -- a camera model that lacks one
        still runs.
        """
        applied = {}
        for name, value in (settings or {}).items():
            try:
                self.set_property(name, value)
                applied[name] = self.get_property(name)
            except Exception as error:
                logger.warning(f"[Camera {self.camera_name}] could not set {name}={value!r}: {error}")
        logger.info(f"[Camera {self.camera_name}] camera settings applied (read back): {applied}")
        return applied

    def enum_entries(self, property_name):
        """The values an enumeration property accepts (None if it is missing or not an enumeration)."""
        try:
            return list(self.source.get_tcam_property(property_name).get_enum_entries())
        except (GLib.Error, AttributeError):      # missing property / not an enumeration
            return None

    def apply_trigger(self, cfg):
        """Put the camera in hardware-trigger mode (cfg: camera_config.yaml `trigger`, see actors/hw_trigger.py).
        Returns the read-back report; properties the camera rejects are logged, not fatal."""
        from . import hw_trigger
        report = hw_trigger.apply(self.set_property, self.get_property, hw_trigger.settings(cfg), self.enum_entries)
        for row in hw_trigger.failures(report):
            logger.warning(f"[Camera {self.camera_name}] trigger: {row['name']}={row['wanted']!r} not applied ({row['error']})")
        mode_ok = any(r['name'] == 'TriggerMode' and r['ok'] for r in report)
        self.hw_trigger_on = mode_ok
        logger.info(f"[Camera {self.camera_name}] hardware trigger {'ON' if mode_ok else 'NOT enabled'}: {hw_trigger.summary(report)}")
        return report

    def release_trigger(self):
        """Back to free-running capture (the camera keeps TriggerMode across sessions otherwise, and would then wait for pulses forever)."""
        from . import hw_trigger
        self.hw_trigger_on = False
        for name, value in hw_trigger.FREE_RUN:
            try:
                self.set_property(name, value)
            except RuntimeError as error:
                logger.warning(f"[Camera {self.camera_name}] could not set {name}={value!r}: {error}")
    
    def start_sharing(self):
        """Start putting frames into the store (frames before this are dropped)."""
        self.sharing_on = True

        self.total_start_time = time.perf_counter()
        # the FPS log counts from here, not from start_pipeline (setup + the wait for the run to start
        # made it read 25 fps for a camera delivering 30.00)
        self.start_time = time.perf_counter()
        self.frame_count = 0
        self.total_delay = 0
        self.max_delay = 0
    
    def __on_new_buffer(self, appsink):
        """appsink callback, once per frame: numpy view -> store -> q_out, with timing."""
        frame_time = time.perf_counter()

        sample = appsink.get_property('last-sample')

        if sample is not None and self.sharing_on:
            self._last_frame_wall = time.time()
            buf = sample.get_buffer()
            camera_start = time.time()
            self.cameraStarts.append(camera_start)
            self.frameNums.append(self.frame_num)
            self.frameSent.append(False)
            capture_time = self._capture_time(buf)
            self.captureTimes.append(capture_time if capture_time is not None else float('nan'))
            # The camera clock identifies the trigger pulse; the host stamp jitters by ms under load. What is sent on is
            # the camera time moved onto the host clock, so frames of one pulse carry (nearly) equal times on all cameras.
            stats = self._stats_by_pts.get(buf.pts)
            camera_time = stats[0] / 1e9 if stats else float('nan')
            self.cameraTimes.append(camera_time)
            self.hwFrameCounts.append(stats[1] if stats else -1)
            if stats and capture_time is not None:
                self._clock_diffs.append(capture_time - camera_time)
                capture_time = camera_time + float(np.median(self._clock_diffs))

            # 1. GStreamer buffer -> numpy (already at stream size; sizes cached in open_device)
            t0 = time.perf_counter()
            frame = self.__convert_to_numpy(buf.extract_dup(0, buf.get_size()))
            if self.camera_name in self._vertically_flipped_cameras:
                # Flip vertically so image top becomes bottom for these mounts.
                frame = np.flip(frame, axis=[0,1]).copy()
            self.convert_latencies.append(time.perf_counter() - t0)

            try:
                # 2. store put
                t0 = time.perf_counter()
                data_id = self.client.put(frame)
                self.store_put_latencies.append(time.perf_counter() - t0)

                # 3. announce it (frame_num lets other actors match frames across logs)
                t0 = time.perf_counter()
                self.q_out.put([data_id, camera_start, self.frame_num, capture_time, camera_time])
                self.queue_put_latencies.append(time.perf_counter() - t0)
                self.frameSent[-1] = True

                self.camera_latencies.append(time.perf_counter() - frame_time)

                delay = time.perf_counter() - frame_time

                if delay > self.max_delay:
                    self.max_delay = delay

                self.total_delay += delay
                self.frame_count += 1
                self.total_frame_count += 1
                self.frame_num += 1

            except Exception as e:
                logger.warning(f"[Camera {self.camera_name}] Could not put frame in the store | {e}")

            if self.frame_count % 600 == 0 and self.frame_count > 0:
                total_time = time.perf_counter() - self.start_time

                logger.info(f"[Camera {self.camera_name}] reader FPS: {round(self.frame_count / total_time,2)} - avg delay: {self.total_delay/self.frame_count:.4f} - max delay: {self.max_delay:.4f}")

                self.total_delay = 0
                self.max_delay = 0
                self.frame_count = 0
                self.start_time = time.perf_counter()
        self.camera_latenciesFull.append(time.perf_counter() - frame_time)
        return Gst.FlowReturn.OK

    def __convert_to_numpy(self, data):
        ''' Convert a GStreamer sample to a numpy array.
            Dimensions come from self.out_height/self.out_width/self.bpp, cached
            once in open_device() -- the frame is always negotiated to exactly
            that size by the caps_out capsfilter, so there is nothing to look up
            per-frame. (Previously queried via caps.get_structure(0).get_value(),
            which was ~1.9 ms of GObject introspection per frame.)
            Adapted from https://gist.github.com/cbenhagen/76b24573fa63e7492fb6#file-gst-appsink-opencv-py-L34
        '''
        return np.ndarray((self.out_height, self.out_width, self.bpp), buffer=data, dtype=np.uint8)
    
    def stop_pipeline(self):
        """Stop the camera and save its timing logs (TIS*_<camera>.npy) to the run folder."""
        stop_time = time.perf_counter()
        self.sharing_on = False
        if hasattr(self, '_watch_stop'):
            self._watch_stop.set()
        
        self.pipeline.set_state(Gst.State.PAUSED)
        self.pipeline.set_state(Gst.State.READY)
        self.pipeline.set_state(Gst.State.NULL)

        if hasattr(self, 'total_start_time'):
            recording_duration = stop_time - self.total_start_time
            logger.info(f"[Camera {self.camera_name}] reader stopped. Total frames: {self.total_frame_count} - Recording duration: {recording_duration:.2f}s ({round(recording_duration/60,1)} min)")
        else:
            logger.info(f"[Camera {self.camera_name}] reader stopped. Total frames: {self.total_frame_count}")

        np.save(self.out_folder / f"TISlatencies_{self.camera_name}.npy", self.camera_latencies)
        np.save(self.out_folder / f"TISstarts_{self.camera_name}.npy", self.cameraStarts)
        np.save(self.out_folder / f"TISlatenciesFull_{self.camera_name}.npy", self.camera_latenciesFull)

        # Per-step breakdowns
        np.save(self.out_folder / f"TIS_convert_{self.camera_name}.npy", self.convert_latencies)
        np.save(self.out_folder / f"TIS_store_put_{self.camera_name}.npy", self.store_put_latencies)
        np.save(self.out_folder / f"TIS_queue_put_{self.camera_name}.npy", self.queue_put_latencies)
        np.save(self.out_folder / f"TIScapture_{self.camera_name}.npy", self.captureTimes)
        np.save(self.out_folder / f"TIScamtime_{self.camera_name}.npy", self.cameraTimes)
        np.save(self.out_folder / f"TIShwframe_{self.camera_name}.npy", np.asarray(self.hwFrameCounts, dtype=np.int64))
        # frame_num and sent flag of every row of TISstarts / TIScapture (a failed store put leaves frame_num unused, so it repeats)
        np.save(self.out_folder / f"TISframe_{self.camera_name}.npy", np.asarray(self.frameNums, dtype=np.int64))
        np.save(self.out_folder / f"TISsent_{self.camera_name}.npy", np.asarray(self.frameSent, dtype=bool))

        logger.info(f"TIS latencies saved to {self.out_folder}")

    def get_source(self):
        '''
        Return the source element of the pipeline.
        '''
        return self.source

    def list_properties(self):
        """Print every tcam property the camera exposes (display name and property name)."""
        property_names = self.source.get_tcam_property_names()

        for name in property_names:
            try:
                base = self.source.get_tcam_property(name)
                print("{}\t{}".format(base.get_display_name(),
                                      name))
            except Exception as error:
                raise RuntimeError(f"Failed to get property '{name}'") from error

    def get_property(self, property_name):
        """
        Return the value of the passed property.
        If something fails an
        exception is thrown.
        :param property_name: Name of the property to set
        :return: Current value of the property
        """
        try:
            baseproperty = self.source.get_tcam_property(property_name)
            val = baseproperty.get_value()
            return val
        except Exception as error:
            raise RuntimeError(f"Failed to get property '{property_name}'") from error

    def set_property(self, property_name, value):
        '''
        Pass a new value to a camera property. If something fails an
        exception is thrown.
        :param property_name: Name of the property to set
        :param value: Property value. Can be of type int, float, string and boolean
        '''
        try:
            baseproperty = self.source.get_tcam_property(property_name)
            baseproperty.set_value(value)
        except Exception as error:
            raise RuntimeError(f"Failed to set property '{property_name}'") from error

    def execute_command(self, property_name):
        '''
        Execute a command property like Software Trigger
        If something fails an exception is thrown.
        :param property_name: Name of the property to set
        '''
        try:
            baseproperty = self.source.get_tcam_property(property_name)
            baseproperty.set_command()
        except Exception as error:
            raise RuntimeError(f"Failed to execute '{property_name}'") from error