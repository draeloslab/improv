"""Per-frame hardware statistics that tiscamera attaches to every buffer (TcamStatisticsMeta): the camera's own clock
(camera_time_ns) and frame counter. PyGObject exposes the meta only as an opaque Gst.Meta, so it is read through the C
library. camera_time_ns is what identifies the trigger pulse a frame was exposed on: the host capture time jitters by
several ms under load, the camera clock does not (actors/hw_trigger.py pulse_numbers)."""
import ctypes as C
import re

_gst = C.CDLL('libgstreamer-1.0.so.0')
_gobject = C.CDLL('libgobject-2.0.so.0')
_glib = C.CDLL('libglib-2.0.so.0')
_gobject.g_type_from_name.restype = C.c_size_t
_gobject.g_type_from_name.argtypes = [C.c_char_p]
_gst.gst_buffer_get_meta.restype = C.c_void_p
_gst.gst_buffer_get_meta.argtypes = [C.c_void_p, C.c_size_t]
_gst.gst_structure_to_string.restype = C.c_void_p
_gst.gst_structure_to_string.argtypes = [C.c_void_p]
_glib.g_free.argtypes = [C.c_void_p]


class _Meta(C.Structure):        # TcamStatisticsMeta: GstMeta {flags, info} followed by GstStructure *structure
    _fields_ = [('flags', C.c_uint), ('info', C.c_void_p), ('structure', C.c_void_p)]


def read(buf):
    """(camera_time_ns, frame_count) of a Gst.Buffer, or None if it carries no tcam statistics."""
    api = _gobject.g_type_from_name(b'TcamStatisticsMetaApi')      # registered once tcambin is loaded
    meta = _gst.gst_buffer_get_meta(hash(buf), api) if api else None   # hash(buf) is the GstBuffer pointer
    if not meta:
        return None
    text = _gst.gst_structure_to_string(_Meta.from_address(meta).structure)
    values = dict(re.findall(r'(\w+)=\(guint64\)(\d+)', C.string_at(text).decode()))
    _glib.g_free(text)
    if 'camera_time_ns' not in values:
        return None
    return int(values['camera_time_ns']), int(values.get('frame_count', 0))
