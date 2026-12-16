"""
Hardware trigger (external frame sync) settings for the TIS DFK 33UX252 cameras: pure logic, no GStreamer, so the same code
configures cameras in CameraReader (actors/TIS.py) and in scripts/trigger_check.py, and can be tested without hardware.

With the cameras free-running, each exposes at its own phase: at 60 fps up to 16.7 ms apart, which is millimetres of 3D error
on a moving fingertip. Wire one pulse train to every camera's TRIGGER_IN (docs: Markdown/hardware_sync_setup.md) and set
`camera_params.trigger.enabled: true` in config/camera_config.yaml: every camera then exposes on the same rising edge.

The property names are the camera's GenICam features (33U TRM sections 5.4-5.7). Their allowed values on the Linux/Aravis
backend are NOT always spelled as in the manual (the camera reports "Rising Edge", "Frame Start" with spaces), so values are
matched against the entries the camera itself reports (see `resolve`), ignoring case, spaces and underscores.
"""
import re

#: config/camera_config.yaml `camera_params.trigger` defaults (anything not given there)
DEFAULTS = dict(
    enabled=False,
    source='Line1',                 # TRIGGER_IN on the 12-pin connector only ("Any" would also accept a software trigger)
    activation='Rising Edge',       # the camera exposes on this edge of TRIGGER_IN
    exposure_mode='Frame Start',    # Frame Start: ExposureTime (camera_settings) sets the exposure; Exposure Active: the pulse width does
    low_latency=False,              # IMX low-latency mode forces TriggerOverlap Off: on the 33UX252 at 960x720 a pulse during readout is then
                                    # ignored, so a 60 Hz train gives 30 fps (12-16). Off: TriggerOverlap Readout, 60 fps, 0.03 ms interval jitter
    delay_us=None,                  # TriggerDelay, microseconds (None = leave the camera's value)
    debounce_us=None,               # TriggerDebouncer: input must be low this long before the next trigger is accepted
    denoise_us=None,                # TriggerDenoise: input must stay high this long to count as a trigger (rejects glitches)
    mask_us=None,                   # TriggerMask: triggers are ignored this long after one is accepted
    strobe=False,                   # STROBE_OUT = high during exposure, to check timing on a scope / logic analyser
    extra={},                       # any other camera properties, set before TriggerMode, e.g. {'TriggerOverlap': 'Off'}
)

#: what to set to return a camera to normal free-running capture
FREE_RUN = [('TriggerMode', 'Off'), ('StrobeEnable', 'Off')]


def merge(global_cfg, camera_cfg=None):
    """DEFAULTS <- camera_params.trigger <- the camera's own `trigger:` block (e.g. {enabled: false} to leave one camera free-running)."""
    cfg = dict(DEFAULTS)
    cfg.update(global_cfg or {})
    cfg.update(camera_cfg or {})
    cfg['extra'] = dict(DEFAULTS['extra'], **dict((global_cfg or {}).get('extra') or {}), **dict((camera_cfg or {}).get('extra') or {}))
    return cfg


def settings(cfg):
    """Ordered (property, value) list that puts a camera into hardware-trigger mode. TriggerMode comes last, so the camera
    only starts waiting for pulses once everything else is configured."""
    cfg = merge(cfg)
    items = [('TriggerSelector', cfg['exposure_mode']),
             ('TriggerSource', cfg['source']),
             ('TriggerActivation', cfg['activation']),
             ('IMXLowLatencyTriggerMode', bool(cfg['low_latency']))]
    for key, prop in (('delay_us', 'TriggerDelay'), ('debounce_us', 'TriggerDebouncer'),
                      ('denoise_us', 'TriggerDenoise'), ('mask_us', 'TriggerMask')):
        if cfg[key] is not None:
            items.append((prop, float(cfg[key])))
    items.extend(cfg['extra'].items())
    items.append(('StrobeEnable', 'On' if cfg['strobe'] else 'Off'))
    items.append(('TriggerMode', 'On'))
    return items


def _norm(text):
    return re.sub(r'[\s_\-]+', '', str(text)).lower()


def resolve(value, entries):
    """Match `value` to one of the camera's enumeration `entries` ignoring case, spaces and underscores
    ('RisingEdge' / 'rising_edge' -> 'Rising Edge'). Returns `value` unchanged if there are no entries or no match."""
    if not entries or isinstance(value, (bool, int, float)):
        return value
    for entry in entries:
        if _norm(entry) == _norm(value):
            return entry
    return value


def _same(wanted, got):
    if isinstance(wanted, bool) or isinstance(got, bool):
        return bool(wanted) == bool(got)
    if isinstance(wanted, (int, float)) and isinstance(got, (int, float)):
        return abs(float(wanted) - float(got)) <= 1e-6 * max(1.0, abs(float(wanted)))
    return _norm(wanted) == _norm(got)


def apply(set_fn, get_fn, items, entries_fn=None):
    """Apply (name, value) items with set_fn(name, value); read each back with get_fn(name).
    entries_fn(name) -> the camera's allowed values for an enumeration (or None). Never raises: returns a report, one dict per
    item {name, wanted, set, got, ok, error}, so one property a camera model lacks does not stop the rest."""
    report = []
    for name, wanted in items:
        row = dict(name=name, wanted=wanted, set=wanted, got=None, ok=False, error=None)
        try:
            entries = entries_fn(name) if entries_fn else None
            row['set'] = resolve(wanted, entries)
            set_fn(name, row['set'])
            row['got'] = get_fn(name)
            row['ok'] = _same(row['set'], row['got'])
            if not row['ok']:
                row['error'] = f"camera reports {row['got']!r}"
        except RuntimeError as error:      # TIS.set_property / get_property wrap every tcam error in RuntimeError
            row['error'] = str(error)
        report.append(row)
    return report


def failures(report):
    """The rows of an apply() report that did not take."""
    return [r for r in report if not r['ok']]


def summary(report):
    """One line per property, for the log."""
    return '; '.join(f"{r['name']}={r['got']!r}" if r['ok'] else f"{r['name']} FAILED ({r['error']})" for r in report)
