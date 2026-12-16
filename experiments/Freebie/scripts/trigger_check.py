"""
Check and debug the hardware frame sync (setup: Markdown/hardware_sync_setup.md). Needs the GStreamer/tcam env (the one fes-run uses),
run from experiments/Freebie. The cameras must not be open in another program.

    python scripts/trigger_check.py --list                    # attached cameras and the config's camera names
    python scripts/trigger_check.py --wiring                  # read every camera's TRIGGER_IN level (GPIn), read-only; --watch 10 for 10 s
    python scripts/trigger_check.py --sync [--seconds 10]     # trigger on, count frames per camera and measure how far apart they arrive
    python scripts/trigger_check.py --sync --free-run         # same with the trigger off = the baseline you are improving on
    python scripts/trigger_check.py --off                     # force TriggerMode Off on every camera (after a crashed run)

`--wiring` changes nothing on the camera. `--sync` turns TriggerMode On for the test and Off again at the end. The spread it prints is
frame arrival at the host (USB), good to about a millisecond: it shows the cameras fire together (triggered: ~<1-2 ms; free-running: spread
over the whole frame period), but for the true exposure alignment put a scope / logic analyser on the STROBE_OUT wires (`strobe: true`).
"""
import argparse
import queue
import sys
import time
from pathlib import Path

import numpy as np
import yaml

FREEBIE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FREEBIE))
from actors import hw_trigger                       # noqa: E402


class _Sink:
    """Stands in for the improv store client: frames are dropped, only the timestamps matter."""
    def put(self, _frame):
        return 0


def load():
    with open(FREEBIE / 'config' / 'camera_config.yaml') as f:
        return yaml.safe_load(f)


def open_cameras(config, which):
    from actors.TIS import TIS, SinkFormats
    params = config['camera_params']
    cams = []
    for n in which:
        cc = config['active_cameras'][n]['camera']
        cam = TIS(cc['name'], _Sink(), queue.Queue())
        # small stream = cheap; the capture mode (960x720 crop) is what the real run uses
        cam.open_device(cc['serial_id'], params['resolution']['width'], params['resolution']['height'], params['fps'],
                        SinkFormats.RGB, showvideo=False, max_buffers=1)
        if not cam.start_pipeline():
            print(f"  cam{n} {cc['name']}: pipeline did not start (plugged in? used by another program?)")
            continue
        # the same fixed exposure / gain the real run applies (CameraReader): a replugged camera reverts to ExposureTime
        # ~16.7 ms = the whole frame period, and every second pulse then arrives mid-exposure and is lost (30 fps)
        settings = dict(params.get('camera_settings') or {})
        settings.update(cc.get('settings') or {})
        cam.apply_settings(settings)
        cams.append((n, cc, cam))
    return cams


def cmd_list(config):
    import subprocess
    print(subprocess.run(['tcam-ctrl', '-l'], capture_output=True, text=True).stdout or "(tcam-ctrl not found)")
    for n, a in enumerate(config['active_cameras']):
        print(f"  camera_num {n}: {a['camera']['name']:<13} {a['camera']['serial_id']}")


def cmd_wiring(config, which, watch):
    """GPIn = the electrical level on TRIGGER_IN/STROBE pins as the camera sees it. Read-only."""
    cams = open_cameras(config, which)
    t_end = time.time() + watch
    seen = {n: set() for n, _, _ in cams}
    first = True
    while first or time.time() < t_end:
        first = False
        for n, cc, cam in cams:
            try:
                seen[n].add(int(cam.get_property('GPIn')))
            except RuntimeError as e:       # TIS.get_property wraps tcam errors
                seen[n].add(f'error: {e}')
        time.sleep(0.01)
    print(f"\nTRIGGER_IN level seen over {watch:.0f} s (GPIn): 0 = low, 1 = high")
    for n, cc, cam in cams:
        s = sorted(seen[n], key=str)
        verdict = ('toggles -> pulses arrive' if s == [0, 1] else
                   'stuck LOW (no pulse source, or TRG+/TRG- swapped / open)' if s == [0] else
                   'stuck HIGH (check polarity / ground)' if s == [1] else str(s))
        print(f"  cam{n} {cc['name']:<13} {s}  {verdict}")
        cam.stop_pipeline()


def cmd_off(config, which):
    cams = open_cameras(config, which)
    for n, cc, cam in cams:
        cam.release_trigger()
        print(f"  cam{n} {cc['name']}: TriggerMode = {cam.get_property('TriggerMode')}")
        cam.stop_pipeline()


def cmd_sync(config, which, seconds, free_run):
    cfg = hw_trigger.merge(config['camera_params'].get('trigger'))
    cfg['enabled'] = True
    cams = open_cameras(config, which)
    if not free_run:
        for n, cc, cam in cams:
            rep = cam.apply_trigger(cfg)
            bad = hw_trigger.failures(rep)
            print(f"  cam{n} {cc['name']}: trigger {'ON' if cam.hw_trigger_on else 'FAILED'}"
                  + (''.join(f"\n      {r['name']}: {r['error']}" for r in bad)))
    else:
        for n, cc, cam in cams:
            cam.release_trigger()
    stamps = {n: [] for n, _, _ in cams}
    for _, _, cam in cams:
        cam.start_sharing()
    t_end = time.time() + seconds
    while time.time() < t_end:
        time.sleep(0.05)
        for n, _, cam in cams:
            while True:
                try:
                    stamps[n].append(cam.q_out.get_nowait()[3])      # capture_time
                except queue.Empty:
                    break
    for n, _, cam in cams:
        cam.release_trigger()
        cam.stop_pipeline()

    print(f"\n{'free-running' if free_run else 'hardware-triggered'}, {seconds:.0f} s")
    t = {n: np.array([x for x in v if x == x]) for n, v in stamps.items()}
    for n, cc, _ in cams:
        d = np.diff(t[n]) * 1e3
        print(f"  cam{n} {cc['name']:<13} {len(t[n]):5d} frames ({len(t[n]) / seconds:5.1f}/s)"
              + (f"  interval median {np.median(d):6.2f} ms, p99 {np.percentile(d, 99):6.2f} ms" if len(d) > 5 else ''))
    ref = min(t, key=lambda n: len(t[n]) or 1e9) if all(len(v) for v in t.values()) else None
    if ref is None or len(t) < 2:
        print("  (need frames from >= 2 cameras to measure the spread)")
        return
    spreads = []
    for tr in t[ref][5:-5]:
        near = [t[n][np.argmin(np.abs(t[n] - tr))] for n in t]
        spreads.append((max(near) - min(near)) * 1e3)
    spreads = np.array(spreads)
    print(f"\n  spread between the {len(t)} cameras for the same frame: median {np.median(spreads):.2f} ms, "
          f"p95 {np.percentile(spreads, 95):.2f} ms, max {spreads.max():.2f} ms")
    print("  triggered should read ~<=2 ms; free-running is spread over up to one frame period (16.7 ms at 60 fps).")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--list', action='store_true')
    g.add_argument('--wiring', action='store_true')
    g.add_argument('--sync', action='store_true')
    g.add_argument('--off', action='store_true')
    ap.add_argument('--cameras', type=int, nargs='+', help='camera_num list (default: all active_cameras)')
    ap.add_argument('--seconds', type=float, default=10)
    ap.add_argument('--watch', type=float, default=3, help='--wiring: how long to watch the input')
    ap.add_argument('--free-run', action='store_true', help='--sync with the trigger off (baseline)')
    a = ap.parse_args()
    config = load()
    which = a.cameras if a.cameras is not None else list(range(len(config['active_cameras'])))
    if a.list:
        cmd_list(config)
    elif a.wiring:
        cmd_wiring(config, which, a.watch)
    elif a.off:
        cmd_off(config, which)
    else:
        cmd_sync(config, which, a.seconds, a.free_run)
