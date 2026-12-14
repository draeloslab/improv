"""3D tracking of identical point objects (snacks) and of one fixed point (the mouth) seen by several calibrated cameras.
Pure numpy + scipy, no improv: the same code runs live (actors/object_tracker.py) and offline on recorded detections.

Per step and per tracked class (PointTracker3D.step):
  1. association: every live track is projected into each camera and takes the nearest free detection within tol_px;
     with >= 2 views it is re-triangulated. Detections left over in different cameras are paired (one batched DLT); a pair
     that reprojects within tol_px seeds a point, other cameras join it, and it needs min_views_new views and must lie in
     `volume` (two-view ghosts on an epipolar line rarely agree with a third camera).
  2. tracks: a new track is tentative until seen min_seen times (otherwise a false positive, dropped). A track unseen for
     max_gap frames ends: eaten if it ended within eaten_mm of the anchor (mouth), otherwise hidden (hand, board).
  3. stitch, the causal version of hoi_tracking.track.stitch: tracks confirmed this step take the label of a hidden one
     (Hungarian, cost = distance in mm + seconds hidden). A track that entered from outside joins only within stitch_mm
     (born within entry_mm of the volume's border; without volume / entry_mm: at the image edge in at least edge_frac
     of its views, the 2D rule of the offline tracker); one born inside the image is a hidden snack coming back, at any distance.
     Eaten snacks never come back. Every confirmed track has a label: the same label = the same snack.
An anchor class (Anchor3D) is one point: the best detection per camera, triangulated, median over the last `window` steps.
"""
import itertools
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .triangulate import triangulator

NOT_ALLOWED = 1e6   # cost of a pair that may not be stitched
STATES = ('tentative', 'visible', 'hidden', 'eaten')


@dataclass
class TrackParams:
    tol_px: float = 15          # reprojection error for a detection to belong to a point
    min_views_new: int = 3      # views a new point needs (an existing track keeps going with 2)
    volume: tuple = None        # ((x0, y0, z0), (x1, y1, z1)) mm: points outside are ignored; None = anywhere
    min_seen: int = 5           # frames a track must be seen to get a label
    max_gap: int = 20           # frames a track may be unseen before it is hidden / eaten
    stitch_mm: float = 60       # how far a snack entering from the edge may be from a hidden one to be it
    edge_px: float = 80         # a point this close to the image border ...
    edge_frac: float = 0.5      # ... in at least this fraction of its views entered from outside
    entry_mm: float = None      # with volume: born this close to the volume's border = entered (replaces the 2D rule)
    eaten_mm: float = 60        # a track ending this close to the anchor was eaten


class Views:
    """Triangulation and reprojection of single points; detections are given per calibration row as (n, 3) x, y, score."""

    def __init__(self, cgroup, method='dlt'):
        self.cg, self.tri = cgroup, triangulator(cgroup, method)
        self.n = len(cgroup.cameras)
        self.sizes = [cam.get_size() for cam in cgroup.cameras]

    def project(self, p3):
        """(N, 3) -> (C, N, 2); NaN points project to NaN."""
        ok = np.isfinite(p3).all(1)
        uv = self.cg.project(np.where(ok[:, None], p3, 0.0)).reshape(self.n, len(p3), 2)
        uv[:, ~ok] = np.nan
        return uv

    def solve(self, dets, views):
        """{row: detection index} -> point (3,), mean reprojection error (px)."""
        p = np.full((self.n, 1, 2), np.nan)
        for r, i in views.items():
            p[r, 0] = dets[r][i, :2]
        p3 = self.tri(p)[0]
        uv = self.project(p3[None])[:, 0]
        return p3, float(np.mean([np.linalg.norm(uv[r] - p[r, 0]) for r in views]))

    def near(self, p3, dets, used, tol, skip=()):
        """{row: index of the nearest free detection within tol px of p3's projection}."""
        uv = self.project(p3[None])[:, 0]
        views = {}
        for r, d in enumerate(dets):
            if r in skip or not len(d):
                continue
            e = np.linalg.norm(d[:, :2] - uv[r], axis=1)
            e[list(used[r])] = np.inf
            i = int(np.argmin(e))
            if e[i] < tol:
                views[r] = i
        return views

    def at_edge(self, dets, views, px, frac):
        """True if the point is within px of the image border in at least `frac` of its views."""
        near = [min(x, w - x, y, h - y) <= px for r, i in views.items() for (x, y), (w, h) in [(dets[r][i, :2], self.sizes[r])]]
        return np.mean(near) >= frac


class Track:
    def __init__(self, p3, views, err, frame, entered):
        self.p3, self.views, self.err = p3, views, err
        self.first = self.last = frame
        self.n_seen, self.state, self.entered, self.label = 1, 'tentative', entered, None


class PointTracker3D:
    """Identical point objects (snacks) -> 3D points with stable labels. step() once per camera step."""

    def __init__(self, views, fps, prm=TrackParams()):
        self.v, self.fps, self.prm = views, float(fps), prm
        self.tracks, self.next_label, self.events = [], 0, []   # events: (frame, label, 'new' | 'stitched' | 'hidden' | 'eaten')

    def step(self, dets, frame, anchor=None):
        """dets: per calibration row an (n, 3) array. frame: camera frame number. anchor: (3,) mouth or None.
        Returns the tracks with a label seen at this frame."""
        prm, used = self.prm, [set() for _ in dets]
        for t in sorted((t for t in self.tracks if t.state in ('tentative', 'visible')), key=lambda t: -t.last):
            views = self.v.near(t.p3, dets, used, prm.tol_px)
            if len(views) >= 2:
                t.p3, t.err = self.v.solve(dets, views)
                t.views, t.last, t.n_seen = views, frame, t.n_seen + 1
                for r, i in views.items():
                    used[r].add(i)
        for p3, views, err in self._seeds(dets, used):
            self.tracks.append(Track(p3, views, err, frame, self._entered(p3, dets, views)))
        self._confirm([t for t in self.tracks if t.state == 'tentative' and t.n_seen >= prm.min_seen], frame)
        for t in self.tracks:
            if t.state in ('tentative', 'visible') and frame - t.last > prm.max_gap:
                if t.state == 'tentative':
                    t.state = 'dropped'
                    continue
                near = anchor is not None and np.linalg.norm(t.p3 - anchor) <= prm.eaten_mm
                t.state = 'eaten' if near else 'hidden'
                self.events.append((frame, t.label, t.state))
        self.tracks = [t for t in self.tracks if t.state not in ('dropped', 'stitched')]
        return [t for t in self.tracks if t.label is not None and t.last == frame]

    def _seeds(self, dets, used):
        """New points from the detections no track took: [(p3, views, err)]."""
        free = [(r, i) for r, d in enumerate(dets) for i in range(len(d)) if i not in used[r]]
        pairs = [(a, b) for a, b in itertools.combinations(free, 2) if a[0] != b[0]]
        if not pairs:
            return []
        p = np.full((self.v.n, len(pairs), 2), np.nan)
        for j, (a, b) in enumerate(pairs):
            p[a[0], j], p[b[0], j] = dets[a[0]][a[1], :2], dets[b[0]][b[1], :2]
        X = self.v.tri(p)
        uv = self.v.project(X)
        idx = np.arange(len(pairs))
        ra, rb = [np.array([q[k][0] for q in pairs]) for k in (0, 1)]
        err = (np.linalg.norm(uv[ra, idx] - p[ra, idx], axis=1) + np.linalg.norm(uv[rb, idx] - p[rb, idx], axis=1)) / 2
        out = []
        for j in np.argsort(err):
            if not err[j] < self.prm.tol_px:
                break
            (a, ia), (b, ib) = pairs[j]
            if ia in used[a] or ib in used[b]:
                continue
            views = {a: ia, b: ib}
            views |= self.v.near(X[j], dets, used, self.prm.tol_px, skip=views)
            p3, e = self.v.solve(dets, views)
            if len(views) >= self.prm.min_views_new and self._inside(p3):
                out.append((p3, views, e))
                for r, i in views.items():
                    used[r].add(i)
        return out

    def _entered(self, p3, dets, views):
        prm = self.prm
        if prm.volume is not None and prm.entry_mm is not None:
            lo, hi = np.asarray(prm.volume, float)
            return bool(np.min(np.r_[p3 - lo, hi - p3]) <= prm.entry_mm)
        return self.v.at_edge(dets, views, prm.edge_px, prm.edge_frac)

    def _inside(self, p3):
        if self.prm.volume is None:
            return True
        lo, hi = np.asarray(self.prm.volume, float)
        return bool(np.all((p3 >= lo) & (p3 <= hi)))

    def _confirm(self, new, frame):
        """Tracks just seen min_seen times: the label of a hidden snack (stitch) or a new one."""
        pool = [t for t in self.tracks if t.state == 'hidden']
        cost = np.full((len(new), len(pool)), NOT_ALLOWED)
        for i, t in enumerate(new):
            for j, h in enumerate(pool):
                d = np.linalg.norm(t.p3 - h.p3)
                if not t.entered or d <= self.prm.stitch_mm:
                    cost[i, j] = d + (t.first - h.last) / self.fps
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < NOT_ALLOWED:
                new[i].label, pool[j].state = pool[j].label, 'stitched'
                self.events.append((frame, new[i].label, 'stitched'))
        for t in new:
            if t.label is None:
                t.label, self.next_label = self.next_label, self.next_label + 1
                self.events.append((frame, t.label, 'new'))
            t.state = 'visible'


class Anchor3D:
    """One point that hardly moves (the mouth): the best detection per camera, triangulated if it reprojects within tol_px,
    median over the last `window` steps (it is hidden by the hand exactly when a snack goes in)."""

    def __init__(self, views, tol_px=15, window=600):
        self.v, self.tol, self.buf = views, tol_px, deque(maxlen=window)

    def step(self, dets):
        views = {r: int(np.argmax(d[:, 2])) for r, d in enumerate(dets) if len(d)}
        if len(views) >= 2:
            p3, err = self.v.solve(dets, views)
            if err < self.tol:
                self.buf.append(p3)
        return np.median(self.buf, axis=0) if self.buf else None


class ObjectTracker3D:
    """Every class of a detector: classes = {name: {'role': 'track' | 'anchor', **params}}. A track class with
    `eaten_at: <anchor class>` uses that anchor for its eaten rule; anchor params: tol_px, window."""

    def __init__(self, cgroup, classes, fps):
        self.v = Views(cgroup)
        self.anchors, self.trackers, self.eaten_at = {}, {}, {}
        for name, p in classes.items():
            p = dict(p)
            role = p.pop('role', 'track')
            if role == 'anchor':
                self.anchors[name] = Anchor3D(self.v, **p)
            else:
                self.eaten_at[name] = p.pop('eaten_at', None)
                self.trackers[name] = PointTracker3D(self.v, fps, TrackParams(**p))

    def step(self, dets, frame):
        """dets: {class: per calibration row an (n, 3) array}. Returns {anchor: (3,) or None, track class: [Track]}."""
        out = {name: a.step(dets[name]) for name, a in self.anchors.items()}
        for name, t in self.trackers.items():
            out[name] = t.step(dets[name], frame, out.get(self.eaten_at[name]))
        return out
