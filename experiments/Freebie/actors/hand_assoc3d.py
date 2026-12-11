"""Geometric cross-camera hand association, tracking and 3D stabilisation.

Replaces "match hands across cameras by MediaPipe's handedness label", which on
the rig pairs the monkey's hand in one camera with an experimenter's glove or the
other hand in another (~95 px median reprojection error, bone lengths varying
~60%). Here a hand only exists in 3D if its detections in
different cameras actually agree geometrically.

Per frame (HandTracker3D.step):
  1. every pair of detections from different cameras is triangulated (one
     batched DLT); pairs whose mean reprojection error is < tol_px and whose
     wrist->middle-MCP length is plausible seed a 3D hand;
  2. greedily (best pair first) other cameras' detections join a hand if they
     reproject within tol_px; each detection is used once;
  3. hands are matched to tracks by palm-centre distance (Hungarian, gate_mm);
     a track's side (right/left) is the sign of its accumulated handedness votes
     (score-weighted, across cameras and frames), so one camera's wrong label
     does not flip a hand;
  4. each side's output goes through a One-Euro filter per keypoint (MediaPipe's
     own landmark smoother); when a side is lost the last hand is held whole for
     hold_frames, and the filter resets when the palm jumps > reset_mm.

Tuned offline with scripts/tune3d (evaluate.py uses this module).
"""
import itertools
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

PALM = [0, 5, 9, 13, 17]          # wrist + the four MCPs (MediaPipe indices)


def chirality(p3):
    """(21, 3) hand -> c in mm: > 0 a RIGHT hand, < 0 a LEFT hand, NaN if undefined. n = (index MCP - wrist) x (pinky MCP -
    wrist) points out of the palm of a right hand and out of the back of a left hand (mirror images), and the fingers curl
    towards the palm: c = unit(n) . mean over the four fingers of (mean(PIP, DIP, tip) - MCP). Needs a right-handed world frame
    (aniposelib's). Near 0 when the fingers are straight. Checked on 699 hand-labelled hands of 9 free-behaviour recordings
    (hand_training/identity_eval.py): 96 % right where it answers, 93 % answered."""
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        n = np.cross(p3[5] - p3[0], p3[17] - p3[0])
        n = n / np.linalg.norm(n)
        curl = np.nanmean([np.nanmean(p3[k + 1:k + 4], 0) - p3[k] for k in (5, 9, 13, 17)], 0)
        return float(n @ curl)


class OneEuroHand:
    """One-Euro filter over a (21, 3) hand, with whole-hand hold and reset."""

    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0, fps=30.0,
                 hold_frames=5, reset_mm=60.0):
        """min_cutoff (Hz): smoothing at rest (lower = smoother, more lag). beta: how fast the cutoff rises with speed
        (higher = less lag when moving). d_cutoff (Hz): smoothing of the speed estimate. hold_frames: frames the last
        hand is repeated after it is lost. reset_mm: palm jump that restarts the filter instead of smoothing across it."""
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.fps, self.hold_frames, self.reset_mm = fps, hold_frames, reset_mm
        self.x = self.dx = None
        self.held = 0

    def _alpha(self, fc):
        """Exponential-smoothing weight for cutoff frequency fc (Hz) at this frame rate."""
        return 1.0 / (1.0 + self.fps / (2 * np.pi * fc))

    def step(self, z):
        """z: (21, 3) or None. Returns the filtered hand or None."""
        if z is None or np.isfinite(z[:, 0]).sum() < 15:
            if self.x is not None and self.held < self.hold_frames:
                self.held += 1
                return self.x.copy()
            self.x = None
            return None
        self.held = 0
        if self.x is not None:
            jump = np.linalg.norm(np.nanmean(z[PALM], 0) - np.nanmean(self.x[PALM], 0))
            if not np.isfinite(jump) or jump > self.reset_mm:
                self.x = None
        if self.x is None:
            self.x = z.copy()
            self.dx = np.zeros_like(z)
            return self.x.copy()
        zz = np.where(np.isfinite(z), z, self.x)        # a missing keypoint keeps its last value
        self.dx = self.dx + self._alpha(self.d_cutoff) * ((zz - self.x) * self.fps - self.dx)
        self.x = self.x + self._alpha(self.min_cutoff + self.beta * np.abs(self.dx)) * (zz - self.x)
        return self.x.copy()


class HandTracker3D:
    """cgroup: aniposelib CameraGroup. Detections are given per frame as a list of
    (calib_row, xy (21, 2) in calibration pixels, label 0=right/1=left, score[, weights (21,)]).
    xy may hold NaN keypoints (DLC: below the likelihood threshold); weights are per-keypoint confidences used by
    the triangulation (None = equal)."""

    def __init__(self, cgroup, tol_px=15.0, size_mm=(20.0, 200.0), gate_mm=100.0,
                 max_miss=10, smooth=None, fps=30.0, join_tol_px=None, keypoint_tol_px=None, hold_tol_px=None,
                 triangulate=None, min_common=6, side_rule=None):
        """cgroup: aniposelib CameraGroup. tol_px: reprojection error for two detections to seed a hand.
        size_mm: plausible wrist -> middle-MCP length. gate_mm: palm distance to stay the same track. max_miss:
        frames a track survives unseen. smooth: OneEuroHand kwargs, or False for raw output.
        join_tol_px: a further camera joins the hand if its MEDIAN keypoint error is below this (None = mean error
        below tol_px). keypoint_tol_px: per keypoint, views reprojecting worse than this are dropped (the
        worst first, down to 2 views) and the keypoint re-triangulated (None = off). hold_tol_px: hysteresis -- a
        camera that was in the hand last frame stays in while its median keypoint error is below this (None = off).
        Why: with all-or-nothing camera membership the hand's camera set changed ~8x/s on 4 cameras and
        each change moved the joint angles ~4-5 deg (>10 deg in ~20% of changes); one occluded finger's guessed
        landmarks pushed a whole camera out.
        triangulate: fn(points (C, N, 2), weights (C, N) or None) -> (N, 3), e.g. actors/triangulate.triangulator
        (None = aniposelib's unweighted DLT). min_common: keypoints two detections must share to be compared (only
        matters for partial hands). side_rule: None = a hand's right/left comes from accumulated handedness votes; a dict
        {row, center_x, leftmost_side[, axis]} = from where it is in camera `row`'s image (for detectors with no handedness).
        axis 0 (default) orders hands left to right; 1 top to bottom ("leftmost" is then the highest, center_x half the height).
        {'mode': 'chirality', 'clip_mm': c}: each frame a hand's vote is its own 3D chirality (chirality(), clipped to +-c mm,
        + = left), summed along its track; of two live hands the one with the larger sum is left, the other right; a lone
        hand goes by the sign of its sum. Detector handedness labels are ignored (rtmpose has none)."""
        self.cg = cgroup
        self.nrows = len(cgroup.cameras)
        self.tol, self.size_mm, self.gate, self.max_miss = tol_px, size_mm, gate_mm, max_miss
        self.tracks = []
        self.next_id = 0
        smooth = {} if smooth is None else smooth
        self.smooth_on = smooth is not False
        self.filters = [OneEuroHand(fps=fps, **(smooth or {})) for _ in range(2)]
        self.last_errors = []
        self.join_tol = join_tol_px
        self.kp_tol = keypoint_tol_px
        self.hold_tol = hold_tol_px
        self.prev_rows = set()           # cameras in the output hands last frame (for hold_tol_px)
        self.tri = triangulate or (lambda p, w=None: cgroup.triangulate(p, progress=False))
        self.min_common = min_common
        self.side_rule = side_rule

    @staticmethod
    def _w(det):
        """Per-keypoint weights of a detection (None if it carries none)."""
        return det[4] if len(det) > 4 else None

    def _size_ok(self, p3):
        """Wrist -> middle-MCP length plausible. A partial hand missing either point is judged by palm width
        instead (index MCP -> pinky MCP is ~0.8x that length); with neither it passes on reprojection alone."""
        size = np.linalg.norm(p3[9] - p3[0])
        if not np.isfinite(size):
            size = np.linalg.norm(p3[5] - p3[17]) / 0.8
        return (not np.isfinite(size)) or self.size_mm[0] <= size <= self.size_mm[1]

    # ------------------------------------------------------------ geometry
    def _stack(self, views):
        """[(row, (21, 2) px[, (21,) weights])] -> points (C, 21, 2), weights (C, 21) or None."""
        p = np.full((self.nrows, 21, 2), np.nan)
        w = np.zeros((self.nrows, 21))
        weighted = False
        for v in views:
            p[v[0]] = v[1]
            if len(v) > 2 and v[2] is not None:
                w[v[0]] = v[2]; weighted = True
            else:
                w[v[0]] = 1.0
        return p, (w if weighted else None)

    def _triangulate(self, views):
        """[(calibration row, (21, 2) pixels[, weights])] -> (21, 3) mm."""
        return self.tri(*self._stack(views))

    def _view_error(self, p3, row, xy, stat=np.nanmean):
        """Mean (or `stat`) reprojection error (px) of a 3D hand in one camera (inf if no keypoint in common)."""
        e = np.linalg.norm(self.cg.project(p3)[row] - xy, axis=1)
        return float(stat(e)) if np.isfinite(e).any() else np.inf

    def _chir_conflict(self, p3, votes):
        """True if the 3D hand's chirality clearly contradicts a track's side: side_rule match_mm set, the track's vote
        is confident (|votes| >= match_votes, + = left) and c points the other way by more than match_mm."""
        r = self.side_rule
        if not self._chirality_mode() or r.get('match_mm') is None or abs(votes) < r.get('match_votes', 100.0):
            return False
        c = chirality(p3)
        return bool(np.isfinite(c) and c * np.sign(votes) > r['match_mm'])      # left track (votes > 0) wants c < 0

    def _near_votes(self, p3):
        """Vote of the nearest track (palm distance within gate_mm), 0 if none."""
        best, v = self.gate, 0.0
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            for t in self.tracks:
                d = np.nanmean(np.linalg.norm(t['p3'][PALM] - p3[PALM], axis=1))
                if np.isfinite(d) and d < best:
                    best, v = d, t['votes']
        return v

    def _robust_triangulate(self, views):
        """Triangulate every keypoint from all views, then repeatedly drop each keypoint's worst view while it
        reprojects worse than keypoint_tol_px and more than 2 views remain (2 rounds is enough with 4 cameras)."""
        p, w = self._stack(views)
        p3 = self.tri(p, w)
        if self.kp_tol is None or len(views) < 3:
            return p3
        for _ in range(2):
            err = np.linalg.norm(self.cg.project(p3) - p, axis=2)               # (rows, 21), NaN where no view
            n = np.isfinite(err).sum(0)
            worst = np.nanargmax(np.where(np.isfinite(err), err, -1), axis=0)
            drop = (n > 2) & (np.nanmax(np.where(np.isfinite(err), err, -1), axis=0) > self.kp_tol)
            if not drop.any():
                break
            p[worst[drop], np.flatnonzero(drop)] = np.nan
            p3 = self.tri(p, w)
        return p3

    def associate(self, dets):
        """Returns a list of hands: dict(p3, members=[det indices], votes, err)."""
        pairs = [(a, b) for a, b in itertools.combinations(range(len(dets)), 2)
                 if dets[a][0] != dets[b][0]]
        if not pairs:
            return []
        P = len(pairs)
        arr = np.full((self.nrows, P, 21, 2), np.nan)
        wts = np.zeros((self.nrows, P, 21))
        weighted = any(self._w(d) is not None for d in dets)
        for j, (a, b) in enumerate(pairs):
            for x in (a, b):
                arr[dets[x][0], j] = dets[x][1]
                wts[dets[x][0], j] = self._w(dets[x]) if self._w(dets[x]) is not None else 1.0
        p3 = self.tri(arr.reshape(self.nrows, -1, 2),
                      wts.reshape(self.nrows, -1) if weighted else None).reshape(P, 21, 3)
        proj = self.cg.project(p3.reshape(-1, 3)).reshape(self.nrows, P, 21, 2)
        cand = []
        for j, (a, b) in enumerate(pairs):
            if np.isfinite(p3[j, :, 0]).sum() < self.min_common:
                continue
            with np.errstate(all='ignore'):
                e = np.mean([np.nanmean(np.linalg.norm(proj[dets[x][0], j] - dets[x][1], axis=1))
                             for x in (a, b)])
            if e < self.tol and self._size_ok(p3[j]) and not self._chir_conflict(p3[j], self._near_votes(p3[j])):
                cand.append((e, a, b))
        cand.sort()
        used, hands = set(), []
        for _, a, b in cand:
            if a in used or b in used:
                continue
            members = [a, b]
            rows = {dets[a][0], dets[b][0]}
            views = [(dets[a][0], dets[a][1], self._w(dets[a])), (dets[b][0], dets[b][1], self._w(dets[b]))]
            p = self._triangulate(views)
            nv = self._near_votes(p)
            for x in range(len(dets)):
                if x in used or x in members or dets[x][0] in rows:
                    continue
                if self.hold_tol is not None and dets[x][0] in self.prev_rows:
                    ok = self._view_error(p, dets[x][0], dets[x][1], np.nanmedian) < self.hold_tol
                elif self.join_tol is None:
                    ok = self._view_error(p, dets[x][0], dets[x][1]) < self.tol
                else:
                    ok = self._view_error(p, dets[x][0], dets[x][1], np.nanmedian) < self.join_tol
                if ok and self._chir_conflict(self._triangulate(views + [(dets[x][0], dets[x][1], self._w(dets[x]))]), nv):
                    ok = False                       # this camera's hand would flip the hand's chirality
                if ok:
                    members.append(x); rows.add(dets[x][0])
                    views.append((dets[x][0], dets[x][1], self._w(dets[x])))
            if len(members) > 2:
                p = self._robust_triangulate(views)
            used.update(members)
            votes = sum((1.0 if dets[x][2] == 1 else -1.0) * dets[x][3] for x in members)   # + = left
            err = float(np.mean([self._view_error(p, v[0], v[1]) for v in views]))
            hands.append(dict(p3=p, members=members, votes=votes, err=err))
        if self._chirality_mode() and self.side_rule.get('reassign') and hands:
            self._reassign(dets, hands, used)
        return hands

    def _reassign(self, dets, hands, used):
        """side_rule reassign: a detection that sits on the wrong hand is MOVED to the hand that explains it, not dropped.
        (1) a member whose reprojection error is under half its own hand's and under tol on another hand that has no view
        from that camera moves there (a hand keeps >= 2 views); if that hand already has a view from the camera and
        swapping the two lowers both errors, they swap. (2) a detection no hand took (e.g. refused by the chirality gate)
        joins the hand it reprojects best on, if under tol, that hand has no view from its camera, and the join does not
        contradict the hand's chirality. Every changed hand is re-triangulated."""
        err = lambda h, x: self._view_error(h['p3'], dets[x][0], dets[x][1])
        view = lambda x: (dets[x][0], dets[x][1], self._w(dets[x]))
        row_of = lambda h: {dets[x][0]: x for x in h['members']}
        changed = set()
        for hi, h in enumerate(hands):
            for x in list(h['members']):
                own = err(h, x)
                best = None
                for gi, g in enumerate(hands):
                    if gi == hi:
                        continue
                    y = row_of(g).get(dets[x][0])
                    if y is None:
                        e = err(g, x)
                        if len(h['members']) > 2 and e < self.tol and e < 0.5 * own and (best is None or e < best[0]):
                            best = (e, gi, None)
                    else:
                        e_x, e_y = err(g, x), err(h, y)
                        if max(e_x, e_y) < self.tol and e_x + e_y < 0.5 * (own + err(g, y)) and (best is None or e_x < best[0]):
                            best = (e_x, gi, y)
                if best is None:
                    continue
                _, gi, y = best
                g = hands[gi]
                h['members'].remove(x); g['members'].append(x)
                if y is not None:
                    g['members'].remove(y); h['members'].append(y)
                changed |= {hi, gi}
        for x in range(len(dets)):
            if x in used:
                continue
            cands = sorted((err(g, x), gi) for gi, g in enumerate(hands) if dets[x][0] not in row_of(g))
            for e, gi in cands:
                if e >= self.tol:
                    break
                g = hands[gi]
                if self._chir_conflict(self._triangulate([view(m) for m in g['members']] + [view(x)]), self._near_votes(g['p3'])):
                    continue
                g['members'].append(x); used.add(x); changed.add(gi)
                break
        for gi in changed:
            g = hands[gi]; views = [view(m) for m in g['members']]
            g['p3'] = self._robust_triangulate(views) if len(views) > 2 else self._triangulate(views)
            g['err'] = float(np.mean([self._view_error(g['p3'], v[0], v[1]) for v in views]))

    # ------------------------------------------------------------ tracking
    def _lateral(self, p3, row, axis=0):
        """Palm position along camera `row`'s image x, or y with axis=1 (calibration pixels); inf if the hand has no palm keypoint."""
        with np.errstate(all='ignore'):
            pts = p3[PALM]
            ok = np.isfinite(pts).all(1)
            if not ok.any():
                ok = np.isfinite(p3).all(1); pts = p3
            if not ok.any():
                return np.inf
            return float(np.nanmean(self.cg.project(pts[ok].mean(0, keepdims=True))[row][:, axis]))

    def _assign_sides(self, live):
        """side_rule: set t['side'] on the live tracks. Two or more: the two oldest, ordered left to right in the reference image;
        otherwise a track that already has a side keeps it, and a new one goes by which half of the image it is in."""
        r = self.side_rule
        if self._chirality_mode():                # the hand with more left evidence is left; a lone hand by its own sign
            if len(live) >= 2:
                pair = sorted(sorted(live, key=lambda t: -t['age'])[:2], key=lambda t: t['votes'])
                pair[0]['side'], pair[1]['side'] = 0, 1
                rest = [t for t in live if all(t is not q for q in pair)]       # by identity: tracks hold arrays
            else:
                rest = live
            for t in rest:
                t['side'] = 1 if t['votes'] > 0 else 0
            return
        xs = {id(t): self._lateral(t['p3'], r['row'], r.get('axis', 0)) for t in live}
        if len(live) >= 2:
            pair = sorted(sorted(live, key=lambda t: -t['age'])[:2], key=lambda t: xs[id(t)])
            pair[0]['side'], pair[1]['side'] = r['leftmost_side'], 1 - r['leftmost_side']
        for t in live:
            if t.get('side') is None:
                t['side'] = r['leftmost_side'] if xs[id(t)] < r['center_x'] else 1 - r['leftmost_side']

    def _chirality_mode(self):
        return isinstance(self.side_rule, dict) and self.side_rule.get('mode') == 'chirality'

    def step(self, dets):
        """Returns (points_3d (42, 3) right block then left, side_of_det list:
        0/1 for detections that ended up in an output hand, else None)."""
        hands = self.associate(dets) if len(dets) >= 2 else []
        if self._chirality_mode():
            clip = float(self.side_rule.get('clip_mm', 20.0))
            for h in hands:
                c = chirality(h['p3'])
                h['chirality'] = c
                h['votes'] = 0.0 if not np.isfinite(c) else -float(np.clip(c, -clip, clip))     # + = left
        self.last_errors = [h['err'] for h in hands]
        pairs = []
        if self.tracks and hands:
            with warnings.catch_warnings():          # partial (dlc) hands can share no palm point: NaN -> no match
                warnings.simplefilter('ignore', RuntimeWarning)
                C = np.array([[np.nanmean(np.linalg.norm(t['p3'][PALM] - h['p3'][PALM], axis=1))
                               for h in hands] for t in self.tracks])
            C = np.nan_to_num(C, nan=1e9)
            for a, t in enumerate(self.tracks):          # never continue a track with a hand of the other side
                for b, h in enumerate(hands):
                    if self._chir_conflict(h['p3'], t['votes']):
                        C[a, b] = 1e9
            ti, hi = linear_sum_assignment(C)
            pairs = [(a, b) for a, b in zip(ti, hi) if C[a, b] < self.gate]
        matched_t = {a for a, _ in pairs}
        matched_h = {b for _, b in pairs}
        for a, b in pairs:
            t = self.tracks[a]
            t.update(p3=hands[b]['p3'], miss=0, votes=t['votes'] + hands[b]['votes'],
                     age=t['age'] + 1, hand=hands[b])
        for a, t in enumerate(self.tracks):
            if a not in matched_t:
                t['miss'] += 1; t['hand'] = None
        self.tracks = [t for t in self.tracks if t['miss'] <= self.max_miss]
        for b, h in enumerate(hands):
            if b not in matched_h:
                self.tracks.append(dict(p3=h['p3'], miss=0, votes=h['votes'], age=1,
                                        id=self.next_id, hand=h))
                self.next_id += 1

        out = np.full((42, 3), np.nan)
        side_of_det = [None] * len(dets)
        live = [t for t in self.tracks if t['miss'] == 0]
        if self.side_rule is not None and live:
            self._assign_sides(live)
        for side in (0, 1):
            cands = ([t for t in live if t.get('side') == side] if self.side_rule is not None
                     else [t for t in live if (t['votes'] > 0) == bool(side)])
            best = max(cands, key=lambda t: t['age']) if cands else None
            raw = best['p3'] if best is not None else None
            if best is not None:
                for x in best['hand']['members']:
                    side_of_det[x] = side
            p = self.filters[side].step(raw) if self.smooth_on else raw
            if p is not None:
                out[side * 21:side * 21 + 21] = p
        self.prev_rows = {dets[x][0] for x, sd in enumerate(side_of_det) if sd is not None}
        return out, side_of_det


def glove_mask(frame_hsv, xy, teal=(85, 112, 60), white=None):
    """True if the hand's keypoints sit on an experimenter's glove (OpenCV HSV).
    Measured: teal nitrile glove H~98 S~100; monkey hand H~8 S~48 V~47."""
    h, w = frame_hsv.shape[:2]
    samples = []
    for x, y in np.asarray(xy, dtype=float):
        if np.isfinite(x) and 2 <= x < w - 2 and 2 <= y < h - 2:
            xi, yi = int(x), int(y)
            samples.append(frame_hsv[yi - 2:yi + 3, xi - 2:xi + 3].reshape(-1, 3))
    if not samples:
        return False
    hh, ss, vv = np.median(np.concatenate(samples), axis=0)
    if teal is not None and teal[0] <= hh <= teal[1] and ss >= teal[2]:
        return True
    if white is not None and ss <= white[0] and vv >= white[1]:
        return True
    return False
