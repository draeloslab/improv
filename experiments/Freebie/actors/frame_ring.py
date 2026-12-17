"""Camera frames in shared memory: one ring of frame slots per camera (or replayed video), written by its CameraReader /
Generator and read by every actor that needs pixels (processor, savers, GUI). Replaces the improv (Redis) store for frames:
writing a 960x720 RGB frame costs ~0.07 ms and reading one ~0.15 ms, where Redis took 1.5-7 ms per put and slowed down with
every camera and saver added (12-16, 7 cameras x 60 fps + savers: put 7 ms, the processor's fetch of 7 frames 44 ms;
at 120 fps the cameras could not keep up).

The frame message is unchanged except for msg[0], which is now a ref (ring name, slot, frame count) instead of a store key:

    ring = FrameRing.create('20261216-1530_top', (720, 960, 3))   # producer, once
    ref = ring.put(frame, flip=True)                               # producer, per frame (flip: rotate 180 degrees while copying)
    frame = get(ref)                                               # consumer: a copy, or None if the slot was overwritten first
    frames = get_many(refs)
    ring.close()                                                   # producer, at stop: removes /dev/shm/fes_<name>

A slot is reused after SLOTS frames (~2 s at 60 fps, ~1 s at 120), so a reader that falls further behind than that gets None
for the frame, as it got None for a frame that had expired from the store. fes-run.sh deletes rings a crashed run left behind.
"""
import mmap
import os
from multiprocessing import shared_memory

import cv2
import numpy as np

SLOTS = 128
PREFIX = 'fes_'
_HEADER = 4                 # int64: slots, height, width, channels


class FrameRing:
    """Shared memory = header, then the frame count held by each slot (-1 while it is written), then the slots."""

    def __init__(self, name, buf, shm=None):
        self.name, self.shm = name, shm          # shm: the producer's SharedMemory (None in a reader)
        slots, h, w, c = np.ndarray((_HEADER,), np.int64, buffer=buf)
        self.count = np.ndarray((slots,), np.int64, buffer=buf, offset=8 * _HEADER)
        self.frames = np.ndarray((slots, h, w, c), np.uint8, buffer=buf, offset=8 * (_HEADER + slots))
        self.n = 0

    @classmethod
    def create(cls, name, shape, slots=SLOTS):
        h, w, c = (int(x) for x in shape)
        shm = shared_memory.SharedMemory(name=PREFIX + name, create=True, size=8 * (_HEADER + slots) + slots * h * w * c)
        np.ndarray((_HEADER,), np.int64, buffer=shm.buf)[:] = (slots, h, w, c)
        ring = cls(shm.name, shm.buf, shm)
        ring.count[:] = -1
        ring.frames[:] = 0          # touch every page now, not while the first ~2 s of frames are written
        _attached[ring.name] = ring     # a reader in this same process uses it as is
        return ring

    def put(self, frame, flip=False):
        """Copy frame into the next slot (rotated 180 degrees if flip) and return its ref."""
        slot = self.n % len(self.count)
        self.count[slot] = -1
        if flip:
            cv2.flip(frame, -1, dst=self.frames[slot])
        else:
            np.copyto(self.frames[slot], frame)
        self.count[slot] = self.n
        self.n += 1
        return self.name, slot, self.n - 1

    def read(self, slot, n):
        """A copy of frame n from its slot, or None if the slot no longer (or not yet) holds it."""
        if self.count[slot] != n:
            return None
        frame = self.frames[slot].copy()
        return frame if self.count[slot] == n else None      # overwritten while it was copied

    def close(self):
        """Producer, at stop: unmap and remove the ring (readers that still map it keep their mapping)."""
        _attached.pop(self.name, None)
        self.count = self.frames = None
        self.shm.close()
        self.shm.unlink()


_attached = {}


def get(ref):
    """The frame a ref points to (a copy), or None if it has been overwritten."""
    name, slot, n = ref
    ring = _attached.get(name)
    if ring is None:
        # mapped read-only straight from /dev/shm: attaching with SharedMemory would register the ring with Python's resource
        # tracker (Python < 3.13), which then deletes it when this reader exits
        fd = os.open(f'/dev/shm/{name}', os.O_RDONLY)
        ring = _attached[name] = FrameRing(name, mmap.mmap(fd, 0, prot=mmap.PROT_READ))
        os.close(fd)
    return ring.read(slot, n)


def get_many(refs):
    return [get(r) for r in refs]
