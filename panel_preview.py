"""Vista de la cámara dentro del panel, sin ventana aparte.

El tracker escribe cada fotograma (ya reducido) en una zona de MEMORIA COMPARTIDA y el panel la lee.
Todo ocurre en la RAM del propio equipo: no se guarda ninguna imagen en disco ni sale nada por red.

  panel   -> PreviewOwner : crea la zona (y la borra al cerrar)
  tracker -> PreviewWriter: se une a ella y escribe fotogramas BGR
"""
import os
import struct
import time

import numpy as np
from multiprocessing import shared_memory

MAX_W, MAX_H = 640, 360
HDR = 16                                   # seq, ancho, alto, reservado (uint32 cada uno)
SIZE = HDR + MAX_W * MAX_H * 3
_FMT = "<4I"


def default_name():
    return f"eyetracker_preview_{os.getpid()}"


def fit_size(w, h):
    """Tamaño que cabe en MAX_W x MAX_H manteniendo la proporción."""
    s = min(MAX_W / w, MAX_H / h, 1.0)
    return max(1, int(round(w * s))), max(1, int(round(h * s)))


class PreviewOwner:
    def __init__(self, name=None):
        self.name = name or default_name()
        try:                                # resto de una ejecución anterior que no se cerró bien
            old = shared_memory.SharedMemory(name=self.name)
            old.close()
            old.unlink()
        except Exception:
            pass
        self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=SIZE)
        struct.pack_into(_FMT, self.shm.buf, 0, 0, 0, 0, 0)
        self.last_seq = 0

    def read(self):
        """Devuelve (seq, imagen RGB HxWx3) si hay un fotograma nuevo; si no, None."""
        buf = self.shm.buf
        seq, w, h, _ = struct.unpack_from(_FMT, buf, 0)
        if seq == self.last_seq or not (0 < w <= MAX_W and 0 < h <= MAX_H):
            return None
        img = np.frombuffer(buf, dtype=np.uint8, count=w * h * 3, offset=HDR).reshape(h, w, 3).copy()
        if struct.unpack_from(_FMT, buf, 0)[0] != seq:      # el tracker escribió a mitad de lectura
            return None
        self.last_seq = seq
        return seq, img[:, :, ::-1]                          # BGR -> RGB

    def close(self):
        try:
            self.shm.close()
            self.shm.unlink()
        except Exception:
            pass


class PreviewWriter:
    def __init__(self, name, max_fps=15):
        self.shm = shared_memory.SharedMemory(name=name)
        self.min_dt = 1.0 / max_fps
        self._t = 0.0
        self.seq = 0

    def write(self, frame_bgr, now=None):
        now = time.time() if now is None else now
        if now - self._t < self.min_dt:
            return False
        self._t = now
        h0, w0 = frame_bgr.shape[:2]
        w, h = fit_size(w0, h0)
        if (w, h) != (w0, h0):
            import cv2
            frame_bgr = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        frame_bgr = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
        buf = self.shm.buf
        self.seq += 1
        struct.pack_into(_FMT, buf, 0, 0, w, h, 0)           # seq 0 = "escribiendo"
        buf[HDR:HDR + w * h * 3] = frame_bgr.tobytes()
        struct.pack_into(_FMT, buf, 0, self.seq, w, h, 0)
        return True

    def close(self):
        try:
            self.shm.close()
        except Exception:
            pass
