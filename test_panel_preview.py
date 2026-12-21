import numpy as np
import pytest

import panel_preview as PP


def test_roundtrip_and_color_order():
    o = PP.PreviewOwner("eyetracker_test_a")
    try:
        w = PP.PreviewWriter("eyetracker_test_a")
        assert o.read() is None
        f = np.zeros((360, 640, 3), np.uint8)
        f[..., 0] = 200                                   # canal B (BGR)
        assert w.write(f, now=10.0)
        seq, img = o.read()
        assert img.shape == (360, 640, 3) and img[0, 0, 2] == 200      # en RGB pasa a ser el canal R
        assert o.read() is None                                          # mismo fotograma: nada nuevo
        w.close()
    finally:
        o.close()


def test_rate_limit_and_resize():
    pytest.importorskip("cv2")
    o = PP.PreviewOwner("eyetracker_test_b")
    try:
        w = PP.PreviewWriter("eyetracker_test_b", max_fps=10)
        big = np.zeros((720, 1280, 3), np.uint8)
        assert w.write(big, now=1.0)
        assert not w.write(big, now=1.05)                 # demasiado pronto
        assert w.write(big, now=1.2)
        seq, img = o.read()
        assert img.shape == (360, 640, 3) and seq == 2
        w.close()
    finally:
        o.close()


def test_fit_size_keeps_aspect():
    assert PP.fit_size(1280, 720) == (640, 360)
    assert PP.fit_size(640, 480) == (480, 360)
    assert PP.fit_size(320, 240) == (320, 240)
