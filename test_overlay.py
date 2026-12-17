import time
import overlay_win as OV


class Fake:
    def __init__(self, **kw):
        self.log, self.pumps = [], 0

    def show(self, l, t, r, b):
        self.log.append(("show", (l, t, r, b)))

    def hide(self):
        self.log.append(("hide",))

    def pump(self):
        self.pumps += 1

    def close(self):
        self.log.append(("close",))


def make(**kw):
    holder = {}

    def factory(**k):
        holder["be"] = Fake()
        return holder["be"]
    ov = OV.HighlightOverlay(backend=factory, **kw)
    return ov, holder["be"]


def wait(cond, secs=1.5):
    end = time.time() + secs
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_shows_the_rect_and_hides_after_hold():
    ov, be = make(hold=0.1)
    assert ov.ok
    ov.set((100, 200, 160, 240))
    assert wait(lambda: ("show", (100, 200, 160, 240)) in be.log)
    ov.set(None)
    assert wait(lambda: ("hide",) in be.log)
    ov.close()
    assert wait(lambda: ("close",) in be.log)


def test_hides_itself_when_orders_stop_arriving():
    ov, be = make(ttl=0.15, hold=0.05)
    ov.set((10, 10, 70, 50))
    assert wait(lambda: ("show", (10, 10, 70, 50)) in be.log)
    assert wait(lambda: ("hide",) in be.log, 1.0)       # nadie refresca: desaparece solo (calibrando, pausa...)
    ov.close()


def test_small_jitter_does_not_redraw_but_real_moves_do():
    ov, be = make(ttl=5.0)
    ov.set((100, 100, 160, 140))
    assert wait(lambda: len([e for e in be.log if e[0] == "show"]) == 1)
    for dx in (1, -1, 2, 0, 1):
        ov.set((100 + dx, 100, 160 + dx, 140))
        time.sleep(0.04)
    assert len([e for e in be.log if e[0] == "show"]) == 1
    ov.set((300, 100, 360, 140))
    assert wait(lambda: len([e for e in be.log if e[0] == "show"]) == 2)
    ov.close()


def test_one_frame_without_target_does_not_make_the_frame_blink():
    ov, be = make(ttl=5.0, hold=0.3)
    ov.set((100, 100, 160, 140))
    assert wait(lambda: ("show", (100, 100, 160, 140)) in be.log)
    ov.set(None)
    time.sleep(0.1)
    ov.set((100, 100, 160, 140))                         # vuelve antes de 'hold'
    time.sleep(0.4)
    assert ("hide",) not in be.log
    ov.close()


def test_without_tk_or_display_the_overlay_is_inert_and_safe():
    def boom(**k):
        raise RuntimeError("no display")
    ov = OV.HighlightOverlay(backend=boom)
    assert not ov.ok and "no display" in ov.error
    ov.set((1, 1, 2, 2))
    ov.hide()
    ov.close()


def test_a_dying_backend_stops_the_thread_and_marks_not_ok():
    class Dies(Fake):
        def pump(self):
            raise RuntimeError("window gone")
    ov = OV.HighlightOverlay(backend=lambda **k: Dies())
    assert wait(lambda: not ov.ok)
    ov.set((1, 1, 2, 2))                                 # no debe lanzar
