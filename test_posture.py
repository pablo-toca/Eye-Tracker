import random
import posture_logic as P

S = (2880, 1800)
REF = [0.50, 0.50, 0.10, 0.20]


def mon(**k):
    m = P.PostureMonitor(**k)
    m.set_reference(REF)
    return m


def run(m, pose, t0, secs, step=1 / 30):
    t, ev = t0, []
    for _ in range(int(secs / step)):
        s, px, e = m.update(t, pose)
        if e:
            ev.append(e)
        t += step
    return ev, t


def test_no_reference_means_no_warnings():
    m = P.PostureMonitor()
    assert m.update(0.0, [0.5, 0.5, 0.1, 0.2]) == ("NOREF", 0.0, None) and m.text() == ""


def test_small_changes_are_ok_and_big_ones_warn_after_hold_time():
    m = mon()
    ev, t = run(m, [0.5, 0.5, 0.10, 0.195], 0, 3)           # cabeza_y -0.005 ~ 25 px
    assert ev == [] and m.state == "OK"
    ev, t = run(m, [0.5, 0.5, 0.10, 0.181], t, 1.0)          # -0.019 ~ 95 px, pero aun no pasa hold_s
    assert ev == []
    ev, t = run(m, [0.5, 0.5, 0.10, 0.181], t, 1.5)
    assert ev == ["enter"] and m.state == "DRIFT" and "pulsa R" in m.text()


def test_hysteresis_and_leave_when_posture_is_recovered():
    m = mon()
    run(m, [0.5, 0.5, 0.10, 0.17], 0, 3)
    assert m.state == "DRIFT"
    ev, t = run(m, [0.5, 0.5, 0.10, 0.19], 3, 2)             # ~50 px: aun por encima del 60 % del umbral (54)? no, 50<54
    assert ev == ["leave"] and m.state == "OK"
    # un solo pico breve no dispara el aviso
    m2 = mon()
    ev, t = run(m2, [0.5, 0.5, 0.10, 0.17], 0, 0.5)
    ev2, t = run(m2, REF, t, 3)
    assert ev + ev2 == []


def test_new_reference_after_R_clears_the_warning():
    m = mon()
    run(m, [0.5, 0.5, 0.10, 0.17], 0, 3)
    assert m.state == "DRIFT"
    m.set_reference([0.5, 0.5, 0.10, 0.17])                  # R / V: la pose actual pasa a ser la referencia
    assert m.state == "OK" and m.update(5.0, [0.5, 0.5, 0.10, 0.17])[1] == 0.0


def test_head_rotation_in_x_and_nose_translation_count_too():
    m = mon()
    assert m.drift_px([0.5, 0.5, 0.10 + 0.03, 0.2]) > 90
    assert m.drift_px([0.5 + 0.1, 0.5, 0.10, 0.2]) > 90


def test_fit_affine_recovers_scale_and_offset_from_five_points():
    # tu caso: escala vertical 0.88, horizontal 0.86 y desplazamiento Y de -238 px
    truth = [(0.5 * S[0], 0.5 * S[1]), (0.08 * S[0], 0.5 * S[1]), (0.92 * S[0], 0.5 * S[1]),
             (0.5 * S[0], 0.08 * S[1]), (0.5 * S[0], 0.92 * S[1])]
    c = (S[0] / 2, S[1] / 2)
    preds = [(c[0] + 0.86 * (x - c[0]) - 26, c[1] + 0.88 * (y - c[1]) - 238) for x, y in truth]
    aff = P.fit_affine(preds, truth, S)
    assert abs(aff[0] - 1 / 0.86) < 0.02 and abs(aff[2] - 1 / 0.88) < 0.02
    before = P.mean_error(preds, truth, P.IDENTITY, S)
    after = P.mean_error(preds, truth, aff, S)
    assert before > 200 and after < 5, (before, after)


def test_fit_affine_is_bounded_and_robust_to_noise():
    rng = random.Random(3)
    truth = [(1440, 900), (230, 900), (2650, 900), (1440, 144), (1440, 1656)]
    preds = [(x + rng.gauss(0, 40), y + rng.gauss(0, 40)) for x, y in truth]
    aff = P.fit_affine(preds, truth, S)
    assert 0.9 < aff[0] < 1.1 and 0.9 < aff[2] < 1.1 and abs(aff[1]) < 80 and abs(aff[3]) < 80
    # datos absurdos no producen correcciones locas
    wild = [(1440, 900), (1440, 900), (1440, 900), (1440, 900), (1440, 900)]
    aff = P.fit_affine(wild, truth, S)
    assert 0.6 <= aff[0] <= 1.7 and abs(aff[1]) <= 0.3 * S[0] and abs(aff[3]) <= 0.3 * S[1]


def test_compose_equals_applying_both_in_sequence():
    a1, a2 = (1.10, 30.0, 0.95, -40.0), (1.05, -12.0, 1.08, 25.0)
    for x, y in [(100, 200), (1440, 900), (2700, 1700)]:
        step = P.apply_affine(a1, x, y, S)
        seq = P.apply_affine(a2, step[0], step[1], S)
        one = P.apply_affine(P.compose(a1, a2), x, y, S)
        assert abs(seq[0] - one[0]) < 1e-6 and abs(seq[1] - one[1]) < 1e-6


def test_scale_about_centre_keeps_the_centre_when_offset_is_zero():
    # lo que garantiza que R siga fijando el centro tras una correccion V (R pone el desplazamiento a 0)
    assert P.apply_affine((1.3, 0.0, 0.8, 0.0), 1440, 900, S) == (1440.0, 900.0)


# ---------------------------------------------------------------------- PoseCompensator
import random
from posture_logic import PoseCompensator

def _pairs(c, n, noise, seed=1):
    rnd = random.Random(seed)
    Ktrue = [[0.0, 4000.0, 0, 0], [0, 5000.0, 0, 0]]   # px por unidad de pose (cabeza_y domina)
    for _ in range(n):
        dp = [rnd.uniform(-.02, .02), rnd.uniform(-.03, .03), rnd.uniform(-.01, .01), rnd.uniform(-.01, .01)]
        d = [sum(Ktrue[o][i] * dp[i] for i in range(4)) + rnd.gauss(0, noise) for o in range(2)]
        c.add(dp, d)

def test_comp_learns_linear_relation():
    c = PoseCompensator(); _pairs(c, 8, 5.0)
    assert c.fit() and c.active
    ox, oy = c.offset([0, 0.02, 0, 0])
    assert abs(oy - 100) < 40 and abs(ox - 80) < 40

def test_comp_inactive_with_few_pairs_or_noise():
    c = PoseCompensator(); _pairs(c, 2, 1.0)
    assert not c.fit() and c.offset([0, .03, 0, 0]) == (0.0, 0.0)
    r = random.Random(3); c2 = PoseCompensator()
    for _ in range(8):
        c2.add([r.uniform(-.03, .03) for _ in range(4)], [r.gauss(0, 120), r.gauss(0, 120)])
    c2.fit()
    assert not c2.active

def test_comp_ignores_tiny_moves_and_huge_corrections_and_roundtrips():
    c = PoseCompensator()
    assert not c.add([0.0001] * 4, [10, 10])
    assert not c.add([0, .03, 0, 0], [5000, 0])
    _pairs(c, 8, 3.0)
    c.fit()
    c2 = PoseCompensator.from_dict(c.to_dict())
    assert c2.active and c2.offset([0, .02, 0, 0]) == c.offset([0, .02, 0, 0])
    assert max(abs(v) for v in c.offset([0, 5, 0, 0])) <= 0.25 * 2880 + 1


# ---------------------------------------------------------------------- DistScale
from posture_logic import DistScale

def test_dist_scale_learns_slope_and_applies_capped_factor():
    d = DistScale()
    for rel in (0.05, -0.08, 0.10, -0.04, 0.07):
        assert d.add(rel, 1.5 * rel + 0.002)
    assert d.fit() and d.active and abs(d.k - 1.5) < 0.1
    assert abs(d.factor(0.1) - 1.15) < 0.02
    assert d.factor(5.0) == 1.25 and d.factor(-5.0) == 0.75        # tope
    assert DistScale.from_dict(d.to_dict()).active


def test_dist_scale_needs_pairs_ignores_small_moves_and_noise():
    d = DistScale()
    assert not d.add(0.005, 0.1) and not d.add(0.1, 0.9)             # cambio de distancia minimo / escala absurda
    d.add(0.05, 0.07); d.add(-0.05, -0.07)
    assert not d.fit() and d.factor(0.1) == 1.0
    r = random.Random(5); n = DistScale()
    for _ in range(8):
        n.add(r.choice([-0.1, 0.1]) * r.uniform(.5, 1), r.gauss(0, .1))
    n.fit()
    assert not n.active


# ---------------------------------------------------------------------- ClickAnchors
from posture_logic import ClickAnchors

RECT = (1000.0, 500.0, 1060.0, 540.0)      # centro (1030, 520)

def _fill(ca, t0=0.0, n=20, gaze=(1070, 540), rect=RECT, group=1, jitter=0.0):
    for i in range(n):
        j = jitter * (1 if i % 2 else -1)
        ca.push(t0 + i / 30, (gaze[0] + j, gaze[1] + j), [0.1, 0.2, 0.3, 0.4], 0.21, rect, group)
    return t0 + n / 30


def test_click_anchor_returns_residual_pose_and_distance():
    ca = ClickAnchors()
    t = _fill(ca)
    pose, dist, res = ca.evaluate(t)
    assert abs(res[0] - (-40)) < 1e-6 and abs(res[1] - (-20)) < 1e-6      # centro - mirada
    assert pose == [0.1, 0.2, 0.3, 0.4] and abs(dist - 0.21) < 1e-9


def test_click_anchor_rejects_ambiguous_or_unreliable_cases():
    for kw in (dict(group=2), dict(rect=None), dict(rect=(0.0, 0.0, 400.0, 300.0)),
               dict(gaze=(1400, 900)), dict(jitter=80.0)):
        ca = ClickAnchors()
        assert ca.evaluate(_fill(ca, **kw)) is None, kw
    ca = ClickAnchors(); ca.push(0.0, (1, 1), [0, 0, 0, 0], 0.2, RECT)
    assert ca.evaluate(0.1) is None                                         # pocas muestras
    ca = ClickAnchors(); _fill(ca, n=10)
    for i in range(10):                                                     # el boton cambia dentro de la ventana
        ca.push(0.34 + i / 30, (1070, 540), [0, 0, 0, 0], 0.2, (1050.0, 500.0, 1110.0, 540.0))
    assert ca.evaluate(0.7) is None


def test_click_anchor_min_gap_between_anchors():
    ca = ClickAnchors()
    t = _fill(ca)
    assert ca.evaluate(t) is not None
    assert ca.evaluate(t + 0.5) is None
    t2 = _fill(ca, t0=t + 4.0)
    assert ca.evaluate(t2) is not None