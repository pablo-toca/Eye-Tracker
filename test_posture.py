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
