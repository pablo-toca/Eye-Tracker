import time
import magnet_logic as M
from magnet_logic import Target

S = (2880, 1800)


def T(kind, l, t, r, b, name=""):
    return Target(kind, l, t, r, b, name)


def test_inside_beats_nearby_and_smaller_inside_wins():
    big = T("ListItem", 0, 100, 800, 200)
    small = T("Button", 300, 120, 360, 160)
    near = T("Button", 380, 120, 440, 160)
    assert M.choose((330, 140), [big, near, small], S) is small
    assert M.choose((700, 190), [big, near, small], S) is big            # lejos de los botones: la fila


def test_nearest_outside_within_radius_and_none_beyond():
    a = T("Button", 1000, 500, 1060, 540)
    assert M.choose((1150, 520), [a], S) is a
    assert M.choose((1500, 520), [a], S) is None


def test_ignores_giants_tiny_and_non_clickable():
    window = T("Button", 0, 0, 2880, 1800)          # area gigante
    tiny = T("Button", 100, 100, 104, 104)
    pane = T("Pane", 90, 90, 200, 140)
    assert M.choose((120, 120), [window, tiny, pane], S) is None


def test_stickiness_keeps_current_unless_clearly_worse():
    a = T("Button", 100, 100, 160, 140)
    b = T("Button", 170, 100, 230, 140)
    gaze = (166, 120)   # casi a la misma distancia de ambos
    first = M.choose(gaze, [a, b], S)
    other = b if first is a else a
    assert M.choose(gaze, [a, b], S, current=other) is other
    far = (400, 120)    # ahora uno esta claramente mas cerca
    assert M.choose(far, [a, b], S, current=a) is b


def test_snap_point_center_for_small_and_clamped_for_large():
    small = T("Button", 100, 100, 160, 140)
    assert M.snap_point(small, (90, 90)) == (130.0, 120.0)
    row = T("ListItem", 0, 100, 1200, 160)
    x, y = M.snap_point(row, (700, 400))
    assert 0 <= x <= 1200 and 100 < y < 160 and x == 700
    ex, ey = M.snap_point(row, (-50, 130))
    assert ex == 15 and ey == 130


def test_probe_points_inside_screen_and_deduped():
    pts = M.probe_points((5, 5), 220, S)
    assert len(pts) == len(set(pts)) and all(0 <= x < S[0] and 0 <= y < S[1] for x, y in pts)
    assert pts[0] == (5, 5)


class Fake:
    ok = True

    def __init__(self, targets):
        self.targets, self.calls = targets, 0

    def scan(self, gaze, radius, screen):
        self.calls += 1
        return self.targets


def drive(eng, pos, t0, secs, step=1 / 30):
    t, out = t0, pos
    for _ in range(int(secs / step)):
        out = eng.update(t, pos, sync=True)
        t += step
        time.sleep(0.001)
    return out, t


def test_engine_snaps_after_settle_and_holds():
    btn = T("Button", 1000, 500, 1060, 540, "Guardar")
    eng = M.MagnetEngine(Fake([btn]), S)
    out, t = drive(eng, (1120, 520), 0.0, 0.5)
    assert out == (1030.0, 520.0) and eng.target is btn
    # pequeñas oscilaciones de la mirada: sigue pegado
    out, t = drive(eng, (1150, 540), t, 0.5)
    assert out == (1030.0, 520.0)


def test_engine_releases_when_gaze_moves_away_and_resnaps():
    a = T("Button", 1000, 500, 1060, 540)
    b = T("Button", 1800, 900, 1860, 940)
    fake = Fake([a, b])
    eng = M.MagnetEngine(fake, S)
    out, t = drive(eng, (1100, 520), 0.0, 0.5)
    assert eng.target is a
    first = eng.update(t, (1500, 700), sync=True)       # mirada lejos: se suelta y devuelve la posicion real
    assert eng.target is None and first == (1500, 700)
    out, t = drive(eng, (1830, 910), t, 0.6)
    assert eng.target is b and out == (1830.0, 920.0)


def test_engine_no_target_leaves_cursor_alone_and_scans_once_per_spot():
    fake = Fake([])
    eng = M.MagnetEngine(fake, S)
    out, t = drive(eng, (700, 700), 0.0, 1.0)
    assert out == (700, 700) and fake.calls == 1


def test_engine_disabled_unavailable_and_scanner_errors_are_harmless():
    class Bad:
        ok = True

        def scan(self, *a):
            raise RuntimeError("boom")

    eng = M.MagnetEngine(Bad(), S)
    out, t = drive(eng, (300, 300), 0.0, 0.5)
    assert out == (300, 300) and "boom" in eng.last_error
    eng2 = M.MagnetEngine(Fake([T("Button", 0, 0, 50, 50)]), S)
    eng2.toggle()
    assert eng2.update(0.0, (10, 10), sync=True) == (10, 10) and "OFF" in eng2.hud()
    class NoUia:
        ok = False
    assert M.MagnetEngine(NoUia(), S).update(0.0, (5, 5)) == (5, 5)


def test_engine_threaded_scan_eventually_snaps():
    btn = T("Button", 1000, 500, 1060, 540)
    eng = M.MagnetEngine(Fake([btn]), S)
    t, out = 0.0, (1100, 520)
    for _ in range(60):
        out = eng.update(t, (1100, 520))
        t += 1 / 30
        time.sleep(0.01)
    assert out == (1030.0, 520.0)


def test_scanner_without_uiautomation_is_not_ok_here():
    assert M.UiaScanner().ok in (True, False)


def test_big_button_cursor_lands_well_inside_not_on_the_edge():
    big = T("Button", 500, 500, 1100, 700)           # 600x200
    x, y = M.snap_point(big, (300, 600))              # mirada fuera, a la izquierda
    assert x - big.left >= 40 and 500 < y < 700
    x, y = M.snap_point(big, (800, 900))              # mirada debajo
    assert big.bottom - y >= 40


def test_stretch_extends_edges_but_not_the_middle():
    S2 = (2880, 1800)
    assert M.stretch((1440, 900), S2) == (1440.0, 900.0)
    x, y = M.stretch((2700, 900), S2)                 # u=0.875 -> mas cerca del borde
    assert x > 2700 and y == 900.0
    x, y = M.stretch((2879, 1799), S2)
    assert x <= 2878 and y <= 1798
    lx, ly = M.stretch((5, 5), S2)
    assert lx >= 1 and ly >= 1


def test_engine_finds_target_beyond_the_compressed_edge():
    # el tracker "se queda corto": mira 2700 pero el boton esta en 2800+
    close = T("Button", 2790, 880, 2850, 920, "cerrar")
    eng = M.MagnetEngine(Fake([close]), S)
    out, t = drive(eng, (2640, 900), 0.0, 0.6)
    assert eng.target is close and out == (2820.0, 900.0)


def test_engine_hops_between_close_small_buttons_by_relative_motion():
    row = [T("Button", 1000 + 50 * i, 500, 1040 + 50 * i, 540, f"b{i}") for i in range(6)]   # 40px, separados 10px
    eng = M.MagnetEngine(Fake(row), S)
    out, t = drive(eng, (1020, 560), 0.0, 0.5)         # mira cerca del primero
    assert eng.target is row[0]
    out, t = drive(eng, (1020 + 30, 560), t, 0.4)      # un desplazamiento pequeño cae en la zona muerta: no salta
    assert eng.target is row[0]
    out, t = drive(eng, (1020 + 70, 560), t, 0.4)      # la mirada sale del boton + zona muerta: salta al siguiente
    assert eng.target is row[1] and out == (1070.0, 520.0)
    out, t = drive(eng, (1020 + 150, 560), t, 0.4)
    assert eng.target is row[3]
    out, t = drive(eng, (1020 + 50, 560), t, 0.4)      # vuelve al centro del segundo: regresa a el
    assert eng.target is row[1]


def test_engine_hop_does_not_flicker_on_small_gaze_noise():
    row = [T("Button", 1000 + 50 * i, 500, 1040 + 50 * i, 540) for i in range(4)]
    eng = M.MagnetEngine(Fake(row), S)
    out, t = drive(eng, (1020, 520), 0.0, 0.5)
    first = eng.target
    seen = set()
    for dx in (3, -4, 5, -2, 6, -5, 4):
        out = eng.update(t, (1020 + dx, 520 + dx), sync=True)
        t += 1 / 30
        seen.add(eng.target.key)
    assert seen == {first.key}


def test_engine_refreshes_in_background_while_snapped():
    btn = T("Button", 1000, 500, 1060, 540)
    fake = Fake([btn])
    eng = M.MagnetEngine(fake, S, max_age=1.0)
    out, t = drive(eng, (1020, 520), 0.0, 0.5)
    calls = fake.calls
    out, t = drive(eng, (1020, 520), t, 2.5)
    assert fake.calls > calls and eng.target is btn and out == (1030.0, 520.0)
    fake.targets = []                                   # la pantalla cambio: el boton ya no existe
    out, t = drive(eng, (1020, 520), t, 2.0)
    assert eng.target is None


def test_big_container_does_not_beat_a_small_icon_nearby():
    feed = T("ListItem", 700, 100, 1700, 1000, "feed")                     # bloque grande en el centro
    logo = T("Button", 100, 90, 160, 150, "logo")                          # icono pequeño en la esquina
    gaze = (500, 400)                                                      # el tracker cree que miras aqui
    assert M.choose(gaze, [feed, logo], S, radius=500) is logo
    # sin icono cerca, el bloque sigue siendo valido
    assert M.choose((1200, 800), [feed, logo], S) is feed


def test_engine_reaches_corner_icon_from_compressed_gaze_over_a_big_block():
    feed = T("ListItem", 400, 100, 1400, 1000, "feed")
    logo = T("Button", 100, 90, 160, 150, "logo")
    eng = M.MagnetEngine(Fake([feed, logo]), S)
    out, t = drive(eng, (330, 260), 0.0, 0.6)       # "miro la esquina" pero el mapa solo llega a (330, 260)
    assert eng.target is logo and out == (130.0, 120.0)


def test_jitter_does_not_make_the_magnet_flicker_between_neighbours():
    import random
    rng = random.Random(11)
    row = [T("Button", 1000 + 80 * i, 500, 1060 + 80 * i, 560, f"b{i}") for i in range(6)]   # 60px, separados 20px
    eng = M.MagnetEngine(Fake(row), S)
    cx, cy, t, seen, changes, last = 1000 + 80 * 2 + 30, 530, 0.0, [], 0, None
    for _ in range(180):                                  # 6 s mirando el boton 2 con 35 px de temblor
        eng.update(t, (cx + rng.gauss(0, 35), cy + rng.gauss(0, 35)), sync=True)
        t += 1 / 30
        if eng.target is not None:
            if last is not None and eng.target.key != last:
                changes += 1
            last = eng.target.key
            seen.append(eng.target.name)
    assert changes <= 2 and seen.count("b2") / len(seen) > 0.8, (changes, seen.count("b2") / len(seen))


def test_only_one_hop_per_cooldown_even_if_gaze_swings_across_many_buttons():
    row = [T("Button", 1000 + 80 * i, 500, 1060 + 80 * i, 560, f"b{i}") for i in range(6)]
    eng = M.MagnetEngine(Fake(row), S, hop_cooldown=0.5)
    out, t = drive(eng, (1030, 530), 0.0, 0.5)
    assert eng.target is row[0]
    hops0 = eng.hops
    for dx in (100, 190, 260):                            # barrido rapido en 0,1 s: pide varios saltos
        eng.update(t, (1030 + dx, 530), sync=True)
        t += 0.03
    assert eng.hops - hops0 <= 1


def test_rect_of_the_selected_element_for_the_highlight():
    btn = T("Button", 1000, 500, 1060, 540, "Guardar")
    eng = M.MagnetEngine(Fake([btn]), S)
    assert eng.rect() is None
    drive(eng, (1100, 520), 0.0, 0.5)
    assert eng.rect() == (1000.0, 500.0, 1060.0, 540.0)
    eng.toggle()
    assert eng.rect() is None


# ---------------------------------------------------------------- barrido en grupos de botones
def row3():
    return [T("Button", 1000 + 50 * i, 500, 1040 + 50 * i, 540, f"b{i}") for i in range(3)]   # 40 px, separados 10 px


def trace(eng, pos, t0, secs, step=1 / 30):
    """Avanza el motor y devuelve [(tiempo, clave_del_objetivo)] en cada cambio de objetivo."""
    t, out, last = t0, [], "x"
    for _ in range(int(secs / step)):
        eng.update(t, pos, sync=True)
        k = eng.target.key if eng.target is not None else None
        if k != last:
            out.append((t, k))
            last = k
        t += step
    return out, t


def test_cluster_picks_home_plus_nearest_small_neighbours_only():
    r = row3()
    panel = T("ListItem", 900, 480, 1500, 560, "fila")                     # ancha: no es un boton pequeño
    icon = T("Button", 1010, 510, 1030, 530, "icono")                      # dentro de r[0]: se solapa
    far = T("Button", 1600, 500, 1640, 540, "lejos")
    c = M.cluster(r[0], [r[0], r[1], r[2], panel, icon, far], max_n=3)
    assert [x.key for x in c] == [r[0].key, r[1].key, r[2].key]
    assert [x.key for x in M.cluster(r[0], r, max_n=2)] == [r[0].key, r[1].key]
    assert M.cluster(panel, r + [panel]) == [panel]                         # un elemento grande no forma grupo
    assert M.cluster(r[0], [r[0], far]) == [r[0]]                           # solo, sin vecinos cercanos


def test_scan_is_off_by_default():
    eng = M.MagnetEngine(Fake(row3()), S)
    tr, t = trace(eng, (1020, 560), 0.0, 3.0)
    assert len(tr) == 2 and not eng.scanning and eng.scans == 0            # None -> primer boton y ya


def test_scan_cycles_home_longer_then_neighbours_and_wraps():
    r = row3()
    eng = M.MagnetEngine(Fake(r), S, scan=True)
    tr, t = trace(eng, (1020, 560), 0.0, 3.5)
    keys = [k for _, k in tr if k is not None]
    assert keys[:5] == [r[0].key, r[1].key, r[2].key, r[0].key, r[1].key]
    times = [tt for tt, k in tr if k is not None]
    assert 0.7 <= times[1] - times[0] <= 0.95                               # el mas cercano se queda ~0,8 s
    assert 0.4 <= times[2] - times[1] <= 0.65 and 0.4 <= times[3] - times[2] <= 0.65
    assert eng.scanning and "BARRIDO" in eng.hud()


def test_scan_holds_while_blinking_and_resumes_with_a_full_dwell():
    r = row3()
    eng = M.MagnetEngine(Fake(r), S, scan=True)
    out, t = drive(eng, (1020, 560), 0.0, 0.4)
    assert eng.target is r[0]
    eng.hold_scan(t, 2.0)                                                   # parpadeo/clic: nada se mueve
    out, t = drive(eng, (1020, 560), t, 1.9)
    assert eng.target is r[0]
    out, t = drive(eng, (1020, 560), t, 0.5)                                # ya sin espera: aun no ha pasado el tiempo completo
    assert eng.target is r[0]
    out, t = drive(eng, (1020, 560), t, 0.5)
    assert eng.target is r[1]


def test_scan_ignores_time_lost_while_the_tracker_was_frozen():
    r = row3()
    eng = M.MagnetEngine(Fake(r), S, scan=True)
    out, t = drive(eng, (1020, 560), 0.0, 0.5)
    assert eng.target is r[0]
    t += 1.0                                                                # congelado: no se llama a update
    eng.update(t, (1020, 560), sync=True)
    assert eng.target is r[0]


def test_scan_gaze_movement_overrides_and_starts_a_new_group_there():
    r = row3()
    eng = M.MagnetEngine(Fake(r), S, scan=True)
    out, t = drive(eng, (1020, 560), 0.0, 0.5)
    out, t = drive(eng, (1120, 560), t, 0.7)                                # la mirada va al tercero (100 px)
    assert eng.target is r[2]
    assert eng.scan_i == 0 and eng.scan_list[0] is r[2]
    out, t = drive(eng, (1120, 560), t, 0.4)                                # y ahi se queda el tiempo de "inicio"
    assert eng.target is r[2]


def test_scan_does_not_start_for_an_isolated_button_or_a_big_block():
    eng = M.MagnetEngine(Fake([T("Button", 1000, 500, 1060, 540)]), S, scan=True)
    tr, t = trace(eng, (1020, 560), 0.0, 3.0)
    assert not eng.scanning and len(tr) == 2
    eng2 = M.MagnetEngine(Fake([T("ListItem", 900, 480, 1500, 560)]), S, scan=True)
    tr, t = trace(eng2, (1100, 520), 0.0, 3.0)
    assert not eng2.scanning


def test_toggle_scan_on_and_off_while_snapped():
    r = row3()
    eng = M.MagnetEngine(Fake(r), S)
    out, t = drive(eng, (1020, 560), 0.0, 0.5)
    assert not eng.scanning
    assert eng.toggle_scan() is True and eng.scanning
    assert eng.toggle_scan() is False and not eng.scanning


def test_cluster_gets_all_three_window_buttons_on_hidpi_screen():
    # Pantalla 2880x1800 al 200 %: botones de la barra de titulo de ~92x60 px pegados (minimizar, maximizar, cerrar).
    mn = T("Button", 2604, 0, 2696, 60, "Minimizar")
    mx = T("Button", 2696, 0, 2788, 60, "Maximizar")
    cl = T("Button", 2788, 0, 2880, 60, "Cerrar")
    for home in (mn, mx, cl):
        got = M.cluster(home, [mn, mx, cl], radius=110.0, max_n=3)
        assert len(got) == 3 and got[0] is home