"""Ejecuta el GazeMapper REAL de Tracker_ojos.py (el archivo importa la camara, asi que se extrae su codigo)."""
import json, os, re, sys
import numpy as np
import appearance_logic as AP
import posture_logic as PL
from test_appearance import render, W as SW, H as SH

SRC = open(os.path.join(os.path.dirname(__file__), "Tracker_ojos.py"), encoding="utf-8").read()


def load_namespace(tmp_path, appearance=True):
    consts = {}
    for name in ("GAZE_RIDGE", "BS_RIDGE", "HEAD_RIDGE", "QUAD_RIDGE", "MIN_SCALE_V", "CALIB_VERSION", "APP_GUARD_FRAC"):
        m = re.search(rf"^{name}\s*=\s*([0-9.]+)", SRC, re.M)
        if m:
            consts[name] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
    m = re.search(r"^RIDGE_SCALES\s*=\s*(\[.*?\])", SRC, re.M)
    ns = dict(PL=PL, np=np, json=json, os=os, AP=AP, N_FEATURES=8, MIN_SCALE=np.full(8, 0.01), SCREEN_W=SW, SCREEN_H=SH,
              RIDGE_SCALES=eval(m.group(1)), DOMINANT_EYE="both", APPEARANCE_ENABLED=appearance,
              CALIB_PATH=str(tmp_path / "c.json"), APP_PATH=str(tmp_path / "c.npz"), CALIB_MIN_SAMPLES=8, **consts)
    ns["CALIB_VERSION"] = consts["CALIB_VERSION"]
    start = SRC.index("class GazeMapper:")
    end = SRC.index("# MIRADA -> PANTALLA")
    exec(SRC[start:end].rsplit("# ====", 1)[0], ns)
    t0 = SRC.index("def trim_outliers")
    t1 = SRC.index("def collect_point")
    exec(SRC[t0:t1], ns)
    return ns


def make_data(rng, cols=6, rows=4, per=14):
    X, Y, G = [], [], []
    for j in range(rows):
        for i in range(cols):
            for _ in range(per):
                gx, gy = (i + .5) / cols, (j + .5) / rows
                img, (c1, c2) = render(gx, gy, rng, gain=rng.uniform(.8, 1.2))
                crop = AP.eyes_vector(img, c1[0], c1[1], c2[0], c2[1])
                # rasgos geometricos "ruidosos y comprimidos en vertical" (como tu tracker real)
                geo = np.array([gx - .5 + rng.normal(0, .05), (gy - .5) * .3 + rng.normal(0, .04),
                                rng.normal(0, .01), rng.normal(0, .01),
                                .5 + rng.normal(0, .004), .5 + rng.normal(0, .004),
                                rng.normal(0, .004), rng.normal(0, .004)], np.float32)
                X.append(np.concatenate([geo, crop])); Y.append((gx * SW, gy * SH)); G.append(j * cols + i)
    return np.array(X), np.array(Y), np.array(G)


def test_mapper_blends_appearance_and_improves_over_geometry(tmp_path):
    rng = np.random.default_rng(5)
    X, Y, G = make_data(rng)
    ns = load_namespace(tmp_path)
    ns["HEAD_RIDGE"] = 1.0
    m = ns["GazeMapper"]()
    m.fit(X, Y, G)
    assert m.app is not None and m.app_w > 0, m.report
    assert "Apariencia del ojo" in m.report and "mezcla" in m.report
    # prueba con muestras nuevas: la mezcla debe mejorar al solo-geometria
    Xt, Yt, _ = make_data(np.random.default_rng(6), cols=5, rows=3, per=4)
    mix = np.mean([np.linalg.norm(m.predict(x) - y) for x, y in zip(Xt, Yt)])
    w = m.app_w; m.app_w = 0.0
    geo = np.mean([np.linalg.norm(m.predict(x) - y) for x, y in zip(Xt, Yt)])
    m.app_w = w
    assert mix < geo, (mix, geo)


def test_mapper_without_appearance_or_with_8d_features_still_works(tmp_path):
    rng = np.random.default_rng(7)
    X, Y, G = make_data(rng, per=8)
    ns = load_namespace(tmp_path, appearance=False)
    m = ns["GazeMapper"]()
    m.fit(X, Y, G)
    assert m.app is None and m.predict(X[0]).shape == (2,)
    ns2 = load_namespace(tmp_path, appearance=True)
    m2 = ns2["GazeMapper"]()
    m2.fit(X, Y, G)
    assert m2.predict(X[0][:8]).shape == (2,)          # vector de 8 (sin recorte): usa solo la geometria


def test_mapper_save_load_roundtrip_and_recenter(tmp_path):
    rng = np.random.default_rng(8)
    X, Y, G = make_data(rng)
    ns = load_namespace(tmp_path)
    m = ns["GazeMapper"](); m.fit(X, Y, G); m.save()
    assert os.path.exists(ns["CALIB_PATH"])
    m2 = ns["GazeMapper"]()
    assert m2.load() and (m.app is None) == (m2.app is None)
    assert np.allclose(m.predict(X[10]), m2.predict(X[10]), atol=1e-6)
    target = (SW / 2, SH / 2)
    m2.recenter(X[100], target)
    assert np.allclose(m2.predict(X[100]), target, atol=1e-6)


def test_trim_outliers_ignores_crop_columns_and_removes_a_blink(tmp_path):
    ns = load_namespace(tmp_path)
    rng = np.random.default_rng(9)
    S = np.hstack([rng.normal(0, .002, (30, 8)), rng.normal(0, 1, (30, AP.CROP_DIM))])
    S[3, :8] += 0.5                                            # muestra rara en la geometria
    kept = ns["trim_outliers"](S)
    assert kept.shape[1] == 8 + AP.CROP_DIM and len(kept) == 29


def test_affine_identity_default_pose_ref_recenter_and_roundtrip(tmp_path):
    rng = np.random.default_rng(11)
    X, Y, G = make_data(rng, per=8)
    ns = load_namespace(tmp_path, appearance=False)
    m = ns["GazeMapper"]()
    m.fit(X, Y, G)
    assert tuple(m.affine) == PL.IDENTITY
    assert np.allclose(m.pose_ref, X[:, 4:8].mean(axis=0))
    m.affine = (1.1, 25.0, 0.9, -30.0)
    m.recenter(X[0], (SW / 2, SH / 2))
    assert m.affine[1] == 0.0 and m.affine[3] == 0.0 and m.affine[0] == 1.1 and m.affine[2] == 0.9
    assert np.allclose(m.pose_ref, X[0][4:8])
    m.save()
    m2 = ns["GazeMapper"]()
    assert m2.load()
    assert tuple(m2.affine) == tuple(m.affine)
    assert np.allclose(m2.pose_ref, m.pose_ref)


def test_note_anchor_learns_and_persists(tmp_path):
    rng = np.random.default_rng(12)
    X, Y, G = make_data(rng, per=8)
    ns = load_namespace(tmp_path, appearance=False)
    m = ns["GazeMapper"]()
    m.fit(X, Y, G)
    assert not m.comp.active and m.comp.pairs == []
    base = m.pose_ref.copy()
    r = np.random.default_rng(2)
    for _ in range(6):
        pose = base + np.array([r.uniform(-.02, .02), r.uniform(-.03, .03), 0, 0])
        d = (0.0, 5000.0 * (pose[1] - m.pose_ref[1]))     # la deriva real depende de cabeza_y
        m.note_anchor(pose, d)
        m.pose_ref = pose
    assert m.comp.active, m.comp.status()
    m.save()
    m2 = ns["GazeMapper"](); assert m2.load()
    assert m2.comp.active and len(m2.comp.pairs) == len(m.comp.pairs)
    m.fit(X, Y, G)   # una calibracion nueva olvida lo aprendido
    assert m.comp.pairs == [] and not m.comp.active


def test_dist_scale_in_mapper_learns_applies_and_persists(tmp_path):
    rng = np.random.default_rng(13)
    X, Y, G = make_data(rng, per=8)
    ns = load_namespace(tmp_path, appearance=False)
    m = ns["GazeMapper"]()
    m.fit(X, Y, G)
    assert m.scale_factor() == 1.0 and m.dist_ref is None
    m.dist_ref = 0.20
    for rel, s in ((0.06, 0.09), (-0.08, -0.12), (0.10, 0.15), (-0.05, -0.075)):   # la escala sigue a la distancia (k=1.5)
        m.dist_now = 0.20 * (1 + rel)
        m.note_scale(m.dist_now, s)
    assert m.dscale.active and abs(m.dscale.k - 1.5) < 0.2
    m.dist_now = 0.22
    assert abs(m.scale_factor() - 1.15) < 0.03
    m.dist_now = None
    assert m.scale_factor() == 1.0
    m.save()
    m2 = ns["GazeMapper"]()
    assert m2.load() and m2.dscale.active and abs(m2.dist_ref - 0.20) < 1e-9
    m.fit(X, Y, G)
    assert not m.dscale.active and m.dist_ref is None