import numpy as np
import cv2
import appearance_logic as AP

W, H = 2880, 1800
EYES = (((100, 120), (180, 120)), ((200, 120), (280, 120)))


def render(gx, gy, rng, gain=1.0, jitter=1.5):
    """Dos ojos sinteticos: pupila oscura que se desplaza con la mirada (gx, gy en 0..1)."""
    img = np.full((240, 320), 190, np.float32)
    corners = []
    for (a, b) in EYES:
        cx, cy = (a[0] + b[0]) / 2, a[1]
        cv2.ellipse(img, (int(cx), int(cy)), (45, 22), 0, 0, 360, 215, -1)     # ojo claro
        px, py = cx + (gx - 0.5) * 34, cy + (gy - 0.5) * 16
        cv2.circle(img, (int(round(px)), int(round(py))), 9, 25, -1)          # pupila
        img[int(cy) - 26:int(cy) - 16, int(cx) - 40:int(cx) + 40] *= 0.6       # parpado
        corners.append((np.array(a, float) + rng.normal(0, jitter, 2), np.array(b, float) + rng.normal(0, jitter, 2)))
    img = np.clip(img * gain + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return img, corners


def dataset(rng, cols=6, rows=4, per=14):
    X, Y, G = [], [], []
    for j in range(rows):
        for i in range(cols):
            g = j * cols + i
            for _ in range(per):
                gx, gy = (i + 0.5) / cols, (j + 0.5) / rows
                img, (c1, c2) = render(gx, gy, rng, gain=rng.uniform(0.8, 1.2))
                v = AP.eyes_vector(img, c1[0], c1[1], c2[0], c2[1])
                assert v is not None and v.shape == (AP.CROP_DIM,)
                X.append(v)
                Y.append((gx * W, gy * H))
                G.append(g)
    return np.array(X), np.array(Y), np.array(G)


def test_eye_crop_shape_normalisation_and_failures():
    rng = np.random.default_rng(0)
    img, (c1, _) = render(0.5, 0.5, rng)
    c = AP.eye_crop(img, c1[0], c1[1])
    assert c.shape == (AP.CROP_H, AP.CROP_W) and abs(float(c.mean())) < 1e-4 and abs(float(c.std()) - 1) < 1e-3
    assert AP.eye_crop(img, (10, 10), (12, 10)) is None                 # ojo diminuto
    assert AP.eye_crop(np.full((240, 320), 120, np.uint8), c1[0], c1[1]) is None   # recorte plano
    c2 = AP.eye_crop((img * 0.5).astype(np.uint8) + 20, c1[0], c1[1])     # otro brillo/contraste: mismo aspecto
    assert float(np.corrcoef(c.ravel(), c2.ravel())[0, 1]) > 0.97


def test_shift_vector_moves_content_and_keeps_shape():
    rng = np.random.default_rng(1)
    v = rng.normal(size=AP.CROP_DIM).astype(np.float32)
    s = AP.shift_vector(v, 1, 0)
    a, b = v.reshape(2, AP.CROP_H, AP.CROP_W), s.reshape(2, AP.CROP_H, AP.CROP_W)
    assert s.shape == v.shape
    assert np.allclose(b[:, :, :-1], a[:, :, 1:])                       # contenido desplazado 1 px
    assert AP.shift_vector(v, 0, 0) is v


def test_model_learns_gaze_from_eye_appearance_with_cross_validation():
    rng = np.random.default_rng(2)
    X, Y, G = dataset(rng)
    m = AP.AppearanceModel()
    rep = m.fit(X, Y, G)
    assert rep["error"] < 0.10 * W, rep["error"]                        # punto NO visto: <10 % del ancho
    # nuevos puntos intermedios (no estaban en la rejilla)
    errs = []
    for gx, gy in [(0.33, 0.41), (0.71, 0.62), (0.18, 0.83), (0.9, 0.2)]:
        img, (c1, c2) = render(gx, gy, rng)
        p = m.predict(AP.eyes_vector(img, c1[0], c1[1], c2[0], c2[1]))
        errs.append(np.hypot(p[0] - gx * W, p[1] - gy * H))
    assert np.mean(errs) < 0.12 * W, errs


def test_model_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    X, Y, G = dataset(rng, cols=5, rows=3, per=8)
    m = AP.AppearanceModel()
    m.fit(X, Y, G)
    p = tmp_path / "app.npz"
    m.save(str(p))
    m2 = AP.AppearanceModel.load(str(p))
    assert np.allclose(m.predict(X[5]), m2.predict(X[5])) and m2.dim == AP.CROP_DIM


def test_best_weight_uses_appearance_only_when_it_helps():
    rng = np.random.default_rng(4)
    tgt = rng.uniform(0, 2000, (24, 2))
    good = tgt + rng.normal(0, 60, tgt.shape)
    bad_geo = tgt + rng.normal(0, 250, tgt.shape)
    w, e, eg, ea = AP.best_weight(bad_geo, good, tgt)
    assert w >= 0.5 and e < eg and ea < eg                              # la apariencia es mejor: pesa mucho
    junk = rng.uniform(0, 2000, tgt.shape)
    w, e, eg, ea = AP.best_weight(good, junk, tgt)
    assert w == 0.0 and e == eg                                         # basura: peso 0
    a = tgt + rng.normal(0, 150, tgt.shape)
    b = tgt + rng.normal(0, 150, tgt.shape)
    w, e, eg, ea = AP.best_weight(a, b, tgt)
    assert w > 0 and e < eg                                             # errores independientes: mezclar ayuda
