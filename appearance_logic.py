"""
Modelo de mirada por APARIENCIA del ojo (segundo estimador, complementa al de rasgos geometricos).

Idea (la usan los trackers web de webcam, p.ej. RealEye): ademas de la posicion del iris, se alimenta la
regresion con el aspecto del ojo: un recorte pequeño (40x20) de cada ojo, alineado con sus esquinas y
normalizado. Ahi viaja informacion fina (parpados, sombra de la pupila, forma del ojo) que el iris solo no da,
sobre todo en vertical.

  eyes_vector(gray, a1, b1, a2, b2)   ->  vector de 1600 valores (2 ojos x 20 x 40), o None
  AppearanceModel.fit(crops, Y, grupos)  PCA + ridge con aumento de ±1 px y validacion cruzada "un punto fuera"
  best_weight(pg, pa, Y)              peso optimo para mezclar con el estimador geometrico (0 si no ayuda)

Todo en numpy (+ cv2 solo para recortar). Codigo propio, sin copiar de ningun proyecto.
"""
import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - el tracker siempre tiene cv2
    cv2 = None

CROP_W, CROP_H = 40, 20
CROP_DIM = 2 * CROP_W * CROP_H


def eye_crop(gray, a, b, width_factor=1.7, out=(CROP_W, CROP_H)):
    """Recorte alineado: el eje ojo-esquina a -> esquina b queda horizontal, el ojo centrado y a escala fija.
    Devuelve (H, W) float32 con media 0 y desviacion 1 (inmune a brillo/contraste), o None si no se puede."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 8.0 or cv2 is None:
        return None
    u = d / length
    v = np.array([-u[1], u[0]])
    w = length * width_factor
    h = w * out[1] / out[0]
    p0 = (a + b) / 2.0 - u * w / 2.0 - v * h / 2.0
    src = np.float32([p0, p0 + u * w, p0 + v * h])
    dst = np.float32([[0, 0], [out[0], 0], [0, out[1]]])
    m = cv2.getAffineTransform(dst, src)   # destino -> origen
    patch = cv2.warpAffine(gray, m, out, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    patch -= patch.mean()
    s = float(patch.std())
    if s < 1.0:      # recorte plano (ojo tapado / sin imagen)
        return None
    return patch / s


def eyes_vector(gray, a1, b1, a2, b2):
    c1, c2 = eye_crop(gray, a1, b1), eye_crop(gray, a2, b2)
    if c1 is None or c2 is None:
        return None
    return np.concatenate([c1.ravel(), c2.ravel()]).astype(np.float32)


def shift_vector(vec, dx, dy):
    """Desplaza ambos recortes dx, dy pixeles (replicando el borde): simula la imprecision de los landmarks."""
    if dx == 0 and dy == 0:
        return vec
    img = vec.reshape(2, CROP_H, CROP_W)
    p = np.pad(img, ((0, 0), (1, 1), (1, 1)), mode="edge")
    return p[:, 1 + dy:1 + dy + CROP_H, 1 + dx:1 + dx + CROP_W].reshape(-1)


class AppearanceModel:
    def __init__(self, k=60, scales=(0.03, 0.1, 0.3, 1.0, 3.0), shifts=((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))):
        self.k, self.scales, self.shifts = k, scales, shifts
        self.mean = self.Vt = self.sd = self.W = None
        self.scale = None
        self.dim = CROP_DIM

    # ------------------------------------------------------------------ entrenamiento
    def _augment(self, C, Y, G):
        rows, ys, gs, orig = [], [], [], []
        for dx, dy in self.shifts:
            for c, y, g in zip(C, Y, G):
                rows.append(shift_vector(c, dx, dy))
                ys.append(y)
                gs.append(g)
                orig.append(dx == 0 and dy == 0)
        return np.asarray(rows, np.float32), np.asarray(ys, np.float64), np.asarray(gs), np.asarray(orig)

    @staticmethod
    def _solve(A, Y, lam):
        pen = np.eye(A.shape[1]) * lam
        pen[0, 0] = 0.0                       # el termino constante no se penaliza
        return np.linalg.solve(A.T @ A + pen, A.T @ Y)

    def fit(self, crops, targets, groups):
        """crops (n, 1600), targets (n, 2) en pixeles, groups (n,) = indice del punto de calibracion.
        Devuelve {"groups", "pred", "target", "scale", "error"} (validacion dejando un punto fuera)."""
        C = np.asarray(crops, np.float32)
        Y = np.asarray(targets, np.float64)
        G = np.asarray(groups)
        Ca, Ya, Ga, orig = self._augment(C, Y, G)

        self.mean = Ca.mean(axis=0)
        Cc = Ca - self.mean
        k = int(min(self.k, Cc.shape[0] - 1, Cc.shape[1]))
        _, _, Vt = np.linalg.svd(Cc, full_matrices=False)
        self.Vt = Vt[:k].astype(np.float32)
        S = Cc @ self.Vt.T
        self.sd = S.std(axis=0) + 1e-6
        A = np.column_stack([np.ones(len(S)), np.clip(S / self.sd, -5, 5)])

        gs = np.unique(G)
        best = None
        for sc in self.scales:
            lam = sc * len(A)
            preds = []
            for g in gs:
                tr, te = Ga != g, (Ga == g) & orig       # se evalua solo con muestras sin desplazar
                W = self._solve(A[tr], Ya[tr], lam)
                preds.append(np.median(A[te] @ W, axis=0))
            preds = np.asarray(preds)
            tgt = np.asarray([Y[G == g][0] for g in gs])
            err = float(np.mean(np.linalg.norm(preds - tgt, axis=1)))
            if best is None or err < best["error"]:
                best = {"groups": gs, "pred": preds, "target": tgt, "scale": sc, "error": err}
        self.scale = best["scale"]
        self.W = self._solve(A, Ya, self.scale * len(A))
        return best

    # ------------------------------------------------------------------ uso
    @property
    def ready(self):
        return self.W is not None

    def predict(self, vec):
        z = ((np.asarray(vec, np.float32) - self.mean) @ self.Vt.T) / self.sd
        a = np.concatenate([[1.0], np.clip(z, -5, 5)])
        return a @ self.W

    # ------------------------------------------------------------------ guardado
    def save(self, path):
        np.savez(path, mean=self.mean, Vt=self.Vt, sd=self.sd, W=self.W, scale=self.scale)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls()
        m.mean, m.Vt, m.sd, m.W, m.scale = d["mean"], d["Vt"], d["sd"], d["W"], float(d["scale"])
        m.dim = int(m.mean.shape[0])
        return m


def best_weight(pg, pa, target, wmax=0.7, step=0.05):
    """Peso w (0..wmax) que minimiza el error de  (1-w)*pg + w*pa  frente al objetivo.
    Devuelve (w, error_mezcla, error_geo, error_app). Si la apariencia no ayuda, w = 0."""
    pg, pa, target = (np.asarray(x, np.float64) for x in (pg, pa, target))
    err = lambda p: float(np.mean(np.linalg.norm(p - target, axis=1)))
    best_w, best_e = 0.0, err(pg)
    for w in np.arange(step, wmax + 1e-9, step):
        e = err((1 - w) * pg + w * pa)
        if e < best_e - 1e-9:
            best_w, best_e = float(w), e
    # exigir una mejora real (>= 3 %) para no mezclar ruido
    if best_e > 0.97 * err(pg):
        best_w, best_e = 0.0, err(pg)
    return best_w, best_e, err(pg), err(pa)
