"""
"Chinrest virtual" del eye tracker (idea tomada de la practica de RealEye: detectar que la cabeza se ha movido
respecto a la calibracion y reanclar con unos puntos rapidos).

  PostureMonitor    compara la pose actual de la cabeza con la de la calibracion (o del ultimo R / V) y avisa
                    cuando el desvio basta para mover el cursor, con una estimacion en pixeles.
  fit_affine(...)   mini-calibracion de 5 puntos: escala por eje (alrededor del centro) + pequeño desplazamiento.
  apply_affine, compose   para aplicar y encadenar correcciones.

La estimacion de pixeles es una heuristica calibrada con tus pruebas (aprox. 5000 px por cada unidad de
cabeza_y; 3500 para cabeza_x): una inclinacion de 0.019 en cabeza_y movio el centro ~95 px.
"""
import math

IDENTITY = (1.0, 0.0, 1.0, 0.0)      # (ax, bx, ay, by):  x' = cx + ax*(x-cx) + bx


class PostureMonitor:
    """Pose = [nariz_x, nariz_y, cabeza_x, cabeza_y] (las 4 ultimas caracteristicas del tracker)."""

    def __init__(self, px_cx=3500.0, px_cy=5000.0, px_nose=1000.0, warn_px=90.0, clear_frac=0.6, hold_s=1.5):
        self.px_cx, self.px_cy, self.px_nose = px_cx, px_cy, px_nose
        self.warn_px, self.clear_frac, self.hold_s = warn_px, clear_frac, hold_s
        self.ref = None
        self.state, self.px = "NOREF", 0.0
        self._since = None
        self.episodes = 0

    def set_reference(self, pose):
        new = None if pose is None else [float(v) for v in pose]
        if new != self.ref:
            self.ref = new
            self.state, self.px, self._since = ("NOREF" if new is None else "OK"), 0.0, None

    def drift_px(self, pose):
        if self.ref is None:
            return 0.0
        d = [float(p) - r for p, r in zip(pose, self.ref)]
        head = math.hypot(self.px_cx * d[2], self.px_cy * d[3])
        nose = self.px_nose * math.hypot(d[0], d[1])
        return head + nose

    def update(self, now, pose):
        """Devuelve (estado, px, evento) con estado OK / DRIFT / NOREF y evento None / 'enter' / 'leave'."""
        if self.ref is None or pose is None:
            return self.state, self.px, None
        self.px = self.drift_px(pose)
        event = None
        if self.state != "DRIFT":
            if self.px >= self.warn_px:
                self._since = self._since if self._since is not None else now
                if now - self._since >= self.hold_s:
                    self.state, event = "DRIFT", "enter"
                    self.episodes += 1
            else:
                self._since = None
        else:
            if self.px < self.warn_px * self.clear_frac:
                self.state, event, self._since = "OK", "leave", None
        return self.state, self.px, event

    def text(self):
        if self.state == "DRIFT":
            return f"POSTURA CAMBIADA (~{self.px:.0f}px): mira al centro y pulsa R (o V)"
        if self.state == "OK":
            return f"postura ok (~{self.px:.0f}px)"
        return ""


# ---------------------------------------------------------------------- mini-calibracion (tecla V)
def _fit_axis(p, t, size, a_range=(0.6, 1.7), b_max_frac=0.30):
    """t - c = a*(p - c) + b  por minimos cuadrados (c = centro de la pantalla). Devuelve (a, b) acotados."""
    c = size / 2.0
    xs, ys = [pi - c for pi in p], [ti - c for ti in t]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    if vx < (0.05 * size) ** 2:        # casi no hay recorrido en este eje: solo desplazamiento
        a = 1.0
    else:
        a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx
    a = min(max(a, a_range[0]), a_range[1])
    b = my - a * mx
    b_max = b_max_frac * size
    return a, min(max(b, -b_max), b_max)


def fit_affine(preds, targets, screen):
    """preds / targets: listas de (x, y) en pixeles (lo que el tracker puso vs donde estaba el punto)."""
    ax, bx = _fit_axis([p[0] for p in preds], [t[0] for t in targets], screen[0])
    ay, by = _fit_axis([p[1] for p in preds], [t[1] for t in targets], screen[1])
    return (ax, bx, ay, by)


def apply_affine(aff, x, y, screen):
    cx, cy = screen[0] / 2.0, screen[1] / 2.0
    ax, bx, ay, by = aff
    return cx + ax * (x - cx) + bx, cy + ay * (y - cy) + by


def compose(first, second, screen=None):
    """Aplicar 'first' y despues 'second' equivale a una sola:  a = a1*a2,  b = a2*b1 + b2  (por eje)."""
    a1x, b1x, a1y, b1y = first
    a2x, b2x, a2y, b2y = second
    return (a1x * a2x, a2x * b1x + b2x, a1y * a2y, a2y * b1y + b2y)


def mean_error(preds, targets, aff=IDENTITY, screen=(1, 1)):
    errs = []
    for p, t in zip(preds, targets):
        x, y = apply_affine(aff, p[0], p[1], screen)
        errs.append(math.hypot(x - t[0], y - t[1]))
    return sum(errs) / max(len(errs), 1)


# ---------------------------------------------------------------------- compensacion por postura (aprende de R / V)
class PoseCompensator:
    """Aprende cuantos pixeles hay que corregir por cada cambio de pose de la cabeza.

    Cada vez que pulsas R o V se guarda un par:  (cambio de pose desde el ancla anterior, correccion que hizo falta).
    Con >=3 pares, un ajuste ridge  D = K * dPose  y una validacion cruzada (dejando uno fuera) decide si se aplica.
    Si no mejora claramente a "no hacer nada", queda desactivado (offset 0)."""

    SC = (3500.0, 5000.0, 1000.0, 1000.0)     # pixeles aprox. por unidad de cada rasgo de pose (cabeza_x, cabeza_y, nariz_x, nariz_y)
    MIN_PAIRS = 3
    MAX_PAIRS = 12
    MIN_MOVE_PX = 30.0                         # un cambio de pose menor que esto (en px equivalentes) no informa
    RIDGE = 1.0
    LOO_FACTOR = 0.8
    CAP_FRAC = 0.25

    def __init__(self, screen=(2880, 1800)):
        self.screen = screen
        self.reset()

    def reset(self):
        self.pairs = []
        self.K = None
        self.active = False
        self.loo = None
        self.base = None

    def _z(self, dpose):
        return [float(d) * s / 100.0 for d, s in zip(dpose, self.SC)]

    def add(self, dpose, correction):
        z = self._z(dpose)
        if math.sqrt(sum(v * v for v in z)) * 100.0 < self.MIN_MOVE_PX:
            return False
        lim = 0.3 * max(self.screen)
        if math.hypot(correction[0], correction[1]) > lim:
            return False
        self.pairs.append(([float(v) for v in dpose], [float(correction[0]), float(correction[1])]))
        self.pairs = self.pairs[-self.MAX_PAIRS:]
        return True

    def _solve(self, pairs):
        n = len(pairs)
        Z = [self._z(p[0]) for p in pairs]
        D = [p[1] for p in pairs]
        # (Z^T Z + lam I)^-1 por Gauss-Jordan (4x4)
        A = [[sum(Z[k][i] * Z[k][j] for k in range(n)) + (self.RIDGE if i == j else 0.0) for j in range(4)] for i in range(4)]
        inv = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        for c in range(4):
            piv = max(range(c, 4), key=lambda r: abs(A[r][c]))
            A[c], A[piv] = A[piv], A[c]
            inv[c], inv[piv] = inv[piv], inv[c]
            d = A[c][c]
            A[c] = [v / d for v in A[c]]
            inv[c] = [v / d for v in inv[c]]
            for r in range(4):
                if r != c:
                    f = A[r][c]
                    A[r] = [a - f * b for a, b in zip(A[r], A[c])]
                    inv[r] = [a - f * b for a, b in zip(inv[r], inv[c])]
        # K (2x4) = D^T Z inv
        DtZ = [[sum(D[k][o] * Z[k][j] for k in range(n)) for j in range(4)] for o in range(2)]
        return [[sum(DtZ[o][j] * inv[j][i] for j in range(4)) for i in range(4)] for o in range(2)]

    @staticmethod
    def _apply(K, z):
        return [sum(K[o][i] * z[i] for i in range(4)) for o in range(2)]

    def fit(self):
        self.K, self.active, self.loo, self.base = None, False, None, None
        n = len(self.pairs)
        if n < self.MIN_PAIRS:
            return False
        errs, bases = [], []
        for i in range(n):
            rest = self.pairs[:i] + self.pairs[i + 1:]
            Ki = self._solve(rest)
            pr = self._apply(Ki, self._z(self.pairs[i][0]))
            errs.append(math.hypot(pr[0] - self.pairs[i][1][0], pr[1] - self.pairs[i][1][1]))
            bases.append(math.hypot(*self.pairs[i][1]))
        self.loo, self.base = sum(errs) / n, sum(bases) / n
        if self.loo <= self.LOO_FACTOR * self.base:
            self.K = self._solve(self.pairs)
            self.active = True
        return self.active

    def offset(self, dpose):
        if not self.active or self.K is None:
            return (0.0, 0.0)
        o = self._apply(self.K, self._z(dpose))
        cx, cy = self.CAP_FRAC * self.screen[0], self.CAP_FRAC * self.screen[1]
        return (min(max(o[0], -cx), cx), min(max(o[1], -cy), cy))

    def to_dict(self):
        return {"pairs": self.pairs}

    @classmethod
    def from_dict(cls, d, screen=(2880, 1800)):
        c = cls(screen)
        try:
            for dp, co in (d or {}).get("pairs", []):
                c.pairs.append(([float(v) for v in dp], [float(co[0]), float(co[1])]))
            c.pairs = c.pairs[-cls.MAX_PAIRS:]
            c.fit()
        except Exception:
            c.reset()
        return c

    def status(self):
        n = len(self.pairs)
        if self.active:
            return f"compensacion de postura ACTIVA ({n} anclas, error cruzado {self.loo:.0f}px vs {self.base:.0f}px sin ella)"
        if n < self.MIN_PAIRS:
            return f"compensacion de postura: aprendiendo ({n}/{self.MIN_PAIRS} anclas)"
        return f"compensacion de postura: desactivada (no mejora: {self.loo:.0f}px vs {self.base:.0f}px)"


# ---------------------------------------------------------------------- escala segun la distancia a la camara
class DistScale:
    """Aprende cuanto se encoge/estira el mapa de la mirada cuando te acercas o alejas de la camara.

    'rel' es el cambio relativo de distancia (separacion entre ojos en la imagen) respecto al ancla anterior
    (positivo = mas cerca). Cada V aporta un par (rel, cambio de escala que hizo falta). Con >=3 pares se
    ajusta una recta por el origen y una validacion cruzada decide si se aplica."""

    MIN_PAIRS = 3
    MIN_MOVE = 0.02       # cambios de distancia menores del 2 % no informan
    MAX_SCALE = 0.4       # un cambio de escala mayor del 40 % en un ancla es un error de medida
    CAP = 0.25            # la correccion de escala nunca pasa del 25 %
    LOO_FACTOR = 0.8
    MAX_PAIRS = 12

    def __init__(self):
        self.reset()

    def reset(self):
        self.pairs, self.k, self.active, self.loo, self.base = [], 0.0, False, None, None

    def add(self, rel, s):
        if abs(rel) < self.MIN_MOVE or abs(s) > self.MAX_SCALE:
            return False
        self.pairs.append((float(rel), float(s)))
        self.pairs = self.pairs[-self.MAX_PAIRS:]
        return True

    @staticmethod
    def _slope(pairs):
        den = sum(r * r for r, _ in pairs)
        return sum(r * s for r, s in pairs) / den if den > 1e-12 else 0.0

    def fit(self):
        self.k, self.active, self.loo, self.base = 0.0, False, None, None
        n = len(self.pairs)
        if n < self.MIN_PAIRS:
            return False
        errs = []
        for i in range(n):
            k = self._slope(self.pairs[:i] + self.pairs[i + 1:])
            errs.append(abs(self.pairs[i][1] - k * self.pairs[i][0]))
        self.loo = sum(errs) / n
        self.base = sum(abs(s) for _, s in self.pairs) / n
        if self.loo <= self.LOO_FACTOR * self.base:
            self.k, self.active = self._slope(self.pairs), True
        return self.active

    def factor(self, rel):
        if not self.active:
            return 1.0
        return 1.0 + max(-self.CAP, min(self.CAP, self.k * rel))

    def to_dict(self):
        return {"pairs": self.pairs}

    @classmethod
    def from_dict(cls, d):
        c = cls()
        try:
            c.pairs = [(float(a), float(b)) for a, b in (d or {}).get("pairs", [])][-cls.MAX_PAIRS:]
            c.fit()
        except Exception:
            c.reset()
        return c

    def status(self):
        n = len(self.pairs)
        if self.active:
            return f"escala por distancia ACTIVA ({n} anclas, k={self.k:+.2f}, error cruzado {self.loo:.3f} vs {self.base:.3f})"
        if n < self.MIN_PAIRS:
            return f"escala por distancia: aprendiendo ({n}/{self.MIN_PAIRS} anclas con cambio de distancia)"
        return f"escala por distancia: desactivada (no mejora: {self.loo:.3f} vs {self.base:.3f})"


# ---------------------------------------------------------------------- anclas automaticas desde los clics
class ClickAnchors:
    """Cada clic con los ojos es una pista de donde estabas mirando: el boton pulsado.

    push() guarda, fotograma a fotograma, la mirada PREVIA al iman, la pose y el boton elegido.
    evaluate() se llama al hacer clic: si la ventana justo antes es fiable devuelve (pose, distancia, error)
    con error = centro del boton - mirada media; si no, None. Reglas para no envenenar la calibracion:
    boton pequeño, siempre el mismo durante la ventana, no dentro de un grupo de botones juntos (ambiguo),
    mirada estable, error razonable y como mucho un ancla cada 'min_gap' segundos."""

    def __init__(self, window_s=0.5, keep_s=3.0, max_size=120.0, min_size=12.0, max_res=150.0,
                 max_std=40.0, min_gap=3.0, min_samples=6):
        self.window_s, self.keep_s, self.max_size, self.min_size = window_s, keep_s, max_size, min_size
        self.max_res, self.max_std, self.min_gap, self.min_samples = max_res, max_std, min_gap, min_samples
        self.hist, self.last_t, self.count, self.rejected = [], -1e9, 0, 0

    def reset(self):
        self.hist, self.last_t = [], -1e9

    def push(self, t, gaze, pose, dist, rect, group_n=1):
        self.hist.append((t, float(gaze[0]), float(gaze[1]), list(map(float, pose)), dist, rect, int(group_n)))
        while self.hist and t - self.hist[0][0] > self.keep_s:
            self.hist.pop(0)

    def evaluate(self, t_ref, now=None):
        now = t_ref if now is None else now
        if now - self.last_t < self.min_gap:
            return None
        win = [h for h in self.hist if t_ref - self.window_s <= h[0] <= t_ref]
        if len(win) < self.min_samples:
            return self._no()
        rects = {h[5] for h in win}
        if None in rects or len(rects) != 1 or any(h[6] > 1 for h in win):
            return self._no()
        l, tp, r, b = next(iter(rects))
        w, hgt = r - l, b - tp
        if not (self.min_size <= w <= self.max_size and self.min_size <= hgt <= self.max_size):
            return self._no()
        xs, ys = [h[1] for h in win], [h[2] for h in win]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        std = math.sqrt(sum((x - mx) ** 2 + (y - my) ** 2 for x, y in zip(xs, ys)) / len(xs))
        res = ((l + r) / 2.0 - mx, (tp + b) / 2.0 - my)
        if std > self.max_std or math.hypot(*res) > self.max_res:
            return self._no()
        pose = [sorted(h[3][i] for h in win)[len(win) // 2] for i in range(len(win[0][3]))]
        ds = sorted(h[4] for h in win if h[4])
        dist = ds[len(ds) // 2] if ds else None
        self.last_t = now
        self.count += 1
        return pose, dist, res

    def _no(self):
        self.rejected += 1
        return None
