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
