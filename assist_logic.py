"""
ASSIST LOGIC - filtro adaptable que aprende del ratón para corregir la mirada
-----------------------------------------------------------------------------
Cuando usas el ratón con la mano casi siempre estás mirando el cursor, y sobre todo en el instante
de un clic. Eso es una "verdad de referencia" gratis: sabemos dónde miras y lo comparamos con lo que
ha estimado el eye tracker. Con esa diferencia aprendemos, mientras usas el ordenador:

  1. Una corrección global (escala y desplazamiento por eje) con mínimos cuadrados recursivos (RLS)
     con olvido: se adapta a cambios de postura o de luz y descarta lo viejo poco a poco.
  2. Una rejilla de pequeños desplazamientos por zonas de la pantalla (esquinas y bordes suelen
     fallar distinto que el centro), interpolada de forma suave.

Es robusto: ignora las muestras en las que claramente miras a otro sitio (puerta de rechazo y pesos
de Huber), da más peso a los clics, y la corrección entra poco a poco según la confianza acumulada.
Sin numpy ni OpenCV: se puede probar en cualquier sitio.

    assist = AdaptiveGazeAssist((W, H))
    assist.observe(now, raw_gaze, mouse_pos, manual=True, click=False)   # aprende
    x, y = assist.correct(*raw_gaze)                                      # mirada corregida
"""
import json
import math


class AdaptiveGazeAssist:
    VERSION = 1

    def __init__(self, screen=(1920, 1080), lam=0.998, gate_frac=0.30, huber=120.0, min_speed=40.0,
                 full_trust=300.0, grid=(5, 4), grid_lr=0.06, grid_max=120.0,
                 slope=(0.6, 1.6), bias_max=0.6, click_weight=4.0, reopen_after=25, max_speed_frac=0.06, min_benefit=0.10):
        self.W, self.H = float(screen[0]), float(screen[1])
        self.lam, self.gate_frac, self.huber, self.min_speed = lam, gate_frac, huber, min_speed
        self.full_trust, self.grid_n, self.grid_lr, self.grid_max = full_trust, grid, grid_lr, grid_max
        self.slope, self.bias_max, self.click_weight = slope, bias_max, click_weight
        self.reopen_after = reopen_after
        self.max_speed = max_speed_frac * self.W   # px/s: por encima, el cursor va por detrás de la mirada
        self.min_benefit = min_benefit
        self.reset()

    # ------------------------------------------------------------------ estado
    def reset(self):
        self.tx, self.ty = [1.0, 0.0], [1.0, 0.0]
        self.Px = [[10.0, 0.0], [0.0, 10.0]]
        self.Py = [[10.0, 0.0], [0.0, 10.0]]
        self.grid = [[0.0, 0.0] for _ in range(self.grid_n[0] * self.grid_n[1])]
        self.n_eff = 0.0
        self.zones = [0.0] * 9   # peso acumulado por zona de pantalla (3x3), segun donde estaba el raton
        self.err = None
        self.last_mouse, self.last_t, self.speed = None, None, 0.0
        self.rejected = 0
        self.res_mean, self.res_var = [0.0, 0.0], 0.0
        self.v_raw = self.v_model = 0.0   # error medio frente al ratón sin / con el modelo (validación honesta)
        self.n_val = 0

    @property
    def coverage(self):
        """0 a 1: fraccion de zonas (de 9) con suficientes muestras; se llega al 100% con 5 zonas."""
        return min(1.0, sum(1 for z in self.zones if z >= 40.0) / 5.0)

    @property
    def trust(self):
        """Cuantas muestras y de cuantas zonas distintas hay. NO mide precision (eso es 'benefit')."""
        return min(1.0, self.n_eff / self.full_trust, self.coverage)

    @property
    def benefit(self):
        """0 a 1: cuánto reduce el modelo el error frente al ratón. Con menos de min_benefit de mejora, no se aplica."""
        if self.n_val < 20 or self.v_raw < 1.0:
            return 0.0
        return min(1.0, max(0.0, (1.0 - self.v_model / self.v_raw) / self.min_benefit))

    @property
    def applied(self):
        return self.trust * self.benefit

    @property
    def error(self):
        """Error medio estimado (px) entre la mirada corregida y el ratón."""
        return 0.0 if self.err is None else self.err

    @property
    def noise(self):
        """Dispersión (px) del error alrededor de su valor medio: la parte que una corrección fija no puede quitar."""
        return math.sqrt(max(self.res_var, 0.0))

    def status(self):
        return f"aprendido {self.trust * 100:.0f}% (zonas {sum(1 for z in self.zones if z >= 40.0)}/9) | aplicado {self.applied * 100:.0f}%"

    def detail(self):
        return (f"error vs raton: sin asistente {self.v_raw:.0f}px, con {self.v_model:.0f}px | "
                f"sesgo {self.res_mean[0]:+.0f},{self.res_mean[1]:+.0f} | ruido {self.noise:.0f}px")

    # ------------------------------------------------------------------ modelo
    def _affine(self, x, y):
        u, v = (x - self.W / 2) / (self.W / 2), (y - self.H / 2) / (self.H / 2)
        return (self.W / 2 + (self.tx[0] * u + self.tx[1]) * self.W / 2,
                self.H / 2 + (self.ty[0] * v + self.ty[1]) * self.H / 2)

    def _nodes(self, x, y):
        gx, gy = self.grid_n
        fx = min(max(x / self.W, 0.0), 1.0) * (gx - 1)
        fy = min(max(y / self.H, 0.0), 1.0) * (gy - 1)
        i0, j0 = int(math.floor(fx)), int(math.floor(fy))
        i1, j1 = min(i0 + 1, gx - 1), min(j0 + 1, gy - 1)
        ax, ay = fx - i0, fy - j0
        return [(j0 * gx + i0, (1 - ax) * (1 - ay)), (j0 * gx + i1, ax * (1 - ay)),
                (j1 * gx + i0, (1 - ax) * ay), (j1 * gx + i1, ax * ay)]

    def _grid(self, x, y):
        dx = dy = 0.0
        for n, w in self._nodes(x, y):
            dx += w * self.grid[n][0]
            dy += w * self.grid[n][1]
        return dx, dy

    def model(self, x, y):
        """Corrección completa (sin mezclar con la confianza)."""
        ax, ay = self._affine(x, y)
        gx, gy = self._grid(x, y)
        return ax + gx, ay + gy

    def correct(self, x, y):
        """Mirada corregida; la corrección entra gradualmente según la confianza acumulada."""
        mx, my = self.model(x, y)
        t = self.applied
        return x + t * (mx - x), y + t * (my - y)

    # ------------------------------------------------------------------ aprendizaje
    def _rls(self, th, P, phi_u, target, w):
        phi = (phi_u, 1.0)
        Pphi = (P[0][0] * phi[0] + P[0][1] * phi[1], P[1][0] * phi[0] + P[1][1] * phi[1])
        denom = self.lam / w + phi[0] * Pphi[0] + phi[1] * Pphi[1]
        K = (Pphi[0] / denom, Pphi[1] / denom)
        e = target - (th[0] * phi[0] + th[1] * phi[1])
        th[0] += K[0] * e
        th[1] += K[1] * e
        for i in (0, 1):
            for j in (0, 1):
                P[i][j] = (P[i][j] - K[i] * Pphi[j]) / self.lam
        P[0][0], P[1][1] = min(P[0][0], 50.0), min(P[1][1], 50.0)  # evita que P se dispare con poca variedad
        th[0] = min(max(th[0], self.slope[0]), self.slope[1])
        th[1] = min(max(th[1], -self.bias_max), self.bias_max)

    def observe(self, now, raw, mouse, manual=True, click=False):
        """
        raw: mirada SIN corregir (px). mouse: posición real del ratón. manual: el ratón lo mueves tú
        (en modo mirada, solo cuando lo tocas). click: clic físico en este instante.
        Devuelve True si la muestra se usó para aprender.
        """
        if not manual:
            self.last_mouse, self.speed = None, 0.0
            return False
        if self.last_mouse is not None and now > self.last_t:
            inst = math.hypot(mouse[0] - self.last_mouse[0], mouse[1] - self.last_mouse[1]) / (now - self.last_t)
            self.speed = 0.6 * self.speed + 0.4 * inst
        else:
            self.speed = 0.0
        self.last_mouse, self.last_t = (mouse[0], mouse[1]), now
        if not (click or self.min_speed <= self.speed <= self.max_speed):
            return False  # solo clics y movimientos lentos: en los rápidos el cursor va por detrás de la mirada

        mx, my = self.model(raw[0], raw[1])
        dist = math.hypot(mouse[0] - mx, mouse[1] - my)
        if dist > self.gate_frac * self.W:
            return False  # miras a otro sitio mientras mueves el ratón: no es una etiqueta fiable
        # Con el modelo ya fiable la puerta se estrecha (los despistes se ignoran); si el desfase PERSISTE
        # (cambio de postura, de silla, de luz) se reabre y vuelve a aprender.
        if self.n_eff >= self.full_trust and self.err is not None:
            tight = max(160.0, 4.0 * self.err + 60.0)
            if dist > tight:
                self.rejected += 1
                if self.rejected < self.reopen_after:
                    return False
        self.rejected = 0
        raw_dist = math.hypot(mouse[0] - raw[0], mouse[1] - raw[1])
        if self.n_val == 0:
            self.v_raw, self.v_model = raw_dist, dist
        else:  # validación "predecir antes de aprender": honesta, no premia el sobreajuste
            self.v_raw += 0.03 * (raw_dist - self.v_raw)
            self.v_model += 0.03 * (dist - self.v_model)
        self.n_val += 1
        a = 0.02  # diagnóstico: error medio (sesgo) y su dispersión (ruido), medidos antes de aprender de esta muestra
        ex, ey = mouse[0] - mx, mouse[1] - my
        self.res_mean[0] += a * (ex - self.res_mean[0])
        self.res_mean[1] += a * (ey - self.res_mean[1])
        self.res_var += a * ((ex - self.res_mean[0]) ** 2 + (ey - self.res_mean[1]) ** 2 - self.res_var)
        w = self.click_weight if click else (1.0 if self.speed < 900 else 0.4)
        w *= min(1.0, self.huber / max(dist, 1e-6))

        u, v = (raw[0] - self.W / 2) / (self.W / 2), (raw[1] - self.H / 2) / (self.H / 2)
        self._rls(self.tx, self.Px, u, (mouse[0] - self.W / 2) / (self.W / 2), w)
        self._rls(self.ty, self.Py, v, (mouse[1] - self.H / 2) / (self.H / 2), w)

        ax, ay = self._affine(raw[0], raw[1])
        gx, gy = self._grid(raw[0], raw[1])
        rx, ry = mouse[0] - ax - gx, mouse[1] - ay - gy
        for n, wn in self._nodes(raw[0], raw[1]):
            node = self.grid[n]
            node[0] = min(max(node[0] + self.grid_lr * w * wn * rx, -self.grid_max), self.grid_max)
            node[1] = min(max(node[1] + self.grid_lr * w * wn * ry, -self.grid_max), self.grid_max)

        self.n_eff += w
        zi = min(2, int(3 * mouse[0] / self.W)) if mouse[0] >= 0 else 0
        zj = min(2, int(3 * mouse[1] / self.H)) if mouse[1] >= 0 else 0
        self.zones[3 * zj + zi] += w
        self.err = dist if self.err is None else 0.98 * self.err + 0.02 * dist
        return True

    # ------------------------------------------------------------------ persistencia
    def to_dict(self):
        return {"version": self.VERSION, "screen": [self.W, self.H], "tx": self.tx, "ty": self.ty,
                "Px": self.Px, "Py": self.Py, "grid": self.grid, "n_eff": self.n_eff, "zones": self.zones, "err": self.err,
                "v_raw": self.v_raw, "v_model": self.v_model, "n_val": self.n_val}

    def from_dict(self, d):
        try:
            if d.get("version") != self.VERSION or [float(v) for v in d["screen"]] != [self.W, self.H]:
                return False
            if len(d["grid"]) != len(self.grid):
                return False
            self.tx, self.ty = [float(v) for v in d["tx"]], [float(v) for v in d["ty"]]
            self.Px, self.Py = [list(map(float, r)) for r in d["Px"]], [list(map(float, r)) for r in d["Py"]]
            self.grid = [[float(a), float(b)] for a, b in d["grid"]]
            self.n_eff = float(d["n_eff"])
            self.zones = [float(v) for v in d.get("zones", [0.0] * 9)][:9] or [0.0] * 9
            self.err = None if d.get("err") is None else float(d["err"])
            self.v_raw, self.v_model = float(d.get("v_raw", 0.0)), float(d.get("v_model", 0.0))
            self.n_val = int(d.get("n_val", 0))
            return True
        except Exception:
            self.reset()
            return False

    def save(self, path):
        try:
            with open(path, "w") as f:
                json.dump(self.to_dict(), f)
            return True
        except Exception:
            return False

    def load(self, path):
        try:
            with open(path) as f:
                return self.from_dict(json.load(f))
        except Exception:
            return False
