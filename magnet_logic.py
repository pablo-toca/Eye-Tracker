"""
Iman a objetivos para el eye tracker.

Con 150-250 px de error es imposible acertar a un boton de 30 px, pero si el cursor se
"pega" al boton / enlace / pestaña mas cercano a donde miras, la precision percibida
sube mucho. Se usa UI Automation de Windows para saber que hay en pantalla.

Piezas:
  * Target, choose, snap_point, probe_points: logica pura (se prueba en cualquier sistema).
  * MagnetEngine: maquina de estados que usa el tracker (espera a que la mirada se pare,
    pregunta en un hilo aparte, se pega al objetivo y se suelta cuando miras lejos).
  * UiaScanner: el unico trozo que habla con Windows (necesita `py -m pip install uiautomation`).
"""
import math
import os
import threading
import time
from collections import deque

# Tipos de control "pulsables" y cuanto nos interesan (mayor = mas atractivo)
KIND_WEIGHT = {
    "Button": 1.0, "Hyperlink": 1.0, "MenuItem": 1.0, "TabItem": 1.0, "CheckBox": 1.0,
    "RadioButton": 1.0, "ComboBox": 1.0, "SplitButton": 1.0, "ToggleButton": 1.0,
    "Edit": 0.9, "ListItem": 0.8, "TreeItem": 0.8, "HeaderItem": 0.7, "DataItem": 0.6,
}


class Target:
    __slots__ = ("kind", "left", "top", "right", "bottom", "name")

    def __init__(self, kind, left, top, right, bottom, name=""):
        self.kind, self.name = kind, name
        self.left, self.top, self.right, self.bottom = float(left), float(top), float(right), float(bottom)

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top

    @property
    def area(self):
        return max(self.width, 0.0) * max(self.height, 0.0)

    @property
    def key(self):
        return (round(self.left), round(self.top), round(self.right), round(self.bottom))

    def distance(self, x, y):
        """0 si el punto esta dentro; si no, distancia al borde mas cercano."""
        dx = max(self.left - x, 0.0, x - self.right)
        dy = max(self.top - y, 0.0, y - self.bottom)
        return math.hypot(dx, dy)

    def depth(self, x, y):
        """Cuanto de DENTRO esta el punto (distancia al borde mas cercano); negativo si esta fuera."""
        return min(x - self.left, self.right - x, y - self.top, self.bottom - y)

    def __repr__(self):
        return f"Target({self.kind} {self.name!r} {self.key})"


BIG_PX2 = 25000.0   # a partir de aqui un elemento "pesa" mas: los bloques grandes (feed, paneles, filas enormes)
                    # no deben ganar a un icono o boton pequeño cercano solo por contener la mirada.


def _score(t, gaze):
    d = t.distance(gaze[0], gaze[1])
    size_pen = 1.0 + t.area / BIG_PX2
    return (d + 0.08 * math.sqrt(t.area)) * size_pen / KIND_WEIGHT.get(t.kind, 0.5)


def choose(gaze, targets, screen, radius=220.0, max_area_frac=0.20, min_size=8.0, current=None, stick=1.35):
    """Objetivo al que pegarse (o None). Mejor el que contiene la mirada y es mas pequeño, luego el mas cercano.
    Se descartan los gigantes (ventanas, paneles), los diminutos y los que quedan fuera del radio.
    current: objetivo anterior; se conserva si no hay uno claramente mejor (evita saltos entre vecinos)."""
    max_area = max_area_frac * screen[0] * screen[1]
    ok = []
    for t in targets:
        if t.kind not in KIND_WEIGHT or t.width < min_size or t.height < min_size or t.area > max_area:
            continue
        if t.distance(gaze[0], gaze[1]) > radius:
            continue
        ok.append(t)
    if not ok:
        return None
    best = min(ok, key=lambda t: _score(t, gaze))
    if current is not None:
        for t in ok:
            if t.key == current.key and _score(t, gaze) <= _score(best, gaze) * stick + 15.0:
                return t
    return best


def _overlap_frac(a, b):
    """Fraccion del mas pequeño de los dos rectangulos que queda cubierta por el otro."""
    w = min(a.right, b.right) - max(a.left, b.left)
    h = min(a.bottom, b.bottom) - max(a.top, b.top)
    if w <= 0 or h <= 0:
        return 0.0
    return (w * h) / max(min(a.area, b.area), 1.0)


def cluster(home, targets, radius=110.0, small=(140.0, 70.0), max_n=3, min_size=8.0):
    """Grupo de botones pequeños y juntos alrededor de 'home' (home va primero, luego los mas cercanos).
    Se ignoran los grandes (filas, paneles), los que se solapan con home (un icono dentro de su boton) y
    los que quedan a mas de 'radius' px de centro a centro. Devuelve [home] si no hay grupo."""
    if home.width > small[0] or home.height > small[1]:
        return [home]
    hx, hy = (home.left + home.right) / 2.0, (home.top + home.bottom) / 2.0
    # Con la pantalla escalada (200 %) los botones miden el doble y los 3 de la esquina (minimizar, maximizar,
    # cerrar) quedan a 2 anchos de distancia: el radio nunca debe ser menor que ~2 botones del mismo tamaño.
    radius = max(radius, 2.2 * max(home.width, home.height))
    near, seen = [], {home.key}
    for c in targets:
        if c.key in seen or c.kind not in KIND_WEIGHT:
            continue
        if c.width < min_size or c.height < min_size or c.width > small[0] or c.height > small[1]:
            continue
        if _overlap_frac(home, c) > 0.5:
            continue
        d = math.hypot((c.left + c.right) / 2.0 - hx, (c.top + c.bottom) / 2.0 - hy)
        if d <= radius:
            seen.add(c.key)
            near.append((d, c))
    near.sort(key=lambda it: it[0])
    return [home] + [c for _, c in near[:max(max_n - 1, 0)]]


def snap_point(t, gaze, small=(140.0, 70.0), margin=None):
    """Donde poner el cursor: el centro si el objetivo es pequeño; si es grande (boton enorme, fila de lista,
    caja de texto), el punto mas cercano a la mirada pero BIEN dentro (no en el borde, donde el clic falla)."""
    if t.width <= small[0] and t.height <= small[1]:
        return ((t.left + t.right) / 2.0, (t.top + t.bottom) / 2.0)
    if margin is None:
        margin = min(max(0.25 * min(t.width, t.height), 8.0), 45.0)
    m = min(margin, t.width / 3.0, t.height / 3.0)
    return (min(max(gaze[0], t.left + m), t.right - m), min(max(gaze[1], t.top + m), t.bottom - m))


def stretch(p, screen, start=0.5, boost=2.2):
    """Cerca de los bordes el mapa de la mirada se queda corto (no llegas a las esquinas): a partir de 'start'
    (fraccion del semieje) se estira la posicion 'boost' veces. Solo se usa para BUSCAR objetivos."""
    out = []
    for v, size in ((p[0], screen[0]), (p[1], screen[1])):
        c = size / 2.0
        u = (v - c) / c
        a = abs(u)
        if a > start:
            a = min(1.0, start + (a - start) * boost)
        out.append(min(max(c + (a if u >= 0 else -a) * c, 1.0), size - 2.0))
    return (out[0], out[1])


def probe_points(gaze, radius, screen, rings=((0.0, 1), (0.4, 6), (0.8, 10))):
    """Puntos alrededor de la mirada donde preguntar a Windows 'que hay aqui'."""
    pts, seen = [], set()
    for frac, n in rings:
        for i in range(n):
            a = 2 * math.pi * i / max(n, 1)
            x = min(max(gaze[0] + frac * radius * math.cos(a), 1), screen[0] - 2)
            y = min(max(gaze[1] + frac * radius * math.sin(a), 1), screen[1] - 2)
            k = (round(x), round(y))
            if k not in seen:
                seen.add(k)
                pts.append(k)
    return pts


class MagnetEngine:
    """
    update(now, pos) -> posicion final del cursor.
      1. La mirada se queda quieta (stable_px) durante settle segundos -> se pregunta a Windows (hilo aparte).
      2. Si hay un objetivo cerca, el cursor se pega a el.
      3. Se suelta cuando la mirada se aleja release_px del sitio donde se pego, o al cambiar de ventana/lista.
    scanner: objeto con scan(gaze, radius, screen) -> [Target]. Cualquier excepcion del escaner se ignora.
    """

    def __init__(self, scanner, screen, radius=220.0, stable_px=70.0, settle=0.18, release_px=120.0, max_age=4.0,
                 hop_radius=90.0, far_px=260.0, edge_start=0.5, edge_boost=2.2,
                 dead_px=30.0, smooth_s=0.25, hop_cooldown=0.22, inside_px=12.0, leave_px=8.0,
                 scan=False, scan_home_s=0.8, scan_step_s=0.5, scan_radius=110.0, scan_gaze_px=45.0, scan_max=3):
        self.scanner, self.screen = scanner, (float(screen[0]), float(screen[1]))
        self.radius, self.stable_px, self.settle, self.release_px, self.max_age = radius, stable_px, settle, release_px, max_age
        self.hop_radius, self.far_px, self.edge_start, self.edge_boost = hop_radius, far_px, edge_start, edge_boost
        # saltos entre vecinos: zona muerta alrededor del boton actual, mirada suavizada y un salto como maximo cada hop_cooldown
        self.dead_px, self.smooth_s, self.hop_cooldown = dead_px, smooth_s, hop_cooldown
        self.inside_px, self.leave_px = inside_px, leave_px   # dentro de un vecino al menos inside_px y a mas de leave_px del actual -> salta
        # barrido en grupos de botones juntos: el cursor pasa de uno a otro (el mas cercano primero y mas rato)
        self.scan_on, self.scan_home_s, self.scan_step_s = bool(scan), scan_home_s, scan_step_s
        self.scan_radius, self.scan_gaze_px, self.scan_max = scan_radius, scan_gaze_px, scan_max
        self.enabled = True
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        self.anchor, self.since = None, 0.0
        self.requested = False
        self.pending = False
        self.result = None          # (anchor, [targets]) listo para usar
        self.target, self.point, self.snap_at, self.snapped_t = None, None, None, 0.0
        self.cache, self.c0, self.origin, self.origin_eff, self.refreshing = [], None, None, None, False
        self.hist, self.last_hop, self.hops = deque(), -1e9, 0
        self.scan_ms = 0.0
        self.last_error = ""
        self.scan_list, self.scan_i, self.scan_t0, self.scan_ref = [], 0, 0.0, None
        self.group_n = 1
        self.scan_hold_until, self.scans, self._last_now = 0.0, 0, None

    def toggle(self):
        self.enabled = not self.enabled
        self.reset()
        return self.enabled

    def toggle_scan(self):
        self.scan_on = not self.scan_on
        self.scan_list, self.scan_i, self.scan_ref = [], 0, None
        if self.scan_on and self.target is not None:
            self._set_cluster(self.target, self._last_now if self._last_now is not None else 0.0)
        return self.scan_on

    @property
    def scanning(self):
        """True si ahora mismo el cursor esta recorriendo un grupo de botones."""
        return bool(self.enabled and self.scan_on and self.target is not None and len(self.scan_list) >= 2)

    def hold_scan(self, now, secs):
        """Congela el barrido en el boton actual durante 'secs' (parpadeo en curso, clic reciente)."""
        self.scan_hold_until = max(self.scan_hold_until, now + secs)

    def _set_cluster(self, home, now):
        lst = cluster(home, self.cache, self.scan_radius, max_n=self.scan_max)
        self.group_n = len(lst)                 # cuantos botones pequeños hay juntos (ambiguo si > 1)
        self.scan_list = lst if self.scan_on else [home]
        self.scan_i, self.scan_t0, self.scan_ref = 0, now, None

    @property
    def available(self):
        return bool(getattr(self.scanner, "ok", False))

    def rect(self):
        """(izq, arriba, der, abajo) del boton elegido, o None (para dibujar el recuadro)."""
        if not self.enabled or self.target is None:
            return None
        t = self.target
        return (t.left, t.top, t.right, t.bottom)

    # ---------------------------------------------------------------- hilo de escaneo
    def _eff(self, p):
        return stretch(p, self.screen, self.edge_start, self.edge_boost)

    def _run_scan(self, anchor):
        t0 = time.monotonic()
        try:
            targets = self.scanner.scan(self._eff(anchor), self.radius, self.screen)
            err = ""
        except Exception as e:  # el escaner nunca debe romper el tracker
            targets, err = [], f"{type(e).__name__}: {e}"
        with self._lock:
            self.result = (anchor, targets, t0)
            self.scan_ms = (time.monotonic() - t0) * 1000.0
            self.last_error = err
            self.pending = False

    def _start_scan(self, anchor):
        self.pending, self.requested = True, True
        threading.Thread(target=self._run_scan, args=(anchor,), daemon=True).start()

    # ---------------------------------------------------------------- bucle principal
    def update(self, now, pos, sync=False):
        """pos: (x, y) de la mirada ya filtrada. sync=True ejecuta el escaneo en el mismo hilo (tests)."""
        if not self.enabled or not self.available:
            return pos

        # el tiempo que el tracker estuvo congelado (parpadeo) no cuenta para el barrido
        if self._last_now is not None and now - self._last_now > 0.15:
            self.scan_t0 += now - self._last_now
        self._last_now = now

        # 1. recoger un resultado listo
        with self._lock:
            res, self.result = self.result, None
        if res is not None:
            anchor, targets, t0 = res
            if self.refreshing and self.target is not None:
                # refresco en segundo plano mientras estamos pegados (la pantalla pudo cambiar)
                self.refreshing = False
                self.cache, self.snapped_t = targets, now
                if not any(t.key == self.target.key for t in targets):
                    self._release(now, pos)
            else:
                ea = self._eff(anchor)
                t = choose(ea, targets, self.screen, self.radius)
                if t is not None and self.anchor is not None and math.hypot(pos[0] - anchor[0], pos[1] - anchor[1]) <= self.release_px:
                    self.target, self.cache = t, targets
                    self.origin, self.origin_eff = anchor, ea
                    self.c0 = snap_point(t, ea)
                    self.point, self.snap_at, self.snapped_t = self.c0, (pos[0], pos[1]), now
                    self.hist.clear()
                    self._set_cluster(t, now)

        # 2. pegado: el movimiento RELATIVO de la mirada (suavizado) salta entre vecinos, de uno en uno;
        #    se suelta al irse lejos
        if self.target is not None:
            ep = self._eff(pos)
            self.hist.append((now, ep))
            while self.hist and now - self.hist[0][0] > self.smooth_s:
                self.hist.popleft()
            es = (sum(h[1][0] for h in self.hist) / len(self.hist), sum(h[1][1] for h in self.hist) / len(self.hist))
            v = (self.c0[0] + es[0] - self.origin_eff[0], self.c0[1] + es[1] - self.origin_eff[1])
            moved = math.hypot(pos[0] - self.origin[0], pos[1] - self.origin[1])
            cur = self.target
            t = cur
            if self.scan_ref is None:
                self.scan_ref = v
            scanning = self.scan_on and len(self.scan_list) >= 2
            if moved > self.far_px:
                t = None
            else:
                # con barrido activo, la mirada solo manda si se ha movido claramente desde el ultimo cambio
                if scanning:
                    dm = math.hypot(v[0] - self.scan_ref[0], v[1] - self.scan_ref[1])
                    gaze_moved = dm > self.scan_gaze_px
                    if not gaze_moved and dm > 0.45 * self.scan_gaze_px and cur.depth(v[0], v[1]) < 0:
                        # un movimiento moderado que acaba DENTRO de otro boton tambien cuenta como "he mirado alli"
                        gaze_moved = any(c.key != cur.key and c.kind in KIND_WEIGHT and c.depth(v[0], v[1]) >= self.inside_px
                                         for c in self.cache)
                else:
                    gaze_moved = True
                if gaze_moved and now - self.last_hop >= self.hop_cooldown:
                    dcur = cur.distance(v[0], v[1])
                    if dcur > self.dead_px:
                        # la mirada ha salido del boton actual (mas la zona muerta): ¿hay otro mas cercano?
                        t = choose(v, self.cache, self.screen, self.hop_radius)
                    elif dcur > self.leave_px:
                        # aun en la zona muerta, pero claramente DENTRO de otro boton: el vecino gana
                        inner = [c for c in self.cache if c.key != cur.key and c.kind in KIND_WEIGHT
                                 and c.depth(v[0], v[1]) >= self.inside_px and c.area <= 0.2 * self.screen[0] * self.screen[1]]
                        if inner:
                            t = max(inner, key=lambda c: c.depth(v[0], v[1]))
                    if t is not None and t.key != cur.key:
                        self.last_hop, self.hops = now, self.hops + 1
                        self._set_cluster(t, now)       # la mirada eligio: este es el nuevo "inicio" del grupo
                    elif t is not None:
                        # la mirada confirma el boton actual: se reinicia su tiempo y la referencia
                        self.scan_ref, self.scan_t0 = v, now
                if scanning and t is not None and t.key == cur.key:
                    if now < self.scan_hold_until:
                        self.scan_t0 = now              # en espera (parpadeo/clic): el boton actual conserva su tiempo
                    else:
                        dwell = self.scan_home_s if self.scan_i == 0 else self.scan_step_s
                        if now - self.scan_t0 >= dwell:
                            self.scan_i = (self.scan_i + 1) % len(self.scan_list)
                            t = self.scan_list[self.scan_i]
                            self.scan_t0, self.scan_ref, self.last_hop = now, v, now
                            self.scans += 1
            if t is None:
                self._release(now, pos)
            else:
                self.target, self.point = t, snap_point(t, v)
                if now - self.snapped_t > self.max_age and not self.pending:
                    self.refreshing = True
                    self.snapped_t = now
                    self._start_scan(self.origin)
                return self.point

        # 3. buscar un nuevo objetivo cuando la mirada se queda quieta
        if self.anchor is None or math.hypot(pos[0] - self.anchor[0], pos[1] - self.anchor[1]) > self.stable_px:
            self.anchor, self.since, self.requested = (pos[0], pos[1]), now, False
        elif not self.requested and not self.pending and now - self.since >= self.settle:
            if sync:
                self._start_scan_sync(self.anchor)
                return self.update(now, pos, sync=False)
            self._start_scan(self.anchor)
        return pos

    def _release(self, now, pos):
        self.target, self.point, self.refreshing = None, None, False
        self.hist.clear()
        self.anchor, self.since, self.requested = (pos[0], pos[1]), now, False

    def _start_scan_sync(self, anchor):
        self.pending, self.requested = True, True
        self._run_scan(anchor)

    def hud(self):
        if not self.enabled:
            return " | iman OFF"
        if not self.available:
            return " | iman: instala uiautomation"
        if self.target is not None:
            nm = (self.target.name or "")[:24]
            sc = f" BARRIDO {self.scan_i + 1}/{len(self.scan_list)}" if self.scanning else ""
            return f" | IMAN {self.target.kind} {nm}{sc}".rstrip()
        return f" | iman {'...' if self.pending else 'listo'} ({self.scan_ms:.0f}ms)"


class UiaScanner:
    """Pregunta a Windows (UI Automation) que controles pulsables hay cerca de un punto."""

    def __init__(self, budget=0.35, max_nodes=220, max_depth=4):
        self.ok = False
        self.auto = None
        self.budget, self.max_nodes, self.max_depth = budget, max_nodes, max_depth
        self.pid = os.getpid()
        try:
            import uiautomation as auto
            self.auto = auto
            self.ok = True
        except Exception:
            self.ok = False

    # -- utilidades -------------------------------------------------------
    def _target(self, c):
        try:
            kind = c.ControlTypeName.replace("Control", "")
            if kind not in KIND_WEIGHT:
                return None
            r = c.BoundingRectangle
            if r.right <= r.left or r.bottom <= r.top:
                return None
            if getattr(c, "IsOffscreen", False):
                return None
            try:
                if c.ProcessId == self.pid:      # la propia ventana del tracker
                    return None
            except Exception:
                pass
            return Target(kind, r.left, r.top, r.right, r.bottom, (c.Name or "")[:60])
        except Exception:
            return None

    @staticmethod
    def _rect(c):
        try:
            r = c.BoundingRectangle
            return (r.left, r.top, r.right, r.bottom)
        except Exception:
            return None

    def _collect(self, node, box, out, state, depth):
        """Recorre los hijos de 'node' que tocan la caja 'box' (izq, arriba, der, abajo)."""
        if depth > self.max_depth or state["n"] >= self.max_nodes or time.monotonic() > state["end"]:
            return
        try:
            children = node.GetChildren()
        except Exception:
            return
        for ch in children:
            state["n"] += 1
            if state["n"] >= self.max_nodes or time.monotonic() > state["end"]:
                return
            r = self._rect(ch)
            if r is not None and r[2] > r[0] and r[3] > r[1]:
                if r[2] < box[0] or r[0] > box[2] or r[3] < box[1] or r[1] > box[3]:
                    continue  # no toca la zona: se poda toda su rama
            t = self._target(ch)
            if t is not None:
                out[t.key] = t
            self._collect(ch, box, out, state, depth + 1)

    # -- API ---------------------------------------------------------------
    def scan(self, gaze, radius, screen):
        if not self.ok:
            return []
        auto = self.auto
        out, state = {}, {"n": 0, "end": time.monotonic() + self.budget}
        box = (gaze[0] - radius, gaze[1] - radius, gaze[0] + radius, gaze[1] + radius)
        init = getattr(auto, "UIAutomationInitializerInThread", None)
        ctx = init() if init else None
        try:
            if ctx is not None:
                ctx.__enter__()
            # 1) lo que hay justo en los puntos alrededor de la mirada (y sus padres inmediatos)
            for (x, y) in probe_points(gaze, radius, screen):
                if time.monotonic() > state["end"]:
                    break
                try:
                    c = auto.ControlFromPoint(int(x), int(y))
                except Exception:
                    c = None
                for _ in range(4):
                    if c is None:
                        break
                    t = self._target(c)
                    if t is not None:
                        out[t.key] = t
                        break
                    try:
                        c = c.GetParentControl()
                    except Exception:
                        break
            # 2) si queda presupuesto: recorrer el contenedor (limitado) para no perder botones pequeños entre puntos
            try:
                c = auto.ControlFromPoint(int(gaze[0]), int(gaze[1]))
                root = c
                for _ in range(6):
                    if root is None:
                        break
                    r = self._rect(root)
                    if r is not None and (r[2] - r[0]) >= radius * 1.6 and (r[3] - r[1]) >= radius * 1.6:
                        break
                    root = root.GetParentControl()
                if root is not None:
                    self._collect(root, box, out, state, 0)
            except Exception:
                pass
        finally:
            if ctx is not None:
                try:
                    ctx.__exit__(None, None, None)
                except Exception:
                    pass
        return list(out.values())