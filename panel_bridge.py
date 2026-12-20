"""
Canal de comunicacion entre el PANEL (tracker_panel.py) y el TRACKER (Tracker_ojos.py).

Son dos procesos: el panel lanza el tracker y se hablan con dos archivos JSON pequeños (nada de red,
nada de sockets: funciona igual en tu PC y dentro de un .exe).

    panel  --(panel_cmd.json)-->     tracker     ajustes nuevos + ordenes (calibrar, pausa...)
    panel  <--(panel_status.json)--  tracker     estado en vivo (fps, mirada, error del test...)

Solo Python estandar. Cada archivo lo escribe UN solo proceso, siempre de forma atomica (archivo
temporal + os.replace), asi nunca se lee a medias. Si una lectura falla (Windows a veces bloquea el
archivo un instante), simplemente se reintenta en la siguiente vuelta.

  SPEC / SWITCHES   catalogo de ajustes (limites, textos) que comparten panel y tracker
  clamp, validate   dejan cualquier valor dentro de rango (y open >= closed + hueco)
  SettingsStore     los ajustes del usuario (panel_settings.json) entre sesiones
  PanelSide         lo que usa el panel: enviar ordenes/ajustes, leer el estado
  TrackerSide       lo que usa el tracker: recoger ordenes/ajustes, publicar el estado
"""
import json
import os
import time

CMD_FILE = "panel_cmd.json"
STATUS_FILE = "panel_status.json"
SETTINGS_FILE = "panel_settings.json"

COMMANDS = ("calibrate", "recenter", "quick", "test", "gain", "pause", "quit")

# --------------------------------------------------------------------------- catalogo de ajustes
# key, etiqueta, grupo, min, max, paso, decimales, unidad, escala de visualizacion, ayuda
SPEC = [
    dict(key="openness_closed", label="Cierre del ojo", group="blink", min=0.40, max=0.85, step=0.01, digits=2,
         unit="", help="Por debajo de este valor el ojo cuenta como cerrado. Si tienes que cerrar muy fuerte para que "
                       "cuente el parpadeo, sube este valor."),
    dict(key="openness_open", label="Apertura del ojo", group="blink", min=0.55, max=0.95, step=0.01, digits=2,
         unit="", help="Por encima de este valor el ojo cuenta como abierto. Debe quedar siempre por encima del cierre."),
    dict(key="double_blink_window", label="Ventana del doble parpadeo", group="blink", min=0.30, max=1.00, step=0.05,
         digits=2, unit="s", help="Tiempo máximo entre los dos parpadeos del clic izquierdo."),
    dict(key="long_blink_time", label="Parpadeo largo (clic derecho)", group="blink", min=0.55, max=1.20, step=0.05,
         digits=2, unit="s", help="Cuánto tienes que mantener el ojo cerrado para el clic derecho."),

    dict(key="scan_home_s", label="Tiempo en el primer botón", group="scan", min=0.30, max=2.00, step=0.05, digits=2,
         unit="s", help="En un grupo de botones juntos, cuánto se queda el cursor en el más cercano a tu mirada."),
    dict(key="scan_step_s", label="Tiempo en los demás", group="scan", min=0.20, max=1.50, step=0.05, digits=2,
         unit="s", help="Cuánto se queda el cursor en cada uno de los otros botones del grupo."),
    dict(key="magnet_radius", label="Radio de búsqueda", group="scan", min=100, max=400, step=10, digits=0,
         unit="px", help="Hasta qué distancia de tu mirada busca botones el imán."),
    dict(key="magnet_settle", label="Espera antes de buscar", group="scan", min=0.08, max=0.50, step=0.01, digits=2,
         unit="s", help="Tiempo que debe quedarse quieta la mirada antes de pegarse a un botón."),

    dict(key="fix_radius", label="Radio de fijación", group="cursor", min=0.010, max=0.060, step=0.001, digits=3,
         unit="% ancho", scale=100.0, digits_view=1,
         help="Mientras la mirada se queda dentro de este radio el cursor no se mueve. Más grande = más firme."),
    dict(key="smooth", label="Suavizado", group="cursor", min=0.3, max=3.0, step=0.1, digits=1, unit="",
         help="Más bajo = cursor más suave pero con más retardo. Más alto = más rápido y más nervioso."),
    dict(key="gain", label="Ganancia del cursor", group="cursor", min=0.60, max=1.60, step=0.01, digits=2, unit="×",
         help="Si no llegas a los bordes de la pantalla, sube la ganancia."),
]

SWITCHES = [
    dict(key="magnet", label="Imán a botones", help="El cursor se pega al botón o enlace más cercano a tu mirada."),
    dict(key="scan", label="Barrido en grupos", help="Con botones muy juntos, el cursor pasa de uno a otro."),
    dict(key="fixation", label="Filtro de fijaciones", help="El cursor se queda quieto mientras fijas la vista."),
    dict(key="head_fine", label="Ajuste fino con la cabeza", help="Pequeños movimientos de cabeza afinan la posición."),
    dict(key="click_anchors", label="Aprender de tus clics", help="Cada clic sobre un botón pequeño ayuda a corregir la deriva."),
    dict(key="actions", label="Acciones", help="Clics, gestos de cara y volumen con la inclinación de la cabeza."),
    dict(key="dwell", label="Clic por permanencia", help="Clic automático si mantienes la mirada quieta 1,2 s."),
]

BY_KEY = {s["key"]: s for s in SPEC}
SWITCH_KEYS = [s["key"] for s in SWITCHES]
MIN_GAP = 0.05          # separacion minima entre "cierre" y "apertura" del ojo


def clamp(key, value):
    """Valor dentro de rango y del tipo correcto; None si la clave no existe o el valor no vale."""
    if key in SWITCH_KEYS:
        return bool(value)
    spec = BY_KEY.get(key)
    if spec is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return round(min(max(v, spec["min"]), spec["max"]), 6)


def validate(values, prefer=None):
    """Filtra claves desconocidas, limita rangos y mantiene apertura >= cierre + MIN_GAP.
    prefer = la clave que el usuario acaba de mover: la otra es la que cede."""
    out = {}
    for k, v in (values or {}).items():
        c = clamp(k, v)
        if c is not None:
            out[k] = c
    if "openness_closed" in out and "openness_open" in out:
        lo, hi = BY_KEY["openness_closed"], BY_KEY["openness_open"]
        if out["openness_open"] < out["openness_closed"] + MIN_GAP:
            if prefer == "openness_open":
                out["openness_closed"] = round(max(out["openness_open"] - MIN_GAP, lo["min"]), 6)
            else:
                out["openness_open"] = round(min(out["openness_closed"] + MIN_GAP, hi["max"]), 6)
            if out["openness_open"] < out["openness_closed"] + MIN_GAP:       # tope del rango
                out["openness_closed"] = round(out["openness_open"] - MIN_GAP, 6)
    return out


# --------------------------------------------------------------------------- archivos
def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_json(path, data, tries=4):
    tmp = f"{path}.{os.getpid()}.tmp"
    for i in range(tries):
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, path)
            return True
        except OSError:
            time.sleep(0.02 * (i + 1))
    try:
        os.remove(tmp)
    except OSError:
        pass
    return False


class SettingsStore:
    """Los ajustes que ha tocado el usuario. Solo se guardan los que ha cambiado: lo demas sigue siendo
    el valor por defecto del tracker (asi actualizar el tracker no pisa tus ajustes sin tocar)."""

    def __init__(self, folder):
        self.path = os.path.join(folder, SETTINGS_FILE)
        self.values = {}
        self.extra = {}                 # opciones del panel que no son del tracker (camara...)

    def load(self):
        d = _read_json(self.path) or {}
        self.values = validate(d.get("values"))
        ex = d.get("extra")
        self.extra = ex if isinstance(ex, dict) else {}
        return self.values

    def save(self):
        return _write_json(self.path, {"values": self.values, "extra": self.extra})

    def set(self, key, value, current=None):
        """Guarda un ajuste. 'current' = valores efectivos de ahora (para acoplar cierre/apertura del ojo)."""
        c = clamp(key, value)
        if c is None:
            return False
        merged = {**(current or {}), **self.values, key: c}
        fixed = validate({k: merged[k] for k in ("openness_closed", "openness_open") if k in merged}, prefer=key)
        self.values[key] = c
        for k, v in fixed.items():
            if k in ("openness_closed", "openness_open") and (k in self.values or k != key):
                self.values[k] = v
        return True

    def reset(self):
        self.values = {}


# --------------------------------------------------------------------------- lado del panel
class PanelSide:
    def __init__(self, folder):
        self.folder = folder
        self.cmd_path = os.path.join(folder, CMD_FILE)
        self.status_path = os.path.join(folder, STATUS_FILE)
        self.cmd_seq, self.values_seq = 0, 0
        self.commands, self.values = [], {}

    def _flush(self):
        return _write_json(self.cmd_path, {"cmd_seq": self.cmd_seq, "commands": self.commands[-20:],
                                           "values_seq": self.values_seq, "values": self.values})

    def start_session(self, values=None):
        """Antes de lanzar el tracker: deja los ajustes iniciales y borra ordenes y estado viejos."""
        self.commands, self.cmd_seq = [], self.cmd_seq + 1
        self.values = validate(values or {})
        self.values_seq += 1
        try:
            os.remove(self.status_path)
        except OSError:
            pass
        return self._flush()

    def send(self, cmd):
        if cmd not in COMMANDS:
            return False
        self.cmd_seq += 1
        self.commands.append({"seq": self.cmd_seq, "cmd": cmd})
        return self._flush()

    def set_values(self, values):
        v = validate(values)
        if not v:
            return False
        self.values = {**self.values, **v}
        self.values_seq += 1
        return self._flush()

    def status(self, max_age=3.0, now=None):
        """Ultimo estado del tracker, o None si no hay o esta viejo (tracker parado o colgado)."""
        d = _read_json(self.status_path)
        if not d:
            return None
        now = time.time() if now is None else now
        if now - float(d.get("t", 0)) > max_age:
            return None
        return d


# --------------------------------------------------------------------------- lado del tracker
class TrackerSide:
    def __init__(self, folder, period=0.25, poll_period=0.15, clock=time.time):
        self.cmd_path = os.path.join(folder, CMD_FILE)
        self.status_path = os.path.join(folder, STATUS_FILE)
        self.settings_path = os.path.join(folder, SETTINGS_FILE)
        self.period, self.poll_period, self.clock = period, poll_period, clock
        d = _read_json(self.cmd_path) or {}
        self.seen_cmd = int(d.get("cmd_seq", 0))        # lo anterior a mi arranque se ignora
        self.seen_values = -1
        self._next_poll, self._next_pub = 0.0, 0.0
        self.log = []

    def initial_values(self):
        """Ajustes guardados por el usuario (panel_settings.json): se aplican al arrancar."""
        d = _read_json(self.settings_path) or {}
        return validate(d.get("values"))

    def poll(self, force=False):
        """Devuelve (ordenes_nuevas, ajustes_nuevos_o_None). Barato: mira el archivo cada poll_period."""
        now = self.clock()
        if not force and now < self._next_poll:
            return [], None
        self._next_poll = now + self.poll_period
        d = _read_json(self.cmd_path)
        if not d:
            return [], None
        cmds = []
        for c in d.get("commands", []):
            try:
                seq, name = int(c["seq"]), c["cmd"]
            except Exception:
                continue
            if seq > self.seen_cmd and name in COMMANDS:
                cmds.append(name)
        self.seen_cmd = max(self.seen_cmd, int(d.get("cmd_seq", 0)))
        vals = None
        vs = int(d.get("values_seq", 0))
        if vs != self.seen_values:
            self.seen_values = vs
            vals = validate(d.get("values"))
        return cmds, vals

    def publish(self, status, force=False):
        now = self.clock()
        if not force and now < self._next_pub:
            return False
        self._next_pub = now + self.period
        data = dict(status)
        data["t"] = now
        data["pid"] = os.getpid()
        return _write_json(self.status_path, data)

    def close(self):
        try:
            os.remove(self.status_path)
        except OSError:
            pass
