"""
EYE TRACKER · panel de control
==============================
Ventana para manejar el tracker sin teclas ni editar codigo:

  * Iniciar / detener el tracker (se lanza como proceso aparte: Tracker_ojos.py --panel).
  * Calibrar, recentrar, reanclar, test de precision, aplicar ganancia, pausa.
  * Interruptores: iman, barrido, fijaciones, ajuste con la cabeza, aprender de clics, acciones, permanencia.
  * Ajustes finos con deslizadores: umbrales de parpadeo, tiempos del barrido, radio del iman, suavizado...
    Se aplican EN CALIENTE y se guardan en panel_settings.json.
  * Estado en vivo: un iris animado que parpadea contigo, un mapa de pantalla con la estela de tu mirada real,
    FPS, postura, distancia a la camara y resultado del ultimo test.

Uso:       py tracker_panel.py
Sin camara (solo ver la ventana):   py tracker_panel.py --demo running      (o nocal, paused, busy, off)

Requisitos:  py -m pip install customtkinter   (y los del tracker: ver requirements.txt)
Se comunica con el tracker por dos archivos JSON (ver panel_bridge.py): no usa red ni guarda imagenes.
"""
import math
import os
import queue
import tkinter as tk
import random
import subprocess
import sys
import threading
import time


def _fatal(title, text):
    """Muestra un error aunque no haya consola (pyw / doble clic) y lo guarda en panel_error.log."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "panel_error.log"), "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {title}\n{text}\n\n")
    except Exception:
        pass
    print(f"{title}\n{text}", file=sys.stderr)
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, text[-1500:], title, 0x10)
    except Exception:
        pass


try:
    import customtkinter as ctk
except ImportError:
    _fatal("Eye Tracker: falta customtkinter",
           "Instálalo con:\n\n    py -m pip install customtkinter\n\ny vuelve a abrir el panel.")
    sys.exit(1)

import panel_bridge as PB
import panel_i18n as I18N

try:
    import panel_preview as PV
except Exception:                                  # sin numpy: el panel funciona igual, sin vista de cámara
    PV = None

APP_NAME = "Eye Tracker"
VERSION = "1.0"
BASE_DIR = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
TRACKER_FILE = "Tracker_ojos.py"

# Identidad propia: grafito + violeta "iris" (distinta de Jarvis, que es azul noche + cian)
C = dict(bg="#0a0b10", side="#0d0f15", card="#12141c", inset="#0e1016", tile="#171a24", tile_hi="#232838",
         line="#1f2330", accent="#8b7bff", accent_hi="#b4a9ff", accent_pale="#d9d3ff", text="#e8e9f2",
         muted="#8a8fa6", dim="#4a4f63", green="#4ade80", amber="#fbbf24", red="#f87171", track="#262b3d",
         on_accent="#0b0816", on_accent_sub="#2b2260")
FONT = "Segoe UI"

LANG = I18N.DEFAULT


def t(key, **kw):
    """Texto de la interfaz en el idioma actual (panel_i18n.py)."""
    return I18N.tr(LANG, key, **kw)


SCREEN_PRESETS = ["1366x768", "1440x900", "1536x864", "1600x900", "1920x1080", "1920x1200", "2560x1440",
                  "2560x1600", "2880x1800", "3840x2160"]


def font(size, weight="normal"):
    return (FONT, size, weight)


def cfont(px, k, weight="normal"):
    """Fuente para lienzos (tk.Canvas no se escala solo): tamaño en pixeles = px logicos x escala."""
    return (FONT, -int(round(px * k)), weight)


def cfg(widget, **kw):
    """widget.configure(...) solo si algo ha cambiado (configurar widgets de customtkinter es caro: el
    refresco a ~8 Hz hacía cientos de llamadas por segundo con los mismos valores)."""
    cache = widget.__dict__.setdefault("_cfg_cache", {})
    new = {k: v for k, v in kw.items() if cache.get(k, _MISSING) != v}
    if new:
        cache.update(new)
        widget.configure(**new)


_MISSING = object()


def scale_of(widget):
    """Factor de escala de la interfaz (1.0 a 100 %, 2.0 a 200 %...)."""
    try:
        return float(ctk.ScalingTracker.get_widget_scaling(widget))
    except Exception:
        try:
            return max(1.0, widget.winfo_fpixels("1i") / 96.0)
        except Exception:
            return 1.0


def make_icon(path):
    """Icono de la ventana: el iris del panel. Solo si hay Pillow; si no, se queda el de por defecto."""
    from PIL import Image, ImageDraw
    n = 256
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((6, 6, n - 6, n - 6), 58, fill=(18, 20, 28, 255))
    d.ellipse((36, 36, n - 36, n - 36), outline=(139, 123, 255, 255), width=14)
    d.ellipse((68, 68, n - 68, n - 68), fill=(62, 54, 134, 255))
    d.ellipse((100, 100, n - 100, n - 100), fill=(6, 6, 10, 255))
    d.ellipse((108, 106, 128, 126), fill=(255, 255, 255, 255))
    im.save(path, format="ICO", sizes=[(256, 256), (64, 64), (32, 32), (16, 16)])


def mix(a, b, t):
    """Mezcla dos colores #rrggbb (t=0 -> a, t=1 -> b)."""
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(x + (y - x) * t) for x, y in zip(ca, cb))


# valores del tracker por defecto, hasta que el tracker publica los suyos
FALLBACK = dict(openness_closed=0.55, openness_open=0.75, double_blink_window=0.60, long_blink_time=0.70,
                scan_home_s=0.8, scan_step_s=0.5, magnet_radius=220, magnet_settle=0.18, fix_radius=0.025,
                smooth=1.0, gain=1.0, magnet=True, scan=True, fixation=True, head_fine=True, click_anchors=True,
                actions=True, dwell=False)

# estado -> (clave del titulo, color, parpado cerrado 0-1, pupila 0-1)
STATES = {
    "off":      ("st.off", C["muted"], 0.0, 0.45),
    "starting": ("st.starting", C["accent_hi"], 0.35, 0.7),
    "nocal":    ("st.nocal", C["amber"], 0.0, 1.0),
    "running":  ("st.running", C["accent"], 0.0, 0.8),
    "paused":   ("st.paused", C["amber"], 0.42, 0.6),
    "busy":     ("st.busy", C["green"], 0.0, 0.9),
    "noface":   ("st.noface", C["muted"], 0.15, 0.7),
    "stalled":  ("st.stalled", C["amber"], 0.3, 0.7),
    "error":    ("st.error", C["red"], 0.0, 1.0),
}
GROUPS = ["blink", "scan", "cursor"]


# =====================================================================================================
# Iris animado y mapa de mirada (identidad propia del panel)
# =====================================================================================================
_RNG = random.Random(7)
FIBERS = [(a * math.tau / 44 + _RNG.uniform(-0.03, 0.03), _RNG.uniform(0.36, 0.5), _RNG.uniform(0.66, 0.8))
          for a in range(44)]


def draw_iris(cv, cx, cy, R, col, bg, look=(0.0, 0.0), closed=0.0, pupil=0.8, spin=0.0, detail=True, k=1.0):
    """Iris con anillo de mira: dial de marcas, fibras radiales, pupila que sigue la mirada y parpado."""
    ring = mix(bg, col, 0.45)
    cv.create_oval(cx - R, cy - R, cx + R, cy + R, outline=ring, width=max(1, round(2 * k)))
    if detail:
        for i in range(60):                                        # dial de marcas (gira al calibrar / iniciar)
            a = i * math.tau / 60 + spin
            major = i % 5 == 0
            r1, r2 = R * (1.08 if major else 1.1), R * 1.18
            cv.create_line(cx + r1 * math.cos(a), cy + r1 * math.sin(a), cx + r2 * math.cos(a), cy + r2 * math.sin(a),
                           fill=mix(bg, col, 0.7 if major else 0.28), width=max(1, round((2 if major else 1) * k)))
    r = R * 0.84
    cv.create_oval(cx - r, cy - r, cx + r, cy + r, fill=mix(bg, col, 0.2), outline=mix(bg, col, 0.55), width=max(1, round(k)))
    if detail:
        for a, r1, r2 in FIBERS:
            cv.create_line(cx + R * r1 * math.cos(a), cy + R * r1 * math.sin(a),
                           cx + R * r2 * math.cos(a), cy + R * r2 * math.sin(a), fill=mix(bg, col, 0.42))
    px, py = cx + look[0] * R * 0.2, cy + look[1] * R * 0.2
    pr = R * (0.2 + 0.2 * pupil)
    cv.create_oval(px - pr, py - pr, px + pr, py + pr, fill="#06060a", outline=mix(bg, col, 0.8), width=max(1, round(k)))
    g = pr * 0.36
    cv.create_oval(px - pr * 0.45 - g, py - pr * 0.45 - g, px - pr * 0.45 + g, py - pr * 0.45 + g, fill="#ffffff", outline="")
    if closed > 0.02:                                               # parpado: dos tapas y una linea
        h = R * 1.3 * closed
        top, bot = cy - R * 1.3 + h, cy + R * 1.3 - h
        cv.create_rectangle(cx - R * 1.3, cy - R * 1.3, cx + R * 1.3, top, fill=bg, outline="")
        cv.create_rectangle(cx - R * 1.3, bot, cx + R * 1.3, cy + R * 1.3, fill=bg, outline="")
        if top >= bot - 1:
            cv.create_line(cx - R * 0.95, cy, cx + R * 0.95, cy, fill=col, width=max(2, round(3 * k)), capstyle="round")


class Hero:
    """Lienzo del panel: iris a la izquierda y mapa de pantalla con la estela de la mirada a la derecha."""

    TRAIL = 44

    def __init__(self, canvas, bg, k=1.0):
        self.cv, self.bg, self.k = canvas, bg, k
        self.W, self.H = int(600 * k), int(220 * k)          # iniciales; <Configure> pone el tamaño real
        canvas.bind("<Configure>", self._resize)
        self.col, self.col_t = C["muted"], C["muted"]
        self.closed, self.closed_t = 0.9, 0.9
        self.pupil, self.pupil_t = 0.6, 0.6
        self.gaze, self.gaze_t = None, None
        self.trail = []
        self.spin, self.pulse, self.active = 0.0, False, False
        self.last = time.time()

    def _resize(self, e):
        self.W, self.H = max(200, e.width), max(100, e.height)

    def set_state(self, color, closed, pupil, gaze, spin_on, idle_blink):
        self.col_t, self.closed_t, self.pupil_t = color, closed, pupil
        self.gaze_t, self.spin_on, self.idle_blink = gaze, spin_on, idle_blink

    def draw(self):
        now = time.time()
        dt, self.last = min(0.1, now - self.last), now
        self.col = mix(self.col, self.col_t, 0.18)
        # parpadeo suave de reposo (la mirada real manda cuando esta en marcha)
        closed_t = self.closed_t
        if getattr(self, "idle_blink", False) and (now % 5.0) < 0.16:
            closed_t = max(closed_t, 1.0 - abs((now % 5.0) / 0.08 - 1.0))
        self.closed += (closed_t - self.closed) * 0.55
        pt = self.pupil_t + (0.08 * math.sin(now * 3) if getattr(self, "spin_on", False) else 0.0)
        self.pupil += (pt - self.pupil) * 0.2
        if getattr(self, "spin_on", False):
            self.spin += dt * 0.9
        g = self.gaze_t
        if g is not None:
            if self.gaze is None:
                self.gaze = list(g)
            self.gaze[0] += (g[0] - self.gaze[0]) * 0.35
            self.gaze[1] += (g[1] - self.gaze[1]) * 0.35
            self.trail.append((self.gaze[0], self.gaze[1]))
            self.trail = self.trail[-self.TRAIL:]
        else:
            self.gaze = None
            self.trail = self.trail[1:]

        cv, W, H, bg = self.cv, self.W, self.H, self.bg
        cv.delete("all")
        k = self.k
        R = min(H * 0.36, W * 0.16)
        cx, cy = W * 0.23, H * 0.5
        look = ((self.gaze[0] - 0.5) * 2, (self.gaze[1] - 0.5) * 2) if self.gaze else (0.0, 0.0)
        draw_iris(cv, cx, cy, R, self.col, bg, look, self.closed, self.pupil, self.spin, k=k)

        # mapa de pantalla (16:10) con rejilla y estela
        mw = min(W * 0.58, (H - 44 * k) * 1.6)
        mh = mw / 1.6
        x0, y0 = W - mw - 20 * k, (H - mh) / 2 + 8 * k
        cv.create_rectangle(x0, y0, x0 + mw, y0 + mh, fill=mix(bg, C["card"], 0.6), outline=C["line"], width=1)
        for i in range(1, 6):
            cv.create_line(x0 + mw * i / 6, y0, x0 + mw * i / 6, y0 + mh, fill=mix(C["line"], bg, 0.35))
        for i in range(1, 4):
            cv.create_line(x0, y0 + mh * i / 4, x0 + mw, y0 + mh * i / 4, fill=mix(C["line"], bg, 0.35))
        cv.create_text(x0, y0 - 12 * k, text=t("map.title"), anchor="w", fill=C["muted"], font=cfont(11, k, "bold"))
        n = len(self.trail)
        for i, (tx, ty) in enumerate(self.trail):
            f = (i + 1) / max(n, 1)
            r = (2 + 5 * f) * k
            px, py = x0 + min(max(tx, 0), 1) * mw, y0 + min(max(ty, 0), 1) * mh
            cv.create_oval(px - r, py - r, px + r, py + r, fill=mix(bg, self.col, 0.12 + 0.6 * f ** 2), outline="")
        if self.gaze:
            px, py = x0 + min(max(self.gaze[0], 0), 1) * mw, y0 + min(max(self.gaze[1], 0), 1) * mh
            cv.create_line(px, y0, px, y0 + mh, fill=mix(bg, self.col, 0.35))
            cv.create_line(x0, py, x0 + mw, py, fill=mix(bg, self.col, 0.35))
            cv.create_oval(px - 9 * k, py - 9 * k, px + 9 * k, py + 9 * k, outline=self.col, width=max(1, round(2 * k)))
            cv.create_oval(px - 3 * k, py - 3 * k, px + 3 * k, py + 3 * k, fill="#ffffff", outline="")
        else:
            cv.create_text(x0 + mw / 2, y0 + mh / 2, text=t("map.none"), fill=C["dim"], font=cfont(13, k))


# =====================================================================================================
# Widgets propios
# =====================================================================================================
def card(parent, **kw):
    return ctk.CTkFrame(parent, fg_color=C["card"], corner_radius=16, border_width=1, border_color=C["line"], **kw)


def section(parent, text, **grid):
    lab = ctk.CTkLabel(parent, text=text.upper(), font=font(11, "bold"), text_color=C["muted"], anchor="w")
    lab.grid(**grid)
    return lab


class Tile(ctk.CTkFrame):
    """Boton grande con titulo y una linea de ayuda (mas comercial que un boton plano)."""

    def __init__(self, parent, icon, title, sub, command, primary=False):
        self.primary = primary
        self.base = C["accent"] if primary else C["tile"]
        self.hover = C["accent_hi"] if primary else C["tile_hi"]
        super().__init__(parent, fg_color=self.base, corner_radius=14, border_width=1, width=10, height=88,
                         border_color=C["accent_hi"] if primary else C["line"])
        self.pack_propagate(False)
        self.command, self.enabled = command, True
        self.title = ctk.CTkLabel(self, text=f"{icon}  {title}", font=font(15, "bold"), anchor="w")
        self.sub = ctk.CTkLabel(self, text=sub, font=font(12), anchor="w", justify="left", wraplength=170)
        self.title.pack(fill="x", padx=14, pady=(12, 0))
        self.sub.pack(fill="x", padx=14, pady=(2, 12))
        for w in (self, self.title, self.sub):
            w.bind("<Enter>", self._enter)
            w.bind("<Leave>", self._leave)
            w.bind("<Button-1>", self._click)
        self.set_enabled(True)

    def _colors(self):
        if not self.enabled:
            return "#0f111a", "#5d6379", "#454a5c"
        if self.primary:
            return self.base, C["on_accent"], C["on_accent_sub"]
        return self.base, C["text"], C["muted"]

    def set_enabled(self, on):
        if getattr(self, "_en", None) == on:
            return
        self._en = self.enabled = on
        bg, t1, t2 = self._colors()
        self.configure(fg_color=bg, cursor="hand2" if on else "arrow")
        self.title.configure(text_color=t1)
        self.sub.configure(text_color=t2)

    def set_text(self, title=None, sub=None, icon=None):
        if title is not None:
            cfg(self.title, text=f"{icon or ''}  {title}")
        if sub is not None:
            cfg(self.sub, text=sub)

    def _enter(self, _e=None):
        if self.enabled:
            self.configure(fg_color=self.hover)

    def _leave(self, _e=None):
        self.configure(fg_color=self._colors()[0])

    def _click(self, _e=None):
        if self.enabled and self.command:
            self.command()


class Stat(ctk.CTkFrame):
    def __init__(self, parent, label):
        super().__init__(parent, fg_color=C["tile"], corner_radius=12, border_width=1, border_color=C["line"],
                         width=10, height=66)
        self.pack_propagate(False)
        ctk.CTkLabel(self, text=label.upper(), font=font(10, "bold"), text_color=C["muted"], anchor="w").pack(
            fill="x", padx=12, pady=(9, 0))
        self.val = ctk.CTkLabel(self, text="—", font=font(20, "bold"), text_color=C["dim"], anchor="w")
        self.val.pack(fill="x", padx=12, pady=(0, 9))

    def set(self, text, color=None):
        cfg(self.val, text=text, text_color=color or C["text"])


# =====================================================================================================
# Proceso del tracker
# =====================================================================================================
class TrackerProcess:
    def __init__(self):
        self.p = None
        self.lines = queue.Queue()
        self.code = None

    def alive(self):
        return self.p is not None and self.p.poll() is None

    def start(self, camera=0, screen="auto", preview=None, window=False):
        if getattr(sys, "frozen", False):
            cmd = [sys.executable, "--tracker"]
        else:
            cmd = [sys.executable, "-u", os.path.join(BASE_DIR, TRACKER_FILE)]
        cmd += ["--panel", "--camera", str(camera)]
        if screen and screen != "auto":
            cmd += ["--screen", screen]
        if preview:
            cmd += ["--preview", preview]
            if window:
                cmd += ["--window"]
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        self.code = None
        self.p = subprocess.Popen(cmd, cwd=BASE_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1)
        threading.Thread(target=self._read, args=(self.p,), daemon=True).start()

    def _read(self, p):
        try:
            for line in p.stdout:
                line = line.rstrip()
                if line:
                    self.lines.put(line)
        except Exception:
            pass

    def poll_exit(self):
        """Codigo de salida la primera vez que se nota que ha terminado; None mientras siga vivo."""
        if self.p is not None and self.p.poll() is not None and self.code is None:
            self.code = self.p.returncode
            return self.code
        return None

    def stop(self, wait=2.5):
        if not self.alive():
            return
        try:
            self.p.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            self.p.terminate()
            try:
                self.p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.p.kill()


# =====================================================================================================
# Aplicacion
# =====================================================================================================
class App(ctk.CTk):
    def __init__(self, demo=None, page="home"):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title(APP_NAME)
        # tamaño y posicion teniendo en cuenta la escala de Windows (a 200 % la ventana mide el doble en pixeles)
        k = scale_of(self)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w = int(min(1200, (sw - 40) / k))
        h = int(min(800, (sh - 120) / k))
        x, y = max(0, int((sw - w * k) // 2)), max(0, int((sh - h * k) // 3))
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(min(1040, w), min(720, h))
        self.configure(fg_color=C["bg"])

        self.demo = demo
        self.proc = TrackerProcess()
        self.panel = PB.PanelSide(BASE_DIR)
        self.store = PB.SettingsStore(BASE_DIR)
        self.store.load()
        global LANG
        LANG = self.store.extra.get("lang") if self.store.extra.get("lang") in I18N.LANGS else I18N.detect_lang()
        self.screen_pref = str(self.store.extra.get("screen", "auto"))
        self.window_ext = bool(self.store.extra.get("window", False))
        self.preview, self.cam_img, self.cam_seen, self.cam_shown = None, None, 0.0, False
        if PV is not None:
            try:
                self.preview = PV.PreviewOwner()
            except Exception:
                self.preview = None
        self.log_hist, self.rebuilding = [], False
        self.baseline = {**FALLBACK, **(self.store.extra.get("baseline") or {})}
        self.values = {**self.baseline, **self.store.values}
        self.camera = int(self.store.extra.get("camera", 0))

        self.ui_state, self.expect_run, self.stopping = "off", False, False
        self.started_at, self.status, self.got_status = 0.0, None, False
        self.last_user_change, self.last_test_t = 0.0, 0.0
        self.was_busy, self.minimized = False, False
        self.pending, self._send_job, self._save_job, self._loading = {}, None, None, False
        self.sliders, self.slider_labels, self.switch_vars = {}, {}, {}
        self.demo_t0 = time.time()

        self.k = scale_of(self)
        self.build()
        self.bind_all("<Key>", self.on_key)          # las mismas teclas que en la ventana de la cámara
        self.show(page)
        self.after(400, self.set_icon)
        self.log_line(t("log.ready") + (t("log.demo") if demo else ""), "sys")
        self.refresh_widgets()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(120, self.tick)
        self.after(33, self.animate)

    # ------------------------------------------------------------------------------------------ UI
    def build(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.build_sidebar()
        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew", padx=(0, 16), pady=16)
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)
        self.pages = {}
        for name, builder in (("home", self.build_home), ("settings", self.build_settings),
                              ("log", self.build_log), ("help", self.build_help)):
            f = ctk.CTkFrame(self.content, fg_color="transparent")
            f.grid(row=0, column=0, sticky="nsew")
            self.pages[name] = f
            builder(f)

    def rebuild(self, page="settings"):
        """Reconstruye toda la ventana (al cambiar de idioma)."""
        self.rebuilding = True
        try:
            for w in (self.side, self.content):
                w.destroy()
            self.sliders, self.slider_labels, self.switch_vars = {}, {}, {}
            self.build()
            self.show(page)
            self.refresh_widgets()
            for stamp, text, tag in self.log_hist[-300:]:
                self.write_log(stamp, text, tag)
        finally:
            self.rebuilding = False

    def build_sidebar(self):
        side = self.side = ctk.CTkFrame(self, fg_color=C["side"], corner_radius=0, width=208)
        side.grid(row=0, column=0, sticky="nsw")
        side.grid_propagate(False)
        side.grid_rowconfigure(10, weight=1)

        self.logo = ctk.CTkCanvas(side, width=int(176 * self.k), height=int(84 * self.k), bg=C["side"], highlightthickness=0)
        self.logo.grid(row=0, column=0, padx=16, pady=(20, 0))
        ctk.CTkLabel(side, text="EYE TRACKER", font=font(18, "bold"), text_color=C["text"]).grid(row=1, column=0, pady=(0, 0))
        ctk.CTkLabel(side, text=t("tagline"), font=font(9, "bold"), text_color=C["accent_hi"]).grid(row=2, column=0, pady=(0, 22))
        self.logo_col = C["muted"]

        self.nav = {}
        for i, (key, text) in enumerate((("home", "◉   " + t("nav.home")), ("settings", "⚙   " + t("nav.settings")),
                                         ("log", "☰   " + t("nav.log")), ("help", "ⓘ   " + t("nav.help")))):
            b = ctk.CTkButton(side, text=text, anchor="w", height=40, corner_radius=10, font=font(14),
                              fg_color="transparent", hover_color=C["tile"], text_color=C["muted"],
                              command=lambda k=key: self.show(k))
            b.grid(row=3 + i, column=0, sticky="ew", padx=14, pady=2)
            self.nav[key] = b

        self.pill = ctk.CTkFrame(side, fg_color=C["tile"], corner_radius=12, border_width=1, border_color=C["line"])
        self.pill.grid(row=11, column=0, sticky="ew", padx=14, pady=(0, 10))
        self.pill_dot = ctk.CTkLabel(self.pill, text="●", font=font(16), text_color=C["muted"])
        self.pill_dot.pack(side="left", padx=(12, 6), pady=10)
        self.pill_text = ctk.CTkLabel(self.pill, text=t("st.off"), font=font(13, "bold"), text_color=C["text"])
        self.pill_text.pack(side="left")
        ctk.CTkLabel(side, text=t("footer", v=VERSION), font=font(10), text_color=C["dim"]).grid(
            row=12, column=0, pady=(0, 16))

    def set_icon(self):
        try:
            import tempfile
            path = os.path.join(tempfile.gettempdir(), "eye_tracker_icon.ico")
            if not os.path.exists(path):
                make_icon(path)
            self.iconbitmap(path)
        except Exception:
            pass

    def show(self, name):
        self.pages[name].tkraise()
        for k, b in self.nav.items():
            on = k == name
            b.configure(fg_color=C["tile"] if on else "transparent", text_color=C["accent_hi"] if on else C["muted"])

    # ---- Inicio
    def build_home(self, page):
        page.grid_columnconfigure(0, weight=1)
        page.grid_columnconfigure(1, weight=0)
        page.grid_rowconfigure(0, weight=1)
        left = ctk.CTkFrame(page, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.grid_columnconfigure(0, weight=1)
        right = card(page)
        right.grid(row=0, column=1, sticky="ns")

        hero = card(left)
        hero.grid(row=0, column=0, sticky="ew")
        hero.grid_columnconfigure(0, weight=1)
        self.hero_canvas = ctk.CTkCanvas(hero, height=int(220 * self.k), bg=C["inset"], highlightthickness=0)
        self.hero_canvas.grid(row=0, column=0, columnspan=2, sticky="ew", padx=14, pady=(14, 0))
        self.hero = Hero(self.hero_canvas, C["inset"], self.k)
        head = ctk.CTkFrame(hero, fg_color="transparent")
        head.grid(row=1, column=0, sticky="ew", padx=20, pady=(10, 14))
        self.hero_title = ctk.CTkLabel(head, text=t("st.off"), font=font(26, "bold"), text_color=C["text"], anchor="w")
        self.hero_title.pack(fill="x")
        self.hero_hint = ctk.CTkLabel(head, text="", font=font(13), text_color=C["muted"], anchor="w",
                                      justify="left", wraplength=360)
        self.hero_hint.pack(fill="x", pady=(2, 0))
        self.start_btn = ctk.CTkButton(hero, text=t("btn.start"), width=150, height=46, corner_radius=12,
                                       font=font(15, "bold"), fg_color=C["accent"], hover_color=C["accent_hi"],
                                       text_color=C["on_accent"], command=self.toggle_run)
        self.start_btn.grid(row=1, column=1, padx=(0, 20), pady=(10, 14))

        section(left, t("sec.actions"), row=1, column=0, sticky="w", pady=(16, 6), padx=4)
        grid = ctk.CTkFrame(left, fg_color="transparent")
        grid.grid(row=2, column=0, sticky="ew")
        for c in range(3):
            grid.grid_columnconfigure(c, weight=1, uniform="tiles")
        self.tiles = {
            "calibrate": Tile(grid, "◉", t("tile.calibrate.t"), t("tile.calibrate.s"), lambda: self.send("calibrate"), primary=True),
            "recenter": Tile(grid, "✛", t("tile.recenter.t"), t("tile.recenter.s"), lambda: self.send("recenter")),
            "quick": Tile(grid, "⊕", t("tile.quick.t"), t("tile.quick.s"), lambda: self.send("quick")),
            "test": Tile(grid, "✓", t("tile.test.t"), t("tile.test.s"), lambda: self.send("test")),
            "gain": Tile(grid, "⇔", t("tile.gain.t"), t("tile.gain.s"), lambda: self.send("gain")),
            "pause": Tile(grid, "‖", t("tile.pause.t"), t("tile.pause.s"), lambda: self.send("pause")),
        }
        for i, tile in enumerate(self.tiles.values()):
            tile.grid(row=i // 3, column=i % 3, sticky="nsew", padx=4, pady=4)

        section(left, t("sec.live"), row=3, column=0, sticky="w", pady=(14, 6), padx=4)
        stats = ctk.CTkFrame(left, fg_color="transparent")
        stats.grid(row=4, column=0, sticky="ew")
        self.stats = {}
        for i, (k, lab) in enumerate((("fps", t("stat.fps")), ("posture", t("stat.posture")), ("dist", t("stat.dist")),
                                      ("error", t("stat.error")), ("jitter", t("stat.jitter")))):
            stats.grid_columnconfigure(i, weight=1, uniform="stats")
            s = Stat(stats, lab)
            s.grid(row=0, column=i, sticky="ew", padx=4)
            self.stats[k] = s

        section(left, t("sec.activity"), row=5, column=0, sticky="w", pady=(14, 6), padx=4)
        act = card(left)
        act.grid(row=6, column=0, sticky="nsew")
        left.grid_rowconfigure(6, weight=1)
        self.activity = ctk.CTkLabel(act, text="", font=("Consolas", 12), text_color=C["muted"], anchor="nw",
                                     justify="left", wraplength=560)
        self.activity.pack(fill="both", expand=True, padx=16, pady=12)
        self.recent = []

        # Funciones
        right.grid_columnconfigure(0, weight=1)
        if self.preview is not None:
            ctk.CTkLabel(right, text=t("cam.live"), font=font(18, "bold"), text_color=C["accent_hi"], anchor="w").grid(
                row=0, column=0, sticky="w", padx=20, pady=(18, 6))
            box = ctk.CTkFrame(right, fg_color=C["inset"], corner_radius=10, width=264, height=149)
            box.grid(row=1, column=0, padx=20)
            box.pack_propagate(False)
            from PIL import Image
            self.cam_blank = Image.new("RGB", (16, 9), C["inset"])
            self.cam_img = ctk.CTkImage(light_image=self.cam_blank, size=(264, 149))
            self.cam_label = ctk.CTkLabel(box, text=t("cam.off"), font=font(12), text_color=C["dim"],
                                          image=self.cam_img, compound="center")
            self.cam_label.pack(fill="both", expand=True)
            ctk.CTkLabel(right, text=t("cam.privacy"), font=font(10), text_color=C["dim"], anchor="w", justify="left",
                         wraplength=250).grid(row=2, column=0, sticky="w", padx=20, pady=(4, 10))
        ctk.CTkLabel(right, text=t("fn.title"), font=font(18, "bold"), text_color=C["accent_hi"], anchor="w").grid(
            row=3, column=0, sticky="w", padx=20, pady=(8, 0))
        ctk.CTkLabel(right, text=t("fn.sub"), font=font(12), text_color=C["muted"], anchor="w").grid(
            row=4, column=0, sticky="w", padx=20, pady=(0, 6))
        for i, sw in enumerate(PB.SWITCHES):
            var = ctk.BooleanVar(value=bool(self.values.get(sw["key"])))
            self.switch_vars[sw["key"]] = var
            row = ctk.CTkFrame(right, fg_color="transparent")
            row.grid(row=5 + i, column=0, sticky="ew", padx=20, pady=4)
            row.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(row, text=t(f"sw.{sw['key']}.label"), font=font(14, "bold"), text_color=C["text"], anchor="w").grid(
                row=0, column=0, sticky="w")
            ctk.CTkLabel(row, text=t(f"sw.{sw['key']}.help"), font=font(11), text_color=C["muted"], anchor="w", justify="left",
                         wraplength=230).grid(row=1, column=0, sticky="w")
            ctk.CTkSwitch(row, text="", variable=var, width=44, progress_color=C["accent"], button_color=C["accent_hi"],
                          button_hover_color="#ffffff", fg_color=C["track"],
                          command=lambda k=sw["key"]: self.on_switch(k)).grid(row=0, column=1, rowspan=2, padx=(8, 0))
        right.grid_rowconfigure(5 + len(PB.SWITCHES), weight=1)

    # ---- Ajustes
    def build_settings(self, page):
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(page, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        top.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(top, text=t("set.title"), font=font(24, "bold"), text_color=C["text"], anchor="w").grid(
            row=0, column=0, sticky="w", padx=4)
        ctk.CTkLabel(top, text=t("set.sub"),
                     font=font(13), text_color=C["muted"], anchor="w").grid(row=1, column=0, sticky="w", padx=4)
        ctk.CTkButton(top, text=t("set.reset"), width=120, height=34, corner_radius=10, fg_color=C["tile"],
                      hover_color=C["tile_hi"], text_color=C["text"], font=font(13), command=self.reset_settings).grid(
            row=0, column=1, rowspan=2, padx=4)

        body = self.settings_body = ctk.CTkScrollableFrame(page, fg_color="transparent", scrollbar_button_color=C["track"],
                                      scrollbar_button_hover_color=C["accent"])
        body.grid(row=1, column=0, sticky="nsew")
        body.grid_columnconfigure(0, weight=1)
        for gi, gkey in enumerate(GROUPS):
            gtitle, gsub = t(f"grp.{gkey}.title"), t(f"grp.{gkey}.sub")
            cd = card(body)
            cd.grid(row=gi, column=0, sticky="ew", pady=6, padx=2)
            cd.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(cd, text=gtitle, font=font(16, "bold"), text_color=C["accent_hi"], anchor="w").grid(
                row=0, column=0, sticky="w", padx=20, pady=(16, 0))
            ctk.CTkLabel(cd, text=gsub, font=font(12), text_color=C["muted"], anchor="w").grid(
                row=1, column=0, sticky="w", padx=20, pady=(0, 6))
            for si, spec in enumerate(s for s in PB.SPEC if s["group"] == gkey):
                self.slider_row(cd, spec, 2 + si)

        # idioma
        lang = card(body)
        lang.grid(row=len(GROUPS), column=0, sticky="ew", pady=6, padx=2)
        lang.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(lang, text=t("lang.title"), font=font(16, "bold"), text_color=C["accent_hi"], anchor="w").grid(
            row=0, column=0, sticky="w", padx=20, pady=(16, 0))
        ctk.CTkLabel(lang, text=t("lang.sub"), font=font(12), text_color=C["muted"], anchor="w").grid(
            row=1, column=0, sticky="w", padx=20, pady=(0, 14))
        self.lang_menu = self.option_menu(lang, list(I18N.LANGS.values()), self.on_language, I18N.LANGS[LANG], 160)
        self.lang_menu.grid(row=0, column=1, rowspan=2, padx=20, pady=16)

        # resolucion de pantalla
        scr = card(body)
        scr.grid(row=len(GROUPS) + 1, column=0, sticky="ew", pady=6, padx=2)
        scr.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(scr, text=t("scr.title"), font=font(16, "bold"), text_color=C["accent_hi"], anchor="w").grid(
            row=0, column=0, sticky="w", padx=20, pady=(16, 0))
        ctk.CTkLabel(scr, text=t("scr.sub"), font=font(12), text_color=C["muted"], anchor="w", justify="left",
                     wraplength=560).grid(row=1, column=0, sticky="w", padx=20)
        self.scr_info = ctk.CTkLabel(scr, text="", font=font(12, "bold"), text_color=C["text"], anchor="w", justify="left")
        self.scr_info.grid(row=2, column=0, sticky="w", padx=20, pady=(8, 0))
        ctk.CTkLabel(scr, text=t("scr.note"), font=font(11), text_color=C["amber"], anchor="w", justify="left",
                     wraplength=560).grid(row=3, column=0, sticky="w", padx=20, pady=(2, 16))
        self.scr_menu = self.option_menu(scr, self.screen_options(), self.on_screen_choice, self.screen_label(), 170)
        self.scr_menu.grid(row=0, column=1, rowspan=2, padx=20, pady=(16, 0), sticky="ne")
        self.scr_row = ctk.CTkFrame(scr, fg_color="transparent")
        self.scr_row.grid(row=2, column=1, rowspan=2, padx=20, pady=(4, 12), sticky="e")
        self.scr_w = ctk.CTkEntry(self.scr_row, width=78, placeholder_text=t("scr.width"), justify="center")
        self.scr_h = ctk.CTkEntry(self.scr_row, width=78, placeholder_text=t("scr.height"), justify="center")
        self.scr_w.pack(side="left")
        ctk.CTkLabel(self.scr_row, text="×", text_color=C["muted"]).pack(side="left", padx=4)
        self.scr_h.pack(side="left")
        ctk.CTkButton(self.scr_row, text=t("scr.apply"), width=84, height=28, corner_radius=8, fg_color=C["accent"],
                      hover_color=C["accent_hi"], text_color=C["on_accent"], font=font(12, "bold"),
                      command=self.apply_custom_screen).pack(side="left", padx=(8, 0))
        if self.screen_label() != t("scr.custom"):
            self.scr_row.grid_remove()
        else:
            w, _x, h = self.screen_pref.partition("x")
            self.scr_w.insert(0, w)
            self.scr_h.insert(0, h)

        # camara
        cam = card(body)
        cam.grid(row=len(GROUPS) + 2, column=0, sticky="ew", pady=6, padx=2)
        cam.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(cam, text=t("cam.title"), font=font(16, "bold"), text_color=C["accent_hi"], anchor="w").grid(
            row=0, column=0, sticky="w", padx=20, pady=(16, 0))
        ctk.CTkLabel(cam, text=t("cam.sub"), font=font(12), text_color=C["muted"], anchor="w").grid(
            row=1, column=0, sticky="w", padx=20, pady=(0, 14))
        self.cam_seg = ctk.CTkSegmentedButton(cam, values=["0", "1", "2", "3"], command=self.on_camera,
                                              selected_color=C["accent"], selected_hover_color=C["accent_hi"],
                                              unselected_color=C["tile"], fg_color=C["tile"],
                                              text_color=C["text"], font=font(13, "bold"))
        self.cam_seg.set(str(self.camera))
        self.cam_seg.grid(row=0, column=1, rowspan=2, padx=20, pady=16)
        if self.preview is not None:
            self.win_var = ctk.BooleanVar(value=self.window_ext)
            ctk.CTkLabel(cam, text=t("cam.window"), font=font(13, "bold"), text_color=C["text"], anchor="w").grid(
                row=2, column=0, sticky="w", padx=20)
            ctk.CTkLabel(cam, text=t("cam.window.sub"), font=font(11), text_color=C["muted"], anchor="w").grid(
                row=3, column=0, sticky="w", padx=20, pady=(0, 14))
            ctk.CTkSwitch(cam, text="", variable=self.win_var, width=44, progress_color=C["accent"],
                          button_color=C["accent_hi"], button_hover_color="#ffffff", fg_color=C["track"],
                          command=self.on_window).grid(row=2, column=1, rowspan=2, padx=20)

    def on_window(self):
        self.window_ext = bool(self.win_var.get())
        self.store.extra["window"] = self.window_ext
        self.save_now()
        self.log_line(t("log.cam"), "warn")

    def update_camera(self, alive, busy):
        """Pinta el último fotograma del tracker en la tarjeta Cámara de Inicio.
        Se reutiliza SIEMPRE el mismo CTkImage (cambiar de imagen cada vez rompe el CTkLabel)."""
        if self.preview is None or not hasattr(self, "cam_label"):
            return
        from PIL import Image
        got = self.preview.read() if (alive or self.demo) else None
        now = time.time()
        if got is not None:
            self.cam_seen = now
            self.cam_img.configure(light_image=Image.fromarray(got[1]))
            if not self.cam_shown:
                self.cam_label.configure(text="")
            self.cam_shown = True
            return
        if self.cam_shown and now - self.cam_seen > 1.5:
            self.cam_img.configure(light_image=self.cam_blank)
            self.cam_shown = False
        if not self.cam_shown:
            txt = t("cam.full") if busy else t("cam.wait") if alive else t("cam.off")
            if self.cam_label.cget("text") != txt:
                self.cam_label.configure(text=txt)

    def option_menu(self, parent, values, command, current, width):
        m = ctk.CTkOptionMenu(parent, values=values, command=command, width=width, height=34, corner_radius=10,
                              fg_color=C["tile"], button_color=C["tile_hi"], button_hover_color=C["track"],
                              dropdown_fg_color=C["card"], dropdown_hover_color=C["tile_hi"], text_color=C["text"],
                              dropdown_text_color=C["text"], font=font(13), dropdown_font=font(13))
        m.set(current)
        return m

    # ---- idioma y pantalla
    def on_language(self, label):
        global LANG
        code = next((c for c, n in I18N.LANGS.items() if n == label), LANG)
        if code == LANG:
            return
        LANG = code
        self.store.extra["lang"] = code
        self.save_now()
        self.after(50, self.rebuild)

    def screen_options(self):
        return [t("scr.auto")] + [p.replace("x", "×") for p in SCREEN_PRESETS] + [t("scr.custom")]

    def screen_label(self):
        if self.screen_pref == "auto":
            return t("scr.auto")
        if self.screen_pref in SCREEN_PRESETS:
            return self.screen_pref.replace("x", "×")
        return t("scr.custom")

    def set_screen(self, pref):
        self.screen_pref = pref
        self.store.extra["screen"] = pref
        self.save_now()
        self.log_line(t("scr.saved_auto") if pref == "auto" else t("scr.saved", v=pref.replace("x", "×")), "warn")

    def on_screen_choice(self, label):
        if label == t("scr.custom"):
            self.scr_row.grid()
            if not (self.scr_w.get() and self.scr_h.get()):
                self.scr_w.insert(0, str(self.winfo_screenwidth()))
                self.scr_h.insert(0, str(self.winfo_screenheight()))
            return
        self.scr_row.grid_remove()
        self.set_screen("auto" if label == t("scr.auto") else label.replace("×", "x"))

    def apply_custom_screen(self):
        try:
            w, h = int(self.scr_w.get()), int(self.scr_h.get())
            if not (320 <= w <= 16384 and 320 <= h <= 16384):
                raise ValueError
        except ValueError:
            self.log_line(t("scr.invalid"), "err")
            return
        self.set_screen(f"{w}x{h}")

    def slider_row(self, parent, spec, row):
        key = spec["key"]
        f = ctk.CTkFrame(parent, fg_color="transparent")
        f.grid(row=row, column=0, sticky="ew", padx=20, pady=(8, 6), columnspan=2)
        f.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(f, text=t(f"spec.{key}.label"), font=font(14, "bold"), text_color=C["text"], anchor="w").grid(
            row=0, column=0, sticky="w")
        lab = ctk.CTkLabel(f, text="", font=font(14, "bold"), text_color=C["accent_hi"], anchor="e")
        lab.grid(row=0, column=1, sticky="e")
        steps = max(1, int(round((spec["max"] - spec["min"]) / spec["step"])))
        sl = ctk.CTkSlider(f, from_=spec["min"], to=spec["max"], number_of_steps=steps, height=18,
                           progress_color=C["accent"], button_color=C["accent_hi"], button_hover_color="#ffffff",
                           fg_color=C["track"], command=lambda v, k=key: self.on_slider(k, v))
        sl.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 2))
        ctk.CTkLabel(f, text=t(f"spec.{key}.help"), font=font(11), text_color=C["muted"], anchor="w", justify="left",
                     wraplength=640).grid(row=2, column=0, columnspan=2, sticky="w")
        self.sliders[key], self.slider_labels[key] = sl, lab

    # ---- Registro
    def build_log(self, page):
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(page, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        top.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(top, text=t("log.title"), font=font(24, "bold"), text_color=C["text"], anchor="w").grid(
            row=0, column=0, sticky="w", padx=4)
        for i, (txt, cmd) in enumerate(((t("log.copy"), self.copy_log), (t("log.clear"), self.clear_log))):
            ctk.CTkButton(top, text=txt, width=92, height=34, corner_radius=10, fg_color=C["tile"],
                          hover_color=C["tile_hi"], text_color=C["text"], font=font(13), command=cmd).grid(
                row=0, column=1 + i, padx=4)
        box = card(page)
        box.grid(row=1, column=0, sticky="nsew")
        box.grid_columnconfigure(0, weight=1)
        box.grid_rowconfigure(0, weight=1)
        self.log = ctk.CTkTextbox(box, font=("Consolas", 13), fg_color=C["inset"], wrap="word", corner_radius=12)
        self.log.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)
        self.log.tag_config("sys", foreground=C["muted"])
        self.log.tag_config("out", foreground=C["accent_hi"])
        self.log.tag_config("ok", foreground=C["green"])
        self.log.tag_config("warn", foreground=C["amber"])
        self.log.tag_config("err", foreground=C["red"])
        self.log.configure(state="disabled")

    # ---- Ayuda
    def build_help(self, page):
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(page, text=t("help.title"), font=font(24, "bold"), text_color=C["text"], anchor="w").grid(
            row=0, column=0, sticky="w", padx=4, pady=(0, 8))
        body = ctk.CTkScrollableFrame(page, fg_color="transparent", scrollbar_button_color=C["track"],
                                      scrollbar_button_hover_color=C["accent"])
        body.grid(row=1, column=0, sticky="nsew")
        body.grid_columnconfigure((0, 1), weight=1, uniform="h")

        def block(r, c, title, rows, span=1):
            cd = card(body)
            cd.grid(row=r, column=c, columnspan=span, sticky="nsew", padx=6, pady=6)
            cd.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(cd, text=title, font=font(16, "bold"), text_color=C["accent_hi"], anchor="w").grid(
                row=0, column=0, columnspan=2, sticky="w", padx=18, pady=(16, 8))
            for i, (a, b) in enumerate(rows):
                ctk.CTkLabel(cd, text=a, font=font(12, "bold"), text_color=C["accent_hi"], fg_color=C["tile"],
                             corner_radius=8, width=92, height=26).grid(row=1 + i, column=0, padx=(18, 10), pady=4, sticky="nw")
                ctk.CTkLabel(cd, text=b, font=font(13), text_color=C["text"], anchor="w", justify="left",
                             wraplength=290).grid(row=1 + i, column=1, sticky="w", padx=(0, 18), pady=4)
            ctk.CTkFrame(cd, fg_color="transparent", width=1, height=10).grid(row=99, column=0)

        block(0, 0, t("help.eyes.title"), [(t("help.eyes.1.k"), t("help.eyes.1.v")), (t("help.eyes.2.k"), t("help.eyes.2.v")),
                                           ("2 s", t("help.eyes.3.v")), (t("help.eyes.4.k"), t("help.eyes.4.v")),
                                           (t("help.eyes.5.k"), t("help.eyes.5.v")), (t("help.eyes.6.k"), t("help.eyes.6.v"))])
        block(0, 1, t("help.drift.title"), [("1º", t("help.drift.1")), ("2º", t("help.drift.2")), ("3º", t("help.drift.3")),
                                            (t("help.drift.4.k"), t("help.drift.4")), (t("help.drift.5.k"), t("help.drift.5"))])
        block(1, 0, t("help.keys.title"), [("C", t("tile.calibrate.t")), ("R", t("tile.recenter.t")), ("V", t("tile.quick.t")),
                                           ("T", t("help.k.test")), ("G", t("tile.gain.t")), ("P", t("tile.pause.t")),
                                           ("Q", t("help.k.quit"))])
        block(1, 1, t("help.more.title"), [("N", t("help.m.magnet")), ("B", t("help.m.scan")), ("F", t("help.m.fix")),
                                           ("H", t("help.m.head")), ("A", t("help.m.actions")), ("D", t("help.m.dwell")),
                                           ("+ / −", t("help.m.gain"))])
        block(2, 0, t("help.priv.title"), [(t("help.priv.1.k"), t("help.priv.1")), (t("help.priv.2.k"), t("help.priv.2")),
                                           (t("help.priv.3.k"), t("help.priv.3"))], span=2)

    # --------------------------------------------------------------------------------- ajustes
    def fmt(self, spec, v):
        sc = spec.get("scale", 1.0)
        d = spec.get("digits_view", spec["digits"])
        unit = f" {t('unit.width') if spec['unit'] == '% ancho' else spec['unit']}" if spec["unit"] else ""
        return f"{v * sc:.{d}f}{unit}"

    def refresh_widgets(self):
        self._loading = True
        try:
            for spec in PB.SPEC:
                k = spec["key"]
                v = float(self.values.get(k, FALLBACK[k]))
                self.sliders[k].set(min(max(v, spec["min"]), spec["max"]))
                self.slider_labels[k].configure(text=self.fmt(spec, v))
            for k, var in self.switch_vars.items():
                var.set(bool(self.values.get(k)))
        finally:
            self._loading = False

    def on_slider(self, key, raw):
        if self._loading:
            return
        spec = PB.BY_KEY[key]
        v = round(round((raw - spec["min"]) / spec["step"]) * spec["step"] + spec["min"], 6)
        self.change({key: v}, prefer=key)

    KEY_CMDS = {"c": "calibrate", "r": "recenter", "v": "quick", "t": "test", "g": "gain", "p": "pause"}
    KEY_SWITCHES = {"n": "magnet", "b": "scan", "f": "fixation", "h": "head_fine", "a": "actions", "d": "dwell"}

    def on_key(self, e):
        """Teclas dentro del panel (con la ventana de cámara oculta ya no llegan al tracker)."""
        if self.rebuilding or (e.state & 0x4) or (e.state & 0x20000):          # Ctrl / Alt: atajos del sistema
            return
        try:
            if isinstance(self.focus_get(), (tk.Entry, tk.Text)):               # escribiendo un número o texto
                return
        except Exception:
            pass
        k = (e.char or "").lower()
        if k in self.KEY_CMDS:
            cmd = self.KEY_CMDS[k]
            if cmd in self.tiles and self.tiles[cmd].enabled:
                self.send(cmd)
        elif k == "q":
            if self.proc.alive():
                self.stop_tracker()
        elif k in self.KEY_SWITCHES:
            key = self.KEY_SWITCHES[k]
            self.switch_vars[key].set(not self.switch_vars[key].get())
            self.on_switch(key)
        elif k in ("+", "=", "-", "_"):
            spec = PB.BY_KEY["gain"]
            d = spec["step"] * 5 if k in ("+", "=") else -spec["step"] * 5
            v = min(max(self.values.get("gain", 1.0) + d, spec["min"]), spec["max"])
            self.sliders["gain"].set(v)
            self.on_slider("gain", v)

    def on_switch(self, key):
        if self._loading:
            return
        self.change({key: bool(self.switch_vars[key].get())}, prefer=key)

    def change(self, new, prefer=None):
        merged = PB.validate({**self.values, **new}, prefer=prefer)
        touched = {k: merged[k] for k in merged if k in new or merged[k] != self.values.get(k)}
        self.values.update(touched)
        self.store.values.update(touched)
        self.last_user_change = time.time()
        for k in touched:
            if k in self.sliders:
                self.sliders[k].set(touched[k])
                self.slider_labels[k].configure(text=self.fmt(PB.BY_KEY[k], touched[k]))
        self.pending.update(touched)
        if self._send_job is None:
            self._send_job = self.after(120, self.flush_send)
        if self._save_job is not None:
            self.after_cancel(self._save_job)
        self._save_job = self.after(600, self.save_now)

    def flush_send(self):
        self._send_job = None
        if self.pending and (self.proc.alive() or self.demo):
            if not self.demo:
                self.panel.set_values(self.pending)
        self.pending = {}

    def save_now(self):
        self._save_job = None
        self.store.extra["camera"] = self.camera
        self.store.extra["baseline"] = self.baseline
        self.store.save()

    def reset_settings(self):
        self.store.reset()
        self.values = dict(self.baseline)
        self.refresh_widgets()
        self.last_user_change = time.time()
        if self.proc.alive() and not self.demo:
            self.panel.set_values(self.baseline)
        self.save_now()
        self.log_line(t("log.reset"), "ok")

    def on_camera(self, v):
        self.camera = int(v)
        self.save_now()
        if self.proc.alive():
            self.log_line(t("log.cam"), "warn")

    # --------------------------------------------------------------------------------- acciones
    def toggle_run(self):
        if self.ui_state in ("off", "error"):
            self.start_tracker()
        else:
            self.stop_tracker()

    def start_tracker(self):
        if self.demo:
            self.log_line(t("log.demo.nostart"), "warn")
            return
        if not os.path.exists(os.path.join(BASE_DIR, TRACKER_FILE)) and not getattr(sys, "frozen", False):
            self.log_line(t("log.notfound", file=TRACKER_FILE), "err")
            return
        self.save_now()
        self.panel.start_session(self.store.values)
        try:
            self.proc.start(self.camera, self.screen_pref, self.preview.name if self.preview else None, self.window_ext)
        except Exception as e:
            self.log_line(t("log.launchfail", e=e), "err")
            return
        self.expect_run, self.stopping, self.got_status = True, False, False
        self.started_at = time.time()
        self.log_line(t("log.starting"), "sys")

    def stop_tracker(self):
        if self.demo or not self.proc.alive():
            return
        self.stopping = True
        self.panel.send("quit")
        self.log_line(t("log.stopping"), "sys")
        self.after(150, lambda t0=time.time(): self.wait_stop(t0))

    def wait_stop(self, t0):
        if not self.proc.alive():
            return
        if time.time() - t0 > 3.0:
            self.proc.stop(0)
            return
        self.after(150, lambda: self.wait_stop(t0))

    def send(self, cmd):
        if self.demo:
            self.log_line(t("log.demo.cmd", cmd=cmd), "sys")
            return
        if self.proc.alive():
            self.panel.send(cmd)

    # ---------------------------------------------------------------------------------- bucle
    def demo_frame(self):
        """Modo demostración: un fotograma de mentira para ver la tarjeta Cámara sin cámara real."""
        if self.preview is None or self.demo in ("off",):
            return
        try:
            import numpy as np
            from PIL import Image, ImageDraw
            if not hasattr(self, "demo_writer"):
                self.demo_writer = PV.PreviewWriter(self.preview.name)
            el = time.time() - self.demo_t0
            im = Image.new("RGB", (480, 270), (58, 62, 74))
            d = ImageDraw.Draw(im)
            cx, cy = 240 + 9 * math.sin(el), 131
            d.ellipse((cx - 68, cy - 88, cx + 68, cy + 88), fill=(196, 160, 138))
            for ex in (-28, 28):
                d.ellipse((cx + ex - 13, cy - 22, cx + ex + 13, cy - 6), fill=(240, 240, 240))
                d.ellipse((cx + ex - 5 + 4 * math.sin(el * 0.8), cy - 19, cx + ex + 5 + 4 * math.sin(el * 0.8), cy - 9),
                          fill=(40, 30, 30))
            d.arc((cx - 26, cy + 22, cx + 26, cy + 56), 20, 160, fill=(120, 60, 60), width=3)
            d.text((14, 12), "DEMO", fill=(255, 200, 0))
            self.demo_writer.write(np.asarray(im)[:, :, ::-1])
        except Exception:
            pass

    def demo_status(self):
        el = time.time() - self.demo_t0
        d = self.demo
        if d == "off":
            return None
        base = dict(face=True, fps=29.4, blink="OPEN", lock="-", posture="OK", posture_px=34.0, dist_pct=1.8,
                    comp=True, dscale=False, anchors=4, scanning=False, magnet_hud="IMAN Button Conectar",
                    values=dict(self.values), baseline=dict(self.baseline), busy="", calibrated=True, paused=False,
                    test=dict(error_px=108.0, jitter_px=7.0, t=1.0, gain=[0.97, 1.02]), state="running",
                    gaze=(0.5 + 0.34 * math.sin(el * 0.8), 0.5 + 0.28 * math.sin(el * 1.3 + 1)))
        if (el % 5.0) < 0.22:
            base["blink"] = "CLOSED - CURSOR LOCKED"
        if d == "nocal":
            base.update(state="nocal", calibrated=False, test=None, posture="NOREF", gaze=None)
        elif d == "paused":
            base.update(state="paused", paused=True)
        elif d == "busy":
            base.update(state="busy", busy="calibrate")
        return base

    def tick(self):
        if self.rebuilding:
            self.after(200, self.tick)
            return
        try:
            self.drain_log()
            if self.demo:
                self.demo_frame()
            st = self.demo_status() if self.demo else self.panel.status()
            if st is None and self.status and self.status.get("busy") and self.proc.alive():
                st = self.status              # calibrando: el tracker no publica hasta acabar
            self.status = st
            if st is not None:
                if not self.got_status:
                    self.got_status = True
                    self.adopt_baseline(st)
                self.sync_from_tracker(st.get("values") or {})
            self.update_state(st)
            self.update_view(st)
        except Exception as e:                      # la interfaz nunca debe morir por un fallo de estado
            self.log_line(f"Panel: {type(e).__name__}: {e}", "err")
        self.after(120, self.tick)

    def adopt_baseline(self, st):
        base = st.get("baseline")
        if isinstance(base, dict) and base:
            self.baseline = {**FALLBACK, **{k: v for k, v in base.items() if k in FALLBACK}}
            self.values = {**self.baseline, **self.store.values}
            self.refresh_widgets()
            self.save_now()

    def sync_from_tracker(self, vals):
        """Si cambias algo con una tecla de la ventana de la camara, el panel lo refleja."""
        if time.time() - self.last_user_change < 1.5 or self.pending:
            return
        changed = False
        for k, v in vals.items():
            if k in self.switch_vars:
                if bool(v) != bool(self.values.get(k)):
                    self.values[k] = bool(v)
                    changed = True
            elif k in PB.BY_KEY:
                tol = PB.BY_KEY[k]["step"] / 2
                if abs(float(v) - float(self.values.get(k, v))) > tol:
                    self.values[k] = float(v)
                    changed = True
        if changed:
            self.refresh_widgets()

    def update_state(self, st):
        code = self.proc.poll_exit()
        if code is not None:
            clean = self.stopping or code == 0
            if clean:
                self.log_line(t("log.stopped"), "sys")
            else:
                self.log_line(t("log.crash", code=code), "err")
            self.expect_run, self.stopping = False, False
            self.ui_state = "off" if clean else "error"
        elif self.demo:
            self.ui_state = "off" if st is None else st["state"]
        elif not self.proc.alive():
            if self.ui_state != "error":
                self.ui_state = "off"
        elif st is None:
            self.ui_state = "stalled" if self.got_status else "starting"
        elif st.get("busy"):
            self.ui_state = "busy"
        elif st.get("state") == "paused":
            self.ui_state = "paused"
        elif st.get("state") == "nocal":
            self.ui_state = "nocal"
        elif not st.get("face"):
            self.ui_state = "noface"
        else:
            self.ui_state = "running"

        # la ventana de la camara ocupa la pantalla entera durante calibraciones y tests
        busy = self.ui_state == "busy"
        if busy and not self.minimized:
            self.minimized, self.was_busy = True, True
            self.iconify()
        elif not busy and self.minimized:
            self.minimized = False
            self.deiconify()
            self.lift()
            self.report_test(st)
        elif st and not busy:
            self.report_test(st, quiet=True)

    def report_test(self, st, quiet=False):
        tt = (st or {}).get("test")
        if not tt or tt.get("t", 0) <= self.last_test_t:
            return
        self.last_test_t = tt["t"]
        if quiet:
            return
        msg = t("log.test", e=f"{tt['error_px']:.0f}", j=f"{tt['jitter_px']:.0f}")
        if tt.get("gain"):
            msg += t("log.test.gain", a=f"{tt['gain'][0]:.2f}", b=f"{tt['gain'][1]:.2f}")
        self.log_line(msg, "ok")

    def update_view(self, st):
        s = self.ui_state
        title_key, color, _closed, _pupil = STATES[s]
        title = t(title_key)
        busy_kind = (st or {}).get("busy") if st else ""
        if s == "busy" and busy_kind:
            title = t(f"busy.{busy_kind}")
        cfg(self.hero_title, text=title, text_color=C["text"] if s == "running" else color)
        cfg(self.pill_dot, text_color=color)
        cfg(self.pill_text, text=t(f"pill.{s}") if s in ("running", "starting", "noface", "error") else title)
        run = s not in ("off", "error")
        cfg(self.start_btn, text=t("btn.stop") if run else t("btn.start"),
                                 fg_color=C["tile"] if run else C["accent"],
                                 hover_color=C["tile_hi"] if run else C["accent_hi"],
                                 text_color=C["text"] if run else C["on_accent"])

        # pista contextual
        hint, hcol = "", C["muted"]
        if s == "off":
            hint = t("hint.off")
        elif s == "error":
            hint = t("hint.error")
            hcol = C["red"]
        elif s == "starting":
            hint = t("hint.starting")
            if time.time() - self.started_at > 25:
                hint, hcol = t("hint.slow"), C["amber"]
        elif s == "nocal":
            hint, hcol = t("hint.nocal"), C["amber"]
        elif s == "busy":
            hint, hcol = t("hint.busy"), C["green"]
        elif s == "paused":
            hint = t("hint.paused")
        elif s == "noface":
            hint = t("hint.noface")
        elif s == "stalled":
            hint, hcol = t("hint.stalled"), C["amber"]
        elif st and st.get("posture") == "DRIFT":
            hint, hcol = t("hint.drift", px=f"{st.get('posture_px', 0):.0f}"), C["amber"]
        elif st and st.get("scanning"):
            hint = t("hint.scan", txt=st.get("magnet_hud", "").lstrip("| ").replace("IMAN ", ""))
        elif st and st.get("magnet_hud"):
            hint = st["magnet_hud"].lstrip("| ").replace("IMAN ", t("hint.magnet") + " · ").replace(
                " BARRIDO", " · " + t("hint.scanword"))
        cfg(self.hero_hint, text=hint, text_color=hcol)

        # tiles
        alive = run and st is not None and s != "busy"
        cal = alive and bool(st.get("calibrated"))
        self.tiles["calibrate"].set_enabled(alive)
        for k in ("recenter", "quick", "test"):
            self.tiles[k].set_enabled(cal)
        self.tiles["gain"].set_enabled(cal and bool((st.get("test") or {}).get("gain")))
        self.tiles["pause"].set_enabled(cal)
        self.tiles["pause"].set_text(t("tile.resume.t") if s == "paused" else t("tile.pause.t"),
                                     icon="▶" if s == "paused" else "‖")
        tt = (st or {}).get("test") or {}
        if tt.get("gain"):
            self.tiles["gain"].set_text(sub=t("tile.gain.sug", a=f"{tt['gain'][0]:.2f}", b=f"{tt['gain'][1]:.2f}"))
        else:
            self.tiles["gain"].set_text(sub=t("tile.gain.s"))

        # medidas en vivo
        if st and run and s != "busy":
            fps = st.get("fps", 0)
            self.stats["fps"].set(f"{fps:.0f}", C["green"] if fps >= 20 else C["amber"] if fps >= 12 else C["red"])
            px = st.get("posture_px", 0)
            if st.get("posture") == "NOREF":
                self.stats["posture"].set("—", C["dim"])
            else:
                self.stats["posture"].set(f"{px:.0f} px", C["amber"] if st.get("posture") == "DRIFT" else C["green"])
            dp = st.get("dist_pct")
            self.stats["dist"].set("—" if dp is None else f"{dp:+.1f} %",
                                   C["dim"] if dp is None else C["amber"] if abs(dp) >= 6 else C["text"])
        else:
            for k in ("fps", "posture", "dist"):
                self.stats[k].set("—", C["dim"])
        if tt:
            e = tt.get("error_px", 0)
            self.stats["error"].set(f"{e:.0f} px", C["green"] if e < 120 else C["amber"] if e < 200 else C["red"])
            self.stats["jitter"].set(f"{tt.get('jitter_px', 0):.0f} px", C["text"])
        else:
            self.stats["error"].set("—", C["dim"])
            self.stats["jitter"].set("—", C["dim"])

        # ojos
        gaze = (st or {}).get("gaze") if s in ("running", "paused") else None
        closed = bool(st) and str(st.get("blink", "")).startswith("CLOSED") and s == "running"
        _title, _color, closed_state, pupil = STATES[s]
        self.hero_args = dict(color=color, closed=1.0 if closed else closed_state, pupil=pupil,
                              gaze=tuple(gaze) if gaze else None, spin_on=s in ("starting", "busy"),
                              idle_blink=s not in ("running", "off", "paused"))

    def animate(self):
        if self.rebuilding:
            self.after(60, self.animate)
            return
        if self.state() == "iconic":                  # minimizado mientras calibras: nada que pintar
            self.after(250, self.animate)
            return
        a = getattr(self, "hero_args", None)
        if a:
            self.hero.set_state(a["color"], a["closed"], a["pupil"], a["gaze"], a["spin_on"], a["idle_blink"])
            self.logo_col = mix(self.logo_col, a["color"], 0.2)
        self.anim_n = getattr(self, "anim_n", 0) + 1
        if self.anim_n % 2 == 0 and self.pages["home"].winfo_ismapped():
            self.update_camera(self.proc.alive(), self.ui_state == "busy")
        if self.pages["home"].winfo_ismapped() or self.anim_n % 6 == 0:
            self.hero.draw()
        if self.anim_n % 4 == 0:                      # el logo cambia despacio: no hace falta a 30 fps
            self.logo.delete("all")
            k = self.k
            draw_iris(self.logo, 88 * k, 42 * k, 28 * k, self.logo_col, C["side"], (0, 0), self.hero.closed,
                      self.hero.pupil, self.hero.spin, detail=True, k=k)
        self.after(40, self.animate)

    # ------------------------------------------------------------------------------------ log
    def drain_log(self):
        n = 0
        while n < 60:
            try:
                line = self.proc.lines.get_nowait()
            except queue.Empty:
                break
            n += 1
            low = line.lower()
            tag = "err" if ("traceback" in low or "error" in low or "exception" in low) else \
                  "warn" if ("falta" in low or "calibrate first" in low or "posture changed" in low) else "out"
            self.log_line(line, tag)

    def log_line(self, text, tag="sys"):
        stamp = time.strftime("%H:%M:%S")
        if self.demo and tag == "err":
            print("ERR:", text, file=sys.stderr)
        self.log_hist = (self.log_hist + [(stamp, text, tag)])[-400:]
        self.write_log(stamp, text, tag)

    def write_log(self, stamp, text, tag):
        self.log.configure(state="normal")
        self.log.insert("end", f"{stamp}  {text}\n", tag)
        if int(self.log.index("end-1c").split(".")[0]) > 1500:
            self.log.delete("1.0", "300.0")
        self.log.see("end")
        self.log.configure(state="disabled")
        self.recent = (self.recent + [(stamp, text, tag)])[-5:]
        self.activity.configure(text="\n".join(f"{a}  {b}" for a, b, _ in self.recent),
                                text_color=C["red"] if self.recent[-1][2] == "err" else C["muted"])

    def clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.log_hist, self.recent = [], []
        self.activity.configure(text="")

    def copy_log(self):
        self.clipboard_clear()
        self.clipboard_append(self.log.get("1.0", "end"))

    # ---------------------------------------------------------------------------------- cierre
    def on_close(self):
        try:
            self.save_now()
            if self.proc.alive():
                self.panel.send("quit")
                self.proc.stop(2.5)
        finally:
            if self.preview is not None:
                self.preview.close()               # después de parar el tracker, que escribe en esa memoria
            self.destroy()


def main():
    if "--tracker" in sys.argv:                        # modo interno: dentro de un .exe el propio programa lanza el tracker
        import runpy
        path = os.path.join(BASE_DIR, TRACKER_FILE)
        sys.argv = [path] + [a for a in sys.argv[1:] if a != "--tracker"]
        runpy.run_path(path, run_name="__main__")
        return
    if "--scale" in sys.argv:                          # solo para probar otros tamaños: --scale 2
        try:
            f = float(sys.argv[sys.argv.index("--scale") + 1])
            ctk.set_widget_scaling(f)
            ctk.set_window_scaling(f)
        except (ValueError, IndexError):
            pass
    demo = None
    if "--demo" in sys.argv:
        i = sys.argv.index("--demo")
        demo = sys.argv[i + 1] if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("-") else "running"
    page = "home"
    if "--page" in sys.argv:
        page = sys.argv[sys.argv.index("--page") + 1]
    try:
        app = App(demo, page)
        if "--lang" in sys.argv:                       # solo pruebas
            global LANG
            LANG = sys.argv[sys.argv.index("--lang") + 1]
            app.rebuild(page)
        if "--scroll" in sys.argv:
            app.after(800, lambda: app.settings_body._parent_canvas.yview_moveto(1.0))
        app.mainloop()
    except Exception:
        import traceback
        _fatal("Eye Tracker: el panel no pudo abrirse", traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()