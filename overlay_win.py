"""
Recuadro sobre el boton elegido por el iman (Windows).

Una ventana transparente, siempre encima y que DEJA PASAR LOS CLICS, que dibuja un marco fino alrededor del
elemento al que se ha pegado el cursor. Asi ves a cual vas a hacer clic y puedes corregir con la mirada.

  ov = HighlightOverlay()        arranca un hilo con su propio Tk (Tk solo se toca desde ese hilo)
  ov.set((izq, arriba, der, abajo))   o  ov.set(None)   -> mostrar / ocultar
  ov.close()

Pensado para no molestar:
  * la ventana se crea una sola vez; mostrar/ocultar/mover solo cambia su geometria (nunca se vuelve a
    "mapear"), asi no roba el foco al programa donde estes escribiendo;
  * estilo WS_EX_TRANSPARENT | NOACTIVATE | TOOLWINDOW (los clics la atraviesan, no sale en Alt+Tab);
  * si dejan de llegar ordenes (calibrando, pausa...), se oculta sola pasado 'ttl' segundos.
La parte de Tk esta aislada en _TkBackend: la logica del hilo (ttl, parpadeos, errores) se prueba con uno falso.
"""
import os
import threading
import time

OFFSCREEN = -32000


class _TkBackend:
    KEY = "#010203"      # color "transparente"

    def __init__(self, color="#00e5ff", width=3, pad=3):
        import tkinter as tk
        self.tk, self.color, self.width, self.pad = tk, color, width, pad
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.configure(bg=self.KEY)
        try:
            self.root.attributes("-topmost", True)
            self.root.attributes("-transparentcolor", self.KEY)   # solo Windows
        except tk.TclError:
            pass
        self.canvas = tk.Canvas(self.root, bg=self.KEY, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.root.geometry(f"1x1+{OFFSCREEN}+{OFFSCREEN}")
        self.root.update_idletasks()
        self._click_through()
        self.root.update()
        self.hidden = True

    def _click_through(self):
        """Que los clics atraviesen la ventana y que nunca se active."""
        if os.name != "nt":
            return
        try:
            import ctypes
            user32 = ctypes.windll.user32
            hwnd = user32.GetAncestor(self.root.winfo_id(), 2)        # GA_ROOT
            style = user32.GetWindowLongW(hwnd, -20)                  # GWL_EXSTYLE
            style |= 0x00080000 | 0x00000020 | 0x00000080 | 0x08000000  # LAYERED|TRANSPARENT|TOOLWINDOW|NOACTIVATE
            user32.SetWindowLongW(hwnd, -20, style)
        except Exception:
            pass

    def show(self, l, t, r, b):
        pad = self.pad
        w, h = int(r - l) + 2 * pad, int(b - t) + 2 * pad
        self.root.geometry(f"{w}x{h}+{int(l) - pad}+{int(t) - pad}")
        self.canvas.configure(width=w, height=h)
        self.canvas.delete("all")
        wd = self.width
        # contorno oscuro fino por fuera (se ve sobre fondos claros) y el color por dentro
        self.canvas.create_rectangle(1, 1, w - 1, h - 1, outline="#101820", width=wd + 2)
        self.canvas.create_rectangle(2, 2, w - 2, h - 2, outline=self.color, width=wd)
        self.hidden = False

    def hide(self):
        if not self.hidden:
            self.root.geometry(f"1x1+{OFFSCREEN}+{OFFSCREEN}")
            self.canvas.delete("all")
            self.hidden = True

    def pump(self):
        self.root.update()

    def close(self):
        try:
            self.root.destroy()
        except Exception:
            pass


class HighlightOverlay:
    def __init__(self, backend=None, ttl=0.6, hold=0.15, tol=2.0, **backend_kw):
        self.ttl, self.hold, self.tol = ttl, hold, tol
        self.ok, self.error = False, ""
        self._factory = backend or _TkBackend
        self._kw = backend_kw
        self._lock = threading.Lock()
        self._want, self._stamp = None, 0.0
        self._stop = False
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait(3.0)

    # --------------------------------------------------------------- API (desde el hilo del tracker)
    def set(self, rect):
        """rect = (izq, arriba, der, abajo) en pixeles de pantalla, o None para ocultar."""
        with self._lock:
            self._want, self._stamp = rect, time.time()

    def hide(self):
        self.set(None)

    def close(self):
        self._stop = True
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(1.0)      # que Tk cierre su ventana en su propio hilo antes de salir

    # --------------------------------------------------------------- hilo del recuadro
    def _same(self, a, b):
        return a is not None and b is not None and all(abs(x - y) <= self.tol for x, y in zip(a, b))

    def _run(self):
        try:
            be = self._factory(**self._kw)
            self.ok = True
        except Exception as e:           # sin Tk / sin pantalla: el recuadro simplemente no existe
            self.error = f"{type(e).__name__}: {e}"
            self._ready.set()
            return
        self._ready.set()
        shown, last_rect_t = None, 0.0
        try:
            while not self._stop:
                now = time.time()
                with self._lock:
                    want, stamp = self._want, self._stamp
                if want is not None and now - stamp > self.ttl:
                    want = None                                   # sin señales: ocultar
                if want is not None:
                    last_rect_t = now
                elif shown is not None and now - last_rect_t < self.hold:
                    want = shown                                  # un fotograma sin objetivo no hace parpadear el marco
                if want is None:
                    if shown is not None:
                        be.hide()
                        shown = None
                elif not self._same(want, shown):
                    be.show(*want)
                    shown = tuple(want)
                try:
                    be.pump()
                except Exception:
                    break
                time.sleep(0.02)
        finally:
            try:
                be.close()
            except Exception:
                pass
            self.ok = False
