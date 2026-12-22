import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import json
import os
import sys
import math
from collections import deque

from assist_logic import AdaptiveGazeAssist
import appearance_logic as AP
import posture_logic as PL
import magnet_logic
import overlay_win
import panel_bridge as PB

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
APP_PATH = os.path.join(BASE_DIR, "calibration_app.npz")
CALIB_PATH = os.path.join(BASE_DIR, "calibration.json")

SCREEN_W, SCREEN_H = pyautogui.size()

# --screen 1920x1080: fuerza la resolucion (lo pasa el panel; sin la opcion se detecta sola)
if "--screen" in sys.argv:
    try:
        _w, _h = (int(v) for v in sys.argv[sys.argv.index("--screen") + 1].lower().replace("×", "x").split("x"))
        if 320 <= _w <= 16384 and 320 <= _h <= 16384:
            SCREEN_W, SCREEN_H = _w, _h
    except (ValueError, IndexError):
        print("--screen needs WIDTHxHEIGHT, e.g. --screen 1920x1080; using the detected resolution")

CAMERA_ID = 0
if "--camera" in sys.argv:
    try:
        CAMERA_ID = int(sys.argv[sys.argv.index("--camera") + 1])
    except (ValueError, IndexError):
        pass

# --panel: lo lanza tracker_panel.py (ajustes en caliente, ordenes y estado por archivos JSON)
PANEL = "--panel" in sys.argv
if PANEL:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
CAMERA_W = 1280
CAMERA_H = 720
CAMERA_FPS = 30

PREVIEW_W = 800
PREVIEW_H = 600

# Modo panel: la imagen de la camara se ve DENTRO del panel (memoria compartida, nada en disco) y la
# ventana de OpenCV se aparca fuera de la pantalla. Con --window se muestra tambien aparte.
PREVIEW_NAME = sys.argv[sys.argv.index("--preview") + 1] if "--preview" in sys.argv[:-1] else None
WINDOW_HIDDEN = "--panel" in sys.argv and PREVIEW_NAME is not None and "--window" not in sys.argv

# ---- Tracking ----
# Mediana corta sobre las caracteristicas (menos retardo que 5 frames)
FEATURE_HISTORY = 3

# One Euro Filter (sustituye al EMA + zona muerta):
#  - MIN_CUTOFF: menor = cursor mas estable cuando miras fijo (mas retardo)
#  - BETA:       mayor = el cursor sigue mas rapido en movimientos grandes
# Ahora el filtro va DESPUES del filtro de fijaciones (que ya quita casi todo
# el temblor), asi que puede ser mas rapido que antes.
ONE_EURO_MIN_CUTOFF = 1.0
ONE_EURO_BETA = 0.01
ONE_EURO_D_CUTOFF = 1.0

# ---- Fijaciones y sacadas (recomendacion del profesor) ----
# Mientras la mirada se queda dentro de un radio, el cursor NO se mueve
# (fijacion). Solo salta cuando varios frames seguidos caen fuera del radio
# en un mismo sitio nuevo (sacada).
FIXATION_ENABLED = True
FIX_RADIUS_FRAC = 0.025      # radio = fraccion del ancho de pantalla (~48 px a 1920)
FIX_SACCADE_FRAMES = 3       # frames seguidos fuera del radio para saltar (~100 ms)
FIX_BIG_JUMP_MULT = 3.0      # si se sale MUCHO (x radio), bastan 2 frames
FIX_DRIFT = 0.04             # durante la fijacion el ancla sigue despacio la media

# ---- Mirada = salto grande, cabeza = ajuste fino ----
# En cada sacada se guarda la posicion de la nariz. Despues, mover la cabeza
# desplaza el cursor un poco respecto al punto de la mirada. Si va al reves,
# pon la ganancia en negativo.
HEAD_FINE_ENABLED = True
HEAD_FINE_GAIN_X = 3000.0    # px por unidad de imagen normalizada
HEAD_FINE_GAIN_Y = 3000.0
HEAD_FINE_MAX = 120.0        # el ajuste fino nunca pasa de +-120 px

# ---- Llegar a los bordes ----
# Por encima de EDGE_START (0 = centro, 1 = borde) se expande el mapeo hasta
# un EDGE_BOOST extra en el borde. El centro no se toca.
EDGE_BOOST = 0.0            # 0 = apagado (usa la ganancia GAIN_X/GAIN_Y)
EDGE_START = 0.6

# Ganancia por eje alrededor del centro. Solo tocala (tecla G) si DOS tests
# seguidos dan la misma escala: en tus pruebas la escala salto entre 0.75 y
# 1.28 de un test a otro, asi que una ganancia fija solo persigue ruido.
GAIN_X = 1.0
GAIN_Y = 1.0

# ---- Calibration ----
CALIB_COLS = 6            # 6x4 = 24 puntos
CALIB_ROWS = 4            # 20 puntos (antes 15)
CALIB_MARGIN = 0.02       # puntos mas cerca del borde
CALIB_SETTLE = 0.7        # tiempo para que el ojo llegue al punto
CALIB_COLLECT = 1.2       # tiempo recogiendo muestras
CALIB_MIN_SAMPLES = 10
CALIB_RETRIES = 2         # reintentos por punto si salen pocas muestras

# Candidatos de regularizacion: se elige el mejor por validacion cruzada
RIDGE_SCALES = [0.03, 0.1, 0.3, 1.0]   # menos encogimiento hacia el centro

# ---- Blink ----
MIN_BLINK_TIME = 0.08
MAX_NORMAL_BLINK = 0.45
LONG_BLINK_TIME = 0.70
PAUSE_BLINK_TIME = 2.0

DOUBLE_BLINK_WINDOW = 0.60
BLINK_COOLDOWN = 0.65

# "Apertura" del ojo entre 0 (cerrado) y 1 (abierto).
# Por defecto sale de los blendshapes eyeBlinkLeft/Right de MediaPipe, que son
# mas robustos que el EAR (no se confunden al mirar abajo ni con la forma del
# ojo de cada persona). Pon False para volver al EAR.
USE_BLINK_BLENDSHAPE = True
OPENNESS_CLOSED = 0.55    # por debajo = ojo cerrado
OPENNESS_OPEN = 0.75      # por encima = ojo abierto (histeresis)

# Al mirar ABAJO los parpados bajan y la apertura sale menor sin que sea un
# parpadeo (en tus pruebas: apertura ~0.68 con mirada-abajo ~0.65 en el borde
# inferior). Se suma LOOKDOWN_COMP * mirada_abajo a la apertura, para que ni el
# detector de parpadeo, ni el congelado del cursor, ni la calibracion
# confundan mirar abajo con cerrar el ojo. 0.0 = desactivado.
LOOKDOWN_COMP = 0.4

# Conversion EAR -> apertura (solo si USE_BLINK_BLENDSHAPE = False)
EAR_MIN = 0.04
EAR_RANGE = 0.24

# Dwell click
# Desactivado por defecto: al mirar un video con la mirada quieta
# haria clic (y pausaria el video). Se activa con la tecla D.
DWELL_ENABLED = False
DWELL_TIME = 1.2
DWELL_RADIUS = 40

# Facial gestures
JAW_THRESHOLD = 0.55
BROW_THRESHOLD = 0.55
GESTURE_HOLD = 0.35

# Head tilt volume control
VOLUME_START_ANGLE = 12.0
VOLUME_NEUTRAL_ANGLE = 8.0
VOLUME_MAX_ANGLE = 35.0

# Interval between volume key presses:
# Small tilt = slow volume change
# Large tilt = fast volume change
VOLUME_SLOW_INTERVAL = 0.45
VOLUME_FAST_INTERVAL = 0.08

# ---- Congelar el cursor (parpadeo / gestos / inclinacion) ----
# El ojo "empieza a cerrarse" cuando su apertura cae este % en ONSET_WINDOW s
ONSET_WINDOW = 0.25
ONSET_RATIO = 0.85
# Solo para el modo EAR: al mirar abajo los parpados bajan sin que sea un
# parpadeo (0 = desactivado). Con blendshapes no hace falta.
EAR_LOOKDOWN_COMP = 0.5

# Segundos que el cursor sigue quieto tras cada causa
HOLD_AFTER_BLINK = 0.30
HOLD_AFTER_GESTURE = 0.40
HOLD_AFTER_TILT = 0.25

# Al empezar a congelar, el cursor vuelve a donde estaba hace X segundos
REWIND_TIME = 0.25

# Umbrales "tempranos" de gesto, solo para congelar (mas bajos que los de accion)
JAW_FREEZE = 0.25
BROW_FREEZE = 0.3

# ---- Mapeo mirada -> pantalla ----
# Caracteristicas (8):
#   0 gaze_x   1 gaze_y      -> posicion del iris dentro del ojo
#   2 bs_x     3 bs_y        -> direccion de la mirada segun los blendshapes
#   4 nariz_x  5 nariz_y     -> posicion de la cara en la imagen
#   6 cabeza_x 7 cabeza_y    -> hacia donde apunta la cara
N_FEATURES = 8
# ---- Apariencia del ojo (segundo estimador) ----
# Ademas de los 8 rasgos geometricos, se guarda un recorte de cada ojo (40x20) y se entrena un segundo modelo
# con ellos. Se mezcla con el geometrico solo en la proporcion que reduce el error de validacion cruzada
# (si no ayuda, el peso es 0). Quitar con --no-appearance. Hay que recalibrar (C) al activarlo.
APPEARANCE_ENABLED = "--no-appearance" not in sys.argv
APP_GUARD_FRAC = 0.4          # si ambos estimadores discrepan mas de esta fraccion del ancho, manda el geometrico
MIN_SCALE = np.full(N_FEATURES, 0.01)
GAZE_RIDGE = 0.01   # casi sin penalizar: no encoger los bordes (iris)
# Caracteristicas bs_x / bs_y (blendshapes eyeLook*). En tus tests, al mirar el
# MISMO punto, el iris casi no cambio (gaze_x -0.004) pero bs_x cambio +0.067
# cuando giraste la cabeza: los blendshapes se contaminan con la pose de la
# cabeza. 1000 = casi desactivadas (solo se usa la geometria del iris).
# Pon 0.01 para volver a usarlas.
BS_RIDGE = 1000.0

# Ojo que se usa para la posicion del iris: "left", "right" o "both" (media).
# "left"/"right" son TUS ojos tal y como los ves en la vista previa (que es un
# espejo): "left" = el ojo de la mitad izquierda de la imagen. El ojo elegido
# se pinta en AMARILLO en la vista previa; comprueba que es el que quieres.
# Al cambiarlo hay que recalibrar (la calibracion guardada lo recuerda).
DOMINANT_EYE = "both"
# Cabeza/nariz: en tus tests un cambio de pose de ~0.03 movia la prediccion
# ~570 px al mirar el mismo punto. Penalizacion alta = manda el iris y la pose
# solo corrige un poco. Si prefieres compensar mas la cabeza, baja a 0.1 o 0.03.
HEAD_RIDGE = 1.0
QUAD_RIDGE = 0.02

CALIB_VERSION = 10

ACTIONS_ENABLED = True

# ---- Modo asistido: el RATON enseña al eye tracker ----
# Cuando usas el ratón con la mano, casi siempre miras el cursor (y sobre todo al hacer clic).
# El asistente usa eso como verdad de referencia y aprende, mientras trabajas, una correccion
# adaptable (escala/desplazamiento + un pequeño mapa por zonas de la pantalla) que se aplica a la mirada.
#   GAZE   (por defecto): el cursor sigue tu mirada ya corregida. Si tocas el ratón, la mirada cede
#          el control un momento y esos movimientos sirven para aprender.
#   ASSIST (M o --assist): el cursor es SIEMPRE tuyo; la mirada nunca lo mueve y solo se aprende.
#          Úsalo unos minutos con el ratón normal y luego vuelve a GAZE con M.
# La correccion se guarda en assist_state.json. X = olvidar lo aprendido.
ASSIST_MODE = "--assist" in sys.argv
ASSIST_EXTERNAL_PX = 8      # px que debe moverse el cursor "por su cuenta" para considerar que lo mueves tú
ASSIST_HANDOFF = 0.8        # s que la mirada deja el cursor tras tocar el ratón
ASSIST_PATH = os.path.join(BASE_DIR, "assist_state.json")

# ---- Iman a objetivos (UI Automation de Windows) ----
# Cuando miras un sitio quieto, el cursor se pega al boton / enlace / pestaña mas cercano.
# Necesita:  py -m pip install uiautomation      Tecla N = activar/desactivar.   --no-magnet = arrancar apagado.
MAGNET_ENABLED = "--no-magnet" not in sys.argv
MAGNET_RADIUS_PX = 220     # a cuanta distancia de la mirada busca objetivos
MAGNET_HIGHLIGHT = "--no-highlight" not in sys.argv   # recuadro sobre el boton elegido (--no-highlight lo quita)
MAGNET_HIGHLIGHT_COLOR = "#00e5ff"
MAGNET_SETTLE_S = 0.18     # la mirada debe quedarse quieta este tiempo antes de buscar
# Barrido en grupos de 2-3 botones juntos: el cursor pasa de uno a otro (el mas cercano primero y mas rato).
# Se detiene al parpadear / hacer clic y si la mirada se mueve claramente. Tecla B = activar/desactivar.
MAGNET_SCAN = "--no-scan" not in sys.argv
SCAN_HOME_S = 0.8          # tiempo en el boton mas cercano a la mirada
SCAN_STEP_S = 0.5          # tiempo en cada uno de los demas
SCAN_HOLD_AFTER_BLINK = 0.9    # el barrido espera tras un parpadeo (cubre el doble parpadeo)
SCAN_HOLD_AFTER_CLICK = 1.5
CLICK_ANCHORS = "--no-click-anchors" not in sys.argv   # aprender de los clics (solo botones pequeños y claros)


GESTURE_KEYS = {
    "MOUTH OPEN": "space",
    "BROW RAISE": "esc"
}

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0


def mouse_button_down():
    """True si el boton izquierdo del raton esta pulsado ahora mismo (solo Windows)."""
    try:
        import ctypes
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x01) & 0x8000)
    except Exception:
        return False


# ============================================================
# MEDIAPIPE INITIALIZATION
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

BaseOptions = mp.tasks.BaseOptions
Vision = mp.tasks.vision

options = Vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=Vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
    # Direccion de la cabeza (mas estable que el recuadro de la cara)
    output_facial_transformation_matrixes=True
)

landmarker = Vision.FaceLandmarker.create_from_options(
    options
)


# ============================================================
# LANDMARK UTILITIES
# ============================================================

def get_point(lm, index, width, height):

    p = lm[index]

    return np.array(
        [p.x * width, p.y * height],
        dtype=np.float32
    )


def iris_center(lm, indices, width, height):

    points = np.array([
        get_point(lm, i, width, height)
        for i in indices
    ])

    return np.mean(points, axis=0)


def eye_features(
    lm,
    width,
    height,
    corner_a,
    corner_b,
    iris_indices
):

    a = get_point(lm, corner_a, width, height)
    b = get_point(lm, corner_b, width, height)

    iris = iris_center(lm, iris_indices, width, height)

    axis = b - a
    length = np.linalg.norm(axis)

    if length < 1:
        return 0.5, 0.0

    unit = axis / length

    perpendicular = np.array([-unit[1], unit[0]])

    relative = iris - a

    horizontal = np.dot(relative, unit) / length
    vertical = np.dot(relative, perpendicular) / length

    return float(horizontal), float(vertical)


def eye_aspect_ratio(lm, width, height, indices):

    p = [get_point(lm, i, width, height) for i in indices]

    vertical_1 = np.linalg.norm(p[1] - p[5])
    vertical_2 = np.linalg.norm(p[2] - p[4])
    horizontal = np.linalg.norm(p[0] - p[3])

    if horizontal < 1:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def get_blendshapes(result):

    values = {}

    if not result.face_blendshapes:
        return values

    for category in result.face_blendshapes[0]:
        values[category.category_name] = category.score

    return values


# ============================================================
# FACE TRACKER
# ============================================================

class FaceTracker:

    def __init__(self):
        self.last_timestamp = 0

    def process(self, frame):

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(time.monotonic() * 1000)

        if timestamp <= self.last_timestamp:
            timestamp = self.last_timestamp + 1

        self.last_timestamp = timestamp

        result = landmarker.detect_for_video(image, timestamp)

        if not result.face_landmarks:
            return None

        lm = result.face_landmarks[0]

        blendshapes = get_blendshapes(result)

        def bs(name):
            return blendshapes.get(name, 0.0)

        # Right eye
        right_x, right_y = eye_features(
            lm, width, height, 33, 133, range(468, 473)
        )

        # Left eye
        left_x, left_y = eye_features(
            lm, width, height, 362, 263, range(473, 478)
        )

        # OJO: la imagen se voltea antes de procesarla, asi que lo que el
        # codigo llama "right" (landmarks 33/133/468-472) es TU ojo izquierdo
        # (el de la mitad izquierda de la vista previa).
        if DOMINANT_EYE == "left":
            gaze_x, gaze_y = right_x, right_y

        elif DOMINANT_EYE == "right":
            gaze_x, gaze_y = left_x, left_y

        else:
            gaze_x = (right_x + left_x) / 2
            gaze_y = (right_y + left_y) / 2

        # Direccion de la mirada segun los blendshapes (con signo, continua).
        # El signo da igual: la regresion lo aprende en la calibracion.
        bs_x = (
            (bs("eyeLookInLeft") + bs("eyeLookOutRight"))
            - (bs("eyeLookOutLeft") + bs("eyeLookInRight"))
        ) / 2

        bs_y = (
            (bs("eyeLookUpLeft") + bs("eyeLookUpRight"))
            - (bs("eyeLookDownLeft") + bs("eyeLookDownRight"))
        ) / 2

        lookdown = (
            bs("eyeLookDownLeft") + bs("eyeLookDownRight")
        ) / 2

        # Eye opening
        ear_right = eye_aspect_ratio(
            lm, width, height, [33, 160, 158, 133, 153, 144]
        )

        ear_left = eye_aspect_ratio(
            lm, width, height, [362, 385, 387, 263, 373, 380]
        )

        ear = (ear_right + ear_left) / 2

        if USE_BLINK_BLENDSHAPE and blendshapes:

            blink = (
                bs("eyeBlinkLeft") + bs("eyeBlinkRight")
            ) / 2

            openness = float(np.clip(
                1.0 - blink + LOOKDOWN_COMP * lookdown, 0.0, 1.0
            ))

        else:

            openness = float(
                np.clip((ear - EAR_MIN) / EAR_RANGE, 0.0, 1.0)
            )

        # Posicion de la nariz en la imagen. Ya NO se usa el recuadro de la
        # cara: abrir la boca o levantar las cejas lo cambia y movia el cursor.
        nose = lm[1]

        # Direccion hacia la que apunta la cara (matriz de transformacion)
        head_x = 0.0
        head_y = 0.0

        matrices = getattr(
            result, "facial_transformation_matrixes", None
        )

        if matrices is not None and len(matrices) > 0:

            try:
                z_axis = np.asarray(matrices[0])[:3, 2]
                z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-9)

                head_x = float(z_axis[0])
                head_y = float(z_axis[1])

            except Exception:
                pass

        # Head roll / tilt (solo para el volumen; NO entra en el mapeo)
        p1 = get_point(lm, 33, width, height)
        p2 = get_point(lm, 263, width, height)

        roll = math.degrees(
            math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        )

        features = np.array([
            gaze_x,
            gaze_y,
            bs_x,
            bs_y,
            nose.x,
            nose.y,
            head_x,
            head_y
        ], dtype=np.float32)

        if APPEARANCE_ENABLED:
            # Aspecto de ambos ojos (recortes alineados con las esquinas) al final del vector de rasgos
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            crop = AP.eyes_vector(
                gray,
                get_point(lm, 33, width, height), get_point(lm, 133, width, height),
                get_point(lm, 362, width, height), get_point(lm, 263, width, height)
            )

            if crop is None:
                return None

            features = np.concatenate([features, crop])

        right_iris = iris_center(lm, range(468, 473), width, height)
        left_iris = iris_center(lm, range(473, 478), width, height)

        return {
            "features": features,
            "gaze_x": gaze_x,
            "gaze_y": gaze_y,
            "ear": ear,
            "ear_right": ear_right,
            "ear_left": ear_left,
            "openness": openness,
            "roll": roll,
            "lookdown": lookdown,
            "blendshapes": blendshapes,
            "right_iris": right_iris,
            "left_iris": left_iris,
            "dist": float(np.linalg.norm(
                get_point(lm, 33, width, height) - get_point(lm, 263, width, height)
            ) / max(width, 1))
        }


# ============================================================
# FEATURE SMOOTHER
# ============================================================

class FeatureSmoother:

    def __init__(self, size=3):
        self.history = deque(maxlen=size)

    def update(self, features):

        self.history.append(
            np.array(features, dtype=np.float32)
        )

        return np.median(np.array(self.history), axis=0)

    def ready(self):
        # Tras un parpadeo / gesto el cursor espera a tener el buffer limpio
        return len(self.history) >= self.history.maxlen

    def get_last(self):

        if not self.history:
            return None

        return np.median(np.array(self.history), axis=0)

    def reset(self):
        self.history.clear()


# ============================================================
# GAZE MAPPER
# ============================================================

class GazeMapper:
    """Regresion ridge (lineal + terminos cuadraticos de la mirada).

    Mejoras respecto a la version anterior:
    - Se ajusta con TODAS las muestras limpias de cada punto (no solo la mediana).
    - La regularizacion se elige por validacion cruzada "dejando un punto fuera".
    - Corrección de deriva (bias) con una sola mirada al centro (tecla R).
    """

    def __init__(self):

        self.W = None
        self.mu = None
        self.sd = None
        self.zlo = None
        self.zhi = None

        self.bias = np.zeros(2)
        self.ridge_scale = 1.0
        self.report = ""
        self.app = None        # modelo de apariencia del ojo (opcional)
        self.app_w = 0.0       # peso con el que se mezcla
        self.affine = PL.IDENTITY   # escala+desplazamiento del reanclaje rapido (V)
        self.pose_ref = None        # pose de cabeza/nariz de referencia
        self.comp = PL.PoseCompensator((SCREEN_W, SCREEN_H))  # aprende pixeles por cambio de pose
        self.dscale = PL.DistScale()   # aprende cuanto cambia la escala al acercarte/alejarte de la camara
        self.dist_ref = None           # distancia (separacion entre ojos / ancho de imagen) del ultimo ancla
        self.dist_now = None           # distancia actual (la pone el bucle principal)

    def design(self, X):

        # Se recorta al rango visto en la calibracion: fuera de el los terminos
        # cuadraticos extrapolan y el cursor "se vuelve loco".
        Z = np.clip((X - self.mu) / self.sd, self.zlo, self.zhi)

        z0 = Z[:, 0]
        z1 = Z[:, 1]

        return np.column_stack([
            np.ones(len(Z)),
            Z,
            z0 * z1,
            z0 ** 2,
            z1 ** 2
        ])

    def _penalty(self, rows, scale):

        # Penalizacion por termino: casi nada en la mirada, mas en cabeza
        # y en los cuadraticos. La constante nunca se penaliza.
        base = np.array(
            [0.0]
            + [GAZE_RIDGE] * 2
            + [BS_RIDGE] * 2
            + [HEAD_RIDGE] * 4
            + [QUAD_RIDGE] * 3
        )

        return base * rows * scale

    def _solve(self, A, Y, scale):

        return np.linalg.solve(
            A.T @ A + np.diag(self._penalty(len(A), scale)),
            A.T @ Y
        )

    def _loo_errors(self, A, Y, groups, scale):
        """Error en pixeles al predecir cada punto sin haberlo usado."""

        errors = []

        for g in np.unique(groups):

            test = groups == g
            train = ~test

            W = self._solve(A[train], Y[train], scale)

            prediction = np.median(A[test] @ W, axis=0)

            errors.append(
                np.linalg.norm(prediction - Y[test][0])
            )

        return np.array(errors)

    def fit(self, features, targets, groups=None):

        X_all = np.array(features, dtype=np.float64)
        Y = np.array(targets, dtype=np.float64)

        # 8 rasgos geometricos + (opcional) recortes del ojo
        crops = X_all[:, N_FEATURES:] if (APPEARANCE_ENABLED and X_all.shape[1] > N_FEATURES) else None
        X = X_all[:, :N_FEATURES]
        self.app, self.app_w = None, 0.0

        self.mu = X.mean(axis=0)

        # Suelo en la escala: si durante la calibracion la cabeza casi no se
        # mueve, su desviacion es ruido y NO debe amplificarse.
        self.sd = np.maximum(X.std(axis=0), MIN_SCALE)

        Z = (X - self.mu) / self.sd

        zmin = Z.min(axis=0)
        zmax = Z.max(axis=0)
        span = zmax - zmin

        self.zlo = np.minimum(zmin - 0.10 * span, -1.5)
        self.zhi = np.maximum(zmax + 0.10 * span, 1.5)

        A = self.design(X)

        self.ridge_scale = 1.0
        lines = []

        if groups is not None:

            groups = np.asarray(groups)

            if len(np.unique(groups)) >= 8:

                best = None

                for scale in RIDGE_SCALES:

                    errors = self._loo_errors(A, Y, groups, scale)
                    score = float(np.mean(errors))

                    if best is None or score < best[0]:
                        best = (score, scale, errors)

                self.ridge_scale = best[1]

                lines.append(
                    f"Validacion cruzada (punto no visto): "
                    f"error medio {best[0]:.0f}px, "
                    f"maximo {float(best[2].max()):.0f}px "
                    f"(regularizacion x{self.ridge_scale})"
                )

        self.W = self._solve(A, Y, self.ridge_scale)
        self.bias = np.zeros(2)
        self.affine = PL.IDENTITY
        self.comp.reset()
        self.dscale.reset()
        self.dist_ref = None
        try:
            self.pose_ref = np.asarray(X)[:, 4:8].mean(axis=0)
        except Exception:
            self.pose_ref = None

        if crops is not None and groups is not None and len(np.unique(groups)) >= 8:

            try:

                g_arr = np.asarray(groups)
                model = AP.AppearanceModel()
                rep_app = model.fit(crops, Y, g_arr)

                # Estimador geometrico con el mismo esquema "un punto fuera", en el mismo orden de grupos
                pg = []

                for g in rep_app["groups"]:
                    te = g_arr == g
                    Wg = self._solve(A[~te], Y[~te], self.ridge_scale)
                    pg.append(np.median(A[te] @ Wg, axis=0))

                w, e_mix, e_geo, e_app = AP.best_weight(
                    np.array(pg), rep_app["pred"], rep_app["target"]
                )

                if w > 0:
                    self.app, self.app_w = model, w

                lines.append(
                    f"Apariencia del ojo (punto no visto): {e_app:.0f}px | "
                    f"geometria {e_geo:.0f}px | mezcla {e_mix:.0f}px | peso {w * 100:.0f}%"
                    + ("" if w > 0 else "  -> no mejora, no se usa")
                )

            except Exception as e:
                lines.append(f"Apariencia del ojo desactivada ({type(e).__name__}: {e})")

        train_error = np.linalg.norm(A @ self.W - Y, axis=1)

        lines.append(
            f"Error sobre los puntos de calibracion: "
            f"mediana {float(np.median(train_error)):.0f}px"
        )

        self.report = "\n".join(lines)

    def _raw(self, features):

        f = np.asarray(features, dtype=np.float64)

        A = self.design(f[:N_FEATURES][None, :])

        pg = (A @ self.W)[0]

        if (
            self.app is not None
            and self.app_w > 0
            and f.size == N_FEATURES + self.app.dim
        ):

            try:

                pa = self.app.predict(f[N_FEATURES:])

                if np.linalg.norm(pa - pg) <= APP_GUARD_FRAC * SCREEN_W:
                    return (1.0 - self.app_w) * pg + self.app_w * pa

            except Exception:
                pass

        return pg

    def predict(self, features):

        if self.W is None:
            return None

        return self._raw(features) + self.bias

    def scale_factor(self):
        """Factor de escala (1.0 = nada) segun cuanto ha cambiado la distancia a la camara desde el ultimo ancla."""
        if not self.dscale.active or not self.dist_ref or not self.dist_now:
            return 1.0
        return self.dscale.factor((self.dist_now - self.dist_ref) / self.dist_ref)

    def note_scale(self, dist, scale_obs):
        """Un V aporta: cuanto cambio la distancia y cuanta escala hizo falta (ademas de la ya aplicada)."""
        if not self.dist_ref or not dist:
            return
        try:
            rel = (float(dist) - self.dist_ref) / self.dist_ref
            applied = self.dscale.factor(rel) - 1.0
            if self.dscale.add(rel, applied + float(scale_obs)):
                self.dscale.fit()
        except Exception:
            pass

    def note_anchor(self, pose, residual):
        """Cada R / V aporta un dato: cuanto cambio la pose desde el ancla anterior y cuanta
        correccion hizo falta (ademas de la que ya se aplicaba por compensacion)."""
        if self.pose_ref is None:
            return
        try:
            dp = np.asarray(pose, dtype=float) - np.asarray(self.pose_ref, dtype=float)
            applied = self.comp.offset(dp)
            D = (applied[0] + float(residual[0]), applied[1] + float(residual[1]))
            if self.comp.add(dp, D):
                self.comp.fit()
        except Exception:
            pass

    def recenter(self, features, target):
        """Correccion de deriva: fija el desplazamiento para que mirar al
        punto 'target' devuelva exactamente ese punto."""

        if self.W is None:
            return

        self.bias = np.asarray(target, dtype=np.float64) - self._raw(features)

        # R fija el centro: la parte de desplazamiento del reanclaje se anula
        a = self.affine
        self.affine = (a[0], 0.0, a[2], 0.0)
        try:
            self.pose_ref = np.asarray(features, dtype=float)[4:8].copy()
        except Exception:
            pass

    def save(self):

        if self.W is None:
            return

        data = {
            "version": CALIB_VERSION,
            "screen": [SCREEN_W, SCREEN_H],
            "W": self.W.tolist(),
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "zlo": self.zlo.tolist(),
            "zhi": self.zhi.tolist(),
            "bias": self.bias.tolist(),
            "ridge_scale": self.ridge_scale,
            "eye_mode": DOMINANT_EYE,
            "app_w": self.app_w,
            "affine": [float(v) for v in self.affine],
            "pose_ref": None if self.pose_ref is None else [float(v) for v in self.pose_ref],
            "comp": self.comp.to_dict(),
            "dist_ref": self.dist_ref,
            "dscale": self.dscale.to_dict()
        }

        with open(CALIB_PATH, "w") as f:
            json.dump(data, f)

        try:
            if self.app is not None and self.app_w > 0:
                self.app.save(APP_PATH)
            elif os.path.exists(APP_PATH):
                os.remove(APP_PATH)
        except Exception:
            pass

    def load(self):

        if not os.path.exists(CALIB_PATH):
            return False

        try:

            with open(CALIB_PATH, "r") as f:
                data = json.load(f)

            if data.get("version") != CALIB_VERSION:
                return False

            if data.get("screen") != [SCREEN_W, SCREEN_H]:
                return False

            if len(data["mu"]) != N_FEATURES:
                return False

            # Una calibracion hecha con otro ojo no sirve
            if data.get("eye_mode", "both") != DOMINANT_EYE:
                return False

            self.W = np.array(data["W"])
            self.mu = np.array(data["mu"])
            self.sd = np.array(data["sd"])
            self.zlo = np.array(data["zlo"])
            self.zhi = np.array(data["zhi"])
            self.bias = np.array(data.get("bias", [0.0, 0.0]))
            self.ridge_scale = float(data.get("ridge_scale", 1.0))

            self.affine = tuple(float(v) for v in data.get("affine", PL.IDENTITY))
            pr = data.get("pose_ref")
            self.pose_ref = None if pr is None else np.array(pr, dtype=float)
            self.comp = PL.PoseCompensator.from_dict(data.get("comp"), (SCREEN_W, SCREEN_H))
            self.dscale = PL.DistScale.from_dict(data.get("dscale"))
            dr = data.get("dist_ref")
            self.dist_ref = None if dr is None else float(dr)

            self.app, self.app_w = None, 0.0

            if float(data.get("app_w", 0.0)) > 0 and os.path.exists(APP_PATH):

                try:
                    self.app = AP.AppearanceModel.load(APP_PATH)
                    self.app_w = float(data["app_w"])
                except Exception:
                    self.app, self.app_w = None, 0.0

            return True

        except Exception:
            return False


# ============================================================
# MIRADA -> PANTALLA (un unico sitio, lo usan el bucle y el test)
# ============================================================

def edge_expand(u):
    """u en [-1, 1] (0 = centro de pantalla). Expande solo cerca del borde."""

    a = abs(u)

    if a <= EDGE_START:
        return u

    t = min((a - EDGE_START) / (1.0 - EDGE_START), 1.0)

    return math.copysign(a * (1.0 + EDGE_BOOST * t), u)


def gaze_to_screen(mapper, features, clip=True):

    prediction = mapper.predict(features)

    if prediction is None:
        return None

    x = SCREEN_W / 2 + (prediction[0] - SCREEN_W / 2) * GAIN_X
    y = SCREEN_H / 2 + (prediction[1] - SCREEN_H / 2) * GAIN_Y

    ux = edge_expand((x - SCREEN_W / 2) / (SCREEN_W / 2))
    uy = edge_expand((y - SCREEN_H / 2) / (SCREEN_H / 2))

    x = SCREEN_W / 2 + ux * SCREEN_W / 2
    y = SCREEN_H / 2 + uy * SCREEN_H / 2

    x, y = PL.apply_affine(mapper.affine, x, y, (SCREEN_W, SCREEN_H))

    f = mapper.scale_factor()
    if f != 1.0:
        x = SCREEN_W / 2 + f * (x - SCREEN_W / 2)
        y = SCREEN_H / 2 + f * (y - SCREEN_H / 2)

    if mapper.comp.active and mapper.pose_ref is not None:
        dx, dy = mapper.comp.offset(np.asarray(features, dtype=float)[4:8] - mapper.pose_ref)
        x += dx
        y += dy

    if not clip:
        return np.array([x, y])

    return np.array([
        np.clip(x, 3, SCREEN_W - 3),
        np.clip(y, 3, SCREEN_H - 3)
    ])


# ============================================================
# CALIBRATION
# ============================================================

def calibration_points():

    margin_x = int(SCREEN_W * CALIB_MARGIN)
    margin_y = int(SCREEN_H * CALIB_MARGIN)

    xs = np.linspace(margin_x, SCREEN_W - margin_x, CALIB_COLS)
    ys = np.linspace(margin_y, SCREEN_H - margin_y, CALIB_ROWS)

    points = []

    for row, y in enumerate(ys):

        row_points = list(xs)

        if row % 2:
            row_points.reverse()

        for x in row_points:
            points.append((int(x), int(y)))

    return points


def _hwnd(window):
    """Ventana de OpenCV por su titulo (solo Windows). 0 si no se encuentra."""
    try:
        import ctypes
        return int(ctypes.windll.user32.FindWindowW(None, window))
    except Exception:
        return 0


def _show(window, visible):
    """Oculta o muestra la ventana de OpenCV sin cerrarla. True si se pudo."""
    h = _hwnd(window)
    if not h:
        return False
    try:
        import ctypes
        ctypes.windll.user32.ShowWindow(h, 5 if visible else 0)      # SW_SHOW / SW_HIDE
        return True
    except Exception:
        return False


def park_window(window):
    """Con el panel, la ventana de OpenCV se OCULTA (la imagen se ve dentro del panel)."""
    return _show(window, False)


def go_fullscreen(window):
    """Pantalla completa para calibrar/testear. Si la ventana estaba oculta, se muestra igual que sin panel
    (tamaño y sitio normales) y luego pasa a pantalla completa."""
    if WINDOW_HIDDEN:
        _show(window, True)
        cv2.resizeWindow(window, PREVIEW_W, PREVIEW_H)
        cv2.moveWindow(window, 100, 80)
        cv2.waitKey(150)
    cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def restore_camera_window(window):

    cv2.setWindowProperty(
        window,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_NORMAL
    )

    cv2.waitKey(150)

    cv2.resizeWindow(window, PREVIEW_W, PREVIEW_H)

    cv2.moveWindow(window, 100, 80)

    cv2.waitKey(100)

    if WINDOW_HIDDEN:
        park_window(window)


def trim_outliers(samples):
    """Descarta muestras raras (parpadeos, saltos del tracker) con MAD."""

    S = np.asarray(samples, dtype=np.float64)

    # Solo las columnas geometricas deciden que es un valor raro (los recortes del ojo no llevan MAD)
    G = S[:, :N_FEATURES]

    median = np.median(G, axis=0)
    mad = np.median(np.abs(G - median), axis=0)

    scale = np.maximum(1.4826 * mad, MIN_SCALE * 0.5)

    deviation = np.max(np.abs(G - median) / scale, axis=1)

    kept = S[deviation < 4.0]

    if len(kept) >= CALIB_MIN_SAMPLES:
        return kept

    return S


def collect_point(cap, tracker, window, target, title, subtitle):
    """Muestra un punto, espera a que el ojo llegue y recoge muestras.
    Devuelve la lista de muestras, o None si se pulsa ESC."""

    start = time.time()
    samples = []
    total = CALIB_SETTLE + CALIB_COLLECT

    frames = 0
    faces = 0
    open_sum = 0.0
    down_sum = 0.0
    dists = []

    while True:

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.flip(frame, 1)

        data = tracker.process(frame)

        elapsed = time.time() - start

        frames += 1

        if data is not None:
            faces += 1
            open_sum += data["openness"]
            down_sum += data["lookdown"]

        display = np.zeros(
            (SCREEN_H, SCREEN_W, 3),
            dtype=np.uint8
        )

        # El punto se encoge: ayuda a mantener la mirada fija en el centro
        progress = min(1.0, elapsed / total)
        radius = int(20 - 12 * progress)

        cv2.circle(display, target, 28, (0, 110, 0), 2)
        cv2.circle(display, target, radius, (0, 255, 0), -1)

        cv2.putText(
            display,
            title,
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            subtitle,
            (40, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(window, display)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            return None

        if (
            elapsed >= CALIB_SETTLE
            and data is not None
            and data["openness"] >= OPENNESS_OPEN
        ):
            samples.append(data["features"])
            if data.get("dist"):
                dists.append(data["dist"])

        if elapsed >= total:
            break

    # (frames, con cara, apertura media, mirada-abajo media)
    collect_point.last_stats = (
        frames,
        faces,
        open_sum / max(faces, 1),
        down_sum / max(faces, 1)
    )

    collect_point.last_fps = frames / max(elapsed, 1e-3)
    collect_point.last_dist = float(np.median(dists)) if dists else None

    return samples


collect_point.last_stats = (0, 0, 0.0, 0.0)
collect_point.last_fps = 0.0
collect_point.last_dist = None


def stats_text():

    frames, faces, openness, down = collect_point.last_stats

    return (
        f"frames con cara {faces}/{frames}, "
        f"apertura media {openness:.2f}, mirada abajo {down:.2f}, "
        f"captura {collect_point.last_fps:.0f} fps"
    )


def calibrate(cap, tracker, mapper, window):

    print("\nStarting calibration...")
    print("Follow the green dot with your eyes.")
    print("Keep your head as still as possible, but relaxed.")
    print("Press ESC to cancel.\n")

    points = calibration_points()

    all_features = []
    all_targets = []
    all_groups = []
    cal_dists = []

    try:

        go_fullscreen(window)

        cv2.waitKey(100)

        for index, target in enumerate(points):

            samples = None

            for attempt in range(CALIB_RETRIES + 1):

                samples = collect_point(
                    cap,
                    tracker,
                    window,
                    target,
                    f"CALIBRATION {index + 1}/{len(points)}",
                    "Follow the green dot | ESC to cancel"
                )

                if samples is None:
                    print("Calibration cancelled.")
                    return False

                if len(samples) >= CALIB_MIN_SAMPLES:
                    break

                print(
                    f"Not enough samples at point {index + 1} "
                    f"({stats_text()}), "
                    f"retrying ({attempt + 1}/{CALIB_RETRIES})..."
                )

            if samples is None or len(samples) < CALIB_MIN_SAMPLES:

                print(
                    f"Calibration failed at point {index + 1}."
                )

                return False

            kept = trim_outliers(samples)

            if collect_point.last_dist:
                cal_dists.append(collect_point.last_dist)

            for row in kept:
                all_features.append(row)
                all_targets.append(target)
                all_groups.append(index)

            print(
                f"Point {index + 1}/{len(points)} collected "
                f"({len(kept)}/{len(samples)} samples)"
            )

        mapper.fit(all_features, all_targets, all_groups)
        mapper.dist_ref = float(np.median(cal_dists)) if cal_dists else None

        mapper.save()

        print("\nCalibration completed and saved.")
        print(mapper.report)

        return True

    finally:
        restore_camera_window(window)


def recenter(cap, tracker, mapper, window):
    """Correccion rapida de deriva: mira al punto central durante ~2 s."""

    print("\nRecentering: look at the green dot in the middle.")

    target = (SCREEN_W // 2, SCREEN_H // 2)

    try:

        go_fullscreen(window)

        cv2.waitKey(100)

        samples = collect_point(
            cap,
            tracker,
            window,
            target,
            "RECENTER",
            "Look at the green dot | ESC to cancel"
        )

        if samples is None or len(samples) < CALIB_MIN_SAMPLES:
            print("Recenter cancelled / not enough samples.")
            return False

        feature = np.median(trim_outliers(samples), axis=0)

        d_now = collect_point.last_dist
        mapper.dist_now = d_now or mapper.dist_now

        try:
            before = gaze_to_screen(mapper, feature, clip=False)
            mapper.note_anchor(feature[4:8], (target[0] - before[0], target[1] - before[1]))
        except Exception:
            pass

        mapper.recenter(feature, target)
        if d_now:
            mapper.dist_ref = d_now
        mapper.save()
        print(mapper.comp.status())

        if float(np.max(np.abs(mapper.bias))) > 0.15 * SCREEN_W:
            print(
                "Large offset: the signal at the centre changed a lot "
                "(posture / head turn?). If it keeps happening, recalibrate (C)."
            )

        print(
            f"Recentered. Offset: "
            f"{mapper.bias[0]:.0f}px, {mapper.bias[1]:.0f}px"
        )

        return True

    finally:
        restore_camera_window(window)


def quick_fit(cap, tracker, mapper, window):
    """Reanclaje rapido (~10 s): 5 puntos -> corrige escala y desplazamiento
    sobre la calibracion actual, sin rehacerla entera."""

    print("\nQuick re-anchor: look at each dot (about 10 s).")

    fr = [(0.5, 0.5), (0.08, 0.5), (0.92, 0.5), (0.5, 0.08), (0.5, 0.92)]
    targets = [(int(SCREEN_W * a), int(SCREEN_H * b)) for a, b in fr]

    preds_mean, used_targets, poses, qdists = [], [], [], []

    try:

        go_fullscreen(window)
        cv2.waitKey(100)

        for index, target in enumerate(targets):

            samples = None

            for attempt in range(CALIB_RETRIES + 1):

                samples = collect_point(
                    cap, tracker, window, target,
                    f"RE-ANCHOR {index + 1}/{len(targets)}",
                    "Look at the dot | ESC to cancel"
                )

                if samples is None or len(samples) >= CALIB_MIN_SAMPLES:
                    break

            if samples is None:
                print("Quick re-anchor cancelled.")
                return False

            if len(samples) < CALIB_MIN_SAMPLES:
                continue

            S = trim_outliers(samples)
            mapper.dist_now = collect_point.last_dist or mapper.dist_now
            if collect_point.last_dist:
                qdists.append(collect_point.last_dist)
            P = np.array([gaze_to_screen(mapper, f, clip=False) for f in S])

            preds_mean.append(P.mean(axis=0))
            used_targets.append(target)
            poses.append(np.median(np.asarray(S)[:, 4:8], axis=0))

        if len(preds_mean) < 4:
            print("Quick re-anchor: not enough valid points. Nothing changed.")
            return False

        screen = (SCREEN_W, SCREEN_H)
        new = PL.fit_affine(preds_mean, used_targets, screen)

        before = PL.mean_error(preds_mean, used_targets, PL.IDENTITY, screen)
        after = PL.mean_error(preds_mean, used_targets, new, screen)

        print(
            f"Quick re-anchor: scale X {new[0]:.2f} Y {new[2]:.2f}, "
            f"offset {new[1]:.0f}px, {new[3]:.0f}px | "
            f"error {before:.0f}px -> {after:.0f}px"
        )

        if after > before * 0.95:
            print("No real improvement (<5%). Nothing changed.")
            return False

        pose_now = np.median(np.array(poses), axis=0)
        mapper.note_anchor(pose_now, (new[1], new[3]))
        if qdists:
            d_now = float(np.median(qdists))
            mapper.dist_now = d_now
            if mapper.dist_ref:
                mapper.note_scale(d_now, (new[0] + new[2]) / 2.0 - 1.0)
        mapper.affine = PL.compose(mapper.affine, new)
        mapper.pose_ref = pose_now
        if qdists:
            mapper.dist_ref = float(np.median(qdists))
        mapper.save()
        print(mapper.comp.status())
        print(mapper.dscale.status())

        print("Applied. Run T to check.")
        return True

    finally:
        restore_camera_window(window)


def accuracy_test(cap, tracker, mapper, window):
    """Test de 9 puntos: mide el error (sesgo), el temblor y cuanto del
    ancho/alto de la pantalla alcanza realmente tu mirada."""

    print("\nAccuracy test: look at each dot (about 17 s).")

    fx = [0.03, 0.5, 0.97]
    fy = [0.03, 0.5, 0.97]

    targets = [
        (int(SCREEN_W * a), int(SCREEN_H * b))
        for b in fy
        for a in fx
    ]

    rows = []
    assisted_errors = []
    t_dists = []

    try:

        go_fullscreen(window)

        cv2.waitKey(100)

        for index, target in enumerate(targets):

            samples = None

            # Si el equipo va justo un momento (pocos fotogramas), se repite el punto en vez de perderlo
            for attempt in range(CALIB_RETRIES + 1):

                samples = collect_point(
                    cap,
                    tracker,
                    window,
                    target,
                    f"TEST {index + 1}/{len(targets)}",
                    "Look at the dot | ESC to cancel"
                )

                if samples is None or len(samples) >= CALIB_MIN_SAMPLES:
                    break

                print(
                    f"Point {index + 1}: not enough samples ({stats_text()}), "
                    f"retrying ({attempt + 1}/{CALIB_RETRIES})..."
                )

            if samples is None:
                print("Test cancelled.")
                return False

            if len(samples) < CALIB_MIN_SAMPLES:
                print(
                    f"Point {index + 1}: not enough samples "
                    f"({stats_text()})."
                )
                rows.append(None)
                continue

            S = trim_outliers(samples)

            if collect_point.last_dist:
                t_dists.append(collect_point.last_dist)
                mapper.dist_now = collect_point.last_dist

            preds = np.array([gaze_to_screen(mapper, f, clip=False) for f in S])

            mean = preds.mean(axis=0)
            error = mean - np.array(target, dtype=float)
            jitter = float(np.sqrt(preds.var(axis=0).sum()))

            # Misma medida pero con la correccion del asistente aplicada (lo que notaras al usarlo)
            corrected_mean = np.mean(
                [assist.correct(p[0], p[1]) for p in preds],
                axis=0
            )

            assisted_errors.append(
                float(np.linalg.norm(corrected_mean - np.array(target, dtype=float)))
            )

            rows.append((target, mean, error, jitter, S.mean(axis=0)))

    finally:
        restore_camera_window(window)

    print("\n  punto      error X   error Y   distancia   temblor")

    valid = [r for r in rows if r is not None]

    for index, row in enumerate(rows):

        if row is None:

            print(
                f"  {index + 1:>2} ({targets[index][0]:>4},"
                f"{targets[index][1]:>4})  SIN MUESTRAS SUFICIENTES"
            )

            continue

        target, mean, error, jitter, _ = row

        print(
            f"  {index + 1:>2} ({target[0]:>4},{target[1]:>4})  "
            f"{error[0]:>7.0f}  {error[1]:>7.0f}  "
            f"{np.linalg.norm(error):>9.0f}  {jitter:>8.0f}"
        )

    if valid:

        print(
            f"\nError medio: "
            f"{np.mean([np.linalg.norm(r[2]) for r in valid]):.0f} px | "
            f"Temblor medio: {np.mean([r[3] for r in valid]):.0f} px"
        )

        accuracy_test.summary = {
            "error_px": float(np.mean([np.linalg.norm(r[2]) for r in valid])),
            "jitter_px": float(np.mean([r[3] for r in valid])),
            "points": len(valid),
            "t": time.time()
        }

    if valid and assisted_errors:

        if assist.trust > 0:
            print(
                f"Con el asistente aplicado: error medio "
                f"{np.mean(assisted_errors):.0f} px  "
                f"(sin el, {np.mean([np.linalg.norm(r[2]) for r in valid]):.0f} px). "
                f"Confianza del asistente: {assist.trust * 100:.0f}%"
            )
        else:
            print("El asistente aun no ha aprendido nada (usa el raton en modo ASSIST y vuelve a probar).")

    if len(valid) == len(targets):

        tx = np.array([r[0][0] for r in rows], dtype=float)
        ty = np.array([r[0][1] for r in rows], dtype=float)
        px = np.array([r[1][0] for r in rows])
        py = np.array([r[1][1] for r in rows])

        slope_x, off_x = np.polyfit(tx, px, 1)
        slope_y, off_y = np.polyfit(ty, py, 1)

        shift_x = slope_x * SCREEN_W / 2 + off_x - SCREEN_W / 2
        shift_y = slope_y * SCREEN_H / 2 + off_y - SCREEN_H / 2

        print(
            f"Escala (1.00 = perfecto): horizontal {slope_x:.2f} | "
            f"vertical {slope_y:.2f}"
        )

        print(
            f"Desplazamiento en el centro: X {shift_x:+.0f} px | "
            f"Y {shift_y:+.0f} px"
        )

        for name, slope, shift, size in (
            ("horizontal", slope_x, shift_x, SCREEN_W),
            ("vertical", slope_y, shift_y, SCREEN_H)
        ):

            if abs(shift) > 0.10 * size:
                print(
                    f"  -> {name}: desplazado {shift:+.0f} px. "
                    f"Mirando al centro, pulsa R."
                )

            elif slope < 0.92:
                print(f"  -> {name}: comprimido (no llegas a los bordes).")

            elif slope > 1.08:
                print(f"  -> {name}: te pasas de los bordes.")

            else:
                print(f"  -> {name}: bien.")

        suggestion = (
            float(np.clip(GAIN_X / slope_x, 0.5, 2.0)),
            float(np.clip(GAIN_Y / slope_y, 0.5, 2.0))
        )

        accuracy_test.suggestion = suggestion

        _sm = getattr(accuracy_test, "summary", None)
        if _sm is not None:
            _sm.update(
                scale_x=float(slope_x), scale_y=float(slope_y),
                shift_x=float(shift_x), shift_y=float(shift_y),
                gain=[float(suggestion[0]), float(suggestion[1])]
            )

        print(
            f"Ganancia sugerida: GAIN_X = {suggestion[0]:.2f}, "
            f"GAIN_Y = {suggestion[1]:.2f}  (pulsa G para aplicarla)"
        )

        means = np.array([r[1] for r in rows])
        feats = np.array([r[4] for r in rows])

        names = [
            "gaze_x", "gaze_y", "bs_x", "bs_y",
            "nariz_x", "nariz_y", "cabeza_x", "cabeza_y"
        ]

        previous = getattr(accuracy_test, "previous", None)

        if previous is not None:

            moved = np.linalg.norm(means - previous[0], axis=1).mean()

            print(
                f"Repetibilidad: las predicciones se movieron {moved:.0f} px "
                f"de media respecto al test anterior."
            )

            delta = feats[4] - previous[1][4]

            print(
                "Cambio de caracteristicas en el punto central: "
                + ", ".join(
                    f"{n} {d:+.3f}" for n, d in zip(names, delta)
                )
            )

        accuracy_test.previous = (means, feats)

    # Distancia a la camara (separacion entre ojos / ancho de la imagen): mayor = mas cerca
    if t_dists:

        d_test = float(np.median(t_dists))
        txt = f"Distancia a la camara: {d_test:.3f}"

        if mapper.dist_ref:
            txt += f" ({100 * (d_test - mapper.dist_ref) / mapper.dist_ref:+.1f}% respecto al ultimo ancla)"

        prev_d = getattr(accuracy_test, "previous_dist", None)

        if prev_d:
            txt += f" | {100 * (d_test - prev_d) / prev_d:+.1f}% respecto al test anterior"

        print(txt)
        accuracy_test.previous_dist = d_test

    return True


# ============================================================
# BLINK DETECTOR
# ============================================================

class BlinkDetector:

    def __init__(self):

        self.closed = False
        self.start_time = None
        self.first_blink = None
        self.cooldown_until = 0

        self.opening_threshold = OPENNESS_OPEN
        self.closing_threshold = OPENNESS_CLOSED

    def update(self, openness):

        now = time.time()

        # Eye closing
        if (
            not self.closed
            and openness < self.closing_threshold
        ):

            self.closed = True
            self.start_time = now

        # Eye opening
        elif (
            self.closed
            and openness > self.opening_threshold
        ):

            duration = now - self.start_time

            self.closed = False
            self.start_time = None

            if now < self.cooldown_until:
                return None

            # Pause / resume
            if duration >= PAUSE_BLINK_TIME:

                self.first_blink = None
                self.cooldown_until = now + 1.0

                return "PAUSE"

            # Right click
            elif duration >= LONG_BLINK_TIME:

                self.first_blink = None
                self.cooldown_until = now + BLINK_COOLDOWN

                return "RIGHT CLICK"

            # Normal blink
            elif MIN_BLINK_TIME <= duration <= MAX_NORMAL_BLINK:

                if (
                    self.first_blink is not None
                    and now - self.first_blink <= DOUBLE_BLINK_WINDOW
                ):

                    self.first_blink = None
                    self.cooldown_until = now + BLINK_COOLDOWN

                    return "LEFT CLICK"

                self.first_blink = now

        # Expire first blink
        if (
            self.first_blink is not None
            and now - self.first_blink > DOUBLE_BLINK_WINDOW
        ):
            self.first_blink = None

        return None

    def should_freeze(self):
        return self.closed


# ============================================================
# BLINK ONSET (el ojo empieza a cerrarse)
# ============================================================

class BlinkOnset:
    """Detecta el INICIO del parpadeo: la apertura del ojo cae rapido.
    Asi el cursor se congela antes de que la mirada se corrompa, y no hace
    falta esperar a que el ojo este del todo cerrado."""

    def __init__(self):
        self.history = deque()

    def update(self, openness, lookdown, now):

        # Solo en modo EAR: mirar abajo baja la apertura sin ser un parpadeo
        comp = 0.0 if USE_BLINK_BLENDSHAPE else EAR_LOOKDOWN_COMP

        compensated = openness * (1.0 + comp * lookdown)

        self.history.append((now, compensated))

        while (
            self.history
            and now - self.history[0][0] > ONSET_WINDOW
        ):
            self.history.popleft()

        recent_max = max(v for _, v in self.history)

        return compensated < recent_max * ONSET_RATIO

    def reset(self):
        self.history.clear()


# ============================================================
# CURSOR FREEZER
# ============================================================

class CursorFreezer:
    """Decide cuando el cursor debe quedarse quieto (parpadeo, gesto,
    inclinacion de cabeza) y gestiona el retroceso a la posicion anterior."""

    def __init__(self):
        self.until = 0.0
        self.frozen = False
        self.history = deque()   # (t, x, y) de las posiciones del cursor

    def remember(self, now, x, y):

        self.history.append((now, float(x), float(y)))

        while self.history and now - self.history[0][0] > 1.0:
            self.history.popleft()

    def extend(self, now, hold):
        self.until = max(self.until, now + hold)

    def step(self, now, triggers):
        """triggers: lista de (activo, segundos_de_espera).
        Devuelve (congelado, empieza_ahora)."""

        for active, hold in triggers:
            if active:
                self.extend(now, hold)

        frozen = (
            any(active for active, _ in triggers)
            or now < self.until
        )

        started = frozen and not self.frozen
        self.frozen = frozen

        return frozen, started

    def rewind(self, now):
        """Posicion que tenia el cursor hace REWIND_TIME segundos."""

        if not self.history:
            return None

        target = self.history[0][1:]

        for t, x, y in reversed(self.history):
            if t <= now - REWIND_TIME:
                target = (x, y)
                break

        self.history.clear()

        return target


# ============================================================
# GESTURE DETECTOR
# ============================================================

class GestureDetector:

    def __init__(self):

        self.current = None
        self.start = 0
        self.last_trigger = 0

    def update(self, data):

        bs = data["blendshapes"]

        gesture = None

        if bs.get("jawOpen", 0) > JAW_THRESHOLD:
            gesture = "MOUTH OPEN"

        elif bs.get("browInnerUp", 0) > BROW_THRESHOLD:
            gesture = "BROW RAISE"

        now = time.time()

        if gesture != self.current:
            self.current = gesture
            self.start = now

        if gesture is None:
            return None

        if (
            now - self.start >= GESTURE_HOLD
            and now - self.last_trigger > 0.8
        ):
            self.last_trigger = now
            return gesture

        return None


# ============================================================
# HEAD TILT VOLUME CONTROLLER
# ============================================================

class VolumeTiltController:

    def __init__(self):

        self.last_action = 0
        self.last_direction = None

    def update(self, roll):

        now = time.time()

        angle = float(roll)

        # Neutral position: do nothing
        if abs(angle) < VOLUME_NEUTRAL_ANGLE:

            self.last_direction = None
            return None, 0.0

        # Activation threshold
        if abs(angle) < VOLUME_START_ANGLE:
            return None, 0.0

        # Positive roll = volume up
        # Negative roll = volume down
        if angle > 0:
            direction = "volumeup"
        else:
            direction = "volumedown"

        # Map tilt intensity to repetition interval
        intensity = (
            abs(angle) - VOLUME_START_ANGLE
        ) / (
            VOLUME_MAX_ANGLE - VOLUME_START_ANGLE
        )

        intensity = float(np.clip(intensity, 0.0, 1.0))

        interval = (
            VOLUME_SLOW_INTERVAL
            - intensity * (
                VOLUME_SLOW_INTERVAL - VOLUME_FAST_INTERVAL
            )
        )

        # Reset timer if direction changes
        if direction != self.last_direction:

            self.last_direction = direction
            self.last_action = 0

        # Repeat volume command according to angle
        if now - self.last_action >= interval:

            pyautogui.press(direction)

            self.last_action = now

            return direction, intensity

        return direction, intensity

    def reset(self):

        self.last_action = 0
        self.last_direction = None


# ============================================================
# DWELL CLICK
# ============================================================

class DwellClick:
    """Clic por permanencia. Tras un clic NO vuelve a hacer clic hasta que
    la mirada salga del radio (antes disparaba en bucle con la mirada quieta)."""

    def __init__(self):

        self.position = None
        self.start = time.time()
        self.armed = True

    def update(self, x, y):

        now = time.time()

        current = np.array([x, y], dtype=float)

        if self.position is None:

            self.position = current
            self.start = now
            self.armed = True

            return False

        distance = np.linalg.norm(current - self.position)

        # Se movio: nuevo punto de reposo y vuelve a armarse
        if distance > DWELL_RADIUS:

            self.position = current
            self.start = now
            self.armed = True

            return False

        if self.armed and now - self.start >= DWELL_TIME:

            self.armed = False

            return True

        return False

    def reset(self):

        self.position = None
        self.start = time.time()
        self.armed = True


# ============================================================
# FIXATION / SACCADE FILTER + AJUSTE FINO CON LA CABEZA
# ============================================================

class FixationFilter:
    """Separa fijaciones de sacadas.

    - Fijacion: la mirada esta dentro de un radio del ancla -> el cursor no
      se mueve (solo sigue muy despacio la media, para absorber deriva).
    - Sacada: varios frames seguidos fuera del radio y juntos entre si ->
      el ancla salta alli.
    - Ajuste fino: tras cada sacada se guarda la posicion de la nariz; moverla
      desplaza el cursor hasta +-HEAD_FINE_MAX px respecto al ancla.
    """

    def __init__(self):

        self.anchor = None
        self.ref_head = None
        self.recent = deque(maxlen=FIX_SACCADE_FRAMES)
        self.window = deque()
        self.state = "FIX"
        self.offset = np.zeros(2)

    def reset(self):

        self.anchor = None
        self.ref_head = None
        self.recent.clear()
        self.window.clear()
        self.state = "FIX"
        self.offset = np.zeros(2)

    def hold(self, x, y):
        """Fija el ancla en (x, y); la referencia de la cabeza se toma en
        el siguiente frame."""

        self.anchor = np.array([x, y], dtype=float)
        self.ref_head = None
        self.recent.clear()
        self.state = "FIX"
        self.offset = np.zeros(2)

    def jitter(self):
        """Temblor (px, desviacion) de la mirada cruda en el ultimo segundo."""

        if len(self.window) < 10:
            return None

        pts = np.array([(x, y) for _, x, y in self.window])

        return float(np.sqrt(pts.var(axis=0).sum()))

    def update(self, p, head, now):

        p = np.asarray(p, dtype=float)
        head = np.asarray(head, dtype=float)

        self.window.append((now, p[0], p[1]))

        while self.window and now - self.window[0][0] > 1.0:
            self.window.popleft()

        if self.anchor is None:
            self.hold(p[0], p[1])

        if self.ref_head is None:
            self.ref_head = head.copy()

        radius = FIX_RADIUS_FRAC * SCREEN_W
        distance = float(np.linalg.norm(p - self.anchor))

        if distance <= radius:

            self.recent.clear()
            self.anchor = self.anchor + FIX_DRIFT * (p - self.anchor)
            self.state = "FIX"

        else:

            self.recent.append(p)

            need = (
                2 if distance > FIX_BIG_JUMP_MULT * radius
                else FIX_SACCADE_FRAMES
            )

            if len(self.recent) >= need:

                pts = np.array(list(self.recent)[-need:])
                center = pts.mean(axis=0)

                spread = float(
                    np.max(np.linalg.norm(pts - center, axis=1))
                )

                # Puntos fuera del radio pero dispersos = ruido, no sacada
                if spread <= 2.0 * radius:

                    self.hold(center[0], center[1])
                    self.ref_head = head.copy()
                    self.state = "SACCADE"

        if HEAD_FINE_ENABLED:

            d = head - self.ref_head

            self.offset = np.clip(
                np.array([
                    d[0] * HEAD_FINE_GAIN_X,
                    d[1] * HEAD_FINE_GAIN_Y
                ]),
                -HEAD_FINE_MAX,
                HEAD_FINE_MAX
            )

        else:

            self.offset = np.zeros(2)

        return self.anchor + self.offset


# ============================================================
# CURSOR FILTER (One Euro Filter)
# ============================================================

class OneEuroFilter:
    """Filtro adaptativo: muy suave cuando la mirada esta quieta (quita el
    temblor) y casi sin retardo cuando te mueves rapido. Un EMA fijo tiene
    que elegir entre uno u otro."""

    def __init__(self, min_cutoff, beta, d_cutoff):

        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):

        tau = 1.0 / (2.0 * math.pi * cutoff)

        return 1.0 / (1.0 + tau / dt)

    def update(self, value, t):

        value = np.asarray(value, dtype=float)

        if self.x is None:

            self.set(value, t)

            return self.x

        dt = max(t - self.t, 1e-3)
        self.t = t

        # Velocidad filtrada
        raw_dx = (value - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)

        self.dx = a_d * raw_dx + (1.0 - a_d) * self.dx

        speed = float(np.linalg.norm(self.dx))

        # Mas velocidad = mas frecuencia de corte = menos suavizado
        cutoff = self.min_cutoff + self.beta * speed

        a = self._alpha(cutoff, dt)

        self.x = a * value + (1.0 - a) * self.x

        return self.x

    def set(self, value, t):

        self.x = np.asarray(value, dtype=float).copy()
        self.dx = np.zeros_like(self.x)
        self.t = t

    def reset(self):

        self.x = None
        self.dx = None
        self.t = None


class CursorFilter:

    def __init__(self):

        self.filter = OneEuroFilter(
            ONE_EURO_MIN_CUTOFF,
            ONE_EURO_BETA,
            ONE_EURO_D_CUTOFF
        )

    def update(self, x, y, t):
        return self.filter.update([x, y], t)

    def set(self, x, y, t):
        self.filter.set([x, y], t)

    def reset(self):
        self.filter.reset()


# ============================================================
# MAIN
# ============================================================

tracker = FaceTracker()
mapper = GazeMapper()

feature_smoother = FeatureSmoother(FEATURE_HISTORY)

cursor_filter = CursorFilter()
def learn_from_click(t_ref, now):
    """Convierte un clic en un ancla para el compensador de postura (si es fiable). No cambia el mapeo."""
    global last_anchor_save

    if not CLICK_ANCHORS or not calibrated or ASSIST_MODE or mapper.pose_ref is None:
        return

    res = click_anchors.evaluate(t_ref, now)

    if res is None:
        return

    pose, dist, residual = res

    before = len(mapper.comp.pairs)
    mapper.note_anchor(pose, residual)

    if len(mapper.comp.pairs) != before and now - last_anchor_save > 20:
        last_anchor_save = now
        mapper.save()


posture = PL.PostureMonitor()
posture_text = ""
dist_ema = None   # distancia a la camara suavizada (separacion entre ojos / ancho)
click_anchors = PL.ClickAnchors()   # cada clic con los ojos = pista de donde mirabas
blink_t0 = None                     # inicio del primer parpadeo del clic en curso
last_anchor_save = 0.0
fixation = FixationFilter()
blink_detector = BlinkDetector()
blink_onset = BlinkOnset()
freezer = CursorFreezer()
gesture_detector = GestureDetector()
volume_controller = VolumeTiltController()
dwell = DwellClick()
assist = AdaptiveGazeAssist((SCREEN_W, SCREEN_H))

if assist.load(ASSIST_PATH):
    print("Assist: " + assist.status() + " | " + assist.detail())

magnet = magnet_logic.MagnetEngine(
    magnet_logic.UiaScanner(), (SCREEN_W, SCREEN_H),
    radius=MAGNET_RADIUS_PX, settle=MAGNET_SETTLE_S,
    scan=MAGNET_SCAN, scan_home_s=SCAN_HOME_S, scan_step_s=SCAN_STEP_S
)
magnet.enabled = MAGNET_ENABLED
if MAGNET_ENABLED and not magnet.available:
    print("Iman: falta 'uiautomation'. Instalalo con:  py -m pip install uiautomation")

# Recuadro fino sobre el boton al que se pega el cursor (ventana transparente que deja pasar los clics)
highlight = None
if MAGNET_ENABLED and MAGNET_HIGHLIGHT:
    highlight = overlay_win.HighlightOverlay(color=MAGNET_HIGHLIGHT_COLOR)
    if not highlight.ok:
        print("Recuadro del iman no disponible (" + highlight.error + "). Sigue funcionando sin el.")
        highlight = None

last_set = None          # donde puso el cursor la mirada en el frame anterior
manual_until = 0.0       # hasta cuando manda el raton
own_click_until = 0.0    # los clics del propio tracker no cuentan como "verdad"
btn_prev = False
assist_text = "-"

calibrated = mapper.load()
paused = False

cap = cv2.VideoCapture(CAMERA_ID)

# MJPG permite 30 fps reales a 720p en la mayoria de webcams (con el formato
# por defecto muchas bajan a 10-15 fps, y eso empeora precision y retardo).
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
# Buffer de 1 frame: evita procesar imagenes antiguas (menos retardo)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

print(
    f"Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
    f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ "
    f"{cap.get(cv2.CAP_PROP_FPS):.0f} fps"
)

# ============================================================
# PANEL (tracker_panel.py): ajustes en caliente, ordenes y estado
# ============================================================

bridge = None
panel_gaze = None        # mirada filtrada (0-1) para los ojos animados del panel
panel_fps = 0.0
panel_prev_t = None
panel_busy = ""          # "calibrate", "test"... mientras una ventana a pantalla completa bloquea el bucle
panel_queue = []

PANEL_KEYS = {
    "calibrate": ord("c"), "recenter": ord("r"), "quick": ord("v"), "test": ord("t"),
    "gain": ord("g"), "pause": ord("p"), "quit": ord("q"),
}


def panel_values():
    """Valores efectivos de ahora mismo (claves de panel_bridge.SPEC / SWITCHES)."""
    return {
        "openness_closed": OPENNESS_CLOSED, "openness_open": OPENNESS_OPEN,
        "double_blink_window": DOUBLE_BLINK_WINDOW, "long_blink_time": LONG_BLINK_TIME,
        "scan_home_s": magnet.scan_home_s, "scan_step_s": magnet.scan_step_s,
        "magnet_radius": magnet.radius, "magnet_settle": magnet.settle,
        "fix_radius": FIX_RADIUS_FRAC, "smooth": ONE_EURO_MIN_CUTOFF, "gain": GAIN_X,
        "magnet": bool(magnet.enabled), "scan": bool(magnet.scan_on), "fixation": FIXATION_ENABLED,
        "head_fine": HEAD_FINE_ENABLED, "click_anchors": CLICK_ANCHORS, "actions": ACTIONS_ENABLED,
        "dwell": DWELL_ENABLED,
    }


def panel_apply(vals):
    """Aplica ajustes del panel sin reiniciar nada (ya vienen validados por panel_bridge)."""
    global OPENNESS_CLOSED, OPENNESS_OPEN, DOUBLE_BLINK_WINDOW, LONG_BLINK_TIME
    global SCAN_HOME_S, SCAN_STEP_S, MAGNET_RADIUS_PX, MAGNET_SETTLE_S
    global FIX_RADIUS_FRAC, ONE_EURO_MIN_CUTOFF, GAIN_X, GAIN_Y
    global FIXATION_ENABLED, HEAD_FINE_ENABLED, CLICK_ANCHORS, ACTIONS_ENABLED, DWELL_ENABLED

    for k, v in vals.items():

        if k == "openness_closed":
            OPENNESS_CLOSED = blink_detector.closing_threshold = v
        elif k == "openness_open":
            OPENNESS_OPEN = blink_detector.opening_threshold = v
        elif k == "double_blink_window":
            DOUBLE_BLINK_WINDOW = v
        elif k == "long_blink_time":
            LONG_BLINK_TIME = v
        elif k == "scan_home_s":
            SCAN_HOME_S = magnet.scan_home_s = v
        elif k == "scan_step_s":
            SCAN_STEP_S = magnet.scan_step_s = v
        elif k == "magnet_radius":
            MAGNET_RADIUS_PX = magnet.radius = v
        elif k == "magnet_settle":
            MAGNET_SETTLE_S = magnet.settle = v
        elif k == "fix_radius":
            FIX_RADIUS_FRAC = v
        elif k == "smooth":
            ONE_EURO_MIN_CUTOFF = cursor_filter.filter.min_cutoff = v
        elif k == "gain":
            GAIN_X = GAIN_Y = v
        elif k == "magnet":
            if bool(v) != magnet.enabled:
                magnet.toggle()
                if highlight is not None and not magnet.enabled:
                    highlight.hide()
        elif k == "scan":
            if bool(v) != magnet.scan_on:
                magnet.toggle_scan()
        elif k == "fixation":
            if bool(v) != FIXATION_ENABLED:
                FIXATION_ENABLED = bool(v)
                fixation.reset()
                cursor_filter.reset()
        elif k == "head_fine":
            if bool(v) != HEAD_FINE_ENABLED:
                HEAD_FINE_ENABLED = bool(v)
                fixation.reset()
        elif k == "click_anchors":
            CLICK_ANCHORS = bool(v)
        elif k == "actions":
            if bool(v) != ACTIONS_ENABLED:
                ACTIONS_ENABLED = bool(v)
                volume_controller.reset()
        elif k == "dwell":
            if bool(v) != DWELL_ENABLED:
                DWELL_ENABLED = bool(v)
                dwell.reset()


def panel_status(face):
    ref = mapper.dist_ref
    dist_pct = None
    if ref and dist_ema:
        dist_pct = 100.0 * (dist_ema - ref) / ref

    if panel_busy:
        state = "busy"
    elif not calibrated:
        state = "nocal"
    elif paused:
        state = "paused"
    else:
        state = "running"

    return {
        "state": state, "busy": panel_busy, "calibrated": bool(calibrated), "paused": bool(paused),
        "face": bool(face), "fps": round(panel_fps, 1), "gaze": panel_gaze,
        "blink": blink_text, "lock": lock_text, "gesture": gesture_text,
        "magnet_hud": magnet.hud().strip(), "scanning": bool(magnet.scanning),
        "posture": posture.state, "posture_px": round(float(posture.px), 0),
        "dist_pct": None if dist_pct is None else round(dist_pct, 1),
        "comp": bool(mapper.comp.active), "dscale": bool(mapper.dscale.active),
        "anchors": int(click_anchors.count),
        "test": getattr(accuracy_test, "summary", None),
        "screen": [SCREEN_W, SCREEN_H],
        "values": panel_values(), "baseline": panel_baseline,
    }


def panel_mark(what):
    """Avisa al panel de que empieza/acaba una ventana a pantalla completa (calibrar, test...)."""
    global panel_busy
    panel_busy = what
    if bridge is not None:
        bridge.publish(panel_status(False), force=True)


def panel_key(key):
    """Recoge ordenes y ajustes del panel; una orden se convierte en la tecla equivalente."""
    cmds, vals = bridge.poll()
    if vals:
        panel_apply(vals)
    panel_queue.extend(cmds)
    if key == 255 and panel_queue:     # waitKey devuelve 255 (-1 & 0xFF) si no hay tecla
        return PANEL_KEYS[panel_queue.pop(0)]
    return key


panel_baseline = panel_values()
if PANEL:
    bridge = PB.TrackerSide(BASE_DIR)
    panel_apply(bridge.initial_values())

window = "Face Controller"

cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window, PREVIEW_W, PREVIEW_H)
cv2.moveWindow(window, 100, 80)

preview = None
if WINDOW_HIDDEN:
    try:
        import panel_preview
        preview = panel_preview.PreviewWriter(PREVIEW_NAME)
        cv2.imshow(window, np.zeros((PREVIEW_H, PREVIEW_W, 3), np.uint8))   # la ventana debe existir antes de ocultarla
        cv2.waitKey(30)
        if not park_window(window):              # no se puede ocultar (no es Windows): ventana normal
            raise RuntimeError("cannot hide the camera window here")
    except Exception as e:                       # sin vista en el panel: se usa la ventana normal
        print(f"Panel preview unavailable ({e}); showing the camera window instead.")
        WINDOW_HIDDEN = False
        _show(window, True)
        if preview is not None:
            preview.close()
            preview = None

print("Panel connected (the keys of this window still work too)." if PANEL else """
========================================
             FACE CONTROLLER
========================================

C       Calibrate (full, ~55 s)
R       Recenter (quick drift fix, ~2 s)
V       Quick re-anchor (5 points, scale+offset, ~10 s)
T       Accuracy test (9 points, ~17 s): error, jitter, scale
G       Apply the gain suggested by the last test
F       Enable / Disable fixation filter
H       Enable / Disable head fine adjust
M       Gaze mode <-> ASSIST mode (mouse is yours; the tracker learns from it)
X       Forget what the assist has learned
N       Magnet to buttons/links ON <-> OFF (needs: pip install uiautomation)
B       Scan through groups of close buttons ON <-> OFF
P       Pause / Resume
A       Enable / Disable actions
D       Enable / Disable dwell click
+ / -   Change cursor gain
Q       Exit

Double blink = Left click
Long blink   = Right click
Eyes closed 2 seconds = Pause / Resume

Head tilt right = Volume up
Head tilt left  = Volume down
Larger tilt     = Faster volume change

The cursor stays still while you blink,
make a gesture or tilt your head.

While you keep looking around one spot the cursor stays put (fixation);
it only jumps when your gaze moves to a new place (saccade). After a jump,
small head movements fine-tune the position.

TIP: if the cursor drifts after a while,
look at the screen centre and press R.

NOTE: after updating, press C to recalibrate
(the old calibration is not compatible).

========================================
""")

try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        now = time.time()

        if panel_prev_t is not None and now > panel_prev_t:
            panel_fps = 0.9 * panel_fps + 0.1 / (now - panel_prev_t)
        panel_prev_t = now

        data = tracker.process(frame)

        if data is not None and data.get("dist"):
            dist_ema = data["dist"] if dist_ema is None else 0.9 * dist_ema + 0.1 * data["dist"]
            mapper.dist_now = dist_ema

        gesture_text = "NONE"
        blink_text = "OPEN"
        volume_text = "NEUTRAL"
        volume_intensity = 0.0
        lock_text = "-"
        mode_text = "-"
        raw_text = "-"
        jitter_text = "-"
        fine_text = "-"

        if data is not None:

            openness = data["openness"]
            bs = data["blendshapes"]

            # =============================================
            # 1. BLINK DETECTION
            # =============================================

            blink_event = blink_detector.update(openness)

            eyes_closed = blink_detector.should_freeze()

            # =============================================
            # 2. BLINK ACTIONS
            # =============================================

            if blink_event == "PAUSE":

                paused = not paused

                cursor_filter.reset()
                feature_smoother.reset()
                fixation.reset()
                dwell.reset()

            elif blink_event == "LEFT CLICK":

                if ACTIONS_ENABLED:
                    own_click_until = now + 0.4
                    magnet.hold_scan(now, SCAN_HOLD_AFTER_CLICK)
                    learn_from_click(blink_t0 if blink_t0 is not None and now - blink_t0 <= 1.5 else now - 0.3, now)
                    pyautogui.click(button="left")

            elif blink_event == "RIGHT CLICK":

                if ACTIONS_ENABLED:
                    own_click_until = now + 0.4
                    magnet.hold_scan(now, SCAN_HOLD_AFTER_CLICK)
                    pyautogui.click(button="right")

            # =============================================
            # 3. FREEZE: parpadeo, gesto o inclinacion
            # =============================================

            onset = blink_onset.update(
                openness,
                data["lookdown"],
                now
            )

            blink_lock = eyes_closed or onset

            gesture_lock = (
                bs.get("jawOpen", 0) > JAW_FREEZE
                or bs.get("browInnerUp", 0) > BROW_FREEZE
            )

            tilt_lock = (
                abs(data["roll"]) >= VOLUME_NEUTRAL_ANGLE
            )

            frozen, started = freezer.step(
                now,
                [
                    (blink_lock, HOLD_AFTER_BLINK),
                    (gesture_lock, HOLD_AFTER_GESTURE),
                    (tilt_lock, HOLD_AFTER_TILT)
                ]
            )

            if started:

                # El barrido espera: el parpadeo (o doble parpadeo) cae en el boton resaltado.
                scanning_now = magnet.scanning and magnet.point is not None
                if blink_t0 is None or now - blink_t0 > 1.2:
                    blink_t0 = now
                magnet.hold_scan(now, SCAN_HOLD_AFTER_BLINK)

                # Los frames justo antes de congelar ya estan contaminados:
                # el cursor vuelve a donde estaba un instante antes.
                if ASSIST_MODE:

                    freezer.history.clear()

                elif calibrated and not paused:

                    target = freezer.rewind(now)

                    if scanning_now:
                        # con barrido, el cursor NO retrocede: se queda en el boton que ves resaltado
                        target = magnet.point

                    if target is not None:

                        pyautogui.moveTo(
                            int(target[0]),
                            int(target[1])
                        )

                        cursor_filter.set(target[0], target[1], now)
                        fixation.hold(target[0], target[1])

                    else:
                        fixation.reset()

                else:
                    freezer.history.clear()
                    fixation.reset()

                feature_smoother.reset()
                dwell.reset()

            reasons = []

            if blink_lock:
                reasons.append("BLINK")

            if gesture_lock:
                reasons.append("GESTURE")

            if tilt_lock:
                reasons.append("TILT")

            if frozen:
                lock_text = "+".join(reasons) or "HOLD"

            # =============================================
            # 4. FEATURES (solo con el cursor libre)
            # =============================================

            if not frozen:

                smoothed_features = feature_smoother.update(
                    data["features"]
                )

            else:

                smoothed_features = None

            # Detector de cambio de postura (chinrest virtual)
            try:
                if (calibrated and not paused and smoothed_features is not None
                        and mapper.pose_ref is not None):

                    posture.set_reference(mapper.pose_ref)
                    _st, _px, _ev = posture.update(
                        time.time(), np.asarray(smoothed_features)[4:8]
                    )

                    if _ev == "enter":
                        print(f"Posture changed (~{_px:.0f}px): look at the centre and press R (or V).")
                        try:
                            import winsound
                            winsound.Beep(900, 150)
                        except Exception:
                            pass
                    elif _ev == "leave":
                        print("Posture back to normal.")

                    posture_text = posture.text()
                    if posture_text and mapper.comp.active:
                        posture_text += "  [compensando]"
                else:
                    posture_text = ""
            except Exception:
                posture_text = ""

            # =============================================
            # 5. FACIAL GESTURES
            # =============================================

            gesture = gesture_detector.update(data)

            if gesture is not None:

                gesture_text = gesture

                if ACTIONS_ENABLED:

                    key = GESTURE_KEYS.get(gesture)

                    if key:
                        pyautogui.press(key)

            # =============================================
            # 6. HEAD TILT VOLUME CONTROL
            # =============================================

            if (
                ACTIONS_ENABLED
                and not paused
                and not eyes_closed
            ):

                direction, volume_intensity = (
                    volume_controller.update(data["roll"])
                )

                if direction == "volumeup":

                    volume_text = (
                        f"VOLUME UP "
                        f"{volume_intensity * 100:.0f}%"
                    )

                elif direction == "volumedown":

                    volume_text = (
                        f"VOLUME DOWN "
                        f"{volume_intensity * 100:.0f}%"
                    )

            else:

                volume_controller.reset()

            # =============================================
            # 7. GAZE TO SCREEN
            # =============================================

            if frozen:

                dwell.reset()

                if eyes_closed:
                    blink_text = "CLOSED - CURSOR LOCKED"

            elif (
                calibrated
                and not paused
                and smoothed_features is not None
                and feature_smoother.ready()
            ):

                raw = gaze_to_screen(mapper, smoothed_features)

                if raw is not None:

                    raw_text = f"{raw[0]:.0f},{raw[1]:.0f}"

                    # --- Asistente adaptable: aprende del raton y corrige la mirada ---
                    raw_free = gaze_to_screen(mapper, smoothed_features, clip=False)

                    mouse_pos = pyautogui.position()
                    mouse_xy = (mouse_pos[0], mouse_pos[1])

                    btn_down = mouse_button_down()
                    click_event = btn_down and not btn_prev and now > own_click_until
                    btn_prev = btn_down

                    if (
                        not ASSIST_MODE
                        and last_set is not None
                        and math.hypot(
                            mouse_xy[0] - last_set[0],
                            mouse_xy[1] - last_set[1]
                        ) > ASSIST_EXTERNAL_PX
                    ):
                        manual_until = now + ASSIST_HANDOFF

                    assist.observe(
                        now,
                        (raw_free[0], raw_free[1]),
                        mouse_xy,
                        ASSIST_MODE or now < manual_until,
                        click_event
                    )

                    corrected = assist.correct(raw_free[0], raw_free[1])

                    raw = np.array([
                        np.clip(corrected[0], 3, SCREEN_W - 3),
                        np.clip(corrected[1], 3, SCREEN_H - 3)
                    ])

                    if FIXATION_ENABLED:

                        # Nariz (caracteristicas 4 y 5) = ajuste fino
                        target_pos = fixation.update(
                            raw,
                            smoothed_features[4:6],
                            now
                        )

                        mode_text = fixation.state

                        fine_text = (
                            f"{fixation.offset[0]:+.0f},"
                            f"{fixation.offset[1]:+.0f}"
                            if HEAD_FINE_ENABLED else "OFF"
                        )

                        j = fixation.jitter()

                        if j is not None:
                            jitter_text = f"{j:.0f}px"

                    else:

                        target_pos = raw
                        mode_text = "OFF"

                    x = float(np.clip(target_pos[0], 3, SCREEN_W - 3))
                    y = float(np.clip(target_pos[1], 3, SCREEN_H - 3))

                    filtered = cursor_filter.update(x, y, now)
                    panel_gaze = (float(filtered[0]) / SCREEN_W, float(filtered[1]) / SCREEN_H)

                    final = filtered

                    if ASSIST_MODE:

                        # El cursor es siempre tuyo: la mirada solo se usa para aprender
                        magnet.reset()

                        if highlight is not None:
                            highlight.hide()
                        assist_text = "LEARNING " + assist.status()
                        last_set = None

                    elif now < manual_until:

                        # Has tocado el ratón: mandas tú; la mirada espera
                        assist_text = "MANUAL " + assist.status()
                        magnet.reset()

                        if highlight is not None:
                            highlight.hide()
                        cursor_filter.set(mouse_xy[0], mouse_xy[1], now)
                        fixation.hold(mouse_xy[0], mouse_xy[1])
                        last_set = None

                    else:

                        final = magnet.update(now, (filtered[0], filtered[1]))

                        if highlight is not None:
                            highlight.set(magnet.rect())

                        pyautogui.moveTo(
                            int(final[0]),
                            int(final[1])
                        )

                        last_set = (int(final[0]), int(final[1]))

                        freezer.remember(now, final[0], final[1])

                        if CLICK_ANCHORS and calibrated:
                            click_anchors.push(
                                now, filtered, smoothed_features[4:8], dist_ema,
                                magnet.rect(), magnet.group_n
                            )

                        assist_text = assist.status() + magnet.hud()

                    if DWELL_ENABLED and ACTIONS_ENABLED and not ASSIST_MODE and now >= manual_until:

                        if dwell.update(final[0], final[1]):
                            own_click_until = now + 0.4
                            magnet.hold_scan(now, SCAN_HOLD_AFTER_CLICK)
                            learn_from_click(now, now)
                            pyautogui.click()

            # =============================================
            # 8. DRAW IRIS
            # =============================================

            for iris_key, used in (
                ("right_iris", DOMINANT_EYE in ("left", "both")),
                ("left_iris", DOMINANT_EYE in ("right", "both"))
            ):

                cv2.circle(
                    frame,
                    tuple(data[iris_key].astype(int)),
                    6 if used else 3,
                    (0, 255, 255) if used else (0, 255, 0),
                    -1
                )

        else:

            blink_text = "NO FACE"
            panel_gaze = None

            # Sin cara (p. ej. ojos cerrados): el cursor NO se reinicia,
            # se queda donde esta y espera al volver la cara.
            freezer.extend(now, HOLD_AFTER_BLINK)
            blink_onset.reset()
            feature_smoother.reset()
            dwell.reset()
            volume_controller.reset()

        # =============================================
        # HUD
        # =============================================

        if data is not None:

            cv2.putText(
                frame,
                f"Gaze X: {data['gaze_x']:.3f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Gaze Y: {data['gaze_y']:.3f}",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Openness: {data['openness']:.2f}  EAR: {data['ear']:.3f}  LD: {data['lookdown']:.2f}",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Head angle: {data['roll']:.1f} deg",
                (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

        status = "PAUSED" if paused else "ACTIVE"

        if not calibrated:
            status = "NOT CALIBRATED"

        cv2.putText(
            frame,
            f"STATUS: {status}",
            (20, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"BLINK: {blink_text}",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"ACTIONS: {'ON' if ACTIONS_ENABLED else 'OFF'}",
            (20, 235),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"DWELL: {'ON' if DWELL_ENABLED else 'OFF'}",
            (20, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"GAIN: {GAIN_X:.2f}   EYE: {DOMINANT_EYE.upper()}",
            (20, 305),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"VOLUME: {volume_text}",
            (20, 340),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 200, 255),
            2
        )

        cv2.putText(
            frame,
            f"CURSOR LOCK: {lock_text}",
            (20, 375),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255) if lock_text != "-" else (255, 255, 255),
            2
        )

        if gesture_text != "NONE":

            cv2.putText(
                frame,
                gesture_text,
                (20, 415),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255),
                2
            )

        cv2.putText(
            frame,
            f"MODE: {mode_text}   HEAD FINE: {fine_text}",
            (20, 450),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"CONTROL: {'ASSIST (you use the mouse, it learns)' if ASSIST_MODE else 'GAZE'}",
            (20, 520),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 200, 0) if ASSIST_MODE else (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            assist_text,
            (20, 550),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 0),
            1
        )

        cv2.putText(
            frame,
            assist.detail(),
            (20, 575),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 0),
            1
        )

        if CLICK_ANCHORS and calibrated:
            cv2.putText(
                frame,
                f"Anclas por clic: {click_anchors.count} (descartados {click_anchors.rejected}) | " + mapper.comp.status(),
                (20, 660),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 200, 0),
                1
            )

        if dist_ema is not None and calibrated:
            rel = (
                100.0 * (dist_ema - mapper.dist_ref) / mapper.dist_ref
                if mapper.dist_ref else None
            )
            cv2.putText(
                frame,
                f"Distancia: {dist_ema:.3f}"
                + (f" ({rel:+.0f}% vs ancla)" if rel is not None else " (pulsa R o V para fijar la referencia)")
                + (f"  [escala x{mapper.scale_factor():.2f}]" if mapper.scale_factor() != 1.0 else ""),
                (20, 635),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255) if rel is not None and abs(rel) >= 6 else (255, 200, 0),
                1
            )

        if posture_text:
            cv2.putText(
                frame,
                posture_text,
                (20, 605),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255) if posture.state == "DRIFT" else (0, 200, 0),
                2 if posture.state == "DRIFT" else 1
            )

        cv2.putText(
            frame,
            f"RAW: {raw_text}   JITTER(1s): {jitter_text}",
            (20, 485),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        if bridge is not None:
            bridge.publish(panel_status(data is not None))

        if preview is not None:
            preview.write(frame)
        if not WINDOW_HIDDEN:
            cv2.imshow(window, frame)

        # =============================================
        # KEYBOARD CONTROLS
        # =============================================

        key = cv2.waitKey(1) & 0xFF

        if bridge is not None:
            key = panel_key(key)

        if key in [ord("q"), 27]:
            break

        elif key == ord("c"):

            paused = True

            panel_mark("calibrate")
            success = calibrate(cap, tracker, mapper, window)
            panel_mark("")

            calibrated = success
            paused = False

            cursor_filter.reset()
            feature_smoother.reset()
            blink_onset.reset()
            freezer.history.clear()
            fixation.reset()
            dwell.reset()
            volume_controller.reset()

            if success:
                assist.reset()  # la correccion aprendida era de la calibracion anterior
                print("New calibration activated.")

        elif key == ord("r"):

            if calibrated:

                paused = True

                panel_mark("recenter")
                recenter(cap, tracker, mapper, window)
                panel_mark("")

                paused = False

                cursor_filter.reset()
                feature_smoother.reset()
                blink_onset.reset()
                freezer.history.clear()
                fixation.reset()
                dwell.reset()
                volume_controller.reset()

            else:
                print("Calibrate first (C).")

        elif key == ord("v"):

            if calibrated:

                paused = True

                panel_mark("quick")
                quick_fit(cap, tracker, mapper, window)
                panel_mark("")

                paused = False

                cursor_filter.reset()
                feature_smoother.reset()
                blink_onset.reset()
                freezer.history.clear()
                fixation.reset()
                dwell.reset()
                volume_controller.reset()

            else:
                print("Calibrate first (C).")

        elif key == ord("t"):

            if calibrated:

                paused = True

                panel_mark("test")
                accuracy_test(cap, tracker, mapper, window)
                panel_mark("")

                paused = False

                cursor_filter.reset()
                feature_smoother.reset()
                blink_onset.reset()
                freezer.history.clear()
                fixation.reset()
                dwell.reset()
                volume_controller.reset()

            else:
                print("Calibrate first (C).")

        elif key == ord("g"):

            suggestion = getattr(accuracy_test, "suggestion", None)

            if suggestion is None:
                print("Run the accuracy test first (T).")

            else:

                GAIN_X, GAIN_Y = suggestion

                fixation.reset()
                cursor_filter.reset()

                print(
                    f"Gain applied: X {GAIN_X:.2f}, Y {GAIN_Y:.2f}. "
                    f"Run T again to check."
                )

        elif key == ord("f"):

            FIXATION_ENABLED = not FIXATION_ENABLED

            fixation.reset()
            cursor_filter.reset()

        elif key == ord("h"):

            HEAD_FINE_ENABLED = not HEAD_FINE_ENABLED

            fixation.reset()

        elif key == ord("m"):

            ASSIST_MODE = not ASSIST_MODE

            last_set = None
            manual_until = 0.0
            cursor_filter.reset()
            feature_smoother.reset()
            fixation.reset()
            dwell.reset()
            assist.last_mouse = None

            assist.save(ASSIST_PATH)

            print(
                "Mode: ASSIST (the mouse is yours; the tracker learns from it)"
                if ASSIST_MODE else "Mode: GAZE (the cursor follows your eyes, corrected)"
            )

        elif key == ord("n"):

            magnet.toggle()

            if highlight is not None and not magnet.enabled:
                highlight.hide()

            print(
                "Iman a objetivos: " + ("ON" if magnet.enabled else "OFF")
                + ("" if magnet.available else "  (falta: py -m pip install uiautomation)")
            )

        elif key == ord("b"):

            print(
                "Barrido en grupos de botones: "
                + ("ON" if magnet.toggle_scan() else "OFF")
            )

        elif key == ord("x"):

            assist.reset()
            assist.save(ASSIST_PATH)

            print("Assist: learned correction cleared.")

        elif key == ord("p"):

            paused = not paused

            cursor_filter.reset()
            feature_smoother.reset()
            fixation.reset()
            dwell.reset()
            volume_controller.reset()

        elif key == ord("a"):

            ACTIONS_ENABLED = not ACTIONS_ENABLED

            volume_controller.reset()

        elif key == ord("d"):

            DWELL_ENABLED = not DWELL_ENABLED

            dwell.reset()

        elif key in [ord("+"), ord("=")]:

            GAIN_X += 0.05
            GAIN_Y += 0.05

        elif key == ord("-"):

            GAIN_X = max(0.2, GAIN_X - 0.05)
            GAIN_Y = max(0.2, GAIN_Y - 0.05)

finally:

    if highlight is not None:
        highlight.close()

    assist.save(ASSIST_PATH)
    cap.release()

    if bridge is not None:
        bridge.close()
    if preview is not None:
        preview.close()
    landmarker.close()
    cv2.destroyAllWindows()