import math
import cv2
import matplotlib.pyplot as plt
import numpy as np
# Cepeda Darrell NC 0030    Fecha 2/12/2026
# Elemento #10 de u3-p9-proc-img-0777 tu imagen no lista.md
ITEM_NUMBER = 10
SUBJECT_NAME = "Tom Hanks"
INPUT_IMAGE_PATH = "tom_hanks.jpg"
PREFIX = f"item_{ITEM_NUMBER:02d}_tom_hanks"

# 1. Carga en color (BGR) y en escala de grises
img_bgr = cv2.imread(INPUT_IMAGE_PATH, cv2.IMREAD_COLOR)
img_gray = cv2.imread(INPUT_IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

if img_bgr is None or img_gray is None:
    raise FileNotFoundError(
        f"No se encontró '{INPUT_IMAGE_PATH}' para el #10 ({SUBJECT_NAME})."
    )

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
cv2.imwrite(f"{PREFIX}_01_original_color.jpg", img_bgr)
cv2.imwrite(f"{PREFIX}_02_escala_grises.jpg", img_gray)

# 1b. Panel de canales Blue, Green y Red en formato .jpg
zeros = np.zeros_like(img_bgr[:, :, 0])
blue_vis = cv2.merge([img_bgr[:, :, 0], zeros, zeros])
green_vis = cv2.merge([zeros, img_bgr[:, :, 1], zeros])
red_vis = cv2.merge([zeros, zeros, img_bgr[:, :, 2]])

fig, axes = plt.subplots(1, 3, figsize=(12, 4), facecolor="#181818")
for ax, panel, title in zip(
    axes,
    [
        cv2.cvtColor(blue_vis, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(green_vis, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(red_vis, cv2.COLOR_BGR2RGB),
    ],
    ["blue channel", "green channel", "red channel"],
):
    ax.imshow(panel)
    ax.set_title(title, color="white", fontsize=11)
    ax.axis("off")
plt.tight_layout()
plt.savefig(f"{PREFIX}_02b_canales_bgr.jpg", dpi=150, facecolor=fig.get_facecolor())
plt.close(fig)

# 2. Detección de rostro y ojos
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eyes_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

img_face_only = img_bgr.copy()
img_face_eyes = img_bgr.copy()
faces = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)

eye_centers = []
face_box = None

if len(faces) > 0:
    (x, y, w, h) = faces[0]
    face_box = (x, y, w, h)
    cv2.rectangle(img_face_only, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.rectangle(img_face_eyes, (x, y), (x + w, y + h), (0, 255, 0), 2)

    roi_gray = img_gray[y : y + h, x : x + w]
    eyes = eyes_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3)
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(
            img_face_eyes,
            (x + ex, y + ey),
            (x + ex + ew, y + ey + eh),
            (255, 255, 255),
            2,
        )
        eye_centers.append((x + ex + ew / 2.0, y + ey + eh / 2.0))

cv2.imwrite(f"{PREFIX}_03_deteccion_rostro.jpg", img_face_only)
cv2.imwrite(f"{PREFIX}_03b_deteccion_rostro_ojos.jpg", img_face_eyes)

# 3. Enderezamiento y rotaciones / volteos (45° y 90°) con borde oscuro
rows, cols = img_bgr.shape[:2]
if len(eye_centers) >= 2:
    eye_centers.sort(key=lambda pt: pt[0])
    (x1, y1), (x2, y2) = eye_centers[0], eye_centers[1]
    angle_deg = math.degrees(math.atan2(y2 - y1, x2 - x1))
    if abs(angle_deg) < 2.0:
        angle_deg = -6.0
else:
    angle_deg = -6.0

rot_enderezada = cv2.getRotationMatrix2D((cols / 2.0, rows / 2.0), angle_deg, 1.0)
img_enderezada = cv2.warpAffine(
    img_bgr,
    rot_enderezada,
    (cols, rows),
    flags=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=(15, 15, 15),
)

rot_45 = cv2.getRotationMatrix2D((cols / 2.0, rows / 2.0), 45.0, 1.0)
img_rotada_45 = cv2.warpAffine(
    img_bgr,
    rot_45,
    (cols, rows),
    flags=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=(15, 15, 15),
)
img_rotada_90 = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)

cv2.imwrite(f"{PREFIX}_04_enderezada.jpg", img_enderezada)
cv2.imwrite(f"{PREFIX}_04b_volteada_45_grados.jpg", img_rotada_45)
cv2.imwrite(f"{PREFIX}_04c_volteada_90_grados.jpg", img_rotada_90)

# 4. Recorte del rostro (con padding)
if face_box is not None:
    (x, y, w, h) = face_box
    p = 20
    y1 = max(0, y - p)
    y2 = min(rows, y + h + p)
    x1 = max(0, x - p)
    x2 = min(cols, x + w + p)
    img_recorte = img_enderezada[y1:y2, x1:x2]
else:
    side = min(rows, cols) // 2
    cy, cx = rows // 2, cols // 2
    img_recorte = img_enderezada[cy - side // 2 : cy + side // 2, cx - side // 2 : cx + side // 2]

cv2.imwrite(f"{PREFIX}_05_recorte_rostro.jpg", img_recorte)

# 5. Cuadrícula de redimensionamiento: cubic, lanczos, linear y area
size_grid = (200, 200)
interp_modes = [
    ("cubic", cv2.INTER_CUBIC),
    ("lanczos", cv2.INTER_LANCZOS4),
    ("linear", cv2.INTER_LINEAR),
    ("area", cv2.INTER_AREA),
]

fig, axes = plt.subplots(2, 2, figsize=(8, 8), facecolor="#181818")
for ax, (label, flag) in zip(axes.flat, interp_modes):
    resized = cv2.resize(img_recorte, size_grid, interpolation=flag)
    ax.imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    ax.set_title(label, color="white", fontsize=11)
    ax.axis("off")
plt.tight_layout()
plt.savefig(f"{PREFIX}_06_interpolaciones_grid.jpg", dpi=150, facecolor=fig.get_facecolor())
plt.close(fig)

# 6. Normalización visual contrastada y salida normalizada en .jpg
resized_base = cv2.resize(img_recorte, (160, 160), interpolation=cv2.INTER_AREA)
baja_contraste = np.clip(resized_base.astype(np.float32) * 0.42 + 72.0, 0, 255).astype(np.uint8)
img_normalizada_minmax = cv2.normalize(baja_contraste, None, 0, 255, cv2.NORM_MINMAX)
cv2.imwrite(f"{PREFIX}_07_normalizada_minmax.jpg", img_normalizada_minmax)

cnn_float = resized_base.astype(np.float32) / 255.0
mean = np.mean(cnn_float, axis=(0, 1), keepdims=True)
std = np.std(cnn_float, axis=(0, 1), keepdims=True) + 1e-7
cnn_tensor = (cnn_float - mean) / std
cnn_tensor_jpg = cv2.normalize(cnn_tensor, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
cv2.imwrite(f"{PREFIX}_08_cnn_tensor.jpg", cnn_tensor_jpg)
print("Programa ejecutado por Cepeda Darrell NC 0030")