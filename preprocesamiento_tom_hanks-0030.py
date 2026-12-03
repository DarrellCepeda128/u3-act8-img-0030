import math
import cv2
import numpy as np
# Cepeda Darrell NC 0030    Fecha 2/12/2026
# Elemento #10 del archivo u3-p9-proc-img-0777 tu imagen no lista.md
ITEM_NUMBER = 10
SUBJECT_NAME = "Tom Hanks"
INPUT_IMAGE_PATH = "tom_hanks.jpg"
OUTPUT_PREFIX = f"item_{ITEM_NUMBER:02d}_tom_hanks"

# 1. Carga de imágenes (color BGR y escala de grises)
img_color = cv2.imread(INPUT_IMAGE_PATH, cv2.IMREAD_COLOR)
img_gray = cv2.imread(INPUT_IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

if img_color is None or img_gray is None:
    raise FileNotFoundError(
        f"No se pudo cargar '{INPUT_IMAGE_PATH}' para el sujeto #{ITEM_NUMBER}: {SUBJECT_NAME}."
    )

# Dimensiones (alto, ancho, canales) y canales individuales B, G, R
print("Forma color (alto, ancho, canales):", img_color.shape)
print("Forma gris (alto, ancho):", img_gray.shape)
canal_azul = img_color[:, :, 0]
canal_verde = img_color[:, :, 1]
canal_rojo = img_color[:, :, 2]
_ = (canal_azul, canal_verde, canal_rojo)

# 2. Detección de rostro y ojos (Haar Cascades)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eyes_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

faces_detected = face_cascade.detectMultiScale(
    img_gray, scaleFactor=1.1, minNeighbors=5
)

img_vis = img_color.copy()
img_rotated = img_color.copy()

if len(faces_detected) > 0:
    (x, y, w, h) = faces_detected[0]
    cv2.rectangle(img_vis, (x, y), (x + w, y + h), (0, 255, 0), 2)

    roi_gray = img_gray[y : y + h, x : x + w]
    eyes = eyes_cascade.detectMultiScale(roi_gray)

    eye_centers = []
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(
            img_vis,
            (x + ex, y + ey),
            (x + ex + ew, y + ey + eh),
            (255, 255, 255),
            2,
        )
        cx = x + ex + ew / 2.0
        cy = y + ey + eh / 2.0
        eye_centers.append((cx, cy))

    # 3. Enderezar la imagen usando el ángulo entre dos ojos detectados
    if len(eye_centers) >= 2:
        eye_centers.sort(key=lambda pt: pt[0])
        (x1, y1), (x2, y2) = eye_centers[0], eye_centers[1]
        angle_deg = math.degrees(math.atan2(y2 - y1, x2 - x1))
        rows, cols = img_color.shape[:2]
        rot_matrix = cv2.getRotationMatrix2D((cols / 2.0, rows / 2.0), angle_deg, 1.0)
        img_rotated = cv2.warpAffine(img_color, rot_matrix, (cols, rows))

    # 4. Recorte del rostro con relleno (padding p)
    p = 20
    y1_crop = max(0, y - p + 1)
    y2_crop = min(img_rotated.shape[0], y + h + p)
    x1_crop = max(0, x - p + 1)
    x2_crop = min(img_rotated.shape[1], x + w + p)
    face_crop = img_rotated[y1_crop:y2_crop, x1_crop:x2_crop]
else:
    face_crop = img_rotated

# 5. Redimensionamiento de imágenes
target_size = (224, 224)
resized_linear = cv2.resize(face_crop, target_size, interpolation=cv2.INTER_LINEAR)
resized_area = cv2.resize(face_crop, target_size, interpolation=cv2.INTER_AREA)
resized_cubic = cv2.resize(face_crop, target_size, interpolation=cv2.INTER_CUBIC)

# 6. Normalización visual (MINMAX) y normalización por canal para CNN
norm_visual = np.zeros_like(resized_area)
norm_visual = cv2.normalize(resized_area, norm_visual, 0, 255, cv2.NORM_MINMAX)

# Normalización estándar por canal (media y desviación estándar) para red neuronal
cnn_ready = resized_area.astype(np.float32) / 255.0
mean = np.mean(cnn_ready, axis=(0, 1), keepdims=True)
std = np.std(cnn_ready, axis=(0, 1), keepdims=True) + 1e-7
cnn_normalized = (cnn_ready - mean) / std

# Guardar salidas intermedias y finales
cv2.imwrite(f"{OUTPUT_PREFIX}_deteccion.jpg", img_vis)
cv2.imwrite(f"{OUTPUT_PREFIX}_recorte.jpg", face_crop)
cv2.imwrite(f"{OUTPUT_PREFIX}_redimensionada.jpg", resized_area)
cv2.imwrite(f"{OUTPUT_PREFIX}_normalizada_minmax.jpg", norm_visual)
np.save(f"{OUTPUT_PREFIX}_cnn_tensor.npy", cnn_normalized)
print("Programa ejecutado por Cepeda Darrell NC 0030")