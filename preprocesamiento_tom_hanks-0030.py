import cv2
import numpy as np
import os

# ==========================================
# Configuración para el personaje #10: Tom Hanks
# ==========================================
PERSONAJE = "Tom Hanks"
RUTA_IMAGEN_ENTRADA = "tom_hanks.jpg"
DIRECTORIO_SALIDA = "salida_tom_hanks"
TAMANO_OBJETIVO = (224, 224)  # Estándar para arquitecturas como VGGFace, ResNet, MobileNet

os.makedirs(DIRECTORIO_SALIDA, exist_ok=True)

# 1. Cargar el clasificador preentrenado de rostros (Haar Cascade)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# 2. Leer la imagen original de Tom Hanks
imagen = cv2.imread(RUTA_IMAGEN_ENTRADA)
if imagen is None:
    raise FileNotFoundError(
        f"No se encontró la imagen '{RUTA_IMAGEN_ENTRADA}'. "
        f"Coloca una foto de {PERSONAJE} en el directorio del proyecto."
    )

# 3. Conversión a escala de grises para detección y reducción de canales
gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
cv2.imwrite(f"{DIRECTORIO_SALIDA}/01_escala_grises.jpg", gris)

# 4. Detección de rostro(s)
rostros = face_cascade.detectMultiScale(
    gris,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

print(f"Rostros detectados para {PERSONAJE}: {len(rostros)}")

imagen_con_caja = imagen.copy()

for idx, (x, y, w, h) in enumerate(rostros):
    # Dibujar rectángulo delimitador (Bounding Box)
    cv2.rectangle(imagen_con_caja, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imwrite(f"{DIRECTORIO_SALIDA}/02_deteccion_rostro.jpg", imagen_con_caja)

    # 5. Recorte del rostro (ROI - Region of Interest)
    rostro_recortado = gris[y:y + h, x:x + w]
    cv2.imwrite(f"{DIRECTORIO_SALIDA}/03_rostro_recortado_{idx}.jpg", rostro_recortado)

    # 6. Ecualización de histograma (mejora contraste ante cambios de iluminación)
    rostro_ecualizado = cv2.equalizeHist(rostro_recortado)
    cv2.imwrite(f"{DIRECTORIO_SALIDA}/04_rostro_ecualizado_{idx}.jpg", rostro_ecualizado)

    # 7. Redimensionamiento a dimensiones fijas de entrada de la red neuronal
    rostro_redimensionado = cv2.resize(
        rostro_ecualizado, TAMANO_OBJETIVO, interpolation=cv2.INTER_AREA
    )
    cv2.imwrite(f"{DIRECTORIO_SALIDA}/05_rostro_redimensionado_{idx}.jpg", rostro_redimensionado)

    # 8. Normalización de píxeles [0, 1] y expansión de dimensiones para tensor (Batch, Alto, Ancho, Canales)
    tensor_normalizado = rostro_redimensionado.astype("float32") / 255.0
    tensor_entrada = np.expand_dims(tensor_normalizado, axis=(0, -1))

    print(f"Forma del tensor final listo para la red neuronal: {tensor_entrada.shape}")
    print(f"Rango de valores: min={tensor_entrada.min():.2f}, max={tensor_entrada.max():.2f}")