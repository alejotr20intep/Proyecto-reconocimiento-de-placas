import numpy as np 
import cv2 
from datetime import datetime 
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract"

#Esto permite tener una intensidad del color amarillo 
amarillo_bajo = np.array([20, 100, 100]) # 20 (tono), 100 (saturación), 100 (brillo) 
amarillo_alto = np.array([30, 255, 255]) # 30 (tono), saturación máxima, brillo máximo 

# Crear lector de video (0 = cámara por defecto)
videoCamara = cv2.VideoCapture(0)  

while True:
    # Leer frame de la cámara
    ret, frame = videoCamara.read()
    if not ret:
        break

    # Convertir de BGR a HSV
    color = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Detectar rango de color amarillo
    amarillo = cv2.inRange(color, amarillo_bajo, amarillo_alto)

    # Buscar contornos en la máscara
    contornos, _ = cv2.findContours(amarillo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contornos:
        # Tomar el contorno más grande
        contorno_grande = max(contornos, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contorno_grande)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)

        # Recorte de la placa
        recorte = frame[y:y+h, x:x+w]

        # Escala de grises
        gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)

        # Mejorar brillo/contraste
        brillo = cv2.equalizeHist(gris)

        # Binarización
        _, binaria = cv2.threshold(brillo, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Invertir colores
        binaria2 = cv2.bitwise_not(binaria)

        # OCR con Tesseract
        texto = pytesseract.image_to_string(binaria2, lang="eng").strip()

        # Verificar longitud y que no esté vacío
        if len(texto) <= 6 and texto != "":
            print("Texto encontrado: " + texto)

    # Mostrar resultados
    cv2.imshow("Video", frame)
    cv2.imshow("Detección Amarillo", amarillo)

    # Salir con tecla "x"
    if cv2.waitKey(1) & 0xFF == ord("x"):
        break

videoCamara.release()
cv2.destroyAllWindows()
