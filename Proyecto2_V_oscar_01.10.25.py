import numpy as np 
import cv2 
from datetime import datetime 
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract"

#Esto permite tener una intensidad del color amarillo 
amarillo_bajo = np.array([20, 100, 100])# 20(Es el tono), 100(Sasturacion), 100(brillo) 
amarillo_alto = np.array([30, 255, 255])# 30 (tono), saturacion maxima, brillo al maximo 

#Lo si siguiente es crear el lector, osea que es lo que se va a mostar en la ventana
videoCamara = cv2.VideoCapture(0) # El 0 representa la camara por defecto y si quiero que busque mas pongo entre el 1 al 2 

 #luego ponemos el RGB para que los colores no los detecte y solo aparezcan el blanco, grises y negro
while True:
    
    #Leera todo lo que se proyecte en la camara y los volvera en fragmetos de imagen
    ret,frame = videoCamara.read()
    #Lo que hara es tomar los colores de la imagen(RGB) y los convertira a (HSV) para tener valores de tono, saturacion y brillo
    color = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    #Lo siguiente que hacemos es que ponemos un rango para que detecte el color que necesitamos 
    amarillo = cv2.inRange(color,amarillo_bajo,amarillo_alto)

    
    #Lo que hace esta linea es que va a tomar los bordes del objeto encontrado de colo amarillo 
    contornos,_ = cv2.findContours(amarillo, cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

    
    if contornos:
        # lo que hace la siguiente linea es tomar los contornos del objeto mas grande y manda
        contorno_grande = max(contornos,key = cv2.contourArea )
        x,y,w,h = cv2.boundingRect(contorno_grande)
        cv2.rectangle(frame,(x,y),(x+w,y+h), (0,255,255),2)
        
        #Esto lo que hace es el recorte de la placa
        recorte = frame[y:y+h,x:x+w]
        
        #luego toma el recorte y lo vuelve a una escala de grises
        gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)

        brillo = cv2.equalizeHist(gris)
    # luego lo que hace es que esa escala de grises los volvera en numeros binarios donde negro(0) y blanco(1)
        _,binaria= cv2.threshold(brillo, 0,255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        #Invierte los colores de negro (1) y blaco(0)
        binaria2 = cv2.bitwise_not(binaria)
    
    #Despues de eso lo que hace es que con los numeros 1 los toma y los convierte a un tipo String 
        texto = pytesseract.image_to_string(binaria2, lang ="eng").strip()
    
    #Luego lo que hace es que si el texto que entra es menor a 6 caracteres y si no tiene espacio al inicio y al final
    #entrara y mostrara los caracteres de la placa
    if len(texto) <= 6 and texto != "":
        print("texto encontrado: " + texto)


    cv2.imshow("ensayo",frame)
    cv2.imshow("Blanco y negro",amarillo)

    if cv2.waitKey(1) & 0xFF == ord("x"):
        break

videoCamara.release()
cv2.destroyAllWindows
