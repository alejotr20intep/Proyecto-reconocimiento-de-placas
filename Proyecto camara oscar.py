import cv2 
import sqlite3
from datetime import datetime
import easyocr
print("Proyecto de programacion")



camara = cv2.VideoCapture(0)
lector = easyocr.Reader(["es"])
if not camara.isOpened():
    print("no se pudo abrir la camara")

bd = sqlite3.connect("registro_vehiculos.db")

cur = bd.cursor()

bd.execute("""
    CREATE TABLE IF NOT EXISTS numeroPlacas(
           placa TEXT,
           hora TEXT,
           fecha TEXT
           )
""")

placa = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_russian_plate_number.xml")

while True:
    ret, frame = camara.read()

    if not ret:
        print("No se pudo detectar la toma de fotos simultanea")
        break

    color = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    placas = placa.detectMultiScale(color, scaleFactor= 1.3, minNeighbors = 6, minSize = (40,40) )

    for (x,y,w,h) in placas:
        cv2.rectangle(frame, (x,y), (x+w , y+h), (255,0,0),3)
        roi = frame[y:y+h, x:x+w]

        
        resultados = lector.readtext(roi)

        for res in resultados:
            textoPlaca = res[1].replace(" ", "").upper()   

            if len(textoPlaca) == 6:
              cv2.putText(frame, textoPlaca, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        fecha = datetime.now().strftime("%Y-%m-%d ")
        hora = datetime.now().strftime("%H:%M:%S")
        cur.execute("INSERT INTO numeroPlacas (placa, fecha, hora) VALUES(?,?,?)", (textoPlaca,hora,fecha))

    bd.commit()

    cv2.imshow("ventana ensayo", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

camara.release()
cv2.destroyAllWindows()      
bd.close()
    

    

