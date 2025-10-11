import cv2
import easyocr
import sqlite3
import threading
import queue
from datetime import datetime

# ------------------------
# Configuración
# ------------------------
reader = easyocr.Reader(['en'], gpu=False)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# DB
conn = sqlite3.connect("vehiculos.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute('''
CREATE TABLE IF NOT EXISTS registros (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    placa TEXT,
    hora_entrada TEXT
)
''')

# Colas y eventos
frame_queue = queue.Queue(maxsize=10)
result_queue = queue.Queue()
stop_event = threading.Event()

# Estado global
tracker = None
placa_actual = None
tracker_lock = threading.Lock()  # sincronizar acceso al tracker

# ------------------------
# Hilo: OCR
# ------------------------
def ocr_worker():
    global tracker, placa_actual
    while not stop_event.is_set():
        if tracker is not None:
            continue  # si ya hay un tracker, no hacer OCR

        try:
            frame = frame_queue.get(timeout=1)
        except queue.Empty:
            continue

        results = reader.readtext(frame)
        for (bbox, text, prob) in results:
            if len(text) >= 5 and prob > 0.5:
                # Calcular bounding box
                (tl, tr, br, bl) = bbox
                x_min = int(min(tl[0], bl[0]))
                y_min = int(min(tl[1], tr[1]))
                x_max = int(max(tr[0], br[0]))
                y_max = int(max(bl[1], br[1]))
                w = x_max - x_min
                h = y_max - y_min

                # Inicializar tracker
                with tracker_lock:
                    try:
                        tracker = cv2.legacy.TrackerCSRT_create()
                    except AttributeError:
                        tracker = cv2.TrackerCSRT_create()
                    tracker.init(frame, (x_min, y_min, w, h))
                    placa_actual = text

                # Guardar en DB solo al detectar
                hora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                result_queue.put((placa_actual, hora))
                break

        frame_queue.task_done()

# ------------------------
# Hilo: DB
# ------------------------
def db_worker():
    while not stop_event.is_set():
        try:
            text, hora = result_queue.get(timeout=1)
        except queue.Empty:
            continue
        print(f"[DB] Placa detectada: {text} - Hora: {hora}")
        cursor.execute("INSERT INTO registros (placa, hora_entrada) VALUES (?, ?)", (text, hora))
        conn.commit()
        result_queue.task_done()

# ------------------------
# Lanzar hilos
# ------------------------
threading.Thread(target=ocr_worker, daemon=True).start()
threading.Thread(target=db_worker, daemon=True).start()

# ------------------------
# Hilo principal: captura + tracking
# ------------------------
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Mandar un frame al OCR cada 5 frames si no hay tracker
    if frame_count % 5 == 0 and tracker is None:
        if not frame_queue.full():
            frame_queue.put(frame.copy())

    # Actualizar tracker si existe
    if tracker is not None:
        with tracker_lock:
            success, box = tracker.update(frame)
        if success:
            (x, y, w, h) = [int(v) for v in box]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, placa_actual, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            # Si se pierde el objeto, reiniciar para que OCR vuelva a trabajar
            with tracker_lock:
                tracker = None
                placa_actual = None

    cv2.imshow("Camara", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        stop_event.set()
        break

cap.release()
conn.close()
cv2.destroyAllWindows()
