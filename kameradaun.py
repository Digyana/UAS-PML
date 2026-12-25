import time
import cv2
import torch
from ultralytics import YOLO

# ==================== KONFIGURASI ====================
# Ganti path ini ke lokasi best.pt hasil ekstrak dari Colab
# Uji satu per satu: pertama yolov8n, lalu yolov8s untuk catat FPS keduanya
MODEL_PATH = r"C:\Users\USER\Downloads\hasil_daun\baseline_yolov8n\weights\best.pt"

# Sumber video: 0 = webcam laptop/PC, atau ganti ke path video misal r"uji_daun.mp4"
SOURCE = 0

# Ambang deteksi (atur saat uji lapangan agar tidak banyak false positive / kedip)
CONF_THRES = 0.50
IOU_THRES = 0.45
IMG_SIZE = 640
# =====================================================

device = 0 if torch.cuda.is_available() else "cpu"
print(f"Memuat model : {MODEL_PATH}")
print(f"Perangkat    : {torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(SOURCE)

if not cap.isOpened():
    raise RuntimeError(f"Gagal membuka kamera/video: {SOURCE}")

fps_history = []
prev_time = time.perf_counter()

print("Sistem realtime berjalan. Tekan 'q' pada jendela kamera untuk berhenti.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Stream berakhir atau frame gagal dibaca.")
        break

    # Inferensi YOLO
    results = model.predict(
        source=frame,
        conf=CONF_THRES,
        iou=IOU_THRES,
        imgsz=IMG_SIZE,
        device=device,
        verbose=False
    )

    # Gambar bounding box, label, dan confidence score otomatis
    annotated_frame = results[0].plot()

    # Hitung FPS realtime
    curr_time = time.perf_counter()
    fps = 1.0 / max(curr_time - prev_time, 1e-6)
    prev_time = curr_time
    fps_history.append(fps)

    # Tampilkan info FPS & threshold di pojok kiri atas
    cv2.rectangle(annotated_frame, (10, 10), (310, 75), (0, 0, 0), -1)
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f} ({'GPU' if device == 0 else 'CPU'})",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )
    cv2.putText(
        annotated_frame,
        f"conf={CONF_THRES} | iou={IOU_THRES}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    cv2.imshow("Deteksi Daun Hijau & Kering (Tekan 'q' untuk keluar)", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

if fps_history:
    avg_fps = sum(fps_history) / len(fps_history)
    print(f"\n================ RINGKASAN PENGUJIAN ================")
    print(f"Model         : {MODEL_PATH}")
    print(f"Total Frame   : {len(fps_history)}")
    print(f"Rata-rata FPS : {avg_fps:.2f} FPS")