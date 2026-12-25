# Deteksi Objek Realtime Daun Hijau dan Kering Menggunakan YOLOv8

Proyek Akhir (UAS) Mata Kuliah **Pembelajaran Mesin Lanjut (ECS60233)**  
Departemen Teknik Komputer, Fakultas Teknologi Informasi, Universitas Andalas  
**Dosen Pengampu:** Yoan Purbolingga, S.Tr.T, M.T.

## Anggota Kelompok
| No | Nama | NIM | Fokus Kontribusi |
| :-: | :--- | :---: | :--- |
| 1 | Zaviandra Chalil | 2311511009 | Pelatihan model (YOLOv8n & YOLOv8s), evaluasi metrik, dan analisis teknis |
| 2 | Aulia Digyana Irwan | 2311512001 | Integrasi aplikasi kamera realtime OpenCV, pengujian langsung, dan dokumentasi demo |
| 3 | Nauval Revalino | 2311513041 | Kurasi dataset 400 citra, anotasi Roboflow, dan pembagian split 70:20:10 |

## Ringkasan Proyek
Sistem ini mendeteksi dan membedakan dua kelas objek secara *realtime*, yaitu **`daun_hijau`** (bahan hijau kaya nitrogen) dan **`daun_kering`** (bahan cokelat kaya karbon) untuk mendukung skenario otomasi pemilahan bahan baku pupuk kompos.

- **Dataset:** 400 citra (280 citra sekunder Google Images yang dipilah manual satu per satu + 120 citra primer), dianotasi *bounding box* di Roboflow tanpa augmentasi *offline*, dengan pembagian **70:20:10** (`280 train`, `78 valid`, `42 test`).
- **Pelatihan:** Membandingkan **YOLOv8n** (*baseline*) dan **YOLOv8s** (*alternatif*) masing-masing selama **50 epoch** (`imgsz=640`, `batch=16`) di Google Colab GPU.
- **Model Terpilih:** **YOLOv8n (`best.pt`)** karena unggul di seluruh metrik data uji sekaligus lebih ringan (6,5 MB) dan cepat.

## Hasil Evaluasi (Split `test` — 42 Citra, 44 Objek)
| Model | mAP@0,5 | mAP@0,5:0,95 | Precision | Recall | Latensi Inferensi | Ukuran `best.pt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n (Baseline)** | **0,9948** | **0,8440** | **0,9745** | **0,9748** | **7,8 ms** | **6,5 MB** |
| YOLOv8s (Alternatif) | 0,9676 | 0,8416 | 0,9523 | 0,9446 | 12,7 ms | 22,5 MB |

Pada pengujian kamera *realtime* lokal menggunakan GPU laptop (`conf=0,50`, `iou=0,45`), model YOLOv8n berjalan lancar pada rentang **18,3–50,0 FPS** (rata-rata **31,59 FPS**).

## Struktur Repositori
```text
.
├── DaunTrain.ipynb                  # Notebook pelatihan (50+50 epoch) & evaluasi di Google Colab
├── kameradaun.py                    # Skrip deteksi kamera realtime lokal berbasis OpenCV
├── best.pt                          # Bobot model terbaik (YOLOv8n)
├── data.yaml                        # Konfigurasi kelas dataset (daun_hijau, daun_kering)
├── confusion_matrix.svg             # Confusion matrix data uji (counts)
├── confusion_matrix_normalized.svg  # Confusion matrix data uji (normalized)
├── .gitignore                       # Mengabaikan folder local/ dan berkas sementara
└── README.md                        # Dokumentasi proyek
```

## Cara Menjalankan Aplikasi Kamera Lokal
1. Pasang pustaka yang dibutuhkan:
   ```bash
   pip install ultralytics opencv-python torch torchvision
   ```
2. Pastikan variabel `MODEL_PATH` di dalam `kameradaun.py` mengarah ke lokasi berkas `best.pt` (misalnya `MODEL_PATH = r"best.pt"` jika berada di folder yang sama).
3. Jalankan skrip:
   ```bash
   python kameradaun.py
   ```
4. Tekan tombol **`q`** pada jendela kamera untuk berhenti dan melihat ringkasan rata-rata FPS di terminal.

## Sumber & Lisensi
- Model *pretrained* `yolov8n.pt` dan `yolov8s.pt` berasal dari [Ultralytics YOLO](https://docs.ultralytics.com) (lisensi AGPL-3.0).
- Integrasi kamera menggunakan [OpenCV](https://docs.opencv.org) dan PyTorch.
