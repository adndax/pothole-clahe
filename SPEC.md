# SPEC: Improving YOLO Performance for Pothole Detection in Low-Light Images Using CLAHE

## 1. Pertanyaan riset
- RQ1: Apakah CLAHE sebagai preprocessing meningkatkan mAP YOLO pada citra pothole malam hari yang nyata?
- RQ2: Bagaimana manfaat CLAHE berubah terhadap tingkat kegelapan citra (diuji dengan low-light sintetis yang terkontrol)?
- RQ3: Apakah CLAHE lebih baik daripada enhancement sederhana, yaitu histogram equalization global dan gamma correction?
- RQ4: Berapa overhead waktu yang ditambahkan CLAHE pada pipeline inferensi?

Hipotesis: CLAHE meningkatkan recall pada citra gelap karena kontras lokal tepi lubang menjadi lebih jelas, tetapi bisa menaikkan false positive di area yang terkena lampu kendaraan atau jalan basah karena noise ikut diperkuat.

Sistem yang dibangun:
- Input: satu foto jalan (RGB, ukuran bebas), biasanya kondisi malam atau low-light.
- Proses: preprocessing (raw atau CLAHE), lalu deteksi dengan YOLO11n.
- Output: foto dengan bounding box di setiap lubang jalan, skor confidence, jumlah lubang terdeteksi, dan waktu proses.

## 2. Dataset
| ID | Dataset | Isi | Peran |
|---|---|---|---|
| D1b | Pothole At Night (Roboflow), https://universe.roboflow.com/laura-hjwf7/pothole-at-night | 3.685 citra 640×640 (stretch), 1 kelas `pothole`, CC BY 4.0, tanpa augmentasi | Dataset malam utama (RQ1, RQ3, RQ4) |
| D2 | Roboflow Pothole, https://public.roboflow.com/object-detection/pothole | 665 citra siang, export format YOLO11 | Basis low-light sintetis (RQ2) |
| D1 | Night Potholes YOLOv8 format (Kaggle), https://www.kaggle.com/datasets/tavishisharma09/night-potholes-yolov8-format | 1.445 citra hasil augmentasi 5× dari sekitar 289 citra sumber (flip, rotasi, brightness ±25%), 2 kelas | Tidak dipakai |
| D3 | Multi-Weather Pothole Detection (MWPD), https://data.mendeley.com/datasets/s5hx9n2jc3/2 | Siang, senja, malam, cuaca normal dan hujan, CC BY 4.0 | Cadangan atau uji generalisasi |

Alasan pemilihan dataset, sebutkan di laporan:
- Nighttime Pothole Dataset (NPD) dari paper Ling dkk. (2024) tidak dipakai karena repo dan link unduhnya sudah tidak bisa diakses.
- D1 tidak dipakai karena 1.445 citranya adalah 5 versi augmentasi dari sekitar 289 citra sumber. Augmentasinya termasuk perubahan brightness dan exposure (yang mengacaukan kondisi low-light) serta rotasi dan flip (yang membuat varian satu citra sumber sulit dikelompokkan sehingga bocor ke test).

Persiapan D1b (`src/data/prepare_night.py`), dengan semua parameter di `night_preparation` pada `configs/experiments.yaml`. Dataset mentah ada di `backend/data/raw/npd/`.
1. Hitung ulang jumlah citra, label, dan box dari file yang diunduh, lalu laporkan. Hasil pemeriksaan 2026-12-08: 3.685 citra, 6.979 box, 0 label rusak, 0 citra tanpa label.
2. Filter low-light: buang citra dengan rata-rata luminance (grayscale) > 90. Sekitar 25% citra D1b adalah foto siang atau senja terang. Ambang 90 dipilih dari inspeksi visual: rentang 75–90 masih foto malam dengan flash, sedangkan 90–105 sudah campuran siang dan malam. Kesalahan klasifikasi di sekitar ambang dicatat sebagai keterbatasan.
3. Hapus label yang rusak (koordinat di luar [0, 1], lebar atau tinggi 0) dan citra tanpa file label; catat jumlahnya.
4. Split resmi Roboflow tidak dipakai karena bocor: 132 dari 372 citra test punya kembaran phash ≤ 8 di train atau valid (frame video). Buat split ulang 70/15/15 dengan seed tetap, dikelompokkan berdasarkan perceptual hash (`imagehash.phash`, jarak Hamming ≤ 8 dianggap satu grup, lewat union-find), supaya frame yang hampir identik tidak terpisah ke train dan test. Simpan daftar file per split, asal setiap citra, luminance, dan laporan jumlahnya ke `data/interim/night/splits.json`.
5. Salin 6 citra test (tersebar merata dari yang paling gelap sampai paling terang) ke `api/examples/` untuk web demo.

Layout target setelah persiapan:
```
<data_root>/night/images/{train,val,test}/*.jpg
<data_root>/night/labels/{train,val,test}/*.txt
<data_root>/day/images/{train,val,test}/*.jpg
<data_root>/day/labels/{train,val,test}/*.txt
```
`<data_root>` dibaca dari environment variable `POTHOLE_DATA_ROOT`, default `data/interim` (relatif terhadap `backend/`). Dataset mentah ditaruh pengguna di `backend/data/raw/npd/` (D1b) dan `backend/data/raw/day/` (D2).

Acuan kewajaran hasil (dataset berbeda, jadi hanya pembanding kasar): proyek publik RTYROCKERS/D_TEAM_12 memakai D1 dengan split serupa dan mendapat mAP@0.5 sekitar 0,60 untuk YOLO11m yang dilatih di data malam nyata, dan menyimpulkan bahwa data malam sintetis tidak bisa menggantikan data malam nyata. Angka itu hanya pembanding kasar karena model dan split-nya berbeda.

Persiapan D2 (`src/data/convert.py`): export Roboflow sudah format YOLO dengan split resmi 70/20/10 (`train`, `valid`, `test`). Split itu dipakai apa adanya; `valid` diganti nama menjadi `val`, citra disalin tanpa re-encode, dan box rusak dibuang serta dicatat seperti langkah 3 di atas. Pemeriksaan phash menunjukkan tidak ada kembaran lintas split di D2.

## 3. Varian preprocessing
Semua varian diimplementasikan di `src/preprocess.py` sebagai fungsi `np.ndarray (BGR uint8) -> np.ndarray (BGR uint8)` dengan ukuran sama.
- `raw`: tanpa perubahan.
- `clahe`: BGR ke LAB, `cv2.createCLAHE(clipLimit, tileGridSize)` pada channel L, lalu kembali ke BGR.
- `he`: `cv2.equalizeHist` pada channel L.
- `gamma`: gamma correction adaptif pada channel V (HSV), dengan `gamma = log(0.5) / log(mean_V / 255)`, dibatasi ke rentang [0.3, 1.0].

Tuning CLAHE: kandidat `(clipLimit, tile)` = (1.0, 8), (2.0, 8), (3.0, 8), (4.0, 8), (2.0, 4), (2.0, 16). Untuk tiap kandidat, latih YOLO11n 30 epoch seed 0 di train D1b, ukur mAP@0.5:0.95 di val D1b, pilih yang terbaik. Simpan hasilnya di `results/clahe_tuning.csv` dan tulis kandidat terpilih ke `configs/experiments.yaml`.

## 4. Low-light sintetis (untuk D2)
Fungsi `darken(img, gamma, beta, sigma, seed)`: `I = (img/255) ** gamma * beta * 255`, ditambah Gaussian noise dengan simpangan baku `sigma`, lalu clip ke [0, 255] dan cast ke uint8. Seed noise tetap agar hasilnya reproducible.

| Level | gamma | beta | sigma |
|---|---|---|---|
| L1 | 1.5 | 0.60 | 2 |
| L2 | 2.0 | 0.45 | 4 |
| L3 | 2.5 | 0.30 | 6 |
| L4 | 3.0 | 0.20 | 8 |

Simpan rata-rata brightness tiap level ke `results/darkness_levels.csv`. Hanya split test D2 yang digelapkan.

## 5. Eksperimen
Real low-light (D1b):
| ID | Train | Test | Tujuan |
|---|---|---|---|
| E1 | raw | raw | Baseline |
| E2 | model E1 | clahe | CLAHE hanya saat inferensi, tanpa retrain |
| E3 | clahe | clahe | Metode yang diusulkan |
| E4 | he | he | Pembanding RQ3 |
| E5 | gamma | gamma | Pembanding RQ3 |

Low-light sintetis (D2):
| ID | Train | Test | Tujuan |
|---|---|---|---|
| S1 | raw siang | L1–L4 raw | Penurunan performa akibat gelap |
| S2 | model S1 | L1–L4 + clahe | CLAHE saat inferensi |
| S3 | clahe siang | L1–L4 + clahe | CLAHE konsisten train dan test |

E2 dan S2 tidak melatih model baru; keduanya memakai bobot E1 dan S1.

Setup training yang sama untuk semua eksperimen: YOLO11n pretrained COCO, `imgsz=640`, `epochs=100`, `patience=20`, `batch=16`, augmentasi default Ultralytics yang sama persis, seed {0, 1, 2}. Laporkan mean ± std.

## 6. Komputasi di Kaggle
Kuota GPU Kaggle gratis sekitar 30 jam per minggu dan satu sesi maksimal 12 jam. Urutan prioritas run, dari yang wajib:
1. Tuning CLAHE (6 run × 30 epoch).
2. E1 dan E3, seed 0.
3. S1 dan S3, seed 0.
4. E4 dan E5, seed 0.
5. E1 dan E3, seed 1 dan 2.

Kalau kuota tidak cukup, eksperimen yang hanya 1 seed ditulis sebagai batasan di laporan.

Alur kerja (tanpa GitHub; semua lewat Kaggle CLI dengan token di `~/.kaggle/kaggle.json`):
1. Kode dikembangkan dan diuji di laptop (CPU).
2. `backend/scripts/kaggle_push.sh "<daftar langkah>"` mengunggah `backend/` (kode, `configs/`, `data/interim/night`, `data/interim/day`, dan `results/` dari sesi sebelumnya; tanpa CLAUDE.md, PROMPTS.md, `.claude/`, `.venv/`, dan data mentah) sebagai Kaggle Dataset privat `<username>/pothole-clahe`, lalu mem-push `notebooks/kaggle_train.ipynb` sebagai notebook privat dengan GPU dan internet aktif. Notebook langsung berjalan.
3. Notebook menyalin kode ke `/kaggle/working`, set `POTHOLE_DATA_ROOT` ke data di input, menjalankan `scripts/run_all.sh` dengan daftar langkah tadi, lalu mengemas `results/` dan `configs/experiments.yaml` ke `/kaggle/working/outputs.zip`.
4. `run_all.sh` idempotent: run yang sudah punya `metrics.json` dilewati, dan run yang terpotong dilanjutkan dari `last.pt`.
5. `backend/scripts/kaggle_pull.sh` mengunduh `outputs.zip` dan mengekstraknya ke `backend/`. Push sesi berikutnya otomatis membawa hasil ini, sehingga tidak ada run yang diulang. Setelah semua selesai, salin bobot E1 dan E3 seed 0 ke `backend/models/e1_raw.pt` dan `backend/models/e3_clahe.pt`.

## 7. Metrik dan analisis
- Deteksi: mAP@0.5, mAP@0.5:0.95, precision, recall, F1 di test set, diambil dari `model.val(split="test")`.
- Waktu: rata-rata ms per citra untuk preprocessing dan inferensi secara terpisah, dengan 10 citra warm-up dibuang. Ukur di GPU Kaggle dan di CPU laptop, karena backend web berjalan di CPU.
- Kualitas citra sebelum dan sesudah enhancement: mean brightness, RMS contrast, entropi Shannon, rata-rata per split test.
- Grafik: bar chart mAP E1–E5; line chart mAP terhadap level kegelapan untuk S1–S3; grid kualitatif 6 citra test (raw vs CLAHE, dengan bounding box prediksi dan ground truth), termasuk minimal 2 kasus gagal.
- Perbandingan E1 vs E3: selisih mAP per seed, ditambah bootstrap confidence interval 95% atas citra test (1.000 resample) untuk selisih mAP@0.5.

## 8. Web demo
Aplikasi web dua bagian, sama seperti pola malaria-detection: backend FastAPI di `backend/api/` yang menjalankan preprocessing dan YOLO di CPU, dan frontend React di `frontend/` yang hanya menampilkan. Frontend memanggil backend lewat `frontend/src/api.ts` (base URL dari `VITE_API_URL`, default kosong sehingga memakai proxy Vite `/api` ke port 8000 saat development); backend mengizinkan CORS dari `http://localhost:5173`. Stack dan struktur frontend mengikuti proyek malaria-detection milik pengguna; kalau tidak tersedia, pakai React + Vite + TypeScript + Tailwind.

### 8.1 API
- `GET /api/health`: status model (E1 dan E3 sudah dimuat atau belum) dan parameter CLAHE default.
- `GET /api/summary`: mAP@0.5 dan mAP@0.5:0.95 E1 vs E3 (mean ± std) dari `results/summary.csv`.
- `GET /api/examples`: daftar 6 contoh citra test D1b dari `backend/api/examples/`, beserta URL-nya.
- `POST /api/detect` (multipart): `file`, `mode` (`compare` atau `single`), `model` (`e1` atau `e3`, hanya untuk `single`), `use_clahe` (bool, hanya untuk `single`), `conf` (0.10–0.90, default 0.25), `clip_limit` (1.0–5.0), `tile` (4, 8, atau 16).
- Respons `/api/detect`: `width`, `height`, dan `results` berisi satu (single) atau dua (compare) objek dengan `label`, `model`, `preprocess`, `image` (JPEG base64 dari citra setelah preprocessing), `detections` (list `{id, box: [x1, y1, x2, y2], confidence}`), `count`, `timing_ms` (`preprocess`, `inference`), dan `histogram` (`before`, `after`, masing-masing 64 bin luminance).

Aturan backend:
- Model dimuat sekali saat aplikasi start, bukan setiap request.
- Preprocessing dan deteksi memanggil `src/inference.py`; logikanya tidak ditulis ulang di `backend/api/`.
- Foto diperkecil sehingga sisi terpanjangnya maks 1280 px sebelum diproses. Koordinat box mengacu ke ukuran setelah resize.
- Validasi input: hanya jpg/png/webp, maks 10 MB. Error dikembalikan sebagai JSON `{detail}` dengan status 4xx, bukan stack trace.
- Jika file bobot di `backend/models/` belum ada, `/api/health` melaporkannya dan `/api/detect` membalas 503 dengan pesan jelas.
- Di mode produksi, FastAPI juga menyajikan hasil build frontend (`frontend/dist`) sehingga cukup satu server.

### 8.2 Tampilan frontend
Halaman tunggal dengan urutan dari atas ke bawah:
1. Header: judul "Deteksi Lubang Jalan Low-Light" dan satu kalimat penjelasan.
2. Kartu ringkasan hasil riset: dua angka besar mAP@0.5 baseline vs CLAHE, beserta selisihnya, dari `/api/summary`.
3. Area input: dropzone upload (klik atau drag-and-drop) dan deretan 6 thumbnail contoh di bawahnya.
4. Panel kontrol satu baris: toggle mode (Bandingkan / Satu model), slider confidence, dan tombol "Pengaturan CLAHE" yang membuka popover berisi slider clipLimit dan pilihan tile. Pada mode Satu model, muncul pilihan model dan toggle CLAHE.
5. Hasil: pada mode Bandingkan, dua kartu berdampingan ("Tanpa CLAHE · Model baseline" dan "Dengan CLAHE · Model CLAHE"). Setiap kartu berisi gambar dengan bounding box sebagai overlay SVG, badge jumlah lubang, waktu proses, dan tabel deteksi yang bisa dibuka-tutup. Hover pada baris tabel menyorot box yang sesuai di gambar, dan sebaliknya.
6. Histogram luminance sebelum dan sesudah CLAHE dalam satu grafik garis kecil.

Prinsip tampilan clean (wajib):
- Latar putih atau abu-abu sangat terang, satu warna aksen (biru) untuk tombol, toggle aktif, dan bounding box. Warna lain hanya abu-abu netral. Jika malaria-detection punya palet sendiri, pakai paletnya.
- Tanpa gradien, tanpa emoji, tanpa ilustrasi dekoratif, tanpa bayangan tebal. Kartu cukup pakai border tipis abu-abu dan sudut membulat kecil.
- Satu font sans-serif (Inter atau font sistem), maksimal dua ketebalan (regular dan semibold). Hierarki dibuat lewat ukuran dan warna teks, bukan banyak warna.
- Whitespace lega dengan skala spasi konsisten (kelipatan 4 px). Lebar konten maks sekitar 1200 px dan berada di tengah.
- Label bounding box ringkas: hanya confidence, misalnya "0.82", dengan teks putih di atas latar aksen.
- Semua teks UI dalam bahasa Indonesia, singkat, tanpa jargon yang tidak perlu.
- Responsif: di layar di bawah 768 px, dua kartu hasil bertumpuk vertikal dan panel kontrol membungkus ke beberapa baris.
- State lengkap: kondisi awal (belum ada foto) menampilkan petunjuk singkat; saat memproses ada skeleton atau spinner di kartu hasil dan tombol nonaktif; error tampil sebagai pesan satu baris di bawah area input; nol deteksi tampil sebagai "Tidak ada lubang terdeteksi", bukan kartu kosong.
- Aksesibilitas dasar: kontras teks cukup, semua kontrol bisa dipakai dengan keyboard, gambar punya alt text.

### 8.3 Deploy
Siap di-deploy ke Hugging Face Spaces dengan SDK Docker (CPU gratis): `Dockerfile` multi-stage di root repo (build `frontend/` dengan Node, lalu image Python yang menyalin `backend/`, menjalankan `uvicorn api.main:app` di port 7860, dan menyajikan `frontend/dist`), plus `README.md` di root dengan header metadata Spaces. Bobot YOLO11n sekitar 5–6 MB sehingga bisa ikut di repo.

## 9. Struktur proyek
Root repo hanya berisi dua folder kode, `backend/` dan `frontend/`, mengikuti pola malaria-detection. Semua path Python di dokumen ini relatif terhadap `backend/`, dan semua perintah Python dijalankan dari folder itu.
```
backend/
  configs/          night.yaml, day.yaml, experiments.yaml
  src/data/         prepare_night.py, convert.py, verify.py, build_variants.py, synthetic.py
  src/              preprocess.py, inference.py, train.py, tune_clahe.py, evaluate.py, timing.py, report.py
  api/              main.py, schemas.py, examples/
  scripts/          run_all.sh
  notebooks/        kaggle_train.ipynb
  models/           e1_raw.pt, e3_clahe.pt
  tests/            test_preprocess.py, test_synthetic.py, test_data.py, test_inference.py, test_api.py
  data/             raw/, interim/, processed/
  results/          <exp>/seed<k>/metrics.json, summary.csv, figures/
  report/           hasil.md
  requirements.txt
frontend/
  src/              App.tsx, main.tsx, api.ts, components/
  package.json, vite.config.ts, .oxlintrc.json
Dockerfile, README.md, CLAUDE.md, SPEC.md, PROMPTS.md
```
`src/inference.py` berisi fungsi `detect(image_bgr, model, preprocess, conf)` yang dipakai bersama oleh `evaluate.py`, `timing.py`, dan `api/main.py`.

## 10. Fase pengerjaan
1. Scaffold, `requirements.txt`, konversi dan verifikasi data, unit test. (Laptop)
2. Preprocessing, pembuatan varian data, low-light sintetis, `src/inference.py`. (Laptop)
3. Script training dan evaluasi, smoke test di CPU, `run_all.sh`, dan `kaggle_train.ipynb`. (Laptop, lalu pengguna menjalankan di Kaggle, termasuk tuning CLAHE)
4. Report: `results/summary.csv`, grafik di `results/figures/`, dan `report/hasil.md`. (Laptop, setelah hasil Kaggle diunduh)
5. Backend FastAPI dan test-nya. (Laptop)
6. Frontend React, lalu Dockerfile untuk deploy. (Laptop)

## 11. Definition of done
- `pytest -q` lulus. Test minimal mencakup: output setiap varian preprocessing punya shape dan dtype sama dengan input; label tidak berubah setelah `build_variants`; brightness hasil `darken` turun monoton dari L1 ke L4; tidak ada nama file yang sama antara train, val, dan test; `detect` mengembalikan list kosong untuk citra hitam polos tanpa error; `/api/detect` mode `compare` mengembalikan dua hasil untuk contoh citra, dan file non-gambar ditolak dengan status 4xx.
- `python -m src.data.verify` melaporkan jumlah citra sama dengan jumlah label di setiap split dan tidak ada label dengan koordinat di luar [0, 1].
- Smoke test E1 di CPU selesai dan menghasilkan `metrics.json`.
- Semua eksperimen yang dijalankan punya `metrics.json`, dan `results/summary.csv` lengkap.
- Setiap angka di `report/hasil.md` dan di web cocok dengan `results/summary.csv`.
- `npm run lint` dan `npm run build` di `frontend/` lulus tanpa error.
- Screenshot halaman (diambil dengan Playwright) di lebar 1440 px dan 390 px untuk: kondisi awal, mode Bandingkan dengan satu contoh citra, dan kondisi error. Setiap screenshot dicek terhadap prinsip tampilan clean di bagian 8.2, dan pelanggarannya diperbaiki sebelum dinyatakan selesai.

## 12. Di luar cakupan
Model enhancement berbasis deep learning (Zero-DCE, EnlightenGAN), detektor selain YOLO, inferensi di browser, input video atau webcam, dan login pengguna di web. Boleh disebut sebagai saran penelitian lanjutan di laporan.
