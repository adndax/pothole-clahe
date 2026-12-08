---
title: Deteksi Lubang Jalan Low-Light
sdk: docker
app_port: 7860
pinned: false
---

# Deteksi Lubang Jalan Low-Light dengan CLAHE

Kode untuk paper IF4073 Pemrosesan Citra Digital *"Improving YOLO Performance for Pothole Detection in Low-Light Images Using CLAHE"*.

Pada citra malam, tepi lubang jalan nyaris tidak terlihat karena kontras lokalnya rendah. Proyek ini menguji apakah CLAHE (Contrast Limited Adaptive Histogram Equalization) pada channel L ruang warna LAB, sebagai preprocessing sebelum YOLO11n, meningkatkan performa deteksi.

## Pertanyaan riset

| | Pertanyaan | Eksperimen |
|---|---|---|
| RQ1 | Apakah CLAHE meningkatkan mAP pada citra malam nyata? | E1 (raw), E2 (CLAHE hanya saat inferensi), E3 (CLAHE di train dan test) |
| RQ2 | Bagaimana manfaat CLAHE berubah terhadap tingkat kegelapan? | S1–S3 pada citra siang yang digelapkan sintetis (L1–L4) |
| RQ3 | Apakah CLAHE lebih baik dari HE global dan gamma correction? | E4 (HE), E5 (gamma adaptif) |
| RQ4 | Berapa overhead waktu CLAHE? | Waktu praproses dan inferensi per citra, di GPU dan CPU |

Hasil eksperimen ada di `backend/results/summary.csv` dan pembahasannya di `backend/report/hasil.md` setelah training selesai.

## Dataset

| Dataset | Peran | Setelah persiapan |
|---|---|---|
| [Pothole At Night](https://universe.roboflow.com/laura-hjwf7/pothole-at-night) (CC BY 4.0) | Citra malam nyata | 2.764 citra: 1.935 train, 415 val, 414 test |
| [Roboflow Pothole](https://public.roboflow.com/object-detection/pothole) (ODbL) | Basis low-light sintetis | 665 citra: 465 train, 133 val, 67 test |

Persiapan dataset malam (`backend/src/data/prepare_night.py`):

- Citra dengan luminance rata-rata di atas 90 dibuang. Sebanyak 921 citra ternyata foto siang atau senja.
- Split resmi tidak dipakai karena 132 dari 372 citra test punya kembaran hampir identik di train. Split dibuat ulang 70/15/15 per grup perceptual hash (Hamming ≤ 8), sehingga frame video yang mirip selalu berada di split yang sama.

Kedua dataset tidak disertakan di repo. Letakkan hasil unduhan di `backend/data/raw/npd/` (malam) dan `backend/data/raw/day/` (siang).

## Struktur proyek

```
.
├── backend/
│   ├── src/                 preprocessing, inference, training, evaluasi, laporan
│   │   └── data/            persiapan dataset, varian preprocessing, low-light sintetis
│   ├── api/                 FastAPI: /api/health, /api/summary, /api/examples, /api/detect
│   ├── configs/             experiments.yaml berisi semua parameter eksperimen
│   ├── scripts/run_all.sh   menjalankan daftar eksperimen secara idempoten
│   ├── notebooks/           kaggle_train.ipynb
│   ├── tests/               pytest
│   ├── models/              e1_raw.pt, e3_clahe.pt (bobot untuk web demo)
│   └── results/             metrics.json per run, summary.csv, figures/
├── frontend/                React 19 + Vite + TypeScript + Tailwind 4
└── Dockerfile               image tunggal untuk Hugging Face Spaces
```

## Menjalankan

### 1. Persiapan (laptop)

```bash
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data.prepare_night
python -m src.data.convert
python -m src.data.verify --data configs/night.yaml
python -m src.data.verify --data configs/day.yaml
pytest -q
```

### 2. Training (Kaggle, GPU)

Simpan token API Kaggle di `~/.kaggle/kaggle.json` (Kaggle → Settings → API → Create New Token), lalu dari folder `backend/`:

```bash
scripts/kaggle_push.sh "tune E1:0 E3:0 E2:0 darkness S1:0 S3:0 S2:0"
kaggle kernels status <username>/pothole-clahe-train
scripts/kaggle_pull.sh
scripts/kaggle_push.sh "E4:0 E5:0 E1:1,2 E3:1,2 E2:1,2 timing"
scripts/kaggle_pull.sh
```

`kaggle_push.sh` mengunggah kode, data interim, dan hasil sesi sebelumnya sebagai dataset privat, lalu menjalankan notebook di GPU Kaggle. `kaggle_pull.sh` mengambil `outputs.zip` ke `backend/`. Run yang sudah selesai tidak diulang.

### 3. Laporan dan web demo (laptop)

```bash
cp backend/results/E1/seed0/weights/best.pt backend/models/e1_raw.pt
cp backend/results/E3/seed0/weights/best.pt backend/models/e3_clahe.pt
cd backend
python -m src.timing --device cpu --label cpu-laptop --weights-source models
python -m src.report
```

Jalankan web demo di dua terminal:

```bash
cd backend && uvicorn api.main:app --reload --port 8000
```

```bash
cd frontend && npm install && npm run dev
```

Lalu buka http://localhost:5173.

### 4. Deploy

Image Docker membangun frontend, lalu menjalankan FastAPI di port 7860 sekaligus menyajikan `frontend/dist`:

```bash
docker build -t pothole-clahe .
docker run -p 7860:7860 pothole-clahe
```

Repo ini siap dipakai sebagai Hugging Face Space dengan SDK Docker. Header di atas README adalah metadata Space-nya.
