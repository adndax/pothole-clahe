<div align="center">
    <h1>Low-Light Pothole Detection</h1>
    <p><em>Improving YOLO performance for pothole detection in low-light images using CLAHE</em></p>
    <p>
        <img src="https://img.shields.io/badge/Python-3.11-3776AB" alt="Python 3.11"/>
        <img src="https://img.shields.io/badge/Ultralytics-YOLO11-111F68" alt="Ultralytics YOLO11"/>
        <img src="https://img.shields.io/badge/OpenCV-5.1-5C3EE8" alt="OpenCV 5.1"/>
        <img src="https://img.shields.io/badge/FastAPI-0.165-009688" alt="FastAPI 0.165"/>
        <img src="https://img.shields.io/badge/React-19-61DAFB" alt="React 19"/>
        <img src="https://img.shields.io/badge/TypeScript-strict-3178C6" alt="TypeScript strict"/>
    </p>
</div>

---

## Overview

This repository holds the code for the IF4073 Digital Image Processing (Pemrosesan Citra Digital, ITB) paper *"Improving YOLO Performance for Pothole Detection in Low-Light Images Using CLAHE."*

At night the edge of a pothole is barely visible, because the local contrast between the hole and the road around it is very low. This project tests whether **CLAHE** (Contrast Limited Adaptive Histogram Equalization) applied as preprocessing before a YOLO11n detector improves detection on low-light road images.

CLAHE only changes the input image. The detector, the training setup and the augmentation are identical across experiments, so any difference in mAP comes from the preprocessing alone.

The study answers four questions:

| | Question | Experiments |
| --- | --- | --- |
| RQ1 | Does CLAHE improve mAP on real night images? | E1, E2, E3 |
| RQ2 | How does the benefit of CLAHE change with darkness level? | S1, S2, S3 |
| RQ3 | Is CLAHE better than global HE and gamma correction? | E4, E5 |
| RQ4 | How much time does CLAHE add per image? | Timing on GPU and CPU |

---

## Method

Every preprocessing method is implemented in `backend/src/preprocess.py` and works on a BGR image:

1. **Raw**: the image is used as is (baseline).
2. **CLAHE**: the image is converted to LAB and CLAHE is applied to the L channel only, so colours are preserved. Parameters are `clipLimit` and `tile` (tile grid size).
3. **HE**: global histogram equalization on the L channel of LAB.
4. **Gamma**: adaptive gamma on the V channel of HSV, with `γ = log(0.5) / log(mean(V) / 255)` clamped to `[0.3, 1.0]`.

Preprocessed datasets are written once to disk as JPEG (quality 95) and reused by every run. The detector is YOLO11n pretrained on COCO, with one class (`pothole`).

| Setting | Value |
| --- | --- |
| Image size | 640 |
| Epochs | 100, early stopping patience 20 |
| Batch size | 16 |
| Seeds | 0, 1, 2 (results reported as mean ± std) |
| Augmentation | Ultralytics defaults, fixed in `configs/experiments.yaml` |

CLAHE parameters are tuned on the validation split only. Six candidates `(clipLimit, tile)` = (1.0, 8), (2.0, 8), (3.0, 8), (4.0, 8), (2.0, 4), (2.0, 16) are each trained for 30 epochs, and the one with the best mAP@0.5:0.95 is used for every CLAHE experiment.

| Experiment | Dataset | Train | Test | Purpose |
| --- | --- | --- | --- | --- |
| E1 | Night | Raw | Raw | Baseline |
| E2 | Night | Raw (E1 weights) | CLAHE | CLAHE at inference only |
| E3 | Night | CLAHE | CLAHE | CLAHE at train and test |
| E4 | Night | HE | HE | Global HE comparison |
| E5 | Night | Gamma | Gamma | Gamma correction comparison |
| S1 | Day, darkened | Raw | Raw, L0–L4 | Synthetic baseline |
| S2 | Day, darkened | Raw (S1 weights) | CLAHE, L0–L4 | CLAHE at inference only |
| S3 | Day, darkened | CLAHE | CLAHE, L0–L4 | CLAHE at train and test |

The synthetic darkness levels apply `(img / 255)^γ · β · 255 + N(0, σ)` to the day test images:

| Level | γ | β | σ | Mean brightness |
| --- | --- | --- | --- | --- |
| L0 | 1.0 | 1.00 | 0 | 134.3 |
| L1 | 1.5 | 0.60 | 2 | 61.8 |
| L2 | 2.0 | 0.45 | 4 | 36.5 |
| L3 | 2.5 | 0.30 | 6 | 19.8 |
| L4 | 3.0 | 0.20 | 8 | 11.7 |

---

## Results

Training runs on a Kaggle GPU and is still in progress. When it finishes, `python -m src.report` writes the numbers to `backend/results/summary.csv` and the tables to `backend/report/tabel_hasil.md`. The report includes:

- **mAP@0.5, mAP@0.5:0.95, precision, recall and F1** on the night test split for E1–E5, as mean ± std over three seeds.
- **Paired bootstrap** (1,000 resamples over test images) of the mAP@0.5 difference between E1 and E3, with a 95% confidence interval.
- **mAP against darkness level** for S1–S3.
- **Time per image** for preprocessing and inference, separately, on a Kaggle GPU and a laptop CPU.

Figures are written to `backend/results/figures/`:

| Figure | Content |
| --- | --- |
| `map_e1_e5.png` | mAP of E1–E5 with error bars over seeds |
| `map_vs_darkness.png` | mAP of S1–S3 against darkness level L0–L4 |
| `qualitative_raw_vs_clahe.png` | Night test images with E1 and E3 detections side by side |

---

## Web Demo

The demo runs the same `preprocess.py` and `inference.py` as the experiments:

- Upload a road photo by dropping it on the page or choosing it from a file picker, or pick one of six night test images.
- **Compare** shows the baseline model (E1) on the raw image next to the CLAHE model (E3) on the CLAHE image. **Single model** lets you choose the model and switch CLAHE on or off.
- Each result shows the detected boxes with their confidence, the number of potholes, the processing time and a table of detections. Hovering a box highlights its row, and the other way round.
- A luminance histogram compares the image before and after CLAHE.
- Move the confidence threshold, `clipLimit` and tile size. The result updates as you move them, and **Reset to tuned values** restores the tuned CLAHE parameters.

The sliders are for exploration only. Every number in the paper uses the tuned values and a confidence threshold of 0.001 for evaluation.

---

## Project Structure

```
.
├── backend/
│   ├── src/
│   │   ├── preprocess.py     # raw, CLAHE, HE, gamma
│   │   ├── inference.py      # preprocessing + YOLO detection for one image
│   │   ├── train.py          # resumable training per experiment and seed
│   │   ├── evaluate.py       # test metrics and predictions
│   │   ├── tune_clahe.py     # CLAHE parameter search on val
│   │   ├── timing.py         # preprocessing and inference time per image
│   │   ├── report.py         # summary.csv, bootstrap, figures, tables
│   │   └── data/             # dataset preparation, preprocessed variants, synthetic darkness
│   ├── api/
│   │   ├── main.py           # FastAPI: /api/health, /api/summary, /api/examples, /api/detect
│   │   └── examples/         # six night test images for the demo
│   ├── configs/              # experiments.yaml, night.yaml, day.yaml
│   ├── scripts/              # run_all.sh, kaggle_push.sh, kaggle_pull.sh
│   ├── notebooks/            # kaggle_train.ipynb
│   ├── tests/                # unit tests
│   ├── data/
│   │   ├── raw/              # downloaded datasets (not in git)
│   │   └── interim/night/splits.json   # the fixed night split
│   ├── models/               # e1_raw.pt, e3_clahe.pt for the demo
│   └── results/              # metrics.json per run, summary.csv, figures/
├── frontend/
│   └── src/
│       ├── App.tsx           # upload, mode switch, controls, results
│       ├── api.ts            # API client and shared types
│       └── components/       # ResultCard, HistogramChart, ControlBar, ...
├── Dockerfile                # single image: frontend build + FastAPI on port 7860
└── SPEC.md                   # research specification
```

---

## Dependencies

- **Backend:** Python 3.11. Packages are listed in `backend/requirements.txt`: Ultralytics (PyTorch), NumPy, OpenCV, ImageHash, pandas, Matplotlib, FastAPI, pytest.
- **Frontend:** Node.js 22 or newer. Packages are pinned in `frontend/package.json`: React, TypeScript, Vite, Tailwind CSS.
- **Training:** a GPU. The scripts in `backend/scripts/` run every experiment on a Kaggle T4 through the [Kaggle CLI](https://github.com/Kaggle/kaggle-api).

---

## Dataset

The project uses two public datasets from Roboflow. Neither is included in this repository.

| Dataset | Role | Images after preparation |
| --- | --- | --- |
| [Pothole At Night](https://universe.roboflow.com/laura-hjwf7/pothole-at-night) (CC BY 4.0) | Real night images | 2,764: 1,935 train, 415 val, 414 test |
| [Roboflow Pothole](https://public.roboflow.com/object-detection/pothole) (ODbL) | Base for synthetic low light | 665: 465 train, 133 val, 67 test |

Download both in YOLO format, then place them in `backend/data/raw/npd/` (night) and `backend/data/raw/day/` (day).

The night dataset is prepared by `backend/src/data/prepare_night.py`:

- Images with a mean luminance above 90 are removed. 921 images in the download are day or dusk photos.
- The official split is not used, because 132 of its 372 test images have a near-identical copy in train (frames from the same video). The data is split again 70/15/15 **by perceptual-hash group** (Hamming distance ≤ 8), so similar frames never appear in two splits.

The resulting split is fixed in `backend/data/interim/night/splits.json`, so every run uses the same images.

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/adndax/pothole-clahe.git
cd pothole-clahe
```

Then place the datasets as described in [Dataset](#dataset).

### 2. Prepare the data

```bash
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data.prepare_night                  # filter and re-split night → data/interim/night
python -m src.data.convert                        # day dataset → data/interim/day
python -m src.data.verify --data configs/night.yaml
python -m src.data.verify --data configs/day.yaml
pytest -q                                         # unit tests
```

### 3. Train on Kaggle

Save a Kaggle API token to `~/.kaggle/kaggle.json` (Kaggle → Settings → API → Create New Token). Then, from `backend/`:

```bash
scripts/kaggle_push.sh "tune E1:0 E3:0 E2:0 darkness S1:0 S3:0 S2:0"   # session 1
kaggle kernels status <username>/pothole-clahe-train
scripts/kaggle_pull.sh                                                 # → results/
scripts/kaggle_push.sh "E4:0 E5:0 E1:1,2 E3:1,2 E2:1,2 timing"           # session 2
scripts/kaggle_pull.sh
```

`kaggle_push.sh` uploads the code, the prepared data and earlier results as a private Kaggle dataset, then runs `notebooks/kaggle_train.ipynb` on a GPU. Runs that already have a `metrics.json` are skipped, and interrupted runs resume from their last checkpoint.

### 4. Build the report

```bash
cp results/E1/seed0/weights/best.pt models/e1_raw.pt
cp results/E3/seed0/weights/best.pt models/e3_clahe.pt
python -m src.timing --device cpu --label cpu-laptop --weights-source models
python -m src.report                              # → results/summary.csv, results/figures/
```

### 5. Run the web demo

Use two terminals.

```bash
# Terminal 1: API on http://localhost:8000 (docs at /docs)
cd backend
uvicorn api.main:app --reload --port 8000
```

```bash
# Terminal 2: frontend on http://localhost:5173
cd frontend
npm install
npm run dev
```

Open http://localhost:5173, then drop a night road photo onto the page or pick one of the examples. The API needs `backend/models/e1_raw.pt` and `backend/models/e3_clahe.pt` from step 4.

To run everything as one container on port 7860:

```bash
docker build -t pothole-clahe .
docker run -p 7860:7860 pothole-clahe
```

---

## Author

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/adndax">
        <img src="https://avatars.githubusercontent.com/adndax" width="100" style="border-radius: 50%;" /><br />
        <span><b>Adinda Putri</b></span><br/>
        <p>13523071</p>
      </a>
    </td>
  </tr>
</table>
