# AEGIS-CUAS

**AEGIS-CUAS** is an offline-capable Counter-Unmanned Aerial System (C-UAS) detection, multi-object tracking, and threat-classification pipeline built on Ultralytics YOLO (`yolo26n`), OpenCV, and Streamlit.

* **Interactive Tactical Console & Dossier (GitHub Pages):** [https://ekakaul.github.io/AegisCuas/](https://ekakaul.github.io/AegisCuas/)
* **Current Release:** `v0.2.0-alpha` (`models/aegis_v0.2-alpha.pt`)

---

## Key Capabilities

* **5-Class Aerial Target Detection:** Real-time inference across `drone`, `bird`, `airplane`, `helicopter`, and `missile`.
* **High-Resolution Small-Target Sensitivity (`960px`):** Fine-tuned on 51,032 unified aerial frames (including 10,000 long-range DUT Anti-UAV samples) to resolve distant micro-UAV silhouettes.
* **Persistent Multi-Target Tracking & Threat Triage:** Integrated ByteTrack ID persistence with automated threat severity tagging (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `IGNORE`).
* **Offline Tactical Console:** Local Streamlit dashboard supporting static imagery, recorded surveillance video, and live webcam feeds with dynamic confidence tuning and checkpoint switching.
* **Modular Training & Verification Pipeline:** Unified dataset schema, YAML-driven training configurations, and automated `pytest` verification.

---

## Benchmark Performance (`v0.2.0-alpha`)

Fine-tuned at `960x960` resolution (`AdamW`, `lr0=0.0005`, `AMP` enabled) across **43,163** unified training/validation pairs (33,915 train / 9,248 val, plus 7,869 held-out test images) on an NVIDIA GeForce RTX 3050 Ti Laptop GPU:

| Class | Precision (`P`) | Recall (`R`) | `mAP50` | `mAP50-95` | `mAP50` vs `v0.1` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All Classes** | **0.880** | **0.804** | **0.851** | **0.575** | **`+0.021`** |
| **Helicopter** | 0.945 | 0.982 | 0.985 | 0.746 | `+0.002` |
| **Airplane** | 0.942 | 0.881 | 0.933 | 0.807 | `+0.003` |
| **Missile** | 0.824 | 0.807 | 0.868 | 0.500 | `+0.017` |
| **Drone** | **0.935** | **0.705** | **0.763** | **0.497** | **`+0.101`** |
| **Bird** | 0.752 | 0.644 | 0.706 | 0.323 | `-0.015` |

* **Drone Recall Gain:** Increased from `0.602` (`v0.1.0-alpha`) to **`0.705`** (`+17.1%` relative improvement) on an expanded 9,248-image validation benchmark containing 2,600 long-range DUT Anti-UAV scenes.
* **Inference Speed:** `4.2 ms` per frame (~238 FPS raw GPU inference at `960px`)
* **Model Footprint:** `5.3 MB` (`models/aegis_v0.2-alpha.pt`)

---

## Project Structure

```text
AegisCuas/
├── configs/
│   └── default.yaml              # Model, training, class schema, and video parameters
├── dashboard/
│   └── app.py                    # Local Streamlit tactical surveillance console
├── datasets/
│   └── aerial/unified/           # Unified YOLO train/val/test images, labels, and data.yaml
├── docs/
│   └── index.html                # Self-contained GitHub Pages tactical console & engineering dossier
├── models/
│   ├── aegis_v0.1-alpha.pt       # Baseline 640px release weights (0.830 mAP50)
│   └── aegis_v0.2-alpha.pt       # Current 960px release weights (0.851 mAP50, 0.763 drone mAP50)
├── scripts/
│   ├── export_model.py           # Model export utilities
│   ├── ingest_dut_anti_uav.py    # DUT Anti-UAV dataset ingestion and YOLO normalization
│   ├── prepare_dataset.py        # Base dataset unification and label normalization
│   └── train.py                  # YOLO training entrypoint
├── src/
│   └── detector.py               # Core inference, ByteTrack tracking, and HUD renderer
├── tests/
│   └── test_pipeline.py          # Automated pytest artifact, inference, and UI tests
├── CHANGELOG.md
├── LICENSE
├── README.md
├── requirements.txt
└── requirements-ui.txt
```

---

## Quickstart

### 1. Environment Setup

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-ui.txt
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
pip install -r requirements-ui.txt
```

### 2. Run Automated Tests
```bash
pytest -v
```

### 3. Launch Tactical Console
```bash
streamlit run dashboard/app.py
```

---

## Development Roadmap

* **`v0.1.0-alpha` (Completed):** Unified 5-class aerial baseline dataset (35,363 pairs), initial `yolo26n` training (`0.830 mAP50`), `src/detector.py` tracking/HUD engine, Streamlit console, and `pytest` suite.
* **`v0.2.0-alpha` (Completed):** Integrated 10,000 DUT Anti-UAV samples, scaled input resolution to `960x960` (`0.851 mAP50`, `0.763` drone `mAP50`, `0.705` drone recall), and deployed self-contained GitHub Pages C2 demo (`docs/index.html`).
* **`v0.3.0-alpha` (Planned):** Hard-negative and adverse-condition fine-tuning (Module 3) integrating synthetic multi-angle renders and cluttered background suppression.