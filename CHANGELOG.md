# Changelog

All notable changes to **AEGIS-CUAS** are documented in this file[cite: 3].

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)[cite: 3].

## [0.2.0-alpha] - 2026-12-04

### Added
- **DUT Anti-UAV Dataset Ingestion (`scripts/ingest_dut_anti_uav.py`):** Normalized and merged 10,000 long-range and small-target UAV frames (`5,200` train, `2,600` val, `2,200` test; `10,108` bounding boxes) into `datasets/aerial/unified/`, bringing total dataset scale to 51,032 image/label pairs.
- **High-Resolution Release Checkpoint (`models/aegis_v0.2-alpha.pt`):** Fine-tuned `yolo26n` at `960x960` resolution (`AdamW`, `lr0=0.0005`, `AMP` enabled) across 43,163 train/val images, achieving `0.851` overall `mAP50` (`0.880` precision, `0.804` recall) and `0.763` drone `mAP50` (`0.705` drone recall) at `4.2 ms` inference latency.
- **Interactive GitHub Pages Tactical Demo (`docs/index.html`):** Built a zero-dependency MIL-STD C2 console and engineering dossier featuring a live EO/IR sensor simulation, `v0.1.0-alpha` vs `v0.2.0-alpha` sensitivity comparison, and empirical validation benchmarks.

### Changed
- **Default Inference Resolution (`configs/default.yaml`):** Updated active weights to `models/aegis_v0.2-alpha.pt` and increased default inference resolution from `640` to `960` pixels to preserve micro-UAV silhouette fidelity.
- **Documentation & Quickstart (`README.md`):** Added cross-platform Linux/Windows installation commands, `v0.2.0-alpha` benchmark comparisons, and GitHub Pages showcase links.

## [0.1.0-alpha] - 2026-11-20

### Added
- **Unified Aerial Dataset (`datasets/aerial/unified/`):** Integrated and validated 35,363 image/label pairs (28,715 train, 6,648 validation) across 5 standardized classes (`drone`, `bird`, `airplane`, `helicopter`, `missile`)[cite: 3].
- **Baseline Detection Model (`models/aegis_v0.1-alpha.pt`):** Trained `yolo26n` for 30 epochs at `640x640` resolution, achieving `0.830 mAP50` (`0.868` precision, `0.781` recall) at `2.4 ms` per-frame inference speed[cite: 3].
- **Core Inference & Tracking Engine (`src/detector.py`):** Implemented `AegisDetector` with ByteTrack target ID persistence, automated threat-level classification (`CRITICAL` to `IGNORE`), and real-time OpenCV HUD overlay[cite: 3].
- **Offline Tactical Console (`dashboard/app.py`):** Built a local Streamlit dashboard supporting Image Upload, Video File playback, Live Webcam feeds, dynamic confidence thresholding, and model checkpoint switching[cite: 3].
- **Automated Verification Suite (`tests/test_pipeline.py`):** Added `pytest` checks validating release artifacts, YAML class schemas, synthetic frame inference, and headless Streamlit UI rendering[cite: 3].