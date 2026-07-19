# WiFi CSI Activity Recognition Pipeline

**Owner:** Pallab Sarangi
**Phase A: Data Engineering & Stream Simulation**

This repository contains the Phase A data engineering pipeline for WiFi-based CSI (Channel State Information) activity and sign language recognition using the **WiAR** and **SignFi** datasets.

---

## Repository Structure

```
imapro/
├── ingest_denoise.py         # CSI ingestion, Intel 5300 decoder, Wavelet/PCA denoising
├── augment_dataset.py        # Synthetic data augmentation (Gaussian noise, time-warping)
├── telemetry_simulator.py    # Mock NIC UDP streamer (30Hz real-time CSI broadcast)
├── requirements.txt          # Python dependencies
├── Dockerfile                # Docker image definition
├── docker-compose.yml        # Orchestrates pipeline + simulator services
├── WiAR-master/              # WiAR dataset (raw .dat files, MATLAB codes)
└── yongsen-SignFi-95ad664/   # SignFi dataset (place .mat files here)
```

---

## Phase A Summary

### 1. Data Ingestion & Denoising (`ingest_denoise.py`)
- **Intel 5300 Parser**: Pure-Python decoder for WiAR raw `.dat` binary files
- **Phase Sanitization**: Linear phase offset correction (SignFi paper method)
- **Wavelet Denoising**: Soft-threshold DWT on CSI amplitude using `PyWavelets`
- **PCA Denoising**: Principal component projection via `scikit-learn`
- **Output**: Standardized `.npy` tensors of shape `[T, Ntx, Nrx, 30 subcarriers]`

### 2. Dataset Augmentation (`augment_dataset.py`)
- **Gaussian Noise**: Adds proportional noise to complex CSI channels
- **Time Warping**: Cubic spline interpolation to simulate speed variation
- **Amplitude Scaling**: Random scale factor (±10%)
- **Phase Shifting**: Global random phase rotation

Achieves **3× dataset expansion** to compensate for lack of a custom physical dataset.

### 3. Telemetry Simulator (`telemetry_simulator.py`)
- Streams CSI frames over **UDP port 5005** at **30Hz**
- Simulates a live Intel 5300 NIC broadcast
- Includes a test receiver for local verification

---

## Quickstart

### Option 1: Run locally with Python

```bash
# Install dependencies
pip install -r requirements.txt

# Step 1: Ingest and denoise raw CSI data
python ingest_denoise.py

# Step 2: Augment the dataset
python augment_dataset.py

# Step 3: Start the telemetry stream simulator
python telemetry_simulator.py

# Step 3b: In a separate terminal, start the test receiver
python telemetry_simulator.py --receiver
```

### Option 2: Run with Docker

```bash
# Run the full ingestion + augmentation pipeline
docker-compose run pipeline

# Start the real-time CSI stream simulator
docker-compose up simulator
```

---

## Datasets

| Dataset | Files | Notes |
|---------|-------|-------|
| WiAR | `WiAR-master/**/*.dat` | Included in repo (raw binary) |
| SignFi | `yongsen-SignFi-95ad664/*.mat` | Download from [SignFi Box](https://wm1693.box.com/s/z9vsrn3998n4xyzkpqtj89yclk28eatp) and place in folder |

---

## Requirements

- Python 3.10+
- numpy >= 1.20
- scipy >= 1.7
- scikit-learn >= 1.0
- PyWavelets >= 1.1.1
