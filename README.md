# CommLab — Baseband PHY & OFDM Signal Analyzer (REV 3.0)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46b97d?logo=render&logoColor=white)](https://commlab-l3ud.onrender.com)
[![CI](https://github.com/Sanskar901/COMMLAB/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanskar901/COMMLAB/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-e5a93b)

**Live Analyzer:** https://commlab-l3ud.onrender.com *(free tier may take ~30s on cold wake-up)*

Zero-hardware, software-only **Digital Modulation, FEC, Pulse Shaping, RF Link Budget & OFDM Signal Analyzer** built with **Python (`NumPy` + `SciPy`)**, **FastAPI**, and zero-dependency high-DPI **HTML5 Canvas** plots styled after a benchtop signal analyzer.

---

## Screenshots

### 1. I/Q Constellation, Welch PSD & LS-Pilot OFDM Channel Estimation
![I/Q Constellation, Welch PSD and LS-Pilot OFDM](docs/screenshots/iq_ofdm_pilot.png)

### 2. RRC Pulse Shaping, Eye Diagram & Nyquist Impulse Response
![RRC Pulse Shaping and Eye Diagram](docs/screenshots/eye_rrc.png)

### 3. BER vs Eb/N0 Waterfall — Hard vs Soft-Decision LLR Viterbi
![BER Waterfall comparing Hard and Soft Viterbi](docs/screenshots/ber_viterbi.png)

### 4. Oversampled OFDM PAPR CCDF (Unclipped vs Amplitude-Clipped)
![OFDM PAPR CCDF](docs/screenshots/ofdm_papr.png)

### 5. Friis / FSPL RF Link Budget & Range Margin Analyzer
![RF Link Budget Calculator](docs/screenshots/link_budget.png)

---

## Key Capabilities

- **Gray-Coded Modulations ($E_s = 1$):** `BPSK`, `QPSK`, `16-QAM`, and `64-QAM` normalized to unit symbol energy.
- **Forward Error Correction & Interleaving:**
  - **Systematic Hamming `(7,4)`** with syndrome single-bit error correction (`R = 4/7`).
  - **Convolutional `(2,1,3)` `[7,5]₈`** with **Hard-Decision** and **Max-Log-MAP CSI-Weighted Soft-Decision LLR Viterbi** decoding (`R = 1/2`).
  - **16-Column Block Matrix Interleaver** preserving both bit and `float64` LLR precision.
- **RRC Pulse Shaping & Eye Diagram:** Root-Raised Cosine TX/RX matched filtering (`α = 0.10–1.00`, `sps = 4/8/12`, `span = 6/8/10 T`), matched vs unmatched ISI eye closure toggle, impulse response overlay, and shaped Welch PSD.
- **Wireless Channel Models & RF Impairments:**
  - **AWGN**, **Flat Rayleigh Fading**, and **5-Tap Multipath OFDM** (`N = 64/128/256`, adjustable Cyclic Prefix + automatic **ISI warning**, **MMSE / ZF** 1-tap equalizer).
  - **Comb LS-Pilot Linear Channel Estimation** (`pilot_spacing = 4/8/16`) overlaying true `|H(k)|` vs estimated `|Ĥ(k)|` with **NMSE (dB)** and pilot overhead tracking.
  - **Normalized CFO** ($\Delta f / f_s \in [-0.02, +0.02]$) and **LO Phase Noise** (`0–12°` RMS).
- **RF Link Budget Calculator:** Free-Space Path Loss (Friis), EIRP, Boltzmann thermal noise floor ($k_B T B + \text{NF}$), required $E_b/N_0$ via analytical bisection, link margin, max range, and **`APPLY Eb/N0 → LAB`** integration.
- **Diagnostics & Exports:** Proakis 4-modulation comparison, zero-padded oversampled **OFDM PAPR CCDF**, end-to-end **UTF-8 text** (192-bit error matrix) & **RGB image** (`PSNR`/`BER`) links, hover crosshairs, **PNG plot export**, and **CSV telemetry export**.

---

## Verified Benchmark Highlights

Measured locally with `python tests/test_dsp_engine.py`:

- **Soft LLR vs Hard Viterbi (`QPSK`, AWGN, `4 dB Eb/N0`):** Uncoded `1.28e-2` → Hard Viterbi `8.33e-3` → **Soft LLR Viterbi `3.33e-4`** (`25×` lower BER vs hard decision).
- **LS-Pilot OFDM Estimation NMSE (`16-QAM`, `25 dB`):** `pilot_spacing=16` (`-11.11 dB`) → `pilot_spacing=4` (**`-28.58 dB`**).
- **RRC Eye Diagram (`QPSK`, `α=0.35`, `sps=8`, `25 dB`):** Matched RC (`96.0%` opening, `2.06%` EVM) vs Unmatched (`30.9%` opening, `61.87%` EVM) in **`5.8 ms`**.
- **Full BER Sweep (`24k bits`, 5 pts, Hamming + Hard + Soft Viterbi):** **`130.2 ms`**.

---

## Quick Start (Local)

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Open **`http://127.0.0.1:8000/`**.

### Run Validation Suite

```bash
python tests/test_dsp_engine.py
```

---

## Live Deployment Options

This repo ships ready-to-deploy configs:

- **Render (Free Web Service):** Connect repo → Render detects [`render.yaml`](render.yaml) automatically (health check: `/api/health`).
- **Docker / Railway / Hugging Face Spaces:** Build with the included [`Dockerfile`](Dockerfile) (`PORT` env supported).
- **Procfile hosts:** Uses [`Procfile`](Procfile) (`uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}`).

---

## Resume Bullet Points (ENTC)

- Engineered **CommLab**, a software-only baseband PHY & OFDM signal analyzer (`NumPy`, `SciPy`, `FastAPI`, HTML5 Canvas) modeling Gray-coded **BPSK/QPSK/16-QAM/64-QAM**, **AWGN**, flat **Rayleigh fading**, and **5-tap multipath OFDM** (`MMSE/ZF`, comb **LS-pilot linear estimation**, CP ISI diagnostics, CFO & LO phase noise).
- Implemented **Hamming `(7,4)`**, **K=3 `[7,5]₈` Hard-Decision & CSI-weighted Max-Log-MAP Soft-Decision LLR Viterbi** decoding with a float-preserving **16-column block interleaver**, achieving `25×` lower BER vs hard decision at `4 dB Eb/N0` on AWGN (`QPSK`).
- Built **RRC pulse shaping + eye diagram** analysis, zero-padded **oversampled OFDM PAPR CCDF** clipping, a **Friis/FSPL RF link budget calculator**, and automated **GitHub Actions CI** with Docker/Render deployment configs.
