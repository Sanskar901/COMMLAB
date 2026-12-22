# CommLab — Baseband PHY & OFDM Signal Analyzer (REV 2.0)

Zero-hardware, software-only **Digital Modulation, FEC, RF Impairment & OFDM Signal Analyzer** built with **Python (`NumPy` + `SciPy`)**, **FastAPI**, and zero-dependency high-DPI **HTML5 Canvas** plots styled like a benchtop signal analyzer.

---

## Key Capabilities

- **Gray-Coded Modulations ($E_s = 1$):** `BPSK`, `QPSK`, `16-QAM`, and `64-QAM` normalized to unit average symbol energy.
- **Forward Error Correction & Interleaving:**
  - **Uncoded** baseline (`R = 1.00`).
  - **Systematic Hamming `(7,4)`** with syndrome single-bit error correction (`R = 4/7`).
  - **Convolutional `(2,1,3)` `[7,5]₈`** with 2 zero tail bits and hard-decision tail-terminated **Viterbi decoder** (`R = 1/2`).
  - **Block Matrix Bit Interleaver** (`16` columns) for burst-error dispersion.
- **Wireless Channel Models & RF Impairments:**
  - **AWGN** with exact $E_b/N_0 \rightarrow E_s/N_0$ scaling accounting for modulation order and code rate.
  - **Flat Rayleigh Fading** ($\mathcal{CN}(0,1)$) with coherent CSI equalization.
  - **5-Tap Multipath OFDM** (`N = 64, 128, 256`, adjustable Cyclic Prefix `0–32`, **MMSE / ZF** 1-tap equalizer, automatic **ISI warning** when `CP < 4`).
  - **Normalized CFO** ($\Delta f / f_s \in [-0.02, +0.02]$) and **LO Phase Noise** (`0–12°` RMS).
- **5 Interactive Analyzer Modes:**
  1. **IQ / PSD** — I/Q constellation (unit circle, crosshair cursor readout, PNG export), **Welch PSD (dB/Hz)**, and OFDM **`|x[n]|` / `|H(k)|`** split/single view.
  2. **BER / Compare** — Monte-Carlo log-scale waterfall (**Theory vs Uncoded vs Hamming (7,4) vs Viterbi K=3**) + **4-Modulation Proakis Comparison** + CSV & PNG export.
  3. **OFDM PAPR** — Zero-padded **oversampled CCDF** (`1×–8×`) comparing unclipped vs soft-clipped OFDM (`mean`, `P99`, `max`, `clipped max` dB) + CSV & PNG export.
  4. **Text Link** — End-to-end UTF-8 frame TX/RX with 192-bit byte-aligned error diff matrix and FEC correction count.
  5. **Image Link** — SMPTE-inspired `64×64` RGB calibration test pattern (or custom upload up to 4 MB) with **PSNR (dB)**, **BER**, and side-by-side pixelated TX/RX viewports.

---

## Quick Start

```bash
cd comm-sim
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Open **`http://127.0.0.1:8000/`**.

### Run Validation & Benchmark Suite

```bash
python tests/test_dsp_engine.py
```

---

## Architecture

- [`dsp_engine.py`](dsp_engine.py) — Vectorized baseband PHY, FEC (Hamming + Viterbi), interleaver, RF impairment models, Welch PSD, PAPR CCDF, and TX/RX pipelines.
- [`app.py`](app.py) — FastAPI REST server (v2.0.0) with strict Pydantic input validation.
- [`static/index.html`](static/index.html), [`static/style.css`](static/style.css), [`static/app.js`](static/app.js) — Zero-CDN benchtop analyzer UI with high-DPI canvas rendering, crosshair readouts, PNG plot snapshots, and CSV telemetry exports.
- [`tests/test_dsp_engine.py`](tests/test_dsp_engine.py) — Unit, analytical-match, RF impairment, and FastAPI endpoint validation tests.

---

## Resume Bullet Points (ENTC)

- Engineered **CommLab**, a software-only baseband PHY & OFDM signal analyzer (`NumPy`, `SciPy`, `FastAPI`, HTML5 Canvas) supporting Gray-coded **BPSK/QPSK/16-QAM/64-QAM**, **AWGN**, flat **Rayleigh fading**, and **5-tap multipath OFDM** (`MMSE/ZF`, cyclic prefix ISI diagnostics, CFO & LO phase noise).
- Implemented **Hamming `(7,4)`** syndrome decoding, **rate-1/2 K=3 `[7,5]₈` convolutional coding with hard-decision Viterbi decoding**, and a **16-column block interleaver**, validating Monte-Carlo **BER vs. $E_b/N_0$** sweeps against closed-form analytical bounds.
- Built **Welch PSD (dB/Hz)** estimation, zero-padded **oversampled OFDM PAPR CCDF** clipping analysis, **Proakis 4-modulation comparisons**, and end-to-end **UTF-8 text / RGB image (`PSNR`/`BER`)** pipelines with PNG/CSV exports and automated tests.
