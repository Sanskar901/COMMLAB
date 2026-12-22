"""Baseband PHY, FEC & OFDM Signal Analysis Engine.

Vectorized NumPy/SciPy implementation supporting:
- Gray-coded BPSK, QPSK, 16-QAM, and 64-QAM normalized to unit symbol energy (Es = 1).
- Forward Error Correction:
  * Systematic Hamming (7,4) with syndrome single-bit correction (rate 4/7).
  * Rate-1/2 K=3 Convolutional code [7, 5]_8 with tail-terminated hard-decision Viterbi.
- Block matrix bit interleaver / deinterleaver for burst-error dispersion.
- Wireless channels & RF impairments:
  * AWGN, flat Rayleigh fading (coherent CSI), and 5-tap multipath OFDM (IFFT/FFT + CP + ZF/MMSE).
  * Normalized Carrier Frequency Offset (CFO) causing phase rotation / OFDM ICI.
  * Local oscillator phase noise (deg RMS).
- Signal diagnostics:
  * RMS EVM (% and dB), Welch PSD estimate (dB/Hz), OFDM oversampled PAPR & CCDF.
  * Analytical closed-form BER (AWGN erfc / Rayleigh) + multi-modulation comparison sweep.
  * End-to-end UTF-8 text and RGB image transmission pipelines with PSNR & bit-diff masks.
"""

from __future__ import annotations

import base64
import io
import math
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import welch
from scipy.special import erfc

MODULATIONS: tuple[str, ...] = ("BPSK", "QPSK", "16-QAM", "64-QAM")
CHANNELS: tuple[str, ...] = ("AWGN", "RAYLEIGH", "OFDM_MULTIPATH")
FEC_MODES: tuple[str, ...] = ("NONE", "HAMMING74", "CONV_VITERBI")
OFDM_SIZES: tuple[int, ...] = (64, 128, 256)

BITS_PER_SYMBOL: dict[str, int] = {
    "BPSK": 1,
    "QPSK": 2,
    "16-QAM": 4,
    "64-QAM": 6,
}

# Systematic Hamming (7,4): G = [I_4 | P], H = [P^T | I_3]
_P_MAT = np.array(
    [
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.uint8,
)
_HAMMING_G = np.hstack([np.eye(4, dtype=np.uint8), _P_MAT])
_HAMMING_H = np.hstack([_P_MAT.T, np.eye(3, dtype=np.uint8)])
_SYNDROME_TO_BIT: dict[int, int] = {
    int(_HAMMING_H[0, col] * 4 + _HAMMING_H[1, col] * 2 + _HAMMING_H[2, col]): col
    for col in range(7)
}

# Convolutional code K=3, rate=1/2, generators g0=(1,1,1)=7_8, g1=(1,0,1)=5_8
_CONV_STATES = 4
_CONV_NEXT = np.zeros((_CONV_STATES, 2), dtype=np.int32)
_CONV_OUT0 = np.zeros((_CONV_STATES, 2), dtype=np.uint8)
_CONV_OUT1 = np.zeros((_CONV_STATES, 2), dtype=np.uint8)
for _s in range(_CONV_STATES):
    _u1 = (_s >> 1) & 1
    _u2 = _s & 1
    for _u in (0, 1):
        _CONV_NEXT[_s, _u] = (_u << 1) | _u1
        _CONV_OUT0[_s, _u] = _u ^ _u1 ^ _u2
        _CONV_OUT1[_s, _u] = _u ^ _u2


def _gray_pam_levels(bits_per_axis: int) -> tuple[np.ndarray, float]:
    m = 1 << bits_per_axis
    amps = np.arange(-(m - 1), m, 2, dtype=np.float64)
    table = np.zeros(m, dtype=np.float64)
    for nat_idx in range(m):
        gray = nat_idx ^ (nat_idx >> 1)
        table[gray] = amps[nat_idx]
    avg_axis_power = (m * m - 1.0) / 3.0
    return table, avg_axis_power


_PAM_4, _PWR_4 = _gray_pam_levels(2)
_PAM_8, _PWR_8 = _gray_pam_levels(3)


def get_ideal_constellation(modulation: str) -> np.ndarray:
    mod = modulation.upper()
    if mod == "BPSK":
        return np.array([-1.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex128)
    if mod == "QPSK":
        s = 1.0 / math.sqrt(2.0)
        return np.array([complex(i * s, q * s) for i in (-1.0, 1.0) for q in (-1.0, 1.0)], dtype=np.complex128)
    if mod == "16-QAM":
        s = 1.0 / math.sqrt(2.0 * _PWR_4)
        lv = np.array([-3.0, -1.0, 1.0, 3.0]) * s
        return np.array([complex(i, q) for i in lv for q in lv], dtype=np.complex128)
    if mod == "64-QAM":
        s = 1.0 / math.sqrt(2.0 * _PWR_8)
        lv = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0]) * s
        return np.array([complex(i, q) for i in lv for q in lv], dtype=np.complex128)
    raise ValueError(f"Unsupported modulation: {modulation}")


# ---------------------------------------------------------------------------
# Forward Error Correction (Hamming 7,4 & Convolutional K=3 Viterbi)
# ---------------------------------------------------------------------------


def hamming_encode(bits: np.ndarray) -> tuple[np.ndarray, int]:
    b = np.asarray(bits, dtype=np.uint8).ravel()
    pad = (-len(b)) % 4
    if pad:
        b = np.concatenate([b, np.zeros(pad, dtype=np.uint8)])
    coded = (b.reshape(-1, 4) @ _HAMMING_G) % 2
    return coded.ravel().astype(np.uint8), pad


def hamming_decode(coded_bits: np.ndarray, pad: int = 0) -> tuple[np.ndarray, int]:
    c = np.asarray(coded_bits, dtype=np.uint8).ravel()
    usable = (len(c) // 7) * 7
    blocks = c[:usable].reshape(-1, 7).copy()
    syn = (blocks @ _HAMMING_H.T) % 2
    syn_int = syn[:, 0] * 4 + syn[:, 1] * 2 + syn[:, 2]
    corrected = 0
    for row_i in np.nonzero(syn_int)[0]:
        col_i = _SYNDROME_TO_BIT.get(int(syn_int[row_i]))
        if col_i is not None:
            blocks[row_i, col_i] ^= 1
            corrected += 1
    data = blocks[:, :4].ravel()
    if pad > 0:
        data = data[:-pad]
    return data.astype(np.uint8), corrected


def conv_encode(bits: np.ndarray) -> tuple[np.ndarray, int]:
    """Rate-1/2 K=3 [7,5]_8 convolutional encoder with 2 zero tail bits."""
    b = np.asarray(bits, dtype=np.uint8).ravel()
    tail_bits = 2
    stream = np.concatenate([b, np.zeros(tail_bits, dtype=np.uint8)])
    out = np.empty(len(stream) * 2, dtype=np.uint8)
    state = 0
    for idx, u in enumerate(stream):
        ui = int(u)
        out[2 * idx] = _CONV_OUT0[state, ui]
        out[2 * idx + 1] = _CONV_OUT1[state, ui]
        state = int(_CONV_NEXT[state, ui])
    return out, tail_bits


def viterbi_decode(coded_bits: np.ndarray, tail_bits: int = 2) -> tuple[np.ndarray, int]:
    """Hard-decision tail-terminated Viterbi decoder for K=3 [7,5]_8."""
    c = np.asarray(coded_bits, dtype=np.uint8).ravel()
    n_steps = len(c) // 2
    if n_steps == 0:
        return np.empty(0, dtype=np.uint8), 0

    pairs = c[: n_steps * 2].reshape(n_steps, 2)
    INF = 1_000_000_000
    pm = [0, INF, INF, INF]
    prev_state = np.zeros((n_steps, _CONV_STATES), dtype=np.int8)
    prev_bit = np.zeros((n_steps, _CONV_STATES), dtype=np.uint8)

    # Pre-flattened transitions for speed inside Python loop
    nxt0 = (_CONV_NEXT[0, 0], _CONV_NEXT[1, 0], _CONV_NEXT[2, 0], _CONV_NEXT[3, 0])
    nxt1 = (_CONV_NEXT[0, 1], _CONV_NEXT[1, 1], _CONV_NEXT[2, 1], _CONV_NEXT[3, 1])
    o00 = (int(_CONV_OUT0[0, 0]), int(_CONV_OUT0[1, 0]), int(_CONV_OUT0[2, 0]), int(_CONV_OUT0[3, 0]))
    o01 = (int(_CONV_OUT1[0, 0]), int(_CONV_OUT1[1, 0]), int(_CONV_OUT1[2, 0]), int(_CONV_OUT1[3, 0]))
    o10 = (int(_CONV_OUT0[0, 1]), int(_CONV_OUT0[1, 1]), int(_CONV_OUT0[2, 1]), int(_CONV_OUT0[3, 1]))
    o11 = (int(_CONV_OUT1[0, 1]), int(_CONV_OUT1[1, 1]), int(_CONV_OUT1[2, 1]), int(_CONV_OUT1[3, 1]))

    r0_arr = pairs[:, 0].tolist()
    r1_arr = pairs[:, 1].tolist()

    for t in range(n_steps):
        r0 = r0_arr[t]
        r1 = r1_arr[t]
        new_pm = [INF, INF, INF, INF]
        ps_row = prev_state[t]
        pb_row = prev_bit[t]
        for s in range(4):
            cur = pm[s]
            if cur >= INF:
                continue
            # u = 0 branch
            ns0 = int(nxt0[s])
            m0 = cur + (r0 ^ o00[s]) + (r1 ^ o01[s])
            if m0 < new_pm[ns0]:
                new_pm[ns0] = m0
                ps_row[ns0] = s
                pb_row[ns0] = 0
            # u = 1 branch
            ns1 = int(nxt1[s])
            m1 = cur + (r0 ^ o10[s]) + (r1 ^ o11[s])
            if m1 < new_pm[ns1]:
                new_pm[ns1] = m1
                ps_row[ns1] = s
                pb_row[ns1] = 1
        pm = new_pm

    # Tail-terminated at state 0
    end_state = 0 if pm[0] < INF else int(np.argmin(pm))
    raw_errors_fixed = int(pm[end_state]) if pm[end_state] < INF else 0
    decoded = np.empty(n_steps, dtype=np.uint8)
    s = end_state
    for t in range(n_steps - 1, -1, -1):
        decoded[t] = prev_bit[t, s]
        s = int(prev_state[t, s])

    if tail_bits > 0 and len(decoded) >= tail_bits:
        decoded = decoded[:-tail_bits]
    return decoded, raw_errors_fixed


def _interleave(bits: np.ndarray, cols: int = 16) -> tuple[np.ndarray, int]:
    b = np.asarray(bits, dtype=np.uint8).ravel()
    pad = (-len(b)) % cols
    if pad:
        b = np.concatenate([b, np.zeros(pad, dtype=np.uint8)])
    return b.reshape(-1, cols).T.ravel().astype(np.uint8), pad


def _deinterleave(bits: np.ndarray, cols: int = 16, pad: int = 0) -> np.ndarray:
    b = np.asarray(bits, dtype=np.uint8).ravel()
    rows = len(b) // cols
    out = b[: rows * cols].reshape(cols, rows).T.ravel()
    if pad > 0:
        out = out[:-pad]
    return out.astype(np.uint8)


def _normalize_fec(fec_mode: str | None, use_hamming: bool = False) -> str:
    if fec_mode:
        m = fec_mode.upper()
        if m in FEC_MODES:
            return m
    return "HAMMING74" if use_hamming else "NONE"


def _encode_chain(raw_bits: np.ndarray, fec_mode: str, use_interleaver: bool) -> tuple[np.ndarray, float, dict[str, int]]:
    meta: dict[str, int] = {"fec_pad": 0, "int_pad": 0}
    if fec_mode == "HAMMING74":
        coded, pad = hamming_encode(raw_bits)
        meta["fec_pad"] = pad
        code_rate = len(raw_bits) / max(len(coded), 1)
    elif fec_mode == "CONV_VITERBI":
        coded, tail = conv_encode(raw_bits)
        meta["fec_pad"] = tail
        code_rate = len(raw_bits) / max(len(coded), 1)
    else:
        coded = np.asarray(raw_bits, dtype=np.uint8).ravel()
        code_rate = 1.0

    if use_interleaver and len(coded) >= 16:
        tx_bits, ip = _interleave(coded, cols=16)
        meta["int_pad"] = ip
    else:
        tx_bits = coded
    return tx_bits, float(code_rate), meta


def _decode_chain(rx_bits_raw: np.ndarray, fec_mode: str, use_interleaver: bool, meta: dict[str, int]) -> tuple[np.ndarray, int]:
    if use_interleaver and len(rx_bits_raw) >= 16:
        deint = _deinterleave(rx_bits_raw, cols=16, pad=meta["int_pad"])
    else:
        deint = rx_bits_raw
    if fec_mode == "HAMMING74":
        return hamming_decode(deint, pad=meta["fec_pad"])
    if fec_mode == "CONV_VITERBI":
        return viterbi_decode(deint, tail_bits=meta["fec_pad"])
    return deint, 0


# ---------------------------------------------------------------------------
# Gray-Coded Mapper & Hard-Decision Demapper
# ---------------------------------------------------------------------------


def modulate(bits: np.ndarray, modulation: str) -> tuple[np.ndarray, int]:
    mod = modulation.upper()
    if mod not in BITS_PER_SYMBOL:
        raise ValueError(f"Unsupported modulation: {modulation}")
    k = BITS_PER_SYMBOL[mod]
    b = np.asarray(bits, dtype=np.uint8).ravel()
    pad = (-len(b)) % k
    if pad:
        b = np.concatenate([b, np.zeros(pad, dtype=np.uint8)])
    g = b.reshape(-1, k)

    if mod == "BPSK":
        return (2.0 * g[:, 0] - 1.0).astype(np.complex128), pad
    if mod == "QPSK":
        scale = 1.0 / math.sqrt(2.0)
        return (((2.0 * g[:, 0] - 1.0) + 1j * (2.0 * g[:, 1] - 1.0)) * scale).astype(np.complex128), pad
    if mod == "16-QAM":
        scale = 1.0 / math.sqrt(2.0 * _PWR_4)
        idx_i = (g[:, 0] << 1) | g[:, 1]
        idx_q = (g[:, 2] << 1) | g[:, 3]
        return ((_PAM_4[idx_i] + 1j * _PAM_4[idx_q]) * scale).astype(np.complex128), pad
    scale = 1.0 / math.sqrt(2.0 * _PWR_8)
    idx_i = (g[:, 0] << 2) | (g[:, 1] << 1) | g[:, 2]
    idx_q = (g[:, 3] << 2) | (g[:, 4] << 1) | g[:, 5]
    return ((_PAM_8[idx_i] + 1j * _PAM_8[idx_q]) * scale).astype(np.complex128), pad


def _nearest_gray_axis(vals: np.ndarray, table: np.ndarray, bits_per_axis: int) -> np.ndarray:
    dists = np.abs(vals[:, None] - table[None, :])
    best_code = np.argmin(dists, axis=1).astype(np.uint8)
    cols = [(best_code >> shift) & 1 for shift in range(bits_per_axis - 1, -1, -1)]
    return np.stack(cols, axis=1).astype(np.uint8)


def demodulate(symbols: np.ndarray, modulation: str, pad: int = 0) -> np.ndarray:
    mod = modulation.upper()
    s = np.asarray(symbols, dtype=np.complex128).ravel()
    if mod == "BPSK":
        bits = (s.real >= 0.0).astype(np.uint8)
    elif mod == "QPSK":
        bits = np.stack([(s.real >= 0.0).astype(np.uint8), (s.imag >= 0.0).astype(np.uint8)], axis=1).ravel()
    elif mod == "16-QAM":
        scale = math.sqrt(2.0 * _PWR_4)
        bits = np.hstack([_nearest_gray_axis(s.real * scale, _PAM_4, 2), _nearest_gray_axis(s.imag * scale, _PAM_4, 2)]).ravel()
    elif mod == "64-QAM":
        scale = math.sqrt(2.0 * _PWR_8)
        bits = np.hstack([_nearest_gray_axis(s.real * scale, _PAM_8, 3), _nearest_gray_axis(s.imag * scale, _PAM_8, 3)]).ravel()
    else:
        raise ValueError(f"Unsupported modulation: {modulation}")
    if pad > 0:
        bits = bits[:-pad]
    return bits


# ---------------------------------------------------------------------------
# Analytical BER Bounds
# ---------------------------------------------------------------------------


def theoretical_ber(modulation: str, eb_n0_db: float, channel: str = "AWGN") -> float:
    mod = modulation.upper()
    ch = channel.upper()
    eb_n0 = 10.0 ** (float(eb_n0_db) / 10.0)
    k = BITS_PER_SYMBOL[mod]

    if ch == "RAYLEIGH":
        if mod in ("BPSK", "QPSK"):
            return float(max(1e-12, 0.5 * (1.0 - math.sqrt(eb_n0 / (1.0 + eb_n0)))))
        m = 1 << k
        sqrt_m = math.sqrt(m)
        g = 3.0 * k / (2.0 * (m - 1.0))
        term = 1.0 - math.sqrt((g * eb_n0) / (1.0 + g * eb_n0))
        return float(max(1e-12, min(0.5, (2.0 / k) * (1.0 - 1.0 / sqrt_m) * term)))

    if mod in ("BPSK", "QPSK"):
        return float(max(1e-12, 0.5 * erfc(math.sqrt(eb_n0))))
    m = 1 << k
    sqrt_m = math.sqrt(m)
    arg = math.sqrt((3.0 * k * eb_n0) / (2.0 * (m - 1.0)))
    ser_1d = (1.0 - 1.0 / sqrt_m) * erfc(arg)
    return float(max(1e-12, min(0.5, ser_1d / (k * 0.5))))


# ---------------------------------------------------------------------------
# Channel Models + RF Impairments (CFO, Phase Noise, Multipath)
# ---------------------------------------------------------------------------


def _noise_variance_es(modulation: str, eb_n0_db: float, code_rate: float = 1.0) -> float:
    k = BITS_PER_SYMBOL[modulation.upper()]
    eb_n0 = 10.0 ** (float(eb_n0_db) / 10.0)
    es_n0 = eb_n0 * k * max(code_rate, 0.1)
    return 1.0 / max(es_n0, 1e-12)


def _apply_rf_impairments(
    sig: np.ndarray,
    *,
    rng: np.random.Generator,
    cfo_norm: float = 0.0,
    phase_noise_deg: float = 0.0,
) -> np.ndarray:
    out = sig
    if abs(cfo_norm) > 1e-9:
        n = np.arange(len(out), dtype=np.float64)
        out = out * np.exp(1j * 2.0 * math.pi * float(cfo_norm) * n)
    if phase_noise_deg > 1e-6:
        sigma_rad = math.radians(float(phase_noise_deg))
        jitter = rng.normal(0.0, sigma_rad, size=len(out))
        out = out * np.exp(1j * jitter)
    return out


def _estimate_psd(sig: np.ndarray, nperseg: int = 128) -> tuple[list[float], list[float]]:
    if len(sig) < 32:
        return [], []
    seg = min(nperseg, max(32, len(sig) // 2))
    freqs, psd = welch(sig, fs=1.0, nperseg=seg, return_onesided=False, scaling="density")
    freqs_s = np.fft.fftshift(freqs)
    psd_s = np.fft.fftshift(psd)
    psd_db = 10.0 * np.log10(np.maximum(psd_s, 1e-12))
    return [round(float(f), 4) for f in freqs_s], [round(float(p), 2) for p in psd_db]


def pass_through_channel(
    tx_symbols: np.ndarray,
    modulation: str,
    eb_n0_db: float,
    channel: str,
    *,
    rng: np.random.Generator,
    code_rate: float = 1.0,
    ofdm_n: int = 64,
    cp_len: int = 16,
    equalizer: str = "MMSE",
    cfo_norm: float = 0.0,
    phase_noise_deg: float = 0.0,
    include_diagnostics: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    ch = channel.upper()
    sym = np.asarray(tx_symbols, dtype=np.complex128).ravel()
    n0 = _noise_variance_es(modulation, eb_n0_db, code_rate=code_rate)
    sigma = math.sqrt(n0 / 2.0)

    extras: dict[str, Any] = {
        "snr_es_n0_db": round(10.0 * math.log10(max(1.0 / n0, 1e-12)), 2),
        "code_rate": round(code_rate, 4),
        "cfo_norm": float(cfo_norm),
        "phase_noise_deg": float(phase_noise_deg),
    }

    if ch == "AWGN":
        noise = sigma * (rng.standard_normal(len(sym)) + 1j * rng.standard_normal(len(sym)))
        rx = _apply_rf_impairments(sym, rng=rng, cfo_norm=cfo_norm, phase_noise_deg=phase_noise_deg) + noise
        if include_diagnostics:
            f_ax, psd_db = _estimate_psd(np.repeat(sym[: min(512, len(sym))], 4))
            extras["psd_freqs"] = f_ax
            extras["psd_db"] = psd_db
        return rx, extras

    if ch == "RAYLEIGH":
        h = (rng.standard_normal(len(sym)) + 1j * rng.standard_normal(len(sym))) / math.sqrt(2.0)
        noise = sigma * (rng.standard_normal(len(sym)) + 1j * rng.standard_normal(len(sym)))
        imp = _apply_rf_impairments(h * sym, rng=rng, cfo_norm=cfo_norm, phase_noise_deg=phase_noise_deg)
        rx = imp + noise
        denom = np.where(np.abs(h) < 1e-6, 1e-6 + 0j, h)
        extras["avg_fade_db"] = round(float(10.0 * math.log10(max(np.mean(np.abs(h) ** 2), 1e-6))), 2)
        if include_diagnostics:
            f_ax, psd_db = _estimate_psd(np.repeat(sym[: min(512, len(sym))], 4))
            extras["psd_freqs"] = f_ax
            extras["psd_db"] = psd_db
        return rx / denom, extras

    if ch == "OFDM_MULTIPATH":
        n_fft = ofdm_n if ofdm_n in OFDM_SIZES else 64
        cp = max(0, min(n_fft // 2, int(cp_len)))
        pad_s = (-len(sym)) % n_fft
        s_pad = np.concatenate([sym, np.zeros(pad_s, dtype=np.complex128)]) if pad_s else sym
        n_blocks = len(s_pad) // n_fft
        freq_blocks = s_pad.reshape(n_blocks, n_fft)

        time_blocks = np.fft.ifft(freq_blocks, axis=1) * math.sqrt(n_fft)
        tx_cp = np.hstack([time_blocks[:, -cp:], time_blocks]) if cp > 0 else time_blocks
        tx_stream = tx_cp.ravel()

        # 5-tap exponentially decaying multipath CIR (delay spread = 4 samples)
        raw_taps = np.array([0.85, 0.42, 0.25, 0.14, 0.08], dtype=np.float64)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=len(raw_taps))
        h_taps = (raw_taps / np.linalg.norm(raw_taps)) * np.exp(1j * phases)

        conv_full = np.convolve(tx_stream, h_taps, mode="full")[: len(tx_stream)]
        imp = _apply_rf_impairments(conv_full, rng=rng, cfo_norm=cfo_norm, phase_noise_deg=phase_noise_deg)
        noise = sigma * (rng.standard_normal(len(imp)) + 1j * rng.standard_normal(len(imp)))
        rx_stream = imp + noise

        rx_mat = rx_stream.reshape(n_blocks, n_fft + cp)
        rx_no_cp = rx_mat[:, cp:] if cp > 0 else rx_mat
        rx_freq = np.fft.fft(rx_no_cp, axis=1) / math.sqrt(n_fft)

        h_freq = np.fft.fft(h_taps, n=n_fft)
        if equalizer.upper() == "ZF":
            safe_h = np.where(np.abs(h_freq) < 1e-4, 1e-4 + 0j, h_freq)
            eq_freq = rx_freq / safe_h[None, :]
        else:
            w_mmse = np.conj(h_freq) / (np.abs(h_freq) ** 2 + n0)
            eq_freq = rx_freq * w_mmse[None, :]

        extras["ofdm_n"] = n_fft
        extras["cp_len"] = cp
        extras["equalizer"] = equalizer.upper()
        extras["isi_warning"] = cp < (len(raw_taps) - 1)
        if include_diagnostics:
            wf_len = min(len(tx_stream), n_fft + cp)
            extras["channel_taps_db"] = [
                round(float(20.0 * math.log10(max(abs(v), 1e-4))), 2) for v in h_freq
            ]
            extras["ofdm_waveform"] = [round(float(v), 4) for v in np.abs(tx_stream[:wf_len])]
            f_ax, psd_db = _estimate_psd(tx_stream, nperseg=min(256, n_fft * 2))
            extras["psd_freqs"] = f_ax
            extras["psd_db"] = psd_db
        return eq_freq.ravel()[: len(sym)], extras

    raise ValueError(f"Unsupported channel: {channel}")


def _compute_evm(tx: np.ndarray, rx: np.ndarray) -> tuple[float, float]:
    err_rms = math.sqrt(float(np.mean(np.abs(rx - tx) ** 2)))
    ref_rms = math.sqrt(float(np.mean(np.abs(tx) ** 2)))
    evm_pct = (err_rms / max(ref_rms, 1e-12)) * 100.0
    evm_db = 20.0 * math.log10(max(evm_pct / 100.0, 1e-6))
    return round(min(evm_pct, 999.9), 2), round(evm_db, 2)


# ---------------------------------------------------------------------------
# Public Lab Simulations
# ---------------------------------------------------------------------------


def simulate_constellation(
    modulation: str = "QPSK",
    channel: str = "AWGN",
    eb_n0_db: float = 10.0,
    num_symbols: int = 1024,
    use_hamming: bool = False,
    fec_mode: str | None = None,
    use_interleaver: bool = False,
    ofdm_n: int = 64,
    cp_len: int = 16,
    equalizer: str = "MMSE",
    cfo_norm: float = 0.0,
    phase_noise_deg: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mod = modulation.upper()
    ch = channel.upper()
    fec = _normalize_fec(fec_mode, use_hamming)
    rng = np.random.default_rng(seed)
    n_sym = max(64, min(4096, int(num_symbols)))
    k = BITS_PER_SYMBOL[mod]

    raw_bits = rng.integers(0, 2, size=n_sym * k, dtype=np.uint8)
    tx_bits, code_rate, enc_meta = _encode_chain(raw_bits, fec, use_interleaver)
    tx_sym, m_pad = modulate(tx_bits, mod)
    rx_sym, ch_meta = pass_through_channel(
        tx_sym,
        mod,
        eb_n0_db,
        ch,
        rng=rng,
        code_rate=code_rate,
        ofdm_n=ofdm_n,
        cp_len=cp_len,
        equalizer=equalizer,
        cfo_norm=cfo_norm,
        phase_noise_deg=phase_noise_deg,
        include_diagnostics=True,
    )
    rx_bits_raw = demodulate(rx_sym, mod, pad=m_pad)
    rx_bits, corrected_bits = _decode_chain(rx_bits_raw, fec, use_interleaver, enc_meta)

    bit_errors = int(np.sum(raw_bits != rx_bits))
    ber = bit_errors / max(len(raw_bits), 1)
    theo = theoretical_ber(mod, eb_n0_db, ch if ch != "OFDM_MULTIPATH" else "RAYLEIGH")
    evm_pct, evm_db = _compute_evm(tx_sym, rx_sym)

    disp_n = min(1400, len(rx_sym))
    ideal = get_ideal_constellation(mod)
    rx_clip = np.clip(rx_sym[:disp_n].real, -2.5, 2.5) + 1j * np.clip(rx_sym[:disp_n].imag, -2.5, 2.5)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "modulation": mod,
        "channel": ch,
        "fec_mode": fec,
        "use_hamming": fec == "HAMMING74",
        "use_interleaver": bool(use_interleaver),
        "eb_n0_db": float(eb_n0_db),
        "bits_per_symbol": k,
        "spectral_efficiency": round(k * code_rate, 3),
        "total_bits": int(len(raw_bits)),
        "total_symbols": int(len(tx_sym)),
        "bit_errors": bit_errors,
        "corrected_errors": int(corrected_bits),
        "ber": ber,
        "theoretical_ber": theo,
        "evm_pct": evm_pct,
        "evm_db": evm_db,
        "elapsed_ms": elapsed_ms,
        "seed": seed,
        "ideal_points": [[round(float(p.real), 4), round(float(p.imag), 4)] for p in ideal],
        "rx_points": [[round(float(p.real), 4), round(float(p.imag), 4)] for p in rx_clip],
        "channel_meta": ch_meta,
    }


def simulate_ber_sweep(
    modulation: str = "QPSK",
    channel: str = "AWGN",
    snr_min_db: float = 0.0,
    snr_max_db: float = 16.0,
    step_db: float = 2.0,
    bits_per_point: int = 16000,
    compare_hamming: bool = True,
    compare_viterbi: bool = True,
    use_interleaver: bool = False,
    ofdm_n: int = 64,
    cp_len: int = 16,
    equalizer: str = "MMSE",
    cfo_norm: float = 0.0,
    phase_noise_deg: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mod = modulation.upper()
    ch = channel.upper()
    rng = np.random.default_rng(seed)
    k = BITS_PER_SYMBOL[mod]
    base_bits = max(1200, min(48000, int(bits_per_point)))
    align = math.lcm(k, 4, 16 if use_interleaver else 1)
    n_bits = ((base_bits + align - 1) // align) * align

    snr_lo = max(-4.0, min(20.0, float(snr_min_db)))
    snr_hi = max(snr_lo + 2.0, min(30.0, float(snr_max_db)))
    st = max(0.5, min(5.0, float(step_db)))
    snr_vals = np.arange(snr_lo, snr_hi + 1e-6, st)

    raw_bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    tx_unc, pad_unc = modulate(raw_bits, mod)

    if compare_hamming:
        hb, h_rate, h_meta = _encode_chain(raw_bits, "HAMMING74", use_interleaver)
        tx_h, pad_h = modulate(hb, mod)
    else:
        h_rate, h_meta, tx_h, pad_h = 1.0, {}, np.empty(0, dtype=np.complex128), 0

    if compare_viterbi:
        # Cap Viterbi sweep length slightly for fast interactive response (<2s)
        vit_bits = raw_bits[: min(len(raw_bits), 6000)]
        vb, v_rate, v_meta = _encode_chain(vit_bits, "CONV_VITERBI", use_interleaver)
        tx_v, pad_v = modulate(vb, mod)
    else:
        vit_bits = np.empty(0, dtype=np.uint8)
        v_rate, v_meta, tx_v, pad_v = 1.0, {}, np.empty(0, dtype=np.complex128), 0

    uncoded_sim: list[float] = []
    hamming_sim: list[float] = []
    viterbi_sim: list[float] = []
    theo_vals: list[float] = []

    for snr in snr_vals:
        rx_u, _ = pass_through_channel(
            tx_unc, mod, float(snr), ch, rng=rng, code_rate=1.0,
            ofdm_n=ofdm_n, cp_len=cp_len, equalizer=equalizer,
            cfo_norm=cfo_norm, phase_noise_deg=phase_noise_deg,
        )
        uncoded_sim.append(float(np.mean(raw_bits != demodulate(rx_u, mod, pad=pad_unc))))
        theo_vals.append(theoretical_ber(mod, float(snr), ch if ch != "OFDM_MULTIPATH" else "RAYLEIGH"))

        if compare_hamming:
            rx_h, _ = pass_through_channel(
                tx_h, mod, float(snr), ch, rng=rng, code_rate=h_rate,
                ofdm_n=ofdm_n, cp_len=cp_len, equalizer=equalizer,
                cfo_norm=cfo_norm, phase_noise_deg=phase_noise_deg,
            )
            dec_h, _ = _decode_chain(demodulate(rx_h, mod, pad=pad_h), "HAMMING74", use_interleaver, h_meta)
            hamming_sim.append(float(np.mean(raw_bits != dec_h)))

        if compare_viterbi:
            rx_v, _ = pass_through_channel(
                tx_v, mod, float(snr), ch, rng=rng, code_rate=v_rate,
                ofdm_n=ofdm_n, cp_len=cp_len, equalizer=equalizer,
                cfo_norm=cfo_norm, phase_noise_deg=phase_noise_deg,
            )
            dec_v, _ = _decode_chain(demodulate(rx_v, mod, pad=pad_v), "CONV_VITERBI", use_interleaver, v_meta)
            viterbi_sim.append(float(np.mean(vit_bits != dec_v)))

    return {
        "modulation": mod,
        "channel": ch,
        "bits_per_point": n_bits,
        "use_interleaver": bool(use_interleaver),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "snr_db": [round(float(v), 2) for v in snr_vals],
        "ber_theoretical": theo_vals,
        "ber_uncoded": uncoded_sim,
        "ber_hamming": hamming_sim if compare_hamming else None,
        "ber_viterbi": viterbi_sim if compare_viterbi else None,
    }


def simulate_compare_modulations(
    channel: str = "AWGN",
    snr_min_db: float = 0.0,
    snr_max_db: float = 20.0,
    step_db: float = 2.0,
    bits_per_point: int = 12000,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate classic Proakis-style BER comparison across BPSK, QPSK, 16-QAM, and 64-QAM."""
    ch = channel.upper()
    snrs = [round(float(v), 2) for v in np.arange(snr_min_db, snr_max_db + 1e-6, step_db)]
    curves: dict[str, dict[str, list[float]]] = {}
    for mod in MODULATIONS:
        sw = simulate_ber_sweep(
            modulation=mod,
            channel=ch,
            snr_min_db=snr_min_db,
            snr_max_db=snr_max_db,
            step_db=step_db,
            bits_per_point=bits_per_point,
            compare_hamming=False,
            compare_viterbi=False,
            seed=seed,
        )
        curves[mod] = {
            "theoretical": sw["ber_theoretical"],
            "simulated": sw["ber_uncoded"],
        }
    return {"channel": ch, "snr_db": snrs, "curves": curves}


def simulate_ofdm_papr_ccdf(
    modulation: str = "16-QAM",
    ofdm_n: int = 64,
    num_symbols: int = 400,
    oversample: int = 4,
    clip_db: float = 7.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute oversampled OFDM PAPR Complementary CDF (unclipped vs soft-clipped)."""
    mod = modulation.upper()
    n_fft = ofdm_n if ofdm_n in OFDM_SIZES else 64
    n_sym = max(100, min(1000, int(num_symbols)))
    ov = max(1, min(8, int(oversample)))
    k = BITS_PER_SYMBOL[mod]
    rng = np.random.default_rng(seed)

    raw_bits = rng.integers(0, 2, size=n_sym * n_fft * k, dtype=np.uint8)
    freq_syms, _ = modulate(raw_bits, mod)
    freq_mat = freq_syms[: n_sym * n_fft].reshape(n_sym, n_fft)

    # Zero-pad spectrum for accurate continuous-time peak detection
    n_ov = n_fft * ov
    padded = np.zeros((n_sym, n_ov), dtype=np.complex128)
    half = n_fft // 2
    padded[:, :half] = freq_mat[:, :half]
    padded[:, -half:] = freq_mat[:, half:]
    time_ov = np.fft.ifft(padded, axis=1) * math.sqrt(n_ov)

    pwr = np.abs(time_ov) ** 2
    mean_pwr = np.mean(pwr, axis=1)
    peak_pwr = np.max(pwr, axis=1)
    papr_db = 10.0 * np.log10(np.maximum(peak_pwr / np.maximum(mean_pwr, 1e-12), 1e-6))

    # Optional amplitude clipping (CR = clip threshold relative to RMS)
    cr = 10.0 ** (float(clip_db) / 20.0)
    rms = np.sqrt(mean_pwr)[:, None]
    thresh = cr * rms
    mag = np.abs(time_ov)
    clipped = np.where(mag > thresh, time_ov * (thresh / np.maximum(mag, 1e-12)), time_ov)
    cpwr = np.abs(clipped) ** 2
    cpapr_db = 10.0 * np.log10(np.maximum(np.max(cpwr, axis=1) / np.maximum(np.mean(cpwr, axis=1), 1e-12), 1e-6))

    thresholds = np.linspace(3.0, 12.5, 39)
    ccdf_raw = [float(np.mean(papr_db > th)) for th in thresholds]
    ccdf_clip = [float(np.mean(cpapr_db > th)) for th in thresholds]

    return {
        "modulation": mod,
        "ofdm_n": n_fft,
        "num_symbols": n_sym,
        "oversample": ov,
        "clip_db": float(clip_db),
        "thresholds_db": [round(float(t), 2) for t in thresholds],
        "ccdf_unclipped": ccdf_raw,
        "ccdf_clipped": ccdf_clip,
        "stats": {
            "mean_db": round(float(np.mean(papr_db)), 2),
            "p99_db": round(float(np.percentile(papr_db, 99)), 2),
            "max_db": round(float(np.max(papr_db)), 2),
            "clipped_max_db": round(float(np.max(cpapr_db)), 2),
        },
    }


def _bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    b = np.asarray(bits, dtype=np.uint8).ravel()
    usable = (len(b) // 8) * 8
    return np.packbits(b[:usable]).tobytes()


def transmit_text_demo(
    text: str,
    modulation: str = "QPSK",
    channel: str = "AWGN",
    eb_n0_db: float = 6.0,
    use_hamming: bool = False,
    fec_mode: str | None = None,
    use_interleaver: bool = False,
    ofdm_n: int = 64,
    cp_len: int = 16,
    equalizer: str = "MMSE",
    cfo_norm: float = 0.0,
    phase_noise_deg: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    clean = str(text or "")[:240] or "PHY_TEST_FRAME_0xA5"
    raw_bits = _bytes_to_bits(clean.encode("utf-8"))
    fec = _normalize_fec(fec_mode, use_hamming)
    rng = np.random.default_rng(seed)

    tx_bits, code_rate, enc_meta = _encode_chain(raw_bits, fec, use_interleaver)
    tx_sym, m_pad = modulate(tx_bits, modulation)
    rx_sym, ch_meta = pass_through_channel(
        tx_sym, modulation, eb_n0_db, channel, rng=rng, code_rate=code_rate,
        ofdm_n=ofdm_n, cp_len=cp_len, equalizer=equalizer,
        cfo_norm=cfo_norm, phase_noise_deg=phase_noise_deg,
    )
    rx_bits, corrected = _decode_chain(demodulate(rx_sym, modulation, pad=m_pad), fec, use_interleaver, enc_meta)
    rx_text = _bits_to_bytes(rx_bits).decode("utf-8", errors="replace")
    diff_mask = (raw_bits != rx_bits).astype(int)
    bit_errors = int(diff_mask.sum())

    preview_len = min(192, len(raw_bits))
    return {
        "tx_text": clean,
        "rx_text": rx_text,
        "exact_match": rx_text == clean,
        "fec_mode": fec,
        "total_bits": int(len(raw_bits)),
        "bit_errors": bit_errors,
        "corrected_errors": int(corrected),
        "ber": bit_errors / max(len(raw_bits), 1),
        "tx_bits_preview": "".join(str(int(x)) for x in raw_bits[:preview_len]),
        "rx_bits_preview": "".join(str(int(x)) for x in rx_bits[:preview_len]),
        "error_indices": [int(i) for i in np.nonzero(diff_mask[:preview_len])[0]],
        "channel_meta": ch_meta,
    }


def make_default_test_image(size: int = 64) -> Image.Image:
    """Deterministic RF calibration test pattern (SMPTE-inspired bars + resolution rings)."""
    img = Image.new("RGB", (size, size), (14, 18, 24))
    draw = ImageDraw.Draw(img)
    bars = [
        (220, 220, 220),
        (230, 190, 50),
        (60, 200, 210),
        (75, 195, 130),
        (210, 85, 185),
        (220, 75, 75),
        (55, 115, 225),
    ]
    bw = size / len(bars)
    for i, col in enumerate(bars):
        draw.rectangle([int(i * bw), 0, int((i + 1) * bw), int(size * 0.62)], fill=col)
    # Grayscale ramp bottom band
    for x in range(size):
        v = int(255 * x / max(size - 1, 1))
        draw.line([(x, int(size * 0.66)), (x, size - 1)], fill=(v, v, v))
    # Crosshair bullseye
    mid = size // 2
    draw.ellipse([mid - 14, 6, mid + 14, 34], outline=(10, 12, 16), width=2)
    draw.ellipse([mid - 6, 14, mid + 6, 26], fill=(232, 168, 56))
    return img


def _img_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def transmit_image_demo(
    image_bytes: bytes | None = None,
    modulation: str = "16-QAM",
    channel: str = "AWGN",
    eb_n0_db: float = 8.0,
    use_hamming: bool = False,
    fec_mode: str | None = None,
    use_interleaver: bool = False,
    ofdm_n: int = 64,
    cp_len: int = 16,
    equalizer: str = "MMSE",
    cfo_norm: float = 0.0,
    phase_noise_deg: float = 0.0,
    size: int = 64,
    seed: int | None = None,
) -> dict[str, Any]:
    dim = max(32, min(80, int(size)))
    if image_bytes:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            img = opened.convert("RGB").resize((dim, dim), Image.Resampling.BILINEAR)
    else:
        img = make_default_test_image(dim)

    tx_arr = np.array(img, dtype=np.uint8)
    raw_bits = np.unpackbits(tx_arr.ravel())
    fec = _normalize_fec(fec_mode, use_hamming)
    rng = np.random.default_rng(seed)

    tx_bits, code_rate, enc_meta = _encode_chain(raw_bits, fec, use_interleaver)
    tx_sym, m_pad = modulate(tx_bits, modulation)
    rx_sym, ch_meta = pass_through_channel(
        tx_sym, modulation, eb_n0_db, channel, rng=rng, code_rate=code_rate,
        ofdm_n=ofdm_n, cp_len=cp_len, equalizer=equalizer,
        cfo_norm=cfo_norm, phase_noise_deg=phase_noise_deg,
    )
    rx_bits, corrected = _decode_chain(demodulate(rx_sym, modulation, pad=m_pad), fec, use_interleaver, enc_meta)

    rx_arr = np.packbits(rx_bits[: len(raw_bits)]).reshape(tx_arr.shape)
    rx_img = Image.fromarray(rx_arr, mode="RGB")

    mse = float(np.mean((tx_arr.astype(np.float64) - rx_arr.astype(np.float64)) ** 2))
    psnr_db = 99.9 if mse < 1e-9 else round(10.0 * math.log10((255.0 ** 2) / mse), 2)
    bit_errors = int(np.sum(raw_bits != rx_bits))

    return {
        "tx_image": _img_to_b64_png(img),
        "rx_image": _img_to_b64_png(rx_img),
        "dimensions": f"{dim}x{dim}",
        "fec_mode": fec,
        "total_bits": int(len(raw_bits)),
        "bit_errors": bit_errors,
        "corrected_errors": int(corrected),
        "ber": bit_errors / max(len(raw_bits), 1),
        "psnr_db": psnr_db,
        "channel_meta": ch_meta,
    }
