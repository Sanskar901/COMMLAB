"""Comprehensive validation, benchmark & API tests for CommLab REV 3.0."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as api_app
import dsp_engine as dsp


def main() -> None:
    rng = np.random.default_rng(123)

    # 1. Unit average symbol energy Es = 1.0 for every constellation
    for mod in dsp.MODULATIONS:
        pts = dsp.get_ideal_constellation(mod)
        avg_e = float(np.mean(np.abs(pts) ** 2))
        assert math.isclose(avg_e, 1.0, rel_tol=1e-9, abs_tol=1e-9), f"{mod} Es={avg_e}"

    # 2. Exact Gray modulate -> demodulate roundtrip
    for mod in dsp.MODULATIONS:
        raw = rng.integers(0, 2, size=1001, dtype=np.uint8)
        syms, pad = dsp.modulate(raw, mod)
        rec = dsp.demodulate(syms, mod, pad=pad)
        assert np.array_equal(raw, rec), f"Roundtrip failed for {mod}"

    # 3. Hamming (7,4) single-bit syndrome correction across all 7 bit positions
    msg = rng.integers(0, 2, size=40, dtype=np.uint8)
    coded, h_pad = dsp.hamming_encode(msg)
    assert len(coded) == 70 and h_pad == 0
    for block_idx in range(10):
        for bit_pos in range(7):
            corrupted = coded.copy()
            corrupted[block_idx * 7 + bit_pos] ^= 1
            decoded, fixed = dsp.hamming_decode(corrupted, pad=h_pad)
            assert fixed == 1 and np.array_equal(msg, decoded), f"Hamming failed at ({block_idx}, {bit_pos})"

    # 4. Convolutional (2,1,3) [7,5]_8 Hard & Soft Viterbi decoders
    c_msg = rng.integers(0, 2, size=200, dtype=np.uint8)
    c_coded, tail = dsp.conv_encode(c_msg)
    assert len(c_coded) == (200 + tail) * 2
    c_dec, c_fix = dsp.viterbi_decode(c_coded, tail_bits=tail)
    assert c_fix == 0 and np.array_equal(c_msg, c_dec), "Hard Viterbi noiseless roundtrip failed"
    c_err = c_coded.copy()
    for pos in (12, 80, 150, 260):
        c_err[pos] ^= 1
    c_dec2, c_fix2 = dsp.viterbi_decode(c_err, tail_bits=tail)
    assert c_fix2 == 4 and np.array_equal(c_msg, c_dec2), f"Hard Viterbi failed (fix={c_fix2})"

    # Soft Viterbi noiseless + reliability weighting test
    llrs_clean = np.where(c_coded == 1, 8.0, -8.0)
    cs_dec, cs_fix = dsp.viterbi_decode_soft(llrs_clean, tail_bits=tail)
    assert cs_fix == 0 and np.array_equal(c_msg, cs_dec), "Soft Viterbi noiseless roundtrip failed"
    llrs_weak = llrs_clean.copy()
    for pos in (12, 80, 150, 260):
        llrs_weak[pos] = -0.3 if c_coded[pos] == 1 else 0.3
    cs_dec2, cs_fix2 = dsp.viterbi_decode_soft(llrs_weak, tail_bits=tail)
    assert cs_fix2 == 4 and np.array_equal(c_msg, cs_dec2), f"Soft Viterbi failed (fix={cs_fix2})"

    # 5. Interleaver preserves float64 LLR precision cleanly
    llr_f = rng.normal(0, 3.0, size=137)
    il, ip = dsp._interleave(llr_f, cols=16)
    dl = dsp._deinterleave(il, cols=16, pad=ip)
    assert np.allclose(llr_f, dl, atol=1e-12), "Float LLR interleaver roundtrip failed"

    # 6. OFDM: Ideal vs LS-Pilot Linear channel estimation + ISI CP=0 check
    for eq in ("MMSE", "ZF"):
        res_ofdm = dsp.simulate_constellation(
            modulation="16-QAM", channel="OFDM_MULTIPATH", eb_n0_db=40.0, num_symbols=512,
            fec_mode="CONV_VITERBI_SOFT", use_interleaver=True, ofdm_n=64, cp_len=16,
            equalizer=eq, channel_est="IDEAL", seed=7,
        )
        assert res_ofdm["bit_errors"] == 0, f"OFDM {eq} errors at 40 dB: {res_ofdm['bit_errors']}"

    res_p4 = dsp.simulate_constellation(
        modulation="16-QAM", channel="OFDM_MULTIPATH", eb_n0_db=25.0, num_symbols=512,
        fec_mode="NONE", ofdm_n=64, cp_len=16, equalizer="MMSE",
        channel_est="LS_PILOT_LINEAR", pilot_spacing=4, seed=7,
    )
    res_p16 = dsp.simulate_constellation(
        modulation="16-QAM", channel="OFDM_MULTIPATH", eb_n0_db=25.0, num_symbols=512,
        fec_mode="NONE", ofdm_n=64, cp_len=16, equalizer="MMSE",
        channel_est="LS_PILOT_LINEAR", pilot_spacing=16, seed=7,
    )
    assert len(res_p4["channel_meta"]["h_est_db"]) == 64
    assert res_p4["channel_meta"]["est_nmse_db"] < res_p16["channel_meta"]["est_nmse_db"], (
        f"Denser pilots should improve NMSE: p4={res_p4['channel_meta']['est_nmse_db']} vs p16={res_p16['channel_meta']['est_nmse_db']}"
    )
    print(f"[BENCH] LS-Pilot OFDM NMSE: p4={res_p4['channel_meta']['est_nmse_db']} dB vs p16={res_p16['channel_meta']['est_nmse_db']} dB")

    res_no_cp = dsp.simulate_constellation(
        modulation="16-QAM", channel="OFDM_MULTIPATH", eb_n0_db=35.0, num_symbols=512,
        fec_mode="NONE", ofdm_n=64, cp_len=0, equalizer="ZF", seed=7,
    )
    assert res_no_cp["channel_meta"]["isi_warning"] is True
    assert res_no_cp["evm_pct"] > 5.0

    # 7. RRC Pulse Shaping + Eye Diagram (Matched RC vs Unmatched ISI)
    t0 = time.perf_counter()
    eye_match = dsp.simulate_rrc_eye("QPSK", alpha=0.35, sps=8, eb_n0_db=25.0, matched_filter=True, seed=42)
    eye_unmatch = dsp.simulate_rrc_eye("QPSK", alpha=0.35, sps=8, eb_n0_db=25.0, matched_filter=False, seed=42)
    print(f"[BENCH] RRC Eye (QPSK, a=0.35, sps=8): {(time.perf_counter() - t0)*1000:.1f} ms | "
          f"Matched open={eye_match['eye_opening_pct']}% EVM={eye_match['evm_pct']}% | "
          f"Unmatched open={eye_unmatch['eye_opening_pct']}% EVM={eye_unmatch['evm_pct']}%")
    assert eye_match["eye_opening_pct"] > 80.0, f"Matched eye should be wide open: {eye_match['eye_opening_pct']}"
    assert eye_unmatch["evm_pct"] > eye_match["evm_pct"] * 2.0, "Unmatched filter must increase ISI/EVM"

    # 8. Soft Viterbi beats Hard Viterbi beats Uncoded on AWGN QPSK @ 4 dB
    t0 = time.perf_counter()
    sweep_awgn = dsp.simulate_ber_sweep(
        modulation="QPSK", channel="AWGN", snr_min_db=0.0, snr_max_db=8.0, step_db=2.0,
        bits_per_point=24000, compare_hamming=True, compare_viterbi=True, compare_viterbi_soft=True, seed=99,
    )
    dt_sweep = (time.perf_counter() - t0) * 1000.0
    idx4 = sweep_awgn["snr_db"].index(4.0)
    b_unc = sweep_awgn["ber_uncoded"][idx4]
    b_hard = sweep_awgn["ber_viterbi"][idx4]
    b_soft = sweep_awgn["ber_viterbi_soft"][idx4]
    print(f"[BENCH] BER sweep (24k, 5pts, HAM+VIT-H+VIT-S): {dt_sweep:.1f} ms | @4dB unc={b_unc:.4e} hard={b_hard:.4e} soft={b_soft:.4e}")
    assert b_soft < b_hard < b_unc, f"Expected soft < hard < uncoded @ 4 dB, got {b_soft}, {b_hard}, {b_unc}"

    # Verify analytical theory match on AWGN & Rayleigh
    for snr, theo, sim in zip(sweep_awgn["snr_db"], sweep_awgn["ber_theoretical"], sweep_awgn["ber_uncoded"]):
        if theo >= 0.005:
            assert abs(sim - theo) / theo < 0.15

    sweep_ray = dsp.simulate_ber_sweep(
        modulation="BPSK", channel="RAYLEIGH", snr_min_db=0.0, snr_max_db=10.0, step_db=5.0,
        bits_per_point=40000, compare_hamming=False, compare_viterbi=True, compare_viterbi_soft=True, seed=101,
    )
    for snr, theo, sim in zip(sweep_ray["snr_db"], sweep_ray["ber_theoretical"], sweep_ray["ber_uncoded"]):
        assert abs(sim - theo) / theo < 0.15
    idx10 = sweep_ray["snr_db"].index(10.0)
    assert sweep_ray["ber_viterbi_soft"][idx10] < sweep_ray["ber_viterbi"][idx10], (
        f"CSI-weighted soft Viterbi should beat hard Viterbi on Rayleigh @ 10 dB"
    )

    # 9. RF Link Budget Calculator exact Friis check (2.4 GHz, 1 km -> FSPL = 100.05 dB)
    lb = dsp.compute_link_budget(
        tx_power_dbm=20.0, tx_gain_dbi=0.0, rx_gain_dbi=0.0,
        freq_ghz=2.4, distance_km=1.0, bandwidth_mhz=20.0,
        noise_figure_db=5.0, impl_loss_db=0.0, temperature_k=290.0,
        target_ber=1e-3, modulation="QPSK", fec_mode="CONV_VITERBI_SOFT",
    )
    expected_fspl = 20 * math.log10(1.0) + 20 * math.log10(2.4) + 92.45
    assert math.isclose(lb["fspl_db"], expected_fspl, abs_tol=0.05), f"FSPL mismatch: {lb['fspl_db']}"
    assert math.isclose(lb["n0_dbm_hz"], -173.98, abs_tol=0.05)
    assert lb["link_margin_db"] > 0 and lb["status"] == "PASS"

    # 10. RF Impairments, Proakis compare, PAPR CCDF, Text & Image
    clean_c = dsp.simulate_constellation("QPSK", "AWGN", 25.0, 512, seed=5)
    cfo_c = dsp.simulate_constellation("QPSK", "AWGN", 25.0, 512, cfo_norm=0.005, seed=5)
    pn_c = dsp.simulate_constellation("QPSK", "AWGN", 25.0, 512, phase_noise_deg=8.0, seed=5)
    assert cfo_c["evm_pct"] > clean_c["evm_pct"] * 3.0
    assert pn_c["evm_pct"] > clean_c["evm_pct"] * 1.5

    cmp = dsp.simulate_compare_modulations("AWGN", 0.0, 12.0, 4.0, bits_per_point=6000, seed=11)
    assert set(cmp["curves"].keys()) == set(dsp.MODULATIONS)

    papr = dsp.simulate_ofdm_papr_ccdf("16-QAM", ofdm_n=64, num_symbols=400, oversample=4, clip_db=7.0, seed=42)
    raw_c = papr["ccdf_unclipped"]
    assert all(raw_c[i] >= raw_c[i + 1] for i in range(len(raw_c) - 1))
    assert papr["stats"]["clipped_max_db"] < papr["stats"]["max_db"]

    txt_res = dsp.transmit_text_demo(
        "ENTC-304 // SYNC", modulation="QPSK", eb_n0_db=20.0,
        fec_mode="CONV_VITERBI_SOFT", use_interleaver=True, seed=1,
    )
    assert txt_res["exact_match"] and txt_res["bit_errors"] == 0

    img_res = dsp.transmit_image_demo(None, modulation="QPSK", eb_n0_db=25.0, fec_mode="NONE", seed=2)
    assert img_res["bit_errors"] == 0 and img_res["psnr_db"] >= 99.0

    # 11. FastAPI v3.0 endpoint checks
    client = TestClient(api_app.app)
    assert client.get("/").status_code == 200
    assert client.head("/").status_code == 200
    health = client.get("/api/health").json()
    assert health["ok"] is True and health["version"] == "3.0.0"
    assert "CONV_VITERBI_SOFT" in health["fec_modes"]
    assert "LS_PILOT_LINEAR" in health["channel_est_modes"]

    assert client.post("/api/constellation", json={
        "modulation": "64-QAM", "channel": "OFDM_MULTIPATH", "eb_n0_db": 18,
        "fec_mode": "CONV_VITERBI_SOFT", "use_interleaver": True,
        "channel_est": "LS_PILOT_LINEAR", "pilot_spacing": 8,
    }).status_code == 200
    assert client.post("/api/rrc-eye", json={"modulation": "16-QAM", "alpha": 0.25, "sps": 8}).status_code == 200
    assert client.post("/api/link-budget", json={"freq_ghz": 5.8, "distance_km": 2.0}).status_code == 200
    assert client.post("/api/ber-sweep", json={
        "modulation": "BPSK", "snr_min_db": 0, "snr_max_db": 6, "bits_per_point": 4000,
        "compare_hamming": True, "compare_viterbi": True, "compare_viterbi_soft": True,
    }).status_code == 200
    assert client.post("/api/ber-sweep", json={"snr_min_db": 10, "snr_max_db": 4}).status_code == 400
    assert client.post("/api/compare-modulations", json={"channel": "AWGN", "snr_min_db": 0, "snr_max_db": 8, "step_db": 4, "bits_per_point": 2400}).status_code == 200
    assert client.post("/api/ofdm-papr", json={"modulation": "16-QAM", "ofdm_n": 128, "num_symbols": 200}).status_code == 200
    assert client.post("/api/transmit-text", json={"text": "Hello RF", "fec_mode": "CONV_VITERBI_SOFT"}).status_code == 200
    assert client.post("/api/transmit-image", data={"modulation": "16-QAM", "eb_n0_db": "12", "fec_mode": "HAMMING74"}).status_code == 200
    assert client.post("/api/constellation", json={"modulation": "256-QAM"}).status_code == 422

    print("ALL_COMMLAB_V3_DSP_AND_API_TESTS_PASSED")


if __name__ == "__main__":
    main()
