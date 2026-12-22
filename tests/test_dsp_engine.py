"""Comprehensive validation, benchmark & API tests for CommLab v2.0."""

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

    # 4. Convolutional (2,1,3) [7,5]_8 + tail-terminated Viterbi decoder
    c_msg = rng.integers(0, 2, size=200, dtype=np.uint8)
    c_coded, tail = dsp.conv_encode(c_msg)
    assert len(c_coded) == (200 + tail) * 2
    c_dec, c_fix = dsp.viterbi_decode(c_coded, tail_bits=tail)
    assert c_fix == 0 and np.array_equal(c_msg, c_dec), "Viterbi noiseless roundtrip failed"
    # Inject sparse errors (d_free = 5 -> guarantees correcting up to 2 errors separated nicely)
    c_err = c_coded.copy()
    for pos in (12, 80, 150, 260):
        c_err[pos] ^= 1
    c_dec2, c_fix2 = dsp.viterbi_decode(c_err, tail_bits=tail)
    assert c_fix2 == 4 and np.array_equal(c_msg, c_dec2), f"Viterbi failed to correct 4 isolated errors (fix={c_fix2})"

    # 5. Block matrix interleaver roundtrip
    int_msg = rng.integers(0, 2, size=137, dtype=np.uint8)
    inter, ip = dsp._interleave(int_msg, cols=16)
    deint = dsp._deinterleave(inter, cols=16, pad=ip)
    assert np.array_equal(int_msg, deint), "Block interleaver roundtrip failed"

    # 6. OFDM + 5-tap multipath: CP=16 clean @ 40 dB vs CP=0 ISI degradation
    for eq in ("MMSE", "ZF"):
        res_ofdm = dsp.simulate_constellation(
            modulation="16-QAM",
            channel="OFDM_MULTIPATH",
            eb_n0_db=40.0,
            num_symbols=512,
            fec_mode="CONV_VITERBI",
            use_interleaver=True,
            ofdm_n=64,
            cp_len=16,
            equalizer=eq,
            seed=7,
        )
        assert res_ofdm["bit_errors"] == 0, f"OFDM {eq} errors at 40 dB: {res_ofdm['bit_errors']}"
        assert not res_ofdm["channel_meta"]["isi_warning"]
        assert len(res_ofdm["channel_meta"]["ofdm_waveform"]) == 80
        assert len(res_ofdm["channel_meta"]["channel_taps_db"]) == 64
        assert len(res_ofdm["channel_meta"]["psd_freqs"]) > 0

    res_no_cp = dsp.simulate_constellation(
        modulation="16-QAM",
        channel="OFDM_MULTIPATH",
        eb_n0_db=35.0,
        num_symbols=512,
        fec_mode="NONE",
        ofdm_n=64,
        cp_len=0,
        equalizer="ZF",
        seed=7,
    )
    assert res_no_cp["channel_meta"]["isi_warning"] is True
    assert res_no_cp["evm_pct"] > 5.0, f"Expected ISI degradation with CP=0, got EVM={res_no_cp['evm_pct']}%"

    # 7. RF Impairments (CFO & Phase Noise increase EVM)
    clean_c = dsp.simulate_constellation("QPSK", "AWGN", 25.0, 512, seed=5)
    cfo_c = dsp.simulate_constellation("QPSK", "AWGN", 25.0, 512, cfo_norm=0.005, seed=5)
    pn_c = dsp.simulate_constellation("QPSK", "AWGN", 25.0, 512, phase_noise_deg=8.0, seed=5)
    assert cfo_c["evm_pct"] > clean_c["evm_pct"] * 3.0, f"CFO did not raise EVM: {clean_c['evm_pct']} vs {cfo_c['evm_pct']}"
    assert pn_c["evm_pct"] > clean_c["evm_pct"] * 1.5, f"Phase noise did not raise EVM: {clean_c['evm_pct']} vs {pn_c['evm_pct']}"

    # 8. Monte-Carlo BER matches analytical theory + Viterbi beats uncoded at mid SNR
    t0 = time.perf_counter()
    sweep_awgn = dsp.simulate_ber_sweep(
        modulation="QPSK",
        channel="AWGN",
        snr_min_db=0.0,
        snr_max_db=8.0,
        step_db=2.0,
        bits_per_point=40000,
        compare_hamming=True,
        compare_viterbi=True,
        seed=99,
    )
    dt_sweep = (time.perf_counter() - t0) * 1000.0
    print(f"[BENCH] BER sweep (40k bits, 5 pts, HAM+VIT): {dt_sweep:.1f} ms")
    for snr, theo, sim in zip(sweep_awgn["snr_db"], sweep_awgn["ber_theoretical"], sweep_awgn["ber_uncoded"]):
        if theo >= 0.005:
            rel_err = abs(sim - theo) / theo
            assert rel_err < 0.15, f"AWGN QPSK mismatch @ {snr} dB: sim={sim} vs theo={theo}"
    # At 6 dB Eb/N0 on AWGN, K=3 Viterbi should substantially outperform uncoded QPSK
    idx6 = sweep_awgn["snr_db"].index(6.0)
    assert sweep_awgn["ber_viterbi"][idx6] < sweep_awgn["ber_uncoded"][idx6], (
        f"Viterbi did not beat uncoded @ 6 dB: {sweep_awgn['ber_viterbi'][idx6]} vs {sweep_awgn['ber_uncoded'][idx6]}"
    )

    sweep_ray = dsp.simulate_ber_sweep(
        modulation="BPSK",
        channel="RAYLEIGH",
        snr_min_db=0.0,
        snr_max_db=10.0,
        step_db=5.0,
        bits_per_point=40000,
        compare_hamming=False,
        compare_viterbi=False,
        seed=101,
    )
    for snr, theo, sim in zip(sweep_ray["snr_db"], sweep_ray["ber_theoretical"], sweep_ray["ber_uncoded"]):
        rel_err = abs(sim - theo) / theo
        assert rel_err < 0.15, f"Rayleigh BPSK mismatch @ {snr} dB: sim={sim} vs theo={theo}"

    # 9. Multi-modulation Proakis comparison
    t0 = time.perf_counter()
    cmp = dsp.simulate_compare_modulations("AWGN", 0.0, 12.0, 4.0, bits_per_point=6000, seed=11)
    print(f"[BENCH] 4-Mod Proakis comparison: {(time.perf_counter() - t0)*1000:.1f} ms")
    assert set(cmp["curves"].keys()) == set(dsp.MODULATIONS)

    # 10. OFDM PAPR CCDF monotonicity & clipping reduction
    t0 = time.perf_counter()
    papr = dsp.simulate_ofdm_papr_ccdf("16-QAM", ofdm_n=64, num_symbols=400, oversample=4, clip_db=7.0, seed=42)
    print(f"[BENCH] OFDM PAPR CCDF (N=64, 400 syms, 4x): {(time.perf_counter() - t0)*1000:.1f} ms")
    raw_c = papr["ccdf_unclipped"]
    assert all(raw_c[i] >= raw_c[i + 1] for i in range(len(raw_c) - 1)), "CCDF must be non-increasing"
    assert papr["stats"]["clipped_max_db"] < papr["stats"]["max_db"], "Clipping must lower max PAPR"

    # 11. Text & Image end-to-end transmission demos (+ Viterbi image timing benchmark)
    txt_res = dsp.transmit_text_demo(
        "ENTC-304 // SYNC", modulation="QPSK", eb_n0_db=25.0,
        fec_mode="CONV_VITERBI", use_interleaver=True, seed=1,
    )
    assert txt_res["exact_match"] and txt_res["bit_errors"] == 0

    img_res = dsp.transmit_image_demo(None, modulation="QPSK", eb_n0_db=25.0, fec_mode="NONE", seed=2)
    assert img_res["bit_errors"] == 0 and img_res["psnr_db"] >= 99.0
    assert img_res["tx_image"].startswith("data:image/png;base64,")

    t0 = time.perf_counter()
    img_vit = dsp.transmit_image_demo(None, modulation="QPSK", eb_n0_db=10.0, fec_mode="CONV_VITERBI", seed=3)
    dt_img_vit = (time.perf_counter() - t0) * 1000.0
    print(f"[BENCH] Image 64x64 CONV_VITERBI TX/RX: {dt_img_vit:.1f} ms (BER={img_vit['ber']:.2e}, PSNR={img_vit['psnr_db']} dB)")

    # 12. FastAPI endpoint smoke checks
    client = TestClient(api_app.app)
    assert client.get("/").status_code == 200
    health = client.get("/api/health").json()
    assert health["ok"] is True and health["version"] == "2.0.0"
    assert "CONV_VITERBI" in health["fec_modes"]

    assert client.post("/api/constellation", json={
        "modulation": "64-QAM", "channel": "OFDM_MULTIPATH", "eb_n0_db": 18,
        "fec_mode": "CONV_VITERBI", "use_interleaver": True, "cfo_norm": 0.002, "phase_noise_deg": 1.5,
    }).status_code == 200
    assert client.post("/api/ber-sweep", json={
        "modulation": "BPSK", "snr_min_db": 0, "snr_max_db": 6, "bits_per_point": 4000,
        "compare_hamming": True, "compare_viterbi": True,
    }).status_code == 200
    assert client.post("/api/ber-sweep", json={"snr_min_db": 10, "snr_max_db": 4}).status_code == 400
    assert client.post("/api/compare-modulations", json={
        "channel": "AWGN", "snr_min_db": 0, "snr_max_db": 8, "step_db": 4, "bits_per_point": 2400,
    }).status_code == 200
    assert client.post("/api/compare-modulations", json={"snr_min_db": 12, "snr_max_db": 6}).status_code == 400
    assert client.post("/api/ofdm-papr", json={
        "modulation": "16-QAM", "ofdm_n": 128, "num_symbols": 200, "oversample": 4, "clip_db": 6.5,
    }).status_code == 200
    assert client.post("/api/transmit-text", json={"text": "Hello RF", "fec_mode": "CONV_VITERBI"}).status_code == 200
    assert client.post("/api/transmit-image", data={"modulation": "16-QAM", "eb_n0_db": "12", "fec_mode": "HAMMING74"}).status_code == 200
    assert client.post("/api/constellation", json={"modulation": "256-QAM"}).status_code == 422
    assert client.post("/api/constellation", json={"cfo_norm": 0.5}).status_code == 422

    print("ALL_COMMLAB_V2_DSP_AND_API_TESTS_PASSED")


if __name__ == "__main__":
    main()
