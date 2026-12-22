"""FastAPI Backend for CommLab PHY / OFDM Signal Analyzer."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import dsp_engine as dsp

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_IMAGE_UPLOAD_BYTES = 4 * 1024 * 1024

app = FastAPI(title="CommLab Baseband Signal Analyzer", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

FecLiteral = Literal["NONE", "HAMMING74", "CONV_VITERBI"]
ModLiteral = Literal["BPSK", "QPSK", "16-QAM", "64-QAM"]
ChLiteral = Literal["AWGN", "RAYLEIGH", "OFDM_MULTIPATH"]


class ConstellationReq(BaseModel):
    modulation: ModLiteral = "QPSK"
    channel: ChLiteral = "AWGN"
    eb_n0_db: float = Field(default=10.0, ge=-4.0, le=30.0)
    num_symbols: int = Field(default=1024, ge=64, le=4096)
    fec_mode: FecLiteral = "NONE"
    use_interleaver: bool = False
    ofdm_n: Literal[64, 128, 256] = 64
    cp_len: int = Field(default=16, ge=0, le=128)
    equalizer: Literal["MMSE", "ZF"] = "MMSE"
    cfo_norm: float = Field(default=0.0, ge=-0.02, le=0.02)
    phase_noise_deg: float = Field(default=0.0, ge=0.0, le=15.0)
    seed: int | None = Field(default=42, ge=0, le=999999)


class BerSweepReq(BaseModel):
    modulation: ModLiteral = "QPSK"
    channel: ChLiteral = "AWGN"
    snr_min_db: float = Field(default=0.0, ge=-4.0, le=20.0)
    snr_max_db: float = Field(default=16.0, ge=2.0, le=30.0)
    step_db: float = Field(default=2.0, ge=0.5, le=5.0)
    bits_per_point: int = Field(default=16000, ge=1200, le=48000)
    compare_hamming: bool = True
    compare_viterbi: bool = True
    use_interleaver: bool = False
    ofdm_n: Literal[64, 128, 256] = 64
    cp_len: int = Field(default=16, ge=0, le=128)
    equalizer: Literal["MMSE", "ZF"] = "MMSE"
    cfo_norm: float = Field(default=0.0, ge=-0.02, le=0.02)
    phase_noise_deg: float = Field(default=0.0, ge=0.0, le=15.0)
    seed: int = Field(default=42, ge=0, le=999999)


class CompareModsReq(BaseModel):
    channel: ChLiteral = "AWGN"
    snr_min_db: float = Field(default=0.0, ge=-4.0, le=18.0)
    snr_max_db: float = Field(default=20.0, ge=4.0, le=30.0)
    step_db: float = Field(default=2.0, ge=1.0, le=5.0)
    bits_per_point: int = Field(default=12000, ge=2400, le=40000)
    seed: int = Field(default=42, ge=0, le=999999)


class PaprReq(BaseModel):
    modulation: ModLiteral = "16-QAM"
    ofdm_n: Literal[64, 128, 256] = 64
    num_symbols: int = Field(default=400, ge=100, le=1000)
    oversample: int = Field(default=4, ge=1, le=8)
    clip_db: float = Field(default=7.0, ge=3.0, le=12.0)
    seed: int = Field(default=42, ge=0, le=999999)


class TextTxReq(BaseModel):
    text: str = Field(default="PHY_SYNC_FRAME // ENTC-304 // OK", max_length=240)
    modulation: ModLiteral = "QPSK"
    channel: ChLiteral = "AWGN"
    eb_n0_db: float = Field(default=5.0, ge=-4.0, le=30.0)
    fec_mode: FecLiteral = "NONE"
    use_interleaver: bool = False
    ofdm_n: Literal[64, 128, 256] = 64
    cp_len: int = Field(default=16, ge=0, le=128)
    equalizer: Literal["MMSE", "ZF"] = "MMSE"
    cfo_norm: float = Field(default=0.0, ge=-0.02, le=0.02)
    phase_noise_deg: float = Field(default=0.0, ge=0.0, le=15.0)
    seed: int | None = Field(default=42, ge=0, le=999999)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health() -> dict:
    return {
        "ok": True,
        "version": "2.0.0",
        "modulations": list(dsp.MODULATIONS),
        "channels": list(dsp.CHANNELS),
        "fec_modes": list(dsp.FEC_MODES),
        "ofdm_sizes": list(dsp.OFDM_SIZES),
    }


@app.post("/api/constellation")
async def api_constellation(req: ConstellationReq) -> dict:
    return dsp.simulate_constellation(
        modulation=req.modulation,
        channel=req.channel,
        eb_n0_db=req.eb_n0_db,
        num_symbols=req.num_symbols,
        fec_mode=req.fec_mode,
        use_interleaver=req.use_interleaver,
        ofdm_n=req.ofdm_n,
        cp_len=req.cp_len,
        equalizer=req.equalizer,
        cfo_norm=req.cfo_norm,
        phase_noise_deg=req.phase_noise_deg,
        seed=req.seed,
    )


@app.post("/api/ber-sweep")
async def api_ber_sweep(req: BerSweepReq) -> dict:
    if req.snr_max_db <= req.snr_min_db:
        raise HTTPException(400, "snr_max_db must exceed snr_min_db.")
    return dsp.simulate_ber_sweep(
        modulation=req.modulation,
        channel=req.channel,
        snr_min_db=req.snr_min_db,
        snr_max_db=req.snr_max_db,
        step_db=req.step_db,
        bits_per_point=req.bits_per_point,
        compare_hamming=req.compare_hamming,
        compare_viterbi=req.compare_viterbi,
        use_interleaver=req.use_interleaver,
        ofdm_n=req.ofdm_n,
        cp_len=req.cp_len,
        equalizer=req.equalizer,
        cfo_norm=req.cfo_norm,
        phase_noise_deg=req.phase_noise_deg,
        seed=req.seed,
    )


@app.post("/api/compare-modulations")
async def api_compare_modulations(req: CompareModsReq) -> dict:
    if req.snr_max_db <= req.snr_min_db:
        raise HTTPException(400, "snr_max_db must exceed snr_min_db.")
    return dsp.simulate_compare_modulations(
        channel=req.channel,
        snr_min_db=req.snr_min_db,
        snr_max_db=req.snr_max_db,
        step_db=req.step_db,
        bits_per_point=req.bits_per_point,
        seed=req.seed,
    )


@app.post("/api/ofdm-papr")
async def api_ofdm_papr(req: PaprReq) -> dict:
    return dsp.simulate_ofdm_papr_ccdf(
        modulation=req.modulation,
        ofdm_n=req.ofdm_n,
        num_symbols=req.num_symbols,
        oversample=req.oversample,
        clip_db=req.clip_db,
        seed=req.seed,
    )


@app.post("/api/transmit-text")
async def api_transmit_text(req: TextTxReq) -> dict:
    return dsp.transmit_text_demo(
        text=req.text,
        modulation=req.modulation,
        channel=req.channel,
        eb_n0_db=req.eb_n0_db,
        fec_mode=req.fec_mode,
        use_interleaver=req.use_interleaver,
        ofdm_n=req.ofdm_n,
        cp_len=req.cp_len,
        equalizer=req.equalizer,
        cfo_norm=req.cfo_norm,
        phase_noise_deg=req.phase_noise_deg,
        seed=req.seed,
    )


@app.post("/api/transmit-image")
async def api_transmit_image(
    modulation: str = Form("16-QAM"),
    channel: str = Form("AWGN"),
    eb_n0_db: float = Form(8.0),
    fec_mode: str = Form("NONE"),
    use_interleaver: bool = Form(False),
    ofdm_n: int = Form(64),
    cp_len: int = Form(16),
    equalizer: str = Form("MMSE"),
    cfo_norm: float = Form(0.0),
    phase_noise_deg: float = Form(0.0),
    seed: int = Form(42),
    file: UploadFile | None = File(None),
) -> dict:
    if modulation.upper() not in dsp.MODULATIONS:
        raise HTTPException(400, "Invalid modulation.")
    if channel.upper() not in dsp.CHANNELS:
        raise HTTPException(400, "Invalid channel.")
    fec = fec_mode.upper() if fec_mode.upper() in dsp.FEC_MODES else "NONE"
    snr_clamped = max(-4.0, min(30.0, float(eb_n0_db)))
    n_fft = ofdm_n if ofdm_n in dsp.OFDM_SIZES else 64
    eq = equalizer.upper() if equalizer.upper() in ("MMSE", "ZF") else "MMSE"

    img_bytes: bytes | None = None
    if file is not None and file.filename:
        raw = await file.read(MAX_IMAGE_UPLOAD_BYTES + 1)
        if len(raw) > MAX_IMAGE_UPLOAD_BYTES:
            raise HTTPException(413, "Image too large (max 4 MB).")
        img_bytes = raw
    try:
        return dsp.transmit_image_demo(
            image_bytes=img_bytes,
            modulation=modulation,
            channel=channel,
            eb_n0_db=snr_clamped,
            fec_mode=fec,
            use_interleaver=use_interleaver,
            ofdm_n=n_fft,
            cp_len=max(0, min(n_fft // 2, int(cp_len))),
            equalizer=eq,
            cfo_norm=max(-0.02, min(0.02, float(cfo_norm))),
            phase_noise_deg=max(0.0, min(15.0, float(phase_noise_deg))),
            seed=seed,
        )
    except Exception:
        raise HTTPException(400, "Invalid or unsupported image file.")
