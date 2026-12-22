/* CommLab REV 2.0 — Benchtop Signal Analyzer Client
 * Zero external dependencies. High-DPI HTML5 Canvas plots with crosshair cursors,
 * PNG export, CSV export, and real-time FastAPI baseband DSP integration.
 */

(() => {
  "use strict";

  const PALETTE = {
    bg: "#080a0d",
    gridMinor: "#141a23",
    gridMajor: "#212936",
    axis: "#344156",
    border: "#272d38",
    text: "#c8d0dd",
    dim: "#7b869a",
    muted: "#505b6d",
    amber: "#e5a93b",
    cyan: "#3ab8c8",
    green: "#46b97d",
    slate: "#6b8fd4",
    red: "#dc5252",
    magenta: "#c074b8",
  };

  const BPS_MAP = { BPSK: 1, QPSK: 2, "16-QAM": 4, "64-QAM": 6 };
  const RATE_MAP = { NONE: "1.00", HAMMING74: "0.57", CONV_VITERBI: "0.50" };
  const MONO = '"Cascadia Mono", "Consolas", "JetBrains Mono", ui-monospace, monospace';

  const state = {
    modulation: "QPSK",
    channel: "AWGN",
    fec_mode: "NONE",
    use_interleaver: false,
    eb_n0_db: 10.0,
    cfo_norm: 0.0,
    phase_noise_deg: 0.0,
    ofdm_n: 64,
    cp_len: 16,
    equalizer: "MMSE",
    seed: 42,
    ofdmView: "both",
    activeTab: "iq",
    berMode: "fec",
    lastConst: null,
    lastBerSweep: null,
    lastCompare: null,
    lastPapr: null,
    hover: { iq: null, psd: null, ber: null, papr: null },
  };

  const $ = (id) => document.getElementById(id);

  function fmtBer(v) {
    if (v === null || v === undefined) return "--";
    if (v === 0) return "0.00e+0";
    if (v >= 0.01) return v.toFixed(4);
    return v.toExponential(2);
  }

  function setStatus(mode, text, elapsedMs = null) {
    const led = $("sb-led");
    led.className = "led " + mode;
    $("sb-state").textContent = text;
    if (elapsedMs !== null) {
      $("sb-time").textContent = `${elapsedMs.toFixed(1)} ms`;
    }
  }

  function setGroupActive(groupId, val) {
    document.querySelectorAll(`#${groupId} .seg`).forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.val === String(val));
    });
  }

  function updateRailLabels() {
    $("rail-bps").textContent = `${BPS_MAP[state.modulation]} b/sym`;
    $("rail-ch-tag").textContent =
      state.channel === "OFDM_MULTIPATH" ? "MP-5" : state.channel === "RAYLEIGH" ? "FADE" : "LIN";
    $("rail-rate").textContent = `R=${RATE_MAP[state.fec_mode]}`;
    $("snr-val").textContent = `${state.eb_n0_db.toFixed(1)} dB`;
    $("cfo-val").textContent = `${state.cfo_norm >= 0 ? "+" : ""}${state.cfo_norm.toFixed(3)}`;
    $("pn-val").textContent = `${state.phase_noise_deg.toFixed(1)} deg`;
    $("cp-val").textContent = `${state.cp_len} smp`;

    const isOfdm = state.channel === "OFDM_MULTIPATH";
    $("ofdm-sec").classList.toggle("disabled", !isOfdm);
    $("ofdm-state-tag").textContent = isOfdm ? "ON" : "OFF";
    const isiRisk = isOfdm && state.cp_len < 4;
    $("isi-inline").classList.toggle("hidden", !isiRisk);
    $("sb-isi").textContent = isiRisk ? "WARN" : "OK";
    $("sb-isi").style.color = isiRisk ? PALETTE.red : PALETTE.green;

    const chShort = state.channel === "OFDM_MULTIPATH" ? "OFDM" : state.channel;
    $("header-cfg").textContent =
      `${state.modulation} · ${chShort} · ${state.fec_mode} · ${state.eb_n0_db.toFixed(1)} dB`;
    $("sb-seed").textContent = String(state.seed);
    const rateNum = state.fec_mode === "HAMMING74" ? 4 / 7 : state.fec_mode === "CONV_VITERBI" ? 0.5 : 1.0;
    $("sb-eff").textContent = `${(BPS_MAP[state.modulation] * rateNum).toFixed(3)} b/s/Hz`;
  }

  function linkParams() {
    return {
      modulation: state.modulation,
      channel: state.channel,
      fec_mode: state.fec_mode,
      use_interleaver: state.use_interleaver,
      eb_n0_db: state.eb_n0_db,
      cfo_norm: state.cfo_norm,
      phase_noise_deg: state.phase_noise_deg,
      ofdm_n: state.ofdm_n,
      cp_len: state.cp_len,
      equalizer: state.equalizer,
      seed: state.seed,
    };
  }

  async function postJson(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const msg = await res.text();
      throw new Error(`HTTP ${res.status}: ${msg}`);
    }
    return res.json();
  }

  // -----------------------------------------------------------------------
  // High-DPI Canvas Helpers
  // -----------------------------------------------------------------------

  function prepCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(240, Math.floor(rect.width || 500));
    const h = Math.max(150, Math.floor(rect.height || 300));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function exportCanvasPng(canvasId, filename) {
    const canvas = $(canvasId);
    if (!canvas) return;
    const link = document.createElement("a");
    link.download = filename;
    link.href = canvas.toDataURL("image/png");
    link.click();
  }

  function drawCornerLabel(ctx, text, x, y, color = PALETTE.dim, align = "left") {
    ctx.save();
    ctx.font = `10px ${MONO}`;
    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.textBaseline = "top";
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  // -----------------------------------------------------------------------
  // Plot 1: I/Q Constellation Diagram
  // -----------------------------------------------------------------------

  function drawConstellation() {
    const canvas = $("const-canvas");
    const { ctx, w, h } = prepCanvas(canvas);
    const data = state.lastConst;
    const padL = 42, padR = 16, padT = 22, padB = 28;
    const size = Math.min(w - padL - padR, h - padT - padB);
    const ox = padL + (w - padL - padR - size) / 2;
    const oy = padT + (h - padT - padB - size) / 2;
    const lim = 2.0;

    const toX = (v) => ox + ((v + lim) / (2 * lim)) * size;
    const toY = (v) => oy + ((lim - v) / (2 * lim)) * size;

    // Graticule box
    ctx.strokeStyle = PALETTE.gridMinor;
    ctx.lineWidth = 1;
    for (let g = -2.0; g <= 2.001; g += 0.5) {
      const x = Math.round(toX(g)) + 0.5;
      const y = Math.round(toY(g)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, oy);
      ctx.lineTo(x, oy + size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(ox, y);
      ctx.lineTo(ox + size, y);
      ctx.stroke();
    }

    // Major integer grid + axes
    ctx.strokeStyle = PALETTE.gridMajor;
    for (const g of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(toX(g), oy);
      ctx.lineTo(toX(g), oy + size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(ox, toY(g));
      ctx.lineTo(ox + size, toY(g));
      ctx.stroke();
    }

    ctx.strokeStyle = PALETTE.axis;
    ctx.beginPath();
    ctx.moveTo(ox, toY(0));
    ctx.lineTo(ox + size, toY(0));
    ctx.moveTo(toX(0), oy);
    ctx.lineTo(toX(0), oy + size);
    ctx.stroke();

    // Unit energy reference circle (Es = 1 => r = 1)
    ctx.save();
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = "#2b394d";
    ctx.beginPath();
    ctx.arc(toX(0), toY(0), size / (2 * lim), 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    // Frame border
    ctx.strokeStyle = PALETTE.border;
    ctx.strokeRect(ox, oy, size, size);

    // Axis ticks
    ctx.font = `10px ${MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const g of [-2, -1, 0, 1, 2]) {
      ctx.fillText(g.toFixed(0), toX(g), oy + size + 5);
    }
    ctx.fillStyle = PALETTE.dim;
    ctx.fillText("IN-PHASE (I)", ox + size / 2, oy + size + 16);

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillStyle = PALETTE.muted;
    for (const g of [-2, -1, 0, 1, 2]) {
      ctx.fillText(g.toFixed(0), ox - 6, toY(g));
    }

    if (data) {
      // Clip plotted points cleanly to analyzer viewport
      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, size, size);
      ctx.clip();

      // Received symbols (flat cyan dots)
      ctx.fillStyle = "rgba(58, 184, 200, 0.58)";
      for (const [ri, rq] of data.rx_points) {
        const px = toX(ri);
        const py = toY(rq);
        ctx.fillRect(px - 1.3, py - 1.3, 2.6, 2.6);
      }

      // Ideal Gray reference crosshairs (amber)
      ctx.strokeStyle = PALETTE.amber;
      ctx.lineWidth = 1.4;
      for (const [ii, iq] of data.ideal_points) {
        const px = toX(ii);
        const py = toY(iq);
        ctx.beginPath();
        ctx.moveTo(px - 5, py);
        ctx.lineTo(px + 5, py);
        ctx.moveTo(px, py - 5);
        ctx.lineTo(px, py + 5);
        ctx.stroke();
      }
      ctx.restore();

      const tag = `${data.modulation} · ${data.channel === "OFDM_MULTIPATH" ? "OFDM" : data.channel} · ${data.fec_mode}`;
      drawCornerLabel(ctx, tag, ox + 6, oy + 5, PALETTE.text);
      drawCornerLabel(ctx, `EVM ${data.evm_pct.toFixed(2)}% (${data.evm_db.toFixed(1)} dB)`, ox + size - 6, oy + 5, PALETTE.amber, "right");
      drawCornerLabel(ctx, `N=${data.rx_points.length} SYMS`, ox + 6, oy + size - 14, PALETTE.muted);
    } else {
      drawCornerLabel(ctx, "AWAITING ACQUISITION", ox + size / 2, oy + size / 2 - 5, PALETTE.muted, "center");
    }

    // Hover crosshair
    if (state.hover.iq) {
      const { mx, my } = state.hover.iq;
      if (mx >= ox && mx <= ox + size && my >= oy && my <= oy + size) {
        ctx.save();
        ctx.strokeStyle = "rgba(229, 169, 59, 0.45)";
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(mx, oy);
        ctx.lineTo(mx, oy + size);
        ctx.moveTo(ox, my);
        ctx.lineTo(ox + size, my);
        ctx.stroke();
        ctx.restore();
        const iv = ((mx - ox) / size) * 2 * lim - lim;
        const qv = lim - ((my - oy) / size) * 2 * lim;
        const mag = Math.hypot(iv, qv);
        $("iq-cursor").textContent = `I: ${iv >= 0 ? "+" : ""}${iv.toFixed(2)}  Q: ${qv >= 0 ? "+" : ""}${qv.toFixed(2)}  |r|: ${mag.toFixed(2)}`;
      }
    }
  }

  // -----------------------------------------------------------------------
  // Plot 2: Welch PSD (dB/Hz)
  // -----------------------------------------------------------------------

  function drawPsd() {
    const canvas = $("psd-canvas");
    const { ctx, w, h } = prepCanvas(canvas);
    const data = state.lastConst;
    const freqs = data?.channel_meta?.psd_freqs || [];
    const psd = data?.channel_meta?.psd_db || [];

    const padL = 44, padR = 14, padT = 18, padB = 26;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    if (!freqs.length || !psd.length) {
      ctx.strokeStyle = PALETTE.border;
      ctx.strokeRect(padL, padT, pw, ph);
      drawCornerLabel(ctx, "NO PSD DATA", padL + pw / 2, padT + ph / 2 - 5, PALETTE.muted, "center");
      return;
    }

    const pMax = Math.ceil((Math.max(...psd) + 3) / 5) * 5;
    const pMin = Math.max(pMax - 55, Math.floor((Math.min(...psd) - 2) / 5) * 5);
    const toX = (f) => padL + ((f + 0.5) / 1.0) * pw;
    const toY = (v) => padT + ((pMax - Math.max(pMin, Math.min(pMax, v))) / (pMax - pMin)) * ph;

    // Grid
    ctx.font = `9px ${MONO}`;
    ctx.strokeStyle = PALETTE.gridMinor;
    for (let db = pMin; db <= pMax; db += 10) {
      const y = Math.round(toY(db)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + pw, y);
      ctx.stroke();
      ctx.fillStyle = PALETTE.muted;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(`${db}`, padL - 5, y);
    }
    for (let f = -0.5; f <= 0.501; f += 0.25) {
      const x = Math.round(toX(f)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + ph);
      ctx.stroke();
      ctx.fillStyle = PALETTE.muted;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(f.toFixed(2), x, padT + ph + 4);
    }

    ctx.strokeStyle = PALETTE.border;
    ctx.strokeRect(padL, padT, pw, ph);

    // Subtle fill + crisp trace
    ctx.beginPath();
    ctx.moveTo(toX(freqs[0]), padT + ph);
    for (let i = 0; i < freqs.length; i++) ctx.lineTo(toX(freqs[i]), toY(psd[i]));
    ctx.lineTo(toX(freqs[freqs.length - 1]), padT + ph);
    ctx.closePath();
    ctx.fillStyle = "rgba(58, 184, 200, 0.11)";
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < freqs.length; i++) {
      const x = toX(freqs[i]);
      const y = toY(psd[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = PALETTE.cyan;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    drawCornerLabel(ctx, "NORMALIZED FREQ (f/fs)", padL + pw / 2, padT + ph + 15, PALETTE.dim, "center");
    drawCornerLabel(ctx, `WELCH PSD · RBW=1/${freqs.length}`, padL + 5, padT + 4, PALETTE.text);

    if (state.hover.psd) {
      const { mx } = state.hover.psd;
      if (mx >= padL && mx <= padL + pw) {
        const fNorm = ((mx - padL) / pw) - 0.5;
        let idx = 0;
        let bestD = Infinity;
        for (let i = 0; i < freqs.length; i++) {
          const d = Math.abs(freqs[i] - fNorm);
          if (d < bestD) { bestD = d; idx = i; }
        }
        const sx = toX(freqs[idx]);
        const sy = toY(psd[idx]);
        ctx.strokeStyle = "rgba(229, 169, 59, 0.55)";
        ctx.beginPath();
        ctx.moveTo(sx, padT);
        ctx.lineTo(sx, padT + ph);
        ctx.stroke();
        ctx.fillStyle = PALETTE.amber;
        ctx.fillRect(sx - 2.5, sy - 2.5, 5, 5);
        $("psd-cursor").textContent = `f/fs: ${freqs[idx].toFixed(3)}  P: ${psd[idx].toFixed(1)} dB/Hz`;
      }
    }
  }

  // -----------------------------------------------------------------------
  // Plot 3: OFDM |x[n]| & Channel |H(k)|
  // -----------------------------------------------------------------------

  function drawMiniSeries(ctx, vals, x, y, w, h, color, label, opts = {}) {
    ctx.strokeStyle = PALETTE.gridMinor;
    for (let i = 1; i < 4; i++) {
      const gy = y + (i / 4) * h;
      ctx.beginPath();
      ctx.moveTo(x, gy);
      ctx.lineTo(x + w, gy);
      ctx.stroke();
    }
    ctx.strokeStyle = PALETTE.border;
    ctx.strokeRect(x, y, w, h);

    const vMin = opts.min !== undefined ? opts.min : 0;
    const vMax = opts.max !== undefined ? opts.max : Math.max(...vals, 1) * 1.1;
    const span = Math.max(vMax - vMin, 1e-6);

    if (opts.cpMark && vals.length > opts.cpMark) {
      const cx = x + (opts.cpMark / (vals.length - 1)) * w;
      ctx.fillStyle = "rgba(229, 169, 59, 0.12)";
      ctx.fillRect(x, y, cx - x, h);
      ctx.strokeStyle = PALETTE.amber;
      ctx.beginPath();
      ctx.moveTo(cx, y);
      ctx.lineTo(cx, y + h);
      ctx.stroke();
    }

    ctx.beginPath();
    for (let i = 0; i < vals.length; i++) {
      const px = x + (i / Math.max(vals.length - 1, 1)) * w;
      const clamped = Math.max(vMin, Math.min(vMax, vals[i]));
      const py = y + h - ((clamped - vMin) / span) * h;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    drawCornerLabel(ctx, label, x + 5, y + 4, PALETTE.text);
    drawCornerLabel(ctx, vMax.toFixed(1), x - 4, y, PALETTE.muted, "right");
    drawCornerLabel(ctx, vMin.toFixed(1), x - 4, y + h - 10, PALETTE.muted, "right");
  }

  function drawOfdmDiag() {
    const canvas = $("ofdm-canvas");
    const { ctx, w, h } = prepCanvas(canvas);
    const meta = state.lastConst?.channel_meta;
    const wf = meta?.ofdm_waveform || [];
    const taps = meta?.channel_taps_db || [];

    const isiWarn = Boolean(meta?.isi_warning);
    $("isi-banner").classList.toggle("hidden", !isiWarn);

    if (!wf.length || !taps.length) {
      ctx.strokeStyle = PALETTE.border;
      ctx.strokeRect(12, 12, w - 24, h - 24);
      drawCornerLabel(ctx, "SELECT CHANNEL = OFDM TO INSPECT |x[n]| & |H(k)|", w / 2, h / 2 - 5, PALETTE.muted, "center");
      return;
    }

    const padL = 36, padR = 12, padT = 10, padB = 10;
    const innerW = w - padL - padR;
    const innerH = h - padT - padB;

    if (state.ofdmView === "time") {
      drawMiniSeries(ctx, wf, padL, padT, innerW, innerH, PALETTE.green, `TIME |x[n]| · CP=${meta.cp_len} SMP`, {
        min: 0,
        cpMark: meta.cp_len,
      });
    } else if (state.ofdmView === "freq") {
      drawMiniSeries(ctx, taps, padL, padT, innerW, innerH, PALETTE.amber, `FREQ |H(k)| (dB) · ${meta.equalizer} EQ`, {
        min: -25,
        max: 10,
      });
    } else {
      const gap = 10;
      const hh = (innerH - gap) / 2;
      drawMiniSeries(ctx, wf, padL, padT, innerW, hh, PALETTE.green, `TIME |x[n]| (CP=${meta.cp_len})`, {
        min: 0,
        cpMark: meta.cp_len,
      });
      drawMiniSeries(ctx, taps, padL, padT + hh + gap, innerW, hh, PALETTE.amber, `FREQ |H(k)| dB (${meta.equalizer})`, {
        min: -25,
        max: 10,
      });
    }
  }

  // -----------------------------------------------------------------------
  // Plot 4: Log-Scale BER Waterfall (FEC or 4-Mod Compare)
  // -----------------------------------------------------------------------

  function drawLogCurves(canvas, cfg) {
    const { ctx, w, h } = prepCanvas(canvas);
    const padL = 56, padR = 18, padT = 22, padB = 34;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    const xMin = cfg.xMin, xMax = cfg.xMax;
    const logMin = cfg.logMin, logMax = cfg.logMax;
    const floorVal = 10 ** logMin;

    const toX = (x) => padL + ((x - xMin) / Math.max(xMax - xMin, 1e-6)) * pw;
    const toY = (y) => {
      const ly = Math.log10(Math.max(floorVal, Math.min(1, y)));
      return padT + ((logMax - ly) / (logMax - logMin)) * ph;
    };

    // Decade horizontal grid
    ctx.font = `10px ${MONO}`;
    for (let dec = logMin; dec <= logMax; dec++) {
      const yMaj = Math.round(toY(10 ** dec)) + 0.5;
      ctx.strokeStyle = PALETTE.gridMajor;
      ctx.beginPath();
      ctx.moveTo(padL, yMaj);
      ctx.lineTo(padL + pw, yMaj);
      ctx.stroke();

      ctx.fillStyle = PALETTE.muted;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(`1e${dec}`, padL - 6, yMaj);

      if (dec < logMax) {
        ctx.strokeStyle = PALETTE.gridMinor;
        for (const m of [2, 3, 5, 7]) {
          const ym = Math.round(toY(m * 10 ** dec)) + 0.5;
          ctx.beginPath();
          ctx.moveTo(padL, ym);
          ctx.lineTo(padL + pw, ym);
          ctx.stroke();
        }
      }
    }

    // Vertical grid
    const xStep = cfg.xStep || 2;
    for (let xv = Math.ceil(xMin / xStep) * xStep; xv <= xMax + 1e-6; xv += xStep) {
      const x = Math.round(toX(xv)) + 0.5;
      ctx.strokeStyle = PALETTE.gridMinor;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + ph);
      ctx.stroke();
      ctx.fillStyle = PALETTE.muted;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(xv.toFixed(0), x, padT + ph + 5);
    }

    ctx.strokeStyle = PALETTE.border;
    ctx.strokeRect(padL, padT, pw, ph);

    // Axis labels
    drawCornerLabel(ctx, cfg.xLabel, padL + pw / 2, padT + ph + 19, PALETTE.dim, "center");
    if (cfg.corner) drawCornerLabel(ctx, cfg.corner, padL + 6, padT + 5, PALETTE.text);

    // Optional vertical marker (e.g., clip_db)
    if (cfg.vMark !== undefined && cfg.vMark >= xMin && cfg.vMark <= xMax) {
      const vx = toX(cfg.vMark);
      ctx.save();
      ctx.strokeStyle = PALETTE.red;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(vx, padT);
      ctx.lineTo(vx, padT + ph);
      ctx.stroke();
      ctx.restore();
      drawCornerLabel(ctx, `CLIP ${cfg.vMark.toFixed(1)} dB`, vx + 4, padT + 6, PALETTE.red);
    }

    // Plot series
    for (const s of cfg.series) {
      if (!s.ys || !s.ys.length) continue;
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, pw, ph);
      ctx.clip();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 1.6;
      if (s.dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let i = 0; i < s.xs.length; i++) {
        const px = toX(s.xs[i]);
        const py = toY(s.ys[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      if (s.markers) {
        ctx.fillStyle = s.color;
        for (let i = 0; i < s.xs.length; i++) {
          const px = toX(s.xs[i]);
          const py = toY(s.ys[i]);
          ctx.fillRect(px - 2.3, py - 2.3, 4.6, 4.6);
        }
      }
      ctx.restore();
    }

    // Hover crosshair readout
    if (cfg.hover && cfg.hover.mx >= padL && cfg.hover.mx <= padL + pw && cfg.hover.my >= padT && cfg.hover.my <= padT + ph) {
      const { mx, my } = cfg.hover;
      ctx.save();
      ctx.strokeStyle = "rgba(229, 169, 59, 0.45)";
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(mx, padT);
      ctx.lineTo(mx, padT + ph);
      ctx.moveTo(padL, my);
      ctx.lineTo(padL + pw, my);
      ctx.stroke();
      ctx.restore();

      const xv = xMin + ((mx - padL) / pw) * (xMax - xMin);
      const yv = 10 ** (logMax - ((my - padT) / ph) * (logMax - logMin));
      if (cfg.onCursor) cfg.onCursor(xv, yv);
    }
  }

  function drawBerPlot() {
    const canvas = $("ber-canvas");
    if (state.berMode === "compare" && state.lastCompare) {
      const cmp = state.lastCompare;
      const xs = cmp.snr_db;
      const colorMap = { BPSK: PALETTE.cyan, QPSK: PALETTE.green, "16-QAM": PALETTE.amber, "64-QAM": PALETTE.magenta };
      const series = [];
      for (const [mod, obj] of Object.entries(cmp.curves)) {
        series.push({ xs, ys: obj.theoretical, color: colorMap[mod], dashed: true, width: 1.2 });
        series.push({ xs, ys: obj.simulated, color: colorMap[mod], markers: true, width: 1.7 });
      }
      drawLogCurves(canvas, {
        xMin: xs[0], xMax: xs[xs.length - 1], xStep: 2, logMin: -5, logMax: 0,
        xLabel: "Eb / N0 (dB)",
        corner: `${cmp.channel} · 4-MOD PROAKIS COMPARISON (DASHED = THEORY)`,
        series,
        hover: state.hover.ber,
        onCursor: (xv, yv) => { $("ber-cursor").textContent = `Eb/N0: ${xv.toFixed(1)} dB  BER: ${fmtBer(yv)}`; },
      });
      $("ber-title").textContent = "PROAKIS 4-MODULATION BER COMPARISON (LOG SCALE)";
      $("ber-legend").innerHTML =
        `<span><i class="swatch cyan"></i> BPSK</span>` +
        `<span><i class="swatch green"></i> QPSK</span>` +
        `<span><i class="swatch amber"></i> 16-QAM</span>` +
        `<span><i class="swatch magenta"></i> 64-QAM</span>`;
      return;
    }

    const sw = state.lastBerSweep;
    if (!sw) {
      drawLogCurves(canvas, {
        xMin: 0, xMax: 16, xStep: 2, logMin: -5, logMax: 0,
        xLabel: "Eb / N0 (dB)", corner: "RUN FEC SWEEP OR COMPARE 4 MODS", series: [],
      });
      return;
    }
    const xs = sw.snr_db;
    drawLogCurves(canvas, {
      xMin: xs[0], xMax: xs[xs.length - 1], xStep: Math.max(1, Number($("ber-step").value) || 2),
      logMin: -5, logMax: 0,
      xLabel: "Eb / N0 (dB)",
      corner: `${sw.modulation} · ${sw.channel} · ${sw.bits_per_point} BITS/PT${sw.use_interleaver ? " · INTL16" : ""}`,
      series: [
        { xs, ys: sw.ber_theoretical, color: PALETTE.cyan, dashed: true, width: 1.4 },
        { xs, ys: sw.ber_uncoded, color: PALETTE.amber, markers: true, width: 1.7 },
        { xs, ys: sw.ber_hamming, color: PALETTE.slate, markers: true, width: 1.6 },
        { xs, ys: sw.ber_viterbi, color: PALETTE.green, markers: true, width: 1.7 },
      ],
      hover: state.hover.ber,
      onCursor: (xv, yv) => { $("ber-cursor").textContent = `Eb/N0: ${xv.toFixed(1)} dB  BER: ${fmtBer(yv)}`; },
    });
    $("ber-title").textContent = "BER vs Eb/N0 WATERFALL (FEC COMPARISON)";
    $("ber-legend").innerHTML =
      `<span><i class="swatch cyan"></i> THEORY (UNCODED)</span>` +
      `<span><i class="swatch amber"></i> SIM UNCODED</span>` +
      `<span><i class="swatch slate"></i> SIM HAMMING (7,4)</span>` +
      `<span><i class="swatch green"></i> SIM VITERBI (2,1,3)</span>`;
  }

  function renderBerTable() {
    const tbody = $("ber-table").querySelector("tbody");
    const thead = $("ber-table").querySelector("thead");

    if (state.berMode === "compare" && state.lastCompare) {
      const cmp = state.lastCompare;
      thead.innerHTML = `<tr><th>Eb/N0 (dB)</th><th>BPSK SIM</th><th>QPSK SIM</th><th>16-QAM SIM</th><th>64-QAM SIM</th></tr>`;
      tbody.innerHTML = cmp.snr_db.map((snr, i) => `
        <tr>
          <td>${snr.toFixed(1)}</td>
          <td class="cyan">${fmtBer(cmp.curves["BPSK"].simulated[i])}</td>
          <td class="green">${fmtBer(cmp.curves["QPSK"].simulated[i])}</td>
          <td class="amber">${fmtBer(cmp.curves["16-QAM"].simulated[i])}</td>
          <td>${fmtBer(cmp.curves["64-QAM"].simulated[i])}</td>
        </tr>`).join("");
      return;
    }

    const sw = state.lastBerSweep;
    if (!sw) return;
    thead.innerHTML = `<tr><th>Eb/N0 (dB)</th><th>THEORY</th><th>UNCODED</th><th>HAMMING (7,4)</th><th>VITERBI (2,1,3)</th></tr>`;
    tbody.innerHTML = sw.snr_db.map((snr, i) => `
      <tr>
        <td>${snr.toFixed(1)}</td>
        <td class="cyan">${fmtBer(sw.ber_theoretical[i])}</td>
        <td class="amber">${fmtBer(sw.ber_uncoded[i])}</td>
        <td class="slate">${fmtBer(sw.ber_hamming ? sw.ber_hamming[i] : null)}</td>
        <td class="green">${fmtBer(sw.ber_viterbi ? sw.ber_viterbi[i] : null)}</td>
      </tr>`).join("");
  }

  // -----------------------------------------------------------------------
  // Plot 5: OFDM PAPR CCDF
  // -----------------------------------------------------------------------

  function drawPaprPlot() {
    const canvas = $("papr-canvas");
    const d = state.lastPapr;
    if (!d) {
      drawLogCurves(canvas, {
        xMin: 3, xMax: 12.5, xStep: 1, logMin: -3, logMax: 0,
        xLabel: "PAPR0 (dB)", corner: "CLICK COMPUTE CCDF", series: [],
      });
      return;
    }
    drawLogCurves(canvas, {
      xMin: d.thresholds_db[0],
      xMax: d.thresholds_db[d.thresholds_db.length - 1],
      xStep: 1,
      logMin: -3,
      logMax: 0,
      xLabel: "PAPR0 (dB)",
      corner: `${d.modulation} · N=${d.ofdm_n} · ${d.oversample}x OV · ${d.num_symbols} SYMS`,
      vMark: d.clip_db,
      series: [
        { xs: d.thresholds_db, ys: d.ccdf_unclipped, color: PALETTE.amber, width: 1.8 },
        { xs: d.thresholds_db, ys: d.ccdf_clipped, color: PALETTE.green, width: 1.8 },
      ],
      hover: state.hover.papr,
      onCursor: (xv, yv) => { $("papr-cursor").textContent = `PAPR0: ${xv.toFixed(2)} dB  Pr: ${fmtBer(yv)}`; },
    });
  }

  // -----------------------------------------------------------------------
  // API Actions
  // -----------------------------------------------------------------------

  async function runConstellation() {
    setStatus("busy", "ACQ IQ");
    try {
      const data = await postJson("/api/constellation", { ...linkParams(), num_symbols: 1024 });
      state.lastConst = data;

      $("kpi-ber").textContent = fmtBer(data.ber);
      $("kpi-biterr").textContent = `${data.bit_errors} / ${data.total_bits} bits`;
      $("kpi-theo").textContent = fmtBer(data.theoretical_ber);
      $("kpi-channel").textContent = data.channel;
      $("kpi-evm").textContent = `${data.evm_pct.toFixed(2)}%`;
      $("kpi-evm-db").textContent = `${data.evm_db.toFixed(2)} dB`;
      $("kpi-eff").textContent = `${data.spectral_efficiency.toFixed(2)} b/s/Hz`;
      $("kpi-fec").textContent = data.fec_mode + (data.use_interleaver ? " + INTL" : "");
      $("kpi-corr").textContent = String(data.corrected_errors);
      $("kpi-sym-cnt").textContent = `${data.total_symbols} syms`;

      const m = data.channel_meta || {};
      $("meta-esn0").textContent = `${m.snr_es_n0_db?.toFixed(2) ?? "--"} dB`;
      $("meta-rate").textContent = `${m.code_rate?.toFixed(4) ?? "1.0000"}`;
      $("meta-cfo").textContent = `${m.cfo_norm >= 0 ? "+" : ""}${(m.cfo_norm || 0).toFixed(3)}`;
      $("meta-pn").textContent = `${(m.phase_noise_deg || 0).toFixed(1)} deg`;
      $("meta-chinfo").textContent =
        data.channel === "OFDM_MULTIPATH"
          ? `N=${m.ofdm_n} CP=${m.cp_len} ${m.equalizer}`
          : data.channel === "RAYLEIGH"
          ? `FADE ${m.avg_fade_db ?? 0} dB`
          : "AWGN";
      $("meta-seed").textContent = String(data.seed ?? "RND");

      drawConstellation();
      drawPsd();
      drawOfdmDiag();
      setStatus("ready", "READY", data.elapsed_ms);
    } catch (err) {
      setStatus("err", "ERR");
      console.error(err);
    }
  }

  async function runBerSweep() {
    setStatus("busy", "SWEEP");
    $("ber-run-btn").disabled = true;
    const t0 = performance.now();
    try {
      const data = await postJson("/api/ber-sweep", {
        modulation: state.modulation,
        channel: state.channel,
        snr_min_db: Number($("ber-min").value),
        snr_max_db: Number($("ber-max").value),
        step_db: Number($("ber-step").value),
        bits_per_point: Number($("ber-bits").value),
        compare_hamming: true,
        compare_viterbi: true,
        use_interleaver: state.use_interleaver,
        ofdm_n: state.ofdm_n,
        cp_len: state.cp_len,
        equalizer: state.equalizer,
        cfo_norm: state.cfo_norm,
        phase_noise_deg: state.phase_noise_deg,
        seed: state.seed,
      });
      state.berMode = "fec";
      state.lastBerSweep = data;
      $("ber-csv-btn").disabled = false;
      $("ber-elapsed").textContent = `${data.elapsed_ms.toFixed(1)} ms`;
      drawBerPlot();
      renderBerTable();
      setStatus("ready", "READY", data.elapsed_ms);
    } catch (err) {
      setStatus("err", "SWEEP ERR");
      console.error(err);
    } finally {
      $("ber-run-btn").disabled = false;
    }
    void t0;
  }

  async function runCompareMods() {
    setStatus("busy", "4-MOD CMP");
    $("ber-cmp-btn").disabled = true;
    const t0 = performance.now();
    try {
      const data = await postJson("/api/compare-modulations", {
        channel: state.channel,
        snr_min_db: Number($("ber-min").value),
        snr_max_db: Math.max(Number($("ber-max").value), 16),
        step_db: Math.max(1, Number($("ber-step").value)),
        bits_per_point: Math.min(20000, Number($("ber-bits").value)),
        seed: state.seed,
      });
      const dt = performance.now() - t0;
      state.berMode = "compare";
      state.lastCompare = data;
      $("ber-csv-btn").disabled = false;
      $("ber-elapsed").textContent = `${dt.toFixed(1)} ms`;
      drawBerPlot();
      renderBerTable();
      setStatus("ready", "READY", dt);
    } catch (err) {
      setStatus("err", "CMP ERR");
      console.error(err);
    } finally {
      $("ber-cmp-btn").disabled = false;
    }
  }

  function exportBerCsv() {
    let lines = [];
    let fname = "commlab_ber_sweep.csv";
    if (state.berMode === "compare" && state.lastCompare) {
      const c = state.lastCompare;
      fname = `commlab_4mod_${c.channel.toLowerCase()}.csv`;
      lines.push("eb_n0_db,bpsk_theo,bpsk_sim,qpsk_theo,qpsk_sim,qam16_theo,qam16_sim,qam64_theo,qam64_sim");
      c.snr_db.forEach((s, i) => {
        lines.push([
          s,
          c.curves["BPSK"].theoretical[i], c.curves["BPSK"].simulated[i],
          c.curves["QPSK"].theoretical[i], c.curves["QPSK"].simulated[i],
          c.curves["16-QAM"].theoretical[i], c.curves["16-QAM"].simulated[i],
          c.curves["64-QAM"].theoretical[i], c.curves["64-QAM"].simulated[i],
        ].join(","));
      });
    } else if (state.lastBerSweep) {
      const sw = state.lastBerSweep;
      fname = `commlab_${sw.modulation.toLowerCase()}_${sw.channel.toLowerCase()}.csv`;
      lines.push("eb_n0_db,ber_theoretical,ber_uncoded,ber_hamming74,ber_viterbi_k3");
      sw.snr_db.forEach((s, i) => {
        lines.push([
          s,
          sw.ber_theoretical[i],
          sw.ber_uncoded[i],
          sw.ber_hamming ? sw.ber_hamming[i] : "",
          sw.ber_viterbi ? sw.ber_viterbi[i] : "",
        ].join(","));
      });
    } else {
      return;
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fname;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function runPapr() {
    setStatus("busy", "PAPR CCDF");
    $("papr-run-btn").disabled = true;
    const t0 = performance.now();
    try {
      const data = await postJson("/api/ofdm-papr", {
        modulation: state.modulation,
        ofdm_n: Number($("papr-n").value),
        num_symbols: Number($("papr-syms").value),
        oversample: Number($("papr-ov").value),
        clip_db: Number($("papr-clip").value),
        seed: state.seed,
      });
      state.lastPapr = data;
      $("papr-mean").textContent = `${data.stats.mean_db.toFixed(2)} dB`;
      $("papr-p99").textContent = `${data.stats.p99_db.toFixed(2)} dB`;
      $("papr-max").textContent = `${data.stats.max_db.toFixed(2)} dB`;
      $("papr-clip-max").textContent = `${data.stats.clipped_max_db.toFixed(2)} dB`;
      $("papr-meta-cfg").textContent = `N=${data.ofdm_n} · ${data.oversample}x`;
      $("papr-clip-thr").textContent = `thr: ${data.clip_db.toFixed(1)} dB`;
      $("papr-csv-btn").disabled = false;
      drawPaprPlot();
      setStatus("ready", "READY", performance.now() - t0);
    } catch (err) {
      setStatus("err", "PAPR ERR");
      console.error(err);
    } finally {
      $("papr-run-btn").disabled = false;
    }
  }

  function exportPaprCsv() {
    const d = state.lastPapr;
    if (!d) return;
    const lines = ["papr0_db,ccdf_unclipped,ccdf_clipped"];
    d.thresholds_db.forEach((t, i) => lines.push(`${t},${d.ccdf_unclipped[i]},${d.ccdf_clipped[i]}`));
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `commlab_papr_n${d.ofdm_n}_${d.oversample}x.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function runTextTx() {
    setStatus("busy", "TX TEXT");
    const t0 = performance.now();
    try {
      const data = await postJson("/api/transmit-text", {
        ...linkParams(),
        text: $("tx-text-input").value,
      });
      $("txt-err").textContent = String(data.bit_errors);
      $("txt-bits").textContent = `${data.total_bits} bits`;
      $("txt-ber").textContent = fmtBer(data.ber);
      $("txt-fec").textContent = data.fec_mode;
      $("txt-corr").textContent = String(data.corrected_errors);
      const st = $("txt-status");
      st.textContent = data.exact_match ? "PASS" : "CORRUPT";
      st.className = "kpi-val " + (data.exact_match ? "green" : "red");
      $("tx-out").textContent = data.tx_text;
      $("rx-out").textContent = data.rx_text;
      $("tx-len").textContent = `${new TextEncoder().encode(data.tx_text).length} B`;
      $("rx-len").textContent = `${new TextEncoder().encode(data.rx_text).length} B`;

      const errSet = new Set(data.error_indices || []);
      const bits = data.rx_bits_preview || "";
      const box = $("bit-diff-view");
      box.classList.remove("muted");
      const rows = [];
      for (let start = 0; start < bits.length; start += 32) {
        const idxLbl = String(start).padStart(3, "0");
        let cells = "";
        for (let b = start; b < Math.min(start + 32, bits.length); b++) {
          const gap = (b - start + 1) % 8 === 0 && b < start + 31 ? " byte-gap" : "";
          const cls = errSet.has(b) ? "bit-cell err" + gap : "bit-cell" + gap;
          cells += `<span class="${cls}">${bits[b]}</span>`;
        }
        rows.push(`<div class="bit-row"><span class="bit-idx">${idxLbl}</span>${cells}</div>`);
      }
      box.innerHTML = rows.join("");
      setStatus("ready", "READY", performance.now() - t0);
    } catch (err) {
      setStatus("err", "TX ERR");
      console.error(err);
    }
  }

  async function runImageTx() {
    setStatus("busy", "TX IMG");
    $("tx-img-btn").disabled = true;
    const t0 = performance.now();
    try {
      const fd = new FormData();
      fd.append("modulation", state.modulation);
      fd.append("channel", state.channel);
      fd.append("eb_n0_db", String(state.eb_n0_db));
      fd.append("fec_mode", state.fec_mode);
      fd.append("use_interleaver", String(state.use_interleaver));
      fd.append("ofdm_n", String(state.ofdm_n));
      fd.append("cp_len", String(state.cp_len));
      fd.append("equalizer", state.equalizer);
      fd.append("cfo_norm", String(state.cfo_norm));
      fd.append("phase_noise_deg", String(state.phase_noise_deg));
      fd.append("seed", String(state.seed));
      const f = $("tx-img-file").files[0];
      if (f) fd.append("file", f);

      const res = await fetch("/api/transmit-image", { method: "POST", body: fd });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      $("img-psnr").textContent = data.psnr_db >= 99 ? "INF (LOSSLESS)" : `${data.psnr_db.toFixed(2)} dB`;
      $("img-ber").textContent = fmtBer(data.ber);
      $("img-bits").textContent = `${data.total_bits} bits`;
      $("img-err").textContent = String(data.bit_errors);
      $("img-dim").textContent = `${data.dimensions} RGB`;
      $("img-corr").textContent = String(data.corrected_errors);
      $("img-fec").textContent = data.fec_mode;
      $("img-tx-preview").src = data.tx_image;
      $("img-rx-preview").src = data.rx_image;
      $("img-rx-meta").textContent = `PSNR ${data.psnr_db.toFixed(1)} dB`;
      setStatus("ready", "READY", performance.now() - t0);
    } catch (err) {
      setStatus("err", "IMG ERR");
      console.error(err);
    } finally {
      $("tx-img-btn").disabled = false;
    }
  }

  function redrawActive() {
    if (state.activeTab === "iq") {
      drawConstellation();
      drawPsd();
      drawOfdmDiag();
    } else if (state.activeTab === "ber") {
      drawBerPlot();
    } else if (state.activeTab === "papr") {
      drawPaprPlot();
    }
  }

  // -----------------------------------------------------------------------
  // Event Binding
  // -----------------------------------------------------------------------

  function bindEvents() {
    // Tabs
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        state.activeTab = target;
        document.querySelectorAll(".tab").forEach((b) => {
          const act = b === btn;
          b.classList.toggle("active", act);
          b.setAttribute("aria-selected", act ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `tab-${target}`);
        });
        requestAnimationFrame(() => {
          redrawActive();
          if (target === "papr" && !state.lastPapr) runPapr();
          if (target === "text" && $("tx-out").textContent === "--") runTextTx();
          if (target === "image" && !$("img-tx-preview").src) runImageTx();
        });
      });
    });

    // Segmented controls
    document.querySelectorAll("#mod-group .seg").forEach((b) => {
      b.addEventListener("click", () => {
        state.modulation = b.dataset.val;
        setGroupActive("mod-group", state.modulation);
        updateRailLabels();
        runConstellation();
      });
    });

    document.querySelectorAll("#ch-group .seg").forEach((b) => {
      b.addEventListener("click", () => {
        state.channel = b.dataset.val;
        setGroupActive("ch-group", state.channel);
        updateRailLabels();
        runConstellation();
      });
    });

    document.querySelectorAll("#fec-group .seg").forEach((b) => {
      b.addEventListener("click", () => {
        state.fec_mode = b.dataset.val;
        setGroupActive("fec-group", state.fec_mode);
        updateRailLabels();
        runConstellation();
      });
    });

    $("intl-toggle").addEventListener("change", (e) => {
      state.use_interleaver = e.target.checked;
      runConstellation();
    });

    document.querySelectorAll("#ofdm-n-group .seg").forEach((b) => {
      b.addEventListener("click", () => {
        state.ofdm_n = Number(b.dataset.val);
        $("papr-n").value = String(state.ofdm_n);
        setGroupActive("ofdm-n-group", state.ofdm_n);
        runConstellation();
      });
    });

    document.querySelectorAll("#eq-group .seg").forEach((b) => {
      b.addEventListener("click", () => {
        state.equalizer = b.dataset.val;
        setGroupActive("eq-group", state.equalizer);
        runConstellation();
      });
    });

    document.querySelectorAll("#ofdm-view-group .seg").forEach((b) => {
      b.addEventListener("click", () => {
        state.ofdmView = b.dataset.val;
        setGroupActive("ofdm-view-group", state.ofdmView);
        drawOfdmDiag();
      });
    });

    // Debounced live sliders
    let liveTimer = null;
    const triggerLive = () => {
      clearTimeout(liveTimer);
      liveTimer = setTimeout(runConstellation, 60);
    };

    $("snr-slider").addEventListener("input", (e) => {
      state.eb_n0_db = Number(e.target.value);
      updateRailLabels();
      triggerLive();
    });
    $("cfo-slider").addEventListener("input", (e) => {
      state.cfo_norm = Number(e.target.value);
      updateRailLabels();
      triggerLive();
    });
    $("pn-slider").addEventListener("input", (e) => {
      state.phase_noise_deg = Number(e.target.value);
      updateRailLabels();
      triggerLive();
    });
    $("cp-slider").addEventListener("input", (e) => {
      state.cp_len = Number(e.target.value);
      updateRailLabels();
      triggerLive();
    });

    $("seed-input").addEventListener("change", (e) => {
      state.seed = Math.max(0, Math.min(999999, Math.floor(Number(e.target.value) || 0)));
      e.target.value = String(state.seed);
      updateRailLabels();
    });

    $("rnd-seed-btn").addEventListener("click", () => {
      state.seed = Math.floor(Math.random() * 999999);
      $("seed-input").value = String(state.seed);
      updateRailLabels();
      runConstellation();
    });

    $("run-btn").addEventListener("click", () => {
      if (state.activeTab === "iq") runConstellation();
      else if (state.activeTab === "ber") runBerSweep();
      else if (state.activeTab === "papr") runPapr();
      else if (state.activeTab === "text") runTextTx();
      else if (state.activeTab === "image") runImageTx();
    });

    $("quick-sweep-btn").addEventListener("click", () => {
      document.querySelector('.tab[data-tab="ber"]').click();
      runBerSweep();
    });

    $("reset-btn").addEventListener("click", () => {
      Object.assign(state, {
        modulation: "QPSK",
        channel: "AWGN",
        fec_mode: "NONE",
        use_interleaver: false,
        eb_n0_db: 10.0,
        cfo_norm: 0.0,
        phase_noise_deg: 0.0,
        ofdm_n: 64,
        cp_len: 16,
        equalizer: "MMSE",
        seed: 42,
      });
      setGroupActive("mod-group", state.modulation);
      setGroupActive("ch-group", state.channel);
      setGroupActive("fec-group", state.fec_mode);
      setGroupActive("ofdm-n-group", state.ofdm_n);
      setGroupActive("eq-group", state.equalizer);
      $("intl-toggle").checked = false;
      $("snr-slider").value = "10";
      $("cfo-slider").value = "0";
      $("pn-slider").value = "0";
      $("cp-slider").value = "16";
      $("seed-input").value = "42";
      updateRailLabels();
      runConstellation();
    });

    // Tab buttons
    $("ber-run-btn").addEventListener("click", runBerSweep);
    $("ber-cmp-btn").addEventListener("click", runCompareMods);
    $("ber-csv-btn").addEventListener("click", exportBerCsv);
    $("papr-run-btn").addEventListener("click", runPapr);
    $("papr-csv-btn").addEventListener("click", exportPaprCsv);
    $("tx-text-btn").addEventListener("click", runTextTx);
    document.querySelectorAll(".preset-btn").forEach((b) => {
      b.addEventListener("click", () => {
        $("tx-text-input").value = b.dataset.txt;
        runTextTx();
      });
    });

    $("tx-img-btn").addEventListener("click", runImageTx);
    $("tx-img-file").addEventListener("change", (e) => {
      const f = e.target.files[0];
      $("img-file-name").textContent = f ? `FILE: ${f.name} (${(f.size / 1024).toFixed(1)} KB)` : "DEFAULT: SMPTE CALIBRATION PATTERN (64x64)";
    });
    $("tx-img-clear").addEventListener("click", () => {
      $("tx-img-file").value = "";
      $("img-file-name").textContent = "DEFAULT: SMPTE CALIBRATION PATTERN (64x64)";
      runImageTx();
    });

    // PNG Exports
    $("save-iq-btn").addEventListener("click", () => exportCanvasPng("const-canvas", `commlab_iq_${state.modulation}.png`));
    $("save-psd-btn").addEventListener("click", () => exportCanvasPng("psd-canvas", `commlab_psd_${state.channel}.png`));
    $("save-ofdm-btn").addEventListener("click", () => exportCanvasPng("ofdm-canvas", `commlab_ofdm_n${state.ofdm_n}.png`));
    $("save-ber-btn").addEventListener("click", () => exportCanvasPng("ber-canvas", "commlab_ber_waterfall.png"));
    $("save-papr-btn").addEventListener("click", () => exportCanvasPng("papr-canvas", `commlab_papr_ccdf_n${state.ofdm_n}.png`));

    // Crosshair hover listeners
    const wireHover = (canvasId, key, redrawFn, defaultText, cursorId) => {
      const cv = $(canvasId);
      cv.addEventListener("mousemove", (e) => {
        const r = cv.getBoundingClientRect();
        state.hover[key] = { mx: e.clientX - r.left, my: e.clientY - r.top };
        redrawFn();
      });
      cv.addEventListener("mouseleave", () => {
        state.hover[key] = null;
        $(cursorId).textContent = defaultText;
        redrawFn();
      });
    };

    wireHover("const-canvas", "iq", drawConstellation, "I: --  Q: --  |r|: --", "iq-cursor");
    wireHover("psd-canvas", "psd", drawPsd, "f/fs: --  P: --", "psd-cursor");
    wireHover("ber-canvas", "ber", drawBerPlot, "Eb/N0: --  BER: --", "ber-cursor");
    wireHover("papr-canvas", "papr", drawPaprPlot, "PAPR0: -- dB  Pr: --", "papr-cursor");

    window.addEventListener("resize", () => requestAnimationFrame(redrawActive));
  }

  bindEvents();
  updateRailLabels();
  runConstellation();
})();
