/**
 * Pure black (#000000) full-screen canvas extension for Obito & Rin white-on-black dot-matrix.
 * Matches obito_rin.py 32-level monochrome palette, 4x4 Bayer dithering, and 5x5 circular dot kernel.
 */
(function () {
  "use strict";

  const BASE_W = 170;
  const BASE_H = 96;
  const CELL_SIZE = 5;

  const PALETTE_HEX = ["#000000"];
  for (let i = 0; i < 31; i++) {
    const v = Math.round(24 + (i * (255 - 24)) / 30);
    const hx = v.toString(16).padStart(2, "0");
    PALETTE_HEX.push(`#${hx}${hx}${hx}`);
  }

  const BAYER_4X4 = [
    0 / 16, 8 / 16, 2 / 16, 10 / 16,
    12 / 16, 4 / 16, 14 / 16, 6 / 16,
    3 / 16, 11 / 16, 1 / 16, 9 / 16,
    15 / 16, 7 / 16, 13 / 16, 5 / 16,
  ];

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(x) {
    const t = clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  }

  function posMod(v, m) {
    const r = v % m;
    return r < 0 ? r + m : r;
  }

  const PALETTE_F32 = new Float32Array(PALETTE_HEX.length * 3);
  const PALETTE_U8 = new Uint8Array(PALETTE_HEX.length * 3);
  const PALETTE_LUM_IDX = new Uint8Array(PALETTE_HEX.length);
  const DOT_LEVELS = 32;
  for (let i = 0; i < PALETTE_HEX.length; i++) {
    const h = PALETTE_HEX[i].slice(1);
    const r = parseInt(h.slice(0, 2), 16);
    const g = parseInt(h.slice(2, 4), 16);
    const b = parseInt(h.slice(4, 6), 16);
    PALETTE_U8[i * 3] = r;
    PALETTE_U8[i * 3 + 1] = g;
    PALETTE_U8[i * 3 + 2] = b;
    const rf = r / 255.0;
    const gf = g / 255.0;
    const bf = b / 255.0;
    PALETTE_F32[i * 3] = rf;
    PALETTE_F32[i * 3 + 1] = gf;
    PALETTE_F32[i * 3 + 2] = bf;
    const lum = 0.30 * rf + 0.59 * gf + 0.11 * bf;
    PALETTE_LUM_IDX[i] = clamp(Math.round(lum * (DOT_LEVELS - 1)), 0, DOT_LEVELS - 1);
  }

  const DOT_LUT_Q = new Uint16Array(DOT_LEVELS * 25);
  (function buildDotKernels() {
    const center = (CELL_SIZE - 1) * 0.5;
    for (let l = 0; l < DOT_LEVELS; l++) {
      const lum = l / (DOT_LEVELS - 1);
      const rad = 1.55 + 0.65 * lum;
      for (let dy = 0; dy < CELL_SIZE; dy++) {
        for (let dx = 0; dx < CELL_SIZE; dx++) {
          const dist = Math.hypot(dx - center, dy - center);
          const disc = 1.0 - smoothstep((dist - (rad - 0.65)) / 1.15);
          const core = Math.exp(-0.55 * dist * dist);
          const w = 0.04 + 0.96 * (0.90 * disc + 0.10 * core);
          DOT_LUT_Q[l * 25 + dy * 5 + dx] = clamp(Math.round(w * 256.0), 0, 256);
        }
      }
    }
  })();

  const PALETTE_DOT_U32 = new Uint32Array(PALETTE_HEX.length * 25);
  for (let p = 0; p < PALETTE_HEX.length; p++) {
    const r0 = PALETTE_U8[p * 3];
    const g0 = PALETTE_U8[p * 3 + 1];
    const b0 = PALETTE_U8[p * 3 + 2];
    const lumIdx = PALETTE_LUM_IDX[p];
    for (let k = 0; k < 25; k++) {
      const w = DOT_LUT_Q[lumIdx * 25 + k];
      const rr = (r0 * w) >> 8;
      const gg = (g0 * w) >> 8;
      const bb = (b0 * w) >> 8;
      PALETTE_DOT_U32[p * 25 + k] = (255 << 24) | (bb << 16) | (gg << 8) | rr;
    }
  }

  class ExtendedDotMatrixScene {
    constructor(xMin, xMax, yMin, yMax) {
      this.xMin = xMin;
      this.xMax = xMax;
      this.yMin = yMin;
      this.yMax = yMax;
      this.gridW = xMax - xMin;
      this.gridH = yMax - yMin;
      this.nCells = this.gridW * this.gridH;
      this.pixW = this.gridW * CELL_SIZE;
      this.pixH = this.gridH * CELL_SIZE;

      this.halfW = Math.max(1, Math.floor(this.gridW / 2));
      this.halfH = Math.max(1, Math.floor(this.gridH / 2));

      this.bayer = new Float32Array(this.nCells);
      this.preloadVal = new Float32Array(this.nCells);

      for (let gy = 0; gy < this.gridH; gy++) {
        const wy = this.yMin + gy;
        const by = posMod(wy, 4);
        for (let gx = 0; gx < this.gridW; gx++) {
          const wx = this.xMin + gx;
          const bx = posMod(wx, 4);
          const i = gy * this.gridW + gx;
          this.bayer[i] = BAYER_4X4[by * 4 + bx];

          // Minimal white dot-matrix Tobi silhouette for pre-load buffering (pure #000000 background)
          const dxT = wx - 85.0;
          const dyT = wy - 41.0;
          const headDist = Math.hypot(dxT, wy - 28.5);
          const isHead = headDist < 3.8;
          const isTorso = Math.abs(dxT) < 5.5 + Math.max(0, dyT) * 0.35 && wy >= 31 && wy <= 49;
          const isArm = wy >= 37 && wy <= 42 && wx >= 70 && wx <= 84 && Math.abs(wy - (41 - (84 - wx) * 0.18)) < 2.2;
          let v = 0.0;
          if (isHead || isTorso || isArm) {
            if (isHead && dxT >= -1.2 && dxT <= 2.4 && wy >= 26.5 && wy <= 31.0) {
              v = 0.85;
            } else if (isTorso && Math.abs(dxT - 1.2) < 2.0 && Math.abs(wy - 38.0) < 1.6) {
              v = 0.78;
            } else if (headDist > 2.6 || Math.abs(dxT) > 4.6) {
              v = 0.56;
            } else {
              v = 0.34;
            }
          }
          this.preloadVal[i] = v;
        }
      }
    }

    renderToImageData(_tSec, mainData, hazeData, bloomData, skipCenter) {
      const out32 = new Uint32Array(mainData.data.buffer);
      out32.fill(0xff000000);

      if (!skipCenter) {
        const gw = this.gridW;
        const gh = this.gridH;
        const pixW = this.pixW;
        for (let gy = 0; gy < gh; gy++) {
          const basePy = gy * CELL_SIZE;
          for (let gx = 0; gx < gw; gx++) {
            const i = gy * gw + gx;
            const v = this.preloadVal[i];
            if (v < 0.02) continue;
            const d = clamp(v + (this.bayer[i] - 0.5) * 0.032, 0.03, 1.0);
            const pIdx = clamp(Math.round(d * 31.0), 1, 31);
            const dotBase = pIdx * 25;
            const basePx = gx * CELL_SIZE;
            for (let dy = 0; dy < 5; dy++) {
              const rowOff = (basePy + dy) * pixW + basePx;
              const kOff = dotBase + dy * 5;
              out32[rowOff] = PALETTE_DOT_U32[kOff];
              out32[rowOff + 1] = PALETTE_DOT_U32[kOff + 1];
              out32[rowOff + 2] = PALETTE_DOT_U32[kOff + 2];
              out32[rowOff + 3] = PALETTE_DOT_U32[kOff + 3];
              out32[rowOff + 4] = PALETTE_DOT_U32[kOff + 4];
            }
          }
        }
      }

      if (hazeData && bloomData) {
        hazeData.data.fill(0);
        bloomData.data.fill(0);
      }
    }
  }

  function computeLayout(vw, vh) {
    const centerAspect = (BASE_W * CELL_SIZE) / (BASE_H * CELL_SIZE);
    const vpAspect = vw / Math.max(1, vh);
    let scale, leftCols, rightCols, topRows, bottomRows;
    if (vpAspect >= centerAspect) {
      scale = vh / (BASE_H * CELL_SIZE);
      const cellPx = CELL_SIZE * scale;
      const sidePx = Math.max(0, (vw - BASE_W * cellPx) * 0.5);
      leftCols = Math.ceil(sidePx / cellPx) + 1;
      rightCols = leftCols;
      topRows = 0;
      bottomRows = 0;
    } else {
      scale = vw / (BASE_W * CELL_SIZE);
      const cellPx = CELL_SIZE * scale;
      const vertPx = Math.max(0, (vh - BASE_H * cellPx) * 0.5);
      leftCols = 0;
      rightCols = 0;
      topRows = Math.ceil(vertPx / cellPx) + 1;
      bottomRows = topRows;
    }
    return {
      scale,
      xMin: -leftCols,
      xMax: BASE_W + rightCols,
      yMin: -topRows,
      yMax: BASE_H + bottomRows,
      centerW: BASE_W * CELL_SIZE * scale,
      centerH: BASE_H * CELL_SIZE * scale,
      canvasW: (BASE_W + leftCols + rightCols) * CELL_SIZE * scale,
      canvasH: (BASE_H + topRows + bottomRows) * CELL_SIZE * scale,
    };
  }

  const exported = { ExtendedDotMatrixScene, computeLayout, BASE_W, BASE_H, CELL_SIZE };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = exported;
  } else {
    window.ObitoRinExtended = exported;
  }
})();
