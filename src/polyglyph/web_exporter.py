"""Self-contained HD HTML5 viewer (polished glassmorphic UI, fullscreen, zoom badge, 22-LOD scroll)."""

import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from polyglyph.core_engine import PolyGlyphPyramid, render_face_heatmap_image
from polyglyph.scripts_bank import SCRIPT_DEBUG_RGB


def _encode_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def export_html_viewer(pyramid: PolyGlyphPyramid, out_html: Path) -> Path:
    bank = pyramid.bank
    n_glyphs = bank.tiles.shape[0]
    tw, th = 32, 48

    strip = np.zeros((th, n_glyphs * tw), dtype=np.uint8)
    for g in range(n_glyphs):
        strip[:, g * tw:(g + 1) * tw] = cv2.resize(bank.tiles[g], (tw, th), interpolation=cv2.INTER_AREA)
    atlas_b64 = _encode_png_b64(Image.fromarray(strip, mode="L"))
    heatmap_b64 = _encode_png_b64(render_face_heatmap_image(pyramid, max_side=900))

    lod_payloads = []
    for lvl in pyramid.levels:
        lod_payloads.append({
            "cols": lvl.cols, "rows": lvl.rows, "active": lvl.active_cells,
            "pcts": lvl.script_pcts, "faceSym": lvl.face_sym_pct,
            "iris": lvl.iris_mode_info, "div": lvl.diversity_stats,
            "g": base64.b64encode(lvl.glyph_ids.astype(np.uint8).tobytes()).decode("ascii"),
            "s": base64.b64encode(lvl.script_ids.astype(np.uint8).tobytes()).decode("ascii"),
            "l": base64.b64encode(lvl.luma.astype(np.uint8).tobytes()).decode("ascii"),
            "c": base64.b64encode(lvl.rgb.astype(np.uint8).tobytes()).decode("ascii"),
        })

    bundle = {
        "title": pyramid.source_name,
        "detector": pyramid.guidance.detector_info,
        "tileW": tw, "tileH": th, "numGlyphs": n_glyphs,
        "atlas": atlas_b64, "heatmap": heatmap_b64,
        "scriptColors": SCRIPT_DEBUG_RGB.tolist(), "levels": lod_payloads,
    }

    html_template = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Polyglyph — Interactive Multi-Script Viewer</title>
<style>
  :root {
    --bg: #050508; --panel: rgba(12, 13, 19, 0.90); --border: rgba(255, 255, 255, 0.13);
    --text: #eef0f6; --muted: #8b92a6;
    --en: #48ccff; --ru: #ff5a76; --ar: #44ec94; --hi: #ffcc48; --sym: #d486ff;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: "Consolas", "Cascadia Mono", "JetBrains Mono", "DejaVu Sans Mono", monospace;
    user-select: none;
  }
  #stage {
    position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
    background: radial-gradient(circle at center, #0a0b12 0%, #040407 100%);
    transition: background 0.25s ease; cursor: grab;
  }
  #stage.dragging { cursor: grabbing; }
  #stage.paper { background: radial-gradient(circle at center, #f0ede4 0%, #e1ddd2 100%); }
  #viewport {
    max-width: 96vw; max-height: 89vh;
    box-shadow: 0 12px 48px rgba(0, 0, 0, 0.52);
    border-radius: 4px;
    transform-origin: center center;
    will-change: transform;
  }
  #topbar {
    position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
    background: var(--panel); border: 1px solid var(--border);
    backdrop-filter: blur(12px);
    padding: 5px 14px; border-radius: 999px; font-size: 11px; color: var(--muted);
    display: flex; align-items: center; gap: 10px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.35);
    transition: opacity 0.22s ease, transform 0.22s ease;
  }
  #topbar.hidden { opacity: 0; pointer-events: none; transform: translate(-50%, -14px); }
  #topbar .brand { color: #fff; font-weight: 700; letter-spacing: 0.08em; }
  #topbar b { color: var(--text); }
  .pill-btn {
    background: rgba(255,255,255,0.08); color: var(--text);
    border: 1px solid rgba(255,255,255,0.14); border-radius: 999px;
    padding: 2px 9px; cursor: pointer; font: inherit; font-size: 10.5px;
    transition: background 0.15s;
  }
  .pill-btn:hover { background: rgba(255,255,255,0.18); }
  #hud {
    position: fixed; left: 14px; right: 14px; bottom: 12px;
    background: var(--panel); border: 1px solid var(--border);
    backdrop-filter: blur(14px); border-radius: 12px;
    padding: 9px 14px 11px 14px; display: flex; flex-wrap: wrap;
    align-items: center; justify-content: space-between; gap: 9px;
    font-size: 11px; box-shadow: 0 8px 32px rgba(0,0,0,0.45);
    transition: opacity 0.22s ease, transform 0.22s ease;
    overflow: hidden;
  }
  #hud.hidden { opacity: 0; pointer-events: none; transform: translateY(18px); }
  #lodProgress {
    position: absolute; left: 0; bottom: 0; height: 2.5px; width: 50%;
    background: linear-gradient(90deg, var(--en), var(--ar), var(--sym));
    transition: width 0.14s ease;
  }
  .group { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .badge {
    padding: 3px 8px; border-radius: 6px; background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12); color: #fff; font-weight: 700;
  }
  .badge.iris { border-color: rgba(68,236,148,0.40); color: #9cf5c7; }
  .badge.div  { border-color: rgba(212,134,255,0.40); color: #e8c2ff; }
  .btn {
    background: rgba(255,255,255,0.06); color: var(--text);
    border: 1px solid var(--border); border-radius: 7px;
    padding: 4px 9px; cursor: pointer; font: inherit; font-size: 11px;
    transition: background 0.14s, border-color 0.14s, transform 0.1s;
  }
  .btn:hover { background: rgba(255,255,255,0.15); border-color: rgba(255,255,255,0.28); }
  .btn:active { transform: scale(0.97); }
  .btn.active {
    background: rgba(72,204,255,0.24); border-color: var(--en); color: #fff;
    box-shadow: 0 0 12px rgba(72,204,255,0.22);
  }
  input[type="range"] { width: 128px; accent-color: #48ccff; cursor: pointer; }
  .bars { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .bar-item { display: flex; align-items: center; gap: 4px; }
  .bar-track { width: 38px; height: 7px; border-radius: 4px; background: rgba(255,255,255,0.09); overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 4px; transition: width 0.15s ease; }
</style>
</head>
<body>
<div id="stage"><canvas id="viewport"></canvas></div>

<div id="topbar">
  <span class="brand">POLYGLYPH</span>
  <span>· <b>Scroll</b> Re-Model · <b>Ctrl+Scroll</b> Zoom · <b>Drag</b> Pan · <b>M</b> Mode · <b>H</b> HUD</span>
  <button class="pill-btn" id="btnZoomReset" style="display:none">100%</button>
  <button class="pill-btn" id="btnFullscreen" title="Toggle Fullscreen">⛶</button>
</div>

<div id="hud">
  <div id="lodProgress"></div>
  <div class="group">
    <button class="btn" id="btnMinus" title="Larger glyphs">−</button>
    <span class="badge" id="lodLabel">LOD 01/22</span>
    <button class="btn" id="btnPlus" title="Finer glyphs">+</button>
    <input type="range" id="lodSlider" min="0" max="21" value="10" />
    <span class="badge iris" id="irisLabel">Iris</span>
    <span class="badge div" id="divLabel">DIV +0%</span>
    <span id="gridLabel" style="color:var(--muted)">0x0</span>
  </div>
  <div class="bars">
    <div class="bar-item"><span style="color:var(--en);font-weight:700">EN</span><div class="bar-track"><div class="bar-fill" id="barEN" style="background:var(--en)"></div></div><span id="pctEN">0%</span></div>
    <div class="bar-item"><span style="color:var(--ru);font-weight:700">RU</span><div class="bar-track"><div class="bar-fill" id="barRU" style="background:var(--ru)"></div></div><span id="pctRU">0%</span></div>
    <div class="bar-item"><span style="color:var(--ar);font-weight:700">AR</span><div class="bar-track"><div class="bar-fill" id="barAR" style="background:var(--ar)"></div></div><span id="pctAR">0%</span></div>
    <div class="bar-item"><span style="color:var(--hi);font-weight:700">HI</span><div class="bar-track"><div class="bar-fill" id="barHI" style="background:var(--hi)"></div></div><span id="pctHI">0%</span></div>
    <div class="bar-item"><span style="color:var(--sym);font-weight:700">SYM</span><div class="bar-track"><div class="bar-fill" id="barSYM" style="background:var(--sym)"></div></div><span id="pctSYM">0%</span></div>
  </div>
  <div class="group">
    <button class="btn active" data-mode="pure_dark">Pure Dark</button>
    <button class="btn" data-mode="pure_paper">Paper Ink</button>
    <button class="btn" data-mode="shaded_mono">Shaded Mono</button>
    <button class="btn" data-mode="photo_color">Photo Color</button>
    <button class="btn" data-mode="cat_flat">5-Cat Map</button>
    <button class="btn" id="btnFace">Face Map</button>
    <button class="btn" id="btnSave">Save PNG</button>
  </div>
</div>

<script>
const DATA = __POLYGLYPH_BUNDLE__;
function b64ToBytes(b64) {
  const bin = atob(b64), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
const LEVELS = DATA.levels.map(lv => ({
  cols: lv.cols, rows: lv.rows, active: lv.active, pcts: lv.pcts,
  faceSym: lv.faceSym, iris: lv.iris, div: lv.div,
  g: b64ToBytes(lv.g), s: b64ToBytes(lv.s), l: b64ToBytes(lv.l), c: b64ToBytes(lv.c),
}));
const MODES = ["pure_dark", "pure_paper", "shaded_mono", "photo_color", "cat_flat"];
const stage = document.getElementById("stage");
const viewport = document.getElementById("viewport");
const vctx = viewport.getContext("2d");
const slider = document.getElementById("lodSlider");
const btnZoomReset = document.getElementById("btnZoomReset");
slider.max = LEVELS.length - 1;
let curLOD = Math.floor(LEVELS.length * 0.50);
let colorMode = "pure_dark", showFaceMap = false, hudVisible = true, wheelAccum = 0;
let zoom = 1.0, panX = 0, panY = 0, dragging = false, dragSX = 0, dragSY = 0;
let tileMasks = null;
const frameCache = new Map();
const heatmapImg = new Image();
heatmapImg.src = "data:image/png;base64," + DATA.heatmap;
const atlasImg = new Image();
atlasImg.onload = () => {
  const tw = DATA.tileW, th = DATA.tileH, ng = DATA.numGlyphs;
  const off = document.createElement("canvas");
  off.width = ng * tw; off.height = th;
  const octx = off.getContext("2d");
  octx.drawImage(atlasImg, 0, 0);
  const raw = octx.getImageData(0, 0, off.width, th).data;
  tileMasks = new Array(ng);
  for (let g = 0; g < ng; g++) {
    const mask = new Uint8Array(tw * th), xBase = g * tw;
    for (let y = 0; y < th; y++) {
      const rowOff = y * off.width, mOff = y * tw;
      for (let x = 0; x < tw; x++) mask[mOff + x] = raw[(rowOff + xBase + x) * 4];
    }
    tileMasks[g] = mask;
  }
  renderCurrent();
};
atlasImg.src = "data:image/png;base64," + DATA.atlas;
function applyTransform() {
  viewport.style.transform = `translate(${panX}px, ${panY}px) scale(${zoom})`;
  btnZoomReset.style.display = zoom > 1.02 ? "inline-block" : "none";
  btnZoomReset.textContent = Math.round(zoom * 100) + "% ↺";
}
function resetZoom() { zoom = 1.0; panX = 0; panY = 0; applyTransform(); updateHUD(); }
function buildLODCanvas(lodIdx, mode) {
  const key = lodIdx + "_" + mode;
  if (frameCache.has(key)) return frameCache.get(key);
  const lv = LEVELS[lodIdx], tw = DATA.tileW, th = DATA.tileH;
  const W = lv.cols * tw, H = lv.rows * th;
  const canvas = document.createElement("canvas");
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(W, H), px = imgData.data;
  const isPaper = (mode === "pure_paper");
  const bgR = isPaper ? 245 : 5, bgG = isPaper ? 243 : 5, bgB = isPaper ? 238 : 8;
  for (let i = 0; i < px.length; i += 4) { px[i] = bgR; px[i+1] = bgG; px[i+2] = bgB; px[i+3] = 255; }
  const gArr = lv.g, sArr = lv.s, lArr = lv.l, cArr = lv.c, scColors = DATA.scriptColors;
  for (let r = 0; r < lv.rows; r++) {
    const rowCellBase = r * lv.cols, baseY = r * th;
    for (let c = 0; c < lv.cols; c++) {
      const idx = rowCellBase + c, gid = gArr[idx];
      if (gid === 0) continue;
      let fgR, fgG, fgB;
      if (isPaper) { fgR = 12; fgG = 12; fgB = 18; }
      else if (mode === "shaded_mono") { fgR = fgG = fgB = lArr[idx]; }
      else if (mode === "photo_color") {
        const ci = idx * 3;
        fgR = Math.min(255, (cArr[ci] * 1.18 + 14) | 0);
        fgG = Math.min(255, (cArr[ci+1] * 1.18 + 14) | 0);
        fgB = Math.min(255, (cArr[ci+2] * 1.18 + 14) | 0);
      } else if (mode === "cat_flat") {
        const sc = scColors[Math.min(4, sArr[idx])];
        fgR = sc[0]; fgG = sc[1]; fgB = sc[2];
      } else { fgR = 240; fgG = 240; fgB = 244; }
      const dR = fgR - bgR, dG = fgG - bgG, dB = fgB - bgB;
      const mask = tileMasks[gid], baseX = c * tw;
      for (let ty = 0; ty < th; ty++) {
        const pRow = ((baseY + ty) * W + baseX) * 4, mRow = ty * tw;
        for (let tx = 0; tx < tw; tx++) {
          const a = mask[mRow + tx];
          if (a) {
            const o = pRow + tx * 4;
            px[o]   = (bgR + (dR * a + 127) / 255) | 0;
            px[o+1] = (bgG + (dG * a + 127) / 255) | 0;
            px[o+2] = (bgB + (dB * a + 127) / 255) | 0;
          }
        }
      }
    }
  }
  ctx.putImageData(imgData, 0, 0);
  frameCache.set(key, canvas);
  return canvas;
}
function updateHUD() {
  const lv = LEVELS[curLOD], dv = lv.div;
  slider.value = curLOD;
  const pctLOD = ((curLOD + 1) / LEVELS.length) * 100;
  document.getElementById("lodProgress").style.width = pctLOD.toFixed(1) + "%";
  stage.classList.toggle("paper", !showFaceMap && colorMode === "pure_paper");
  document.getElementById("lodLabel").textContent = `LOD ${String(curLOD + 1).padStart(2, "0")}/${LEVELS.length}`;
  document.getElementById("irisLabel").textContent = `${lv.iris} · FaceSYM ${lv.faceSym.toFixed(0)}%`;
  document.getElementById("divLabel").textContent = `DIV ${dv.gain_pct >= 0 ? "+" : ""}${dv.gain_pct.toFixed(1)}%`;
  document.getElementById("gridLabel").textContent = `${lv.cols}x${lv.rows}`;
  for (const s of ["EN", "RU", "AR", "HI", "SYM"]) {
    const val = lv.pcts[s] || 0;
    document.getElementById("pct" + s).textContent = val.toFixed(1) + "%";
    document.getElementById("bar" + s).style.width = Math.min(100, (val / 45) * 100) + "%";
  }
  document.querySelectorAll("[data-mode]").forEach(btn => btn.classList.toggle("active", !showFaceMap && btn.dataset.mode === colorMode));
  document.getElementById("btnFace").classList.toggle("active", showFaceMap);
}
function renderCurrent() {
  if (!tileMasks) return;
  updateHUD();
  if (showFaceMap && heatmapImg.complete) {
    viewport.width = heatmapImg.naturalWidth || 900; viewport.height = heatmapImg.naturalHeight || 900;
    vctx.drawImage(heatmapImg, 0, 0); applyTransform(); return;
  }
  const src = buildLODCanvas(curLOD, colorMode);
  viewport.width = src.width; viewport.height = src.height;
  vctx.drawImage(src, 0, 0); applyTransform();
}
function stepLOD(delta) {
  const next = Math.max(0, Math.min(LEVELS.length - 1, curLOD + delta));
  if (next !== curLOD) { curLOD = next; showFaceMap = false; renderCurrent(); }
}
window.addEventListener("wheel", (e) => {
  e.preventDefault();
  if (e.ctrlKey) {
    zoom = Math.max(1.0, Math.min(5.0, zoom * (e.deltaY < 0 ? 1.18 : 1/1.18)));
    if (zoom <= 1.04) { zoom = 1.0; panX = 0; panY = 0; }
    applyTransform(); updateHUD(); return;
  }
  wheelAccum += e.deltaY;
  if (Math.abs(wheelAccum) >= 30) { stepLOD(wheelAccum < 0 ? 1 : -1); wheelAccum = 0; }
}, { passive: false });
stage.addEventListener("mousedown", (e) => {
  if (zoom > 1.01) { dragging = true; stage.classList.add("dragging"); dragSX = e.clientX - panX; dragSY = e.clientY - panY; }
});
window.addEventListener("mousemove", (e) => { if (dragging) { panX = e.clientX - dragSX; panY = e.clientY - dragSY; applyTransform(); } });
window.addEventListener("mouseup", () => { dragging = false; stage.classList.remove("dragging"); });
stage.addEventListener("dblclick", resetZoom);
btnZoomReset.addEventListener("click", resetZoom);
document.getElementById("btnFullscreen").addEventListener("click", () => {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
  else document.exitFullscreen?.();
});
document.getElementById("btnMinus").addEventListener("click", () => stepLOD(-1));
document.getElementById("btnPlus").addEventListener("click", () => stepLOD(1));
slider.addEventListener("input", () => { curLOD = parseInt(slider.value, 10); showFaceMap = false; renderCurrent(); });
document.querySelectorAll("[data-mode]").forEach(btn => btn.addEventListener("click", () => { colorMode = btn.dataset.mode; showFaceMap = false; renderCurrent(); }));
document.getElementById("btnFace").addEventListener("click", () => { showFaceMap = !showFaceMap; renderCurrent(); });
document.getElementById("btnSave").addEventListener("click", () => {
  const link = document.createElement("a");
  link.download = `polyglyph_LOD${String(curLOD + 1).padStart(2, "0")}_${colorMode}.png`;
  link.href = viewport.toDataURL("image/png"); link.click();
});
window.addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (e.key === "ArrowUp" || e.key === "ArrowRight") stepLOD(1);
  else if (e.key === "ArrowDown" || e.key === "ArrowLeft") stepLOD(-1);
  else if (k === "0") resetZoom();
  else if (k === "m") { colorMode = MODES[(MODES.indexOf(colorMode) + 1) % MODES.length]; showFaceMap = false; renderCurrent(); }
  else if (k === "i") { colorMode = (colorMode === "pure_paper") ? "pure_dark" : "pure_paper"; showFaceMap = false; renderCurrent(); }
  else if (k === "f") { showFaceMap = !showFaceMap; renderCurrent(); }
  else if (k === "h") {
    hudVisible = !hudVisible;
    document.getElementById("hud").classList.toggle("hidden", !hudVisible);
    document.getElementById("topbar").classList.toggle("hidden", !hudVisible);
  } else if (k === "s") document.getElementById("btnSave").click();
});
</script>
</body>
</html>
"""

    final_html = html_template.replace("__POLYGLYPH_BUNDLE__", json.dumps(bundle, separators=(",", ":")))
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(final_html, encoding="utf-8")
    return out_html