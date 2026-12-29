<div align="center">

# POLYGLYPH

**Face-Aware Pure-Ink Multi-Script Unicode Modeling & Interactive Scroll-LOD Engine**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](src/polyglyph/)
[![HTML5 Canvas](https://img.shields.io/badge/Web%20Viewer-Offline%20HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)](#interactive-html5-web-viewer--desktop-app)
[![MediaPipe 478-pt](https://img.shields.io/badge/Face%20Geometry-MediaPipe%20478--pt-00E664?style=for-the-badge)](#how-the-modeling-engine-works)
[![5 Categories](https://img.shields.io/badge/Scripts-EN%20%C2%B7%20RU%20%C2%B7%20AR%20%C2%B7%20HI%20%C2%B7%20SYM-D486FF?style=for-the-badge)](#5-category-unicode-architecture)
[![Pure Ink](https://img.shields.io/badge/Rendering-Pure%20Ink%20%2B%205%20Modes-48CCFF?style=for-the-badge)](#visual-modes-showcase)
[![License: MIT](https://img.shields.io/badge/License-MIT-FFE600?style=for-the-badge)](LICENSE)

*An artistic modeling engine that reconstructs **any photograph** — with specialized geometric precision for human faces at any angle — purely from the physical shapes of **English, Russian, Arabic, Hindi, and Typographic/Math symbols**, precomputed across **22 interactive mouse-wheel scroll resolutions**.*

<br />

| Mouse-Wheel Scroll Re-Modeling (`LOD 01` ↔ `LOD 22`) | Paper Ink Scroll & All 5 Visual Modes + Face Geometry |
| :---: | :---: |
| <img src="assets/scroll_lod_demo.gif" alt="Polyglyph Mouse-Wheel Scroll LOD Re-Modeling Demo" width="440" /> | <img src="assets/modes_showcase.gif" alt="Polyglyph Visual Modes and Face Geometry Demo" width="440" /> |
| *Every scroll tick replaces the entire character model from 12 giant columns to 220+ micro columns* | *Seamless switching across Pure Dark, Paper Ink, Shaded Mono, Photo Color, 5-Cat Map & Face Geometry* |

<br />

[Visual Modes](#visual-modes-showcase) · [Scroll-LOD Progression](#precomputed-scroll-lod-pyramid) · [How It Works](#how-the-modeling-engine-works) · [5-Category Balance](#5-category-unicode-architecture) · [Dependencies](#dependencies--requirements) · [Usage](#installation--usage)

</div>

---

## Core Idea

Most ASCII generators cheat by dimming and brightening each character to mimic pixel grayscale, making the actual shapes of characters irrelevant.

**Polyglyph** is built around the opposite philosophy:
- **True Pure-Ink Geometry:** In `Pure Dark` and `Paper Ink` modes, **every single character shares the exact same uniform ink color** (zero brightness shading, zero solid block characters like `█ ▓ ■`). Shadows, highlights, skin softness, and sharp facial curves emerge **100% from real 2D character geometry and physical ink coverage**.
- **Not a Static Zoom — Live Re-Modeling on Scroll:** Rather than stretching pixels when you scroll, Polyglyph precomputes a **22-level pyramid** (`12` giant columns up to `240` micro columns). Every mouse-wheel notch swaps in an independently modeled Unicode artwork in under 2 ms.
- **Universal + Face-Specialized:** Works on **any photo or object**, and automatically activates **478-point MediaPipe facial & iris geometry** whenever human faces are detected (at any pose or angle).

---

## Precomputed Scroll-LOD Pyramid

As you scroll from coarse (`LOD 02`) to fine (`LOD 22`), not only do characters scale down — the geometric primitives adapt automatically. Small irises (`r <= 1.15 cells`) are modeled with single circular characters (`O`, `o`, `0`, `○`, `◎`, `ه`, `о`), while larger irises dynamically transition into multi-character rings assembled from tangent straight, slanted, and curved strokes (`/`, `\`, `|`, `-`, `(`, `)`, `╭`, `╮`, `╯`, `╰`).

<p align="center">
  <img src="assets/lod_progression.jpg" alt="Polyglyph 4-Stage Scroll LOD Progression" width="100%" />
</p>

---

## Visual Modes Showcase

Every output includes **5 live visual modes** plus a **Face Geometry diagnostic overlay** — switchable instantly via click or hotkey (`M`, `I`, `F`) in both the **offline HTML5 web viewer** and the **High-DPI desktop app**:

| **Pure Dark Ink** *(0% Brightness Shading)* | **Paper Ink** *(0% Brightness Shading)* | **Shaded Mono** *(Luminance-Shaded)* |
| :---: | :---: | :---: |
| <img src="assets/mode_pure_dark.jpg" alt="Pure Dark Ink Mode" width="300" /> | <img src="assets/mode_pure_paper.jpg" alt="Paper Ink Mode" width="300" /> | <img src="assets/mode_shaded_mono.jpg" alt="Shaded Mono Mode" width="300" /> |
| *Uniform `#F0F0F4` ink on `#050508` canvas* | *Uniform `#0C0C12` ink on warm gallery paper* | *Classic high-contrast shaded typography* |

| **Photo Color** *(Original RGB Hues)* | **5-Cat Map** *(EN · RU · AR · HI · SYM)* | **Face Geometry Map** *(478 Landmarks)* |
| :---: | :---: | :---: |
| <img src="assets/mode_photo_color.jpg" alt="Photo Color Mode" width="300" /> | <img src="assets/mode_5cat_map.jpg" alt="5-Category Script Distribution Map" width="300" /> | <img src="assets/mode_face_geometry.jpg" alt="478-Point Face Geometry Map" width="300" /> |
| *Source colors mapped onto pure typographic glyphs* | *Cyan=EN · Red=RU · Green=AR · Amber=HI · Violet=SYM* | *Extracted eyelids, brows, nose, lips, jaw & iris rings* |

---

### Works on Any Image — Not Limited to Faces

While Polyglyph includes dedicated 478-point geometric landmark modeling for human portraits, its underlying **Pure-Ink 6x9 perceptual shape matcher, XDoG contour extractor, and Structure Tensor coherence engine** work seamlessly on **any photograph, object, animal, architecture, or artwork**. When no face is present, it automatically activates its universal geometric pipeline.

<p align="center">
  <img src="assets/universal_nonface.jpg" alt="Polyglyph Universal Non-Face Subject Showcase" width="100%" />
</p>

---

## How the Modeling Engine Works

1. **Ultra-HD Multi-Font Cell-by-Cell Rasterization (Zero BiDi Bugs)**
   Mixing Arabic (RTL), Hindi (Devanagari shaping), Russian (Cyrillic), and English inside a normal terminal breaks column alignment due to Unicode BiDi reordering and ligatures. Polyglyph isolates and rasterizes every single glyph individually from native OS TrueType fonts (`110 px` vector → `64 x 96` Ultra-HD master tiles), guaranteeing laser-straight columns across both the desktop app and the self-contained HTML5 sprite atlas.
2. **6x9 Perceptual Ink & 108-Dim Sobel Stroke Matching**
   Each cell of the target image is sliced into a **6x9 (54 sub-pixel)** physical ink field plus a **108-dimensional Sobel gradient vector** and matched directly against every calibrated glyph's real physical ink coverage and stroke orientation. Smooth skin areas receive gentle ordered Bayer halftoning to prevent tonal banding without dimming any glyph.
3. **478-Point Geometric Face & Iris Guidance**
   When faces are present, **MediaPipe FaceLandmarker** extracts 12 anatomical curves (upper/lower eyelids, eyebrows, nose bridge/base, upper/lower lips, mouth crease, face oval) and both iris circles:
   - **Tangent & Curvature Alignment:** Each glyph carries its exact structure-tensor stroke angle and signed bend affinity (`(` left arc, `)` right arc, `^` top arch, `u` bottom bowl). Facial curves steer adjacent cells to trace smooth contours with single arcs or multi-character stroke chains.
   - **Scale-Adaptive Circles:** Automatically switches irises from round single glyphs (`O`, `o`, `0`, `○`, `ه`) at coarse LODs to multi-glyph tangent circles at fine LODs.
   - **Face-Concentrated Symbols:** General lines, brackets, math, and curve symbols (`SYM`) concentrate more heavily along facial contours while remaining globally balanced across the full canvas.
4. **Ink-Guarded Statistical Diversity Engine (~+40% Over Greedy Baseline)**
   To prevent monotonous glyph repetition across smooth regions, Polyglyph collects the Top-12 geometric matches per category and runs **importance-aware Gumbel-Softmax sampling**, **per-category frequency equalization**, and a **4-phase 3x3 checkerboard anti-repetition pass** — all protected by a strict physical ink guard so facial contours never turn noisy.

---

## 5-Category Unicode Architecture

Polyglyph strictly excludes solid square/rectangle block characters (`█ ▓ ▀ ▄ ■`) and balances **~248 calibrated typographic characters** across five independent categories using Primal-Dual Lagrangian optimization with a Knight's-move `(2y + x) % 5` anti-clumping prior:

| Category | Target Share | Role & Character Pool | Debug Color |
| :--- | :---: | :--- | :---: |
| **`SYM`** | **~30%** *(higher on facial curves)* | Digits (`0–9`), lines & slashes (`- _ = | / \ ─ │ ╱ ╲`), brackets (`() [] {} <>`), curves & rings (`○ ◎ ◉ ╭ ╮ ╯ ╰ ⌢ ⌣`), math & arrows (`± × ÷ ≈ ≡ ≠ ≤ ≥ ∞ √ ∂ ∑ ∫ ← → ↑ ↓`) | ![#D486FF](https://img.shields.io/badge/%20%20%20%20%20-D486FF?style=flat-square) |
| **`EN`** | **~17.5%** | Pure Latin letters (`a–z`, `A–Z`) | ![#48CCFF](https://img.shields.io/badge/%20%20%20%20%20-48CCFF?style=flat-square) |
| **`RU`** | **~17.5%** | Distinct Cyrillic letters (`Ж Ф Щ Я Ю Ч Б Д Л П У Ш Э Ы ...`) | ![#FF5A76](https://img.shields.io/badge/%20%20%20%20%20-FF5A76?style=flat-square) |
| **`AR`** | **~17.5%** | Isolated Arabic/Persian letter forms (non-joining, zero diacritics) | ![#44EC94](https://img.shields.io/badge/%20%20%20%20%20-44EC94?style=flat-square) |
| **`HI`** | **~17.5%** | Independent Devanagari consonants & vowels (zero combining marks) | ![#FFCC48](https://img.shields.io/badge/%20%20%20%20%20-FFCC48?style=flat-square) |

---

## Interactive HTML5 Web Viewer & Desktop App

Running Polyglyph on any image produces **both**:
1. **A single self-contained offline HTML5 file** (`*_interactive.html`) with the pre-rasterized 5-category glyph atlas embedded inside — opens instantly in any modern browser (`file://`) with zero internet or font installation required.
2. **A High-DPI Native Desktop App** (`Tkinter` with Per-Monitor DPI Awareness on Windows) rendering 1:1 native screen pixels directly from the `64 x 96` master tiles.

### Controls (Identical in Web & Desktop)
| Input / Hotkey | Action |
| :--- | :--- |
| **Mouse Wheel** (or `↑` / `↓` / `←` / `→`) | Re-model live across all 22 precomputed LOD levels (`12` → `240` cols) |
| **`Ctrl` + Mouse Wheel** | Optical zoom (`100%` – `500%`) to inspect individual glyphs & irises up close |
| **Click + Drag** | Pan smoothly when zoomed in (`Double-Click` or `0` to reset zoom) |
| **`M`** | Cycle through all 5 modes (`Pure Dark` → `Paper Ink` → `Shaded Mono` → `Photo Color` → `5-Cat Map`) |
| **`I`** | Quick toggle between `Pure Dark` and `Paper Ink` |
| **`F`** | Toggle 478-point Face Geometry & Iris Map overlay |
| **`S`** | Export current LOD & visual mode as a crisp PNG |
| **`H`** | Show / Hide floating HUD for distraction-free viewing |

---

## Dependencies & Requirements

| Dependency | Version | Required? | Purpose |
| :--- | :--- | :---: | :--- |
| **Python** | `>= 3.9` | Yes | Core engine, CLI, HTML5 exporter & desktop viewer |
| [`Pillow`](https://pypi.org/project/pillow/) | `>= 10.0.0` | Yes | Native TrueType glyph rasterization, EXIF rotation & PNG export |
| [`NumPy`](https://pypi.org/project/numpy/) | `>= 1.24.0` | Yes | 54-dim patch matching, Lagrangian balancing & diversity engine |
| [`opencv-python`](https://pypi.org/project/opencv-python/) | `>= 4.8.0` | Yes | XDoG contours, Structure Tensor, CLAHE, Sobel & multi-pose fallback |
| [`mediapipe`](https://pypi.org/project/mediapipe/) | `>= 0.10.14` | Optional *(recommended)* | 478-point 3D facial & iris landmark extraction (auto-downloads `face_landmarker.task` ~3.6 MB on first run; falls back cleanly to OpenCV + XDoG if omitted) |

**OS Fonts:** Uses standard built-in Unicode fonts automatically (`Consolas`, `Tahoma`, `Nirmala UI`, `Segoe UI Symbol` on Windows; `DejaVu` / `Noto Sans` on Linux; `Menlo` on macOS).

---

## Installation & Usage

```bash
git clone https://github.com/HesamAhadi/Polyglyph.git
cd Polyglyph
pip install -e ".[face]"
```

*(Or without MediaPipe: `pip install -e .` — works universally on all images via OpenCV + XDoG.)*

### Run on Any Image
```bash
polyglyph path/to/any_image.jpg --open-web
```

### Advanced Options
```bash
polyglyph portrait.jpg \
  --levels 22 \
  --min-cols 12 \
  --max-cols 240 \
  --sym-share 0.30 \
  --diversity-boost 0.40 \
  --open-web \
  --out ./output
```

### Batch Process Multiple Images (Headless Web Export Only)
```bash
polyglyph img1.jpg img2.jpg img3.jpg --no-desktop --out ./output
```

### Windows PowerShell Helper
```powershell
.\scripts\run.ps1 -ImagePath "path\to\image.jpg"
```

---

## Repository Structure

```text
Polyglyph/
├── src/polyglyph/
│   ├── scripts_bank.py     # 5-category Ultra-HD 64x96 font rasterizer & curve/circle profiles
│   ├── face_guidance.py    # MediaPipe 478-pt landmarker + OpenCV + XDoG & Structure Tensor
│   ├── core_engine.py      # 6x9 Pure-Ink matcher, scale-adaptive circles, Lagrangian & diversity
│   ├── web_exporter.py     # Self-contained offline HTML5 Canvas viewer with embedded sprite atlas
│   ├── desktop_viewer.py   # High-DPI native desktop viewer (22-LOD scroll + 5x zoom + pan)
│   └── cli.py              # Single & batch CLI entry point
├── scripts/
│   └── run.ps1             # Quick Windows PowerShell runner
├── assets/                 # Scroll-LOD GIFs & per-mode showcase gallery
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## License

MIT License — Created by [HesamAhadi](https://github.com/HesamAhadi).