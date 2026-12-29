"""5-category Ultra-HD Unicode bank (110px TrueType -> 64x96 master tiles) with 6x9 ink & geometry."""

from dataclasses import dataclass
import glob
import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_NAMES = ("EN", "RU", "AR", "HI", "SYM")
SCRIPT_LABELS = ("English", "Russian", "Arabic", "Hindi", "Symbols")

SCRIPT_DEBUG_RGB = np.array([
    [ 72, 204, 255],  # EN  -> Cyan
    [255,  90, 118],  # RU  -> Coral Red
    [ 68, 236, 148],  # AR  -> Emerald
    [255, 204,  72],  # HI  -> Amber
    [212, 134, 255],  # SYM -> Violet
], dtype=np.uint8)

RAW_SCRIPT_CHARS: Dict[str, List[str]] = {
    "EN": list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    "RU": list(
        "\u0431\u0432\u0433\u0434\u0451\u0436\u0437\u0438\u0439\u043a\u043b"
        "\u043c\u043d\u043f\u0442\u0444\u0446\u0447\u0448\u0449\u044a\u044b"
        "\u044c\u044d\u044e\u044f"
        "\u0411\u0413\u0414\u0401\u0416\u0417\u0418\u0419\u041b\u041f\u0423"
        "\u0424\u0426\u0427\u0428\u0429\u042a\u042b\u042c\u042d\u042e\u042f"
    ),
    "AR": list(
        "\u0627\u0622\u0628\u067e\u062a\u062b\u062c\u0686\u062d\u062e\u062f"
        "\u0630\u0631\u0632\u0698\u0633\u0634\u0635\u0636\u0637\u0638\u0639"
        "\u063a\u0641\u0642\u0643\u06af\u0644\u0645\u0646\u0647\u0648\u064a"
        "\u0629\u0621\ufefb"
    ),
    "HI": list(
        "\u0905\u0906\u0907\u0908\u0909\u090a\u090b\u090f\u0910\u0913\u0914"
        "\u0915\u0916\u0917\u0918\u0919\u091a\u091b\u091c\u091d\u091e\u091f"
        "\u0920\u0921\u0922\u0923\u0924\u0925\u0926\u0927\u0928\u092a\u092b"
        "\u092c\u092d\u092e\u092f\u0930\u0932\u0935\u0936\u0937\u0938\u0939"
        "\u0950\u093d\u0964"
    ),
    "SYM": list(
        "0123456789"
        "-_=+|/\\~"
        "()[]{}<>"
        ".,:;!?'\"`^"
        "*$%#&@"
        "\u00b0\u00b1\u00b7\u00ab\u00bb\u00d7\u00f7\u2039\u203a"
        "\u2218\u221a\u221e\u2229\u222a\u2248\u2260\u2261\u2264\u2265\u2211\u222b\u2202"
        "\u2500\u2502\u253c\u256d\u256e\u256f\u2570\u2571\u2572\u2573"
        "\u25cb\u25ce\u25c9\u2322\u2323"
        "\u2190\u2191\u2192\u2193"
    ),
}

MAX_PER_CATEGORY: Dict[str, int] = {
    "EN":  44,
    "RU":  42,
    "AR":  34,
    "HI":  40,
    "SYM": 88,
}

CIRCULAR_STRONG = set("Oo0\u25cb\u25ce\u25c9\u00b0\u2218\u043e\u041e\u0647\u0629\u0966")
CIRCULAR_SOFT   = set("QCGcea689@\u044d\u042d\u0645\u0648\u0920\u0922")
LINE_STROKES    = set("/\\|-_=~+!Il\u2500\u2502\u2571\u2572\u0627\u0964")
LEFT_ARCS       = set("([{<cC\u256d\u2570\u0441\u0421\u2039\u00ab")
RIGHT_ARCS      = set(")]}>\u256e\u256f\u062f\u0630\u0631\u0632\u203a\u00bb")
TOP_ARCHES      = set("^~\u2229\u2322\u256d\u256e-\u2500'`\"\u00b0\u043f\u041f")
BOTTOM_BOWLS    = set("uvUV\u222a\u2323\u2570\u256f_\u2500.,\u0628\u062a\u0646")

TEST_PROBE: Dict[str, str] = {"EN": "W", "RU": "\u0416", "AR": "\u0634", "HI": "\u0915", "SYM": "="}

PATCH_W = 6
PATCH_H = 9
PATCH_DIM = PATCH_W * PATCH_H


@dataclass
class GlyphBank:
    chars: List[str]
    script_ids: np.ndarray
    tiles: np.ndarray           # (M, 96, 64) uint8 Ultra-HD master glyph tiles
    raw_ink: np.ndarray
    ink_patches: np.ndarray
    grad_vecs: np.ndarray
    stroke_angle: np.ndarray
    stroke_aniso: np.ndarray
    circ_score: np.ndarray
    bend_scores: np.ndarray
    peak_ink: float
    tile_w: int
    tile_h: int
    fonts_used: Dict[str, str]


def _render_raw_probe(font: ImageFont.FreeTypeFont, ch: str) -> np.ndarray:
    img = Image.new("L", (96, 96), 0)
    ImageDraw.Draw(img).text((12, 12), ch, fill=255, font=font)
    return np.array(img, dtype=np.uint8)


def _font_supports_char(font_path: str, probe_ch: str) -> bool:
    try:
        font = ImageFont.truetype(font_path, 48)
        a = _render_raw_probe(font, probe_ch)
        if a.max() == 0:
            return False
        if np.array_equal(a, _render_raw_probe(font, "\ufffd")):
            return False
        if np.array_equal(a, _render_raw_probe(font, "\u0378")):
            return False
        return True
    except Exception:
        return False


def _discover_font_candidates() -> Dict[str, List[str]]:
    win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    cands: Dict[str, List[str]] = {
        "EN": [
            os.path.join(win_fonts, "consolab.ttf"),
            os.path.join(win_fonts, "consola.ttf"),
            os.path.join(win_fonts, "courbd.ttf"),
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ],
        "RU": [
            os.path.join(win_fonts, "consolab.ttf"),
            os.path.join(win_fonts, "consola.ttf"),
            os.path.join(win_fonts, "arialbd.ttf"),
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ],
        "AR": [
            os.path.join(win_fonts, "tahomabd.ttf"),
            os.path.join(win_fonts, "arialbd.ttf"),
            os.path.join(win_fonts, "segoeuib.ttf"),
            os.path.join(win_fonts, "tahoma.ttf"),
            os.path.join(win_fonts, "arial.ttf"),
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
        ],
        "HI": [
            os.path.join(win_fonts, "NirmalaB.ttf"),
            os.path.join(win_fonts, "Nirmala.ttf"),
            os.path.join(win_fonts, "Nirmala.ttc"),
            os.path.join(win_fonts, "NirmalaUI.ttf"),
            os.path.join(win_fonts, "mangalb.ttf"),
            os.path.join(win_fonts, "mangal.ttf"),
            os.path.join(win_fonts, "kokilab.ttf"),
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
            "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
        ],
        "SYM": [
            os.path.join(win_fonts, "consolab.ttf"),
            os.path.join(win_fonts, "consola.ttf"),
            os.path.join(win_fonts, "seguisym.ttf"),
            os.path.join(win_fonts, "cambriab.ttf"),
            os.path.join(win_fonts, "arialbd.ttf"),
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ],
    }
    if os.path.isdir(win_fonts):
        cands["HI"].extend(sorted(glob.glob(os.path.join(win_fonts, "*[Nn]irmala*"))))
        cands["HI"].extend(sorted(glob.glob(os.path.join(win_fonts, "*[Mm]angal*"))))
        cands["HI"].extend(sorted(glob.glob(os.path.join(win_fonts, "*[Dd]evanagari*"))))
        cands["AR"].extend(sorted(glob.glob(os.path.join(win_fonts, "*[Aa]rabic*"))))
    return {k: [p for p in v if os.path.isfile(p)] for k, v in cands.items()}


def _render_tight_glyph(font: ImageFont.FreeTypeFont, ch: str) -> Optional[np.ndarray]:
    img = Image.new("L", (220, 220), 0)
    ImageDraw.Draw(img).text((48, 36), ch, fill=255, font=font)
    arr = np.array(img, dtype=np.uint8)
    ys, xs = np.nonzero(arr > 10)
    if len(ys) == 0:
        return None
    return arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _extract_glyph_geometry(ch: str, tile: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, float, np.ndarray]:
    f = tile.astype(np.float32) / 255.0
    blurred = cv2.GaussianBlur(f, (0, 0), 2.8)
    patch = cv2.resize(blurred, (PATCH_W, PATCH_H), interpolation=cv2.INTER_AREA)

    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    gvec = np.concatenate([gx.reshape(-1), gy.reshape(-1)])
    gnorm = float(np.linalg.norm(gvec))
    gvec = (gvec / gnorm) if gnorm > 1e-4 else np.zeros_like(gvec)

    fgx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    fgy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    tx, ty = -fgy, fgx
    jxx, jyy, jxy = float(np.sum(tx * tx)), float(np.sum(ty * ty)), float(np.sum(tx * ty))
    angle = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
    if angle < 0.0:
        angle += math.pi
    aniso = math.hypot(jxx - jyy, 2.0 * jxy) / (jxx + jyy + 1e-6)
    if ch in LINE_STROKES:
        aniso = max(aniso, 0.88)

    circ = 1.0 if ch in CIRCULAR_STRONG else (0.55 if ch in CIRCULAR_SOFT else 0.0)

    bend = np.zeros(5, dtype=np.float32)
    if ch in LEFT_ARCS:    bend[1] = 1.0
    if ch in RIGHT_ARCS:   bend[2] = 1.0
    if ch in TOP_ARCHES:   bend[3] = 1.0
    if ch in BOTTOM_BOWLS: bend[4] = 1.0

    h_t, w_t = f.shape
    tot_ink = float(f.sum()) + 1e-5
    yy, xx = np.mgrid[0:h_t, 0:w_t]
    cx = float((xx * f).sum() / tot_ink) / max(1.0, w_t - 1.0)
    cy = float((yy * f).sum() / tot_ink) / max(1.0, h_t - 1.0)
    if cx < 0.42:   bend[1] = max(bend[1], 0.45)
    elif cx > 0.58: bend[2] = max(bend[2], 0.45)
    if cy < 0.42:   bend[3] = max(bend[3], 0.45)
    elif cy > 0.58: bend[4] = max(bend[4], 0.45)

    return (
        patch.reshape(PATCH_DIM).astype(np.float32),
        gvec.astype(np.float32),
        float(angle), float(min(1.0, aniso)), float(circ), bend,
    )


def build_glyph_bank(tile_w: int = 64, tile_h: int = 96) -> GlyphBank:
    """Build Ultra-HD 64x96 master glyph tiles (only ~1.5 MB RAM -> razor-sharp at ALL sizes!)."""
    cand_map = _discover_font_candidates()
    fonts_used: Dict[str, str] = {}

    all_chars: List[str] = [" "]
    all_scripts: List[int] = [255]
    all_tiles: List[np.ndarray] = [np.zeros((tile_h, tile_w), dtype=np.uint8)]
    all_raw_ink: List[float] = [0.0]
    all_patches: List[np.ndarray] = [np.zeros(PATCH_DIM, dtype=np.float32)]
    all_grads: List[np.ndarray] = [np.zeros(PATCH_DIM * 2, dtype=np.float32)]
    all_angles: List[float] = [0.0]
    all_aniso: List[float] = [0.0]
    all_circ: List[float] = [0.0]
    all_bends: List[np.ndarray] = [np.zeros(5, dtype=np.float32)]

    # Tight fill (88% height, 90% width) expands real typographic ink range for bold Pure-Ink contrast
    target_h = tile_h * 0.88
    target_w = tile_w * 0.90
    per_script_p92: List[float] = []
    top_chars = {"'", '"', "`", "^", "\u00b0", "\u2322"}
    bot_chars = {".", ",", "_", "\u2323"}

    for s_idx, s_name in enumerate(SCRIPT_NAMES):
        loaded_fonts = []
        primary_path = None
        for p in cand_map.get(s_name, []):
            if primary_path is None and _font_supports_char(p, TEST_PROBE[s_name]):
                primary_path = p
            try:
                fo = ImageFont.truetype(p, 110)
                loaded_fonts.append((p, fo, _render_tight_glyph(fo, "\ufffd"), _render_tight_glyph(fo, "\u0378")))
            except Exception:
                continue

        if primary_path is None and loaded_fonts:
            primary_path = loaded_fonts[0][0]
        if primary_path is None:
            raise RuntimeError(f"No font found supporting {s_name}.")
        fonts_used[s_name] = primary_path

        active_fonts = loaded_fonts if s_name == "SYM" else [f for f in loaded_fonts if f[0] == primary_path]

        raw_crops: List[Tuple[str, np.ndarray]] = []
        seen = set()
        for ch in RAW_SCRIPT_CHARS[s_name]:
            if ch in seen:
                continue
            seen.add(ch)
            crop = None
            for _, fo, mt, ut in active_fonts:
                c = _render_tight_glyph(fo, ch)
                if c is None:
                    continue
                if mt is not None and c.shape == mt.shape and np.array_equal(c, mt):
                    continue
                if ut is not None and c.shape == ut.shape and np.array_equal(c, ut):
                    continue
                crop = c
                break
            if crop is not None:
                raw_crops.append((ch, crop))

        heights = np.array([c.shape[0] for _, c in raw_crops], dtype=np.float32)
        widths = np.array([c.shape[1] for _, c in raw_crops], dtype=np.float32)
        script_scale = min(
            target_h / max(1.0, float(np.percentile(heights, 82))),
            target_w / max(1.0, float(np.percentile(widths, 88))),
        )

        entries = []
        for ch, crop in raw_crops:
            ch_h, ch_w = crop.shape
            sc = min(script_scale, (tile_h - 4) / float(ch_h), (tile_w - 4) / float(ch_w))
            nw, nh = max(3, int(round(ch_w * sc))), max(3, int(round(ch_h * sc)))
            resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC)

            tile = np.zeros((tile_h, tile_w), dtype=np.uint8)
            x0 = (tile_w - nw) // 2
            if ch in top_chars:   y0 = max(2, int(tile_h * 0.08))
            elif ch in bot_chars: y0 = max(2, tile_h - nh - int(tile_h * 0.08))
            else:                 y0 = (tile_h - nh) // 2
            tile[y0:y0 + nh, x0:x0 + nw] = resized
            entries.append((float(tile.mean()) / 255.0, ch, tile))

        entries.sort(key=lambda item: item[0])
        cap = MAX_PER_CATEGORY[s_name]
        if len(entries) > cap:
            essential = CIRCULAR_STRONG | LINE_STROKES | LEFT_ARCS | RIGHT_ARCS | TOP_ARCHES | BOTTOM_BOWLS
            must = [e for e in entries if e[1] in essential]
            rest = [e for e in entries if e[1] not in essential]
            if len(must) >= cap:
                entries = [must[i] for i in np.linspace(0, len(must) - 1, cap).round().astype(int)]
            else:
                rem = cap - len(must)
                pick = np.linspace(0, len(rest) - 1, rem).round().astype(int) if rest else []
                entries = must + [rest[i] for i in pick]
            entries.sort(key=lambda item: item[0])

        per_script_p92.append(float(np.percentile([e[0] for e in entries], 92)))
        for ink, ch, tile in entries:
            pvec, gvec, ang, aniso, circ, bend = _extract_glyph_geometry(ch, tile)
            all_chars.append(ch)
            all_scripts.append(s_idx)
            all_tiles.append(tile)
            all_raw_ink.append(float(ink))
            all_patches.append(pvec)
            all_grads.append(gvec)
            all_angles.append(ang)
            all_aniso.append(aniso)
            all_circ.append(circ)
            all_bends.append(bend)

    return GlyphBank(
        chars=all_chars, script_ids=np.array(all_scripts, dtype=np.uint8),
        tiles=np.stack(all_tiles, axis=0), raw_ink=np.array(all_raw_ink, dtype=np.float32),
        ink_patches=np.stack(all_patches, axis=0), grad_vecs=np.stack(all_grads, axis=0),
        stroke_angle=np.array(all_angles, dtype=np.float32), stroke_aniso=np.array(all_aniso, dtype=np.float32),
        circ_score=np.array(all_circ, dtype=np.float32), bend_scores=np.stack(all_bends, axis=0),
        peak_ink=float(np.median(per_script_p92)), tile_w=tile_w, tile_h=tile_h, fonts_used=fonts_used,
    )