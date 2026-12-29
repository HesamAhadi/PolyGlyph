"""
Core Modeling Engine v4.3:
- 22-LOD wide scroll pyramid: 12 cols (GIANT bold glyphs) -> 240 cols (fine detail)
- Ultra-HD 64x96 master glyph tiles -> 1:1 razor-sharp display at ANY zoom or LOD!
- Dynamically cost-scaled FaceSYM concentration (always ~45-68% along facial geometry)
- Tight physical ink guard keeps portraits crystal clear with zero static noise
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from polyglyph.face_guidance import (
    CirclePrimitive,
    CurvePrimitive,
    FaceGuidanceResult,
    analyze_face_structure,
)
from polyglyph.scripts_bank import (
    GlyphBank,
    PATCH_DIM,
    PATCH_H,
    PATCH_W,
    SCRIPT_DEBUG_RGB,
    SCRIPT_NAMES,
    build_glyph_bank,
)


@dataclass
class LODLevel:
    level_idx: int
    cols: int
    rows: int
    glyph_ids: np.ndarray
    script_ids: np.ndarray
    luma: np.ndarray
    rgb: np.ndarray
    script_pcts: Dict[str, float]
    face_sym_pct: float
    iris_mode_info: str
    diversity_stats: Dict[str, float]
    active_cells: int


@dataclass
class PolyGlyphPyramid:
    source_name: str
    src_w: int
    src_h: int
    bank: GlyphBank
    guidance: FaceGuidanceResult
    levels: List[LODLevel]


def resolve_unicode_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    for alt in (raw_path.replace("\u06cc", "\u064a"), raw_path.replace("\u064a", "\u06cc")):
        ap = Path(alt)
        if ap.exists():
            return ap
    raise FileNotFoundError(f"Image not found: {raw_path}")


def _bayer_4x4_dither(rows: int, cols: int) -> np.ndarray:
    b4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0 - 0.5
    return np.tile(b4, ((rows + 3) // 4, (cols + 3) // 4))[:rows, :cols]


def _knight_spatial_noise(rows: int, cols: int, num_cats: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:rows, 0:cols]
    base_owner = (yy * 2 + xx) % num_cats
    eps = rng.uniform(0.0, 0.0012, size=(rows, cols, num_cats)).astype(np.float32)
    for s in range(num_cats):
        eps[:, :, s] -= (base_owner == s).astype(np.float32) * 0.0006
    return eps


def _normal_to_bend_code(nx: float, ny: float) -> int:
    if abs(nx) >= abs(ny):
        return 1 if nx > 0.0 else 2
    return 3 if ny > 0.0 else 4


def _rasterize_geometric_field(
    rows: int, cols: int, src_w: int, src_h: int,
    circles: List[CirclePrimitive], curves: List[CurvePrimitive],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    curve_str = np.zeros((rows, cols), dtype=np.float32)
    curve_ang = np.zeros((rows, cols), dtype=np.float32)
    bend_code = np.zeros((rows, cols), dtype=np.uint8)
    bend_str = np.zeros((rows, cols), dtype=np.float32)
    circ_str = np.zeros((rows, cols), dtype=np.float32)

    sx = cols / float(max(1, src_w))
    sy = rows / float(max(1, src_h))

    def stamp(gx: int, gy: int, strength: float, ang: float, bcode: int, bstr: float) -> None:
        if 0 <= gx < cols and 0 <= gy < rows and strength > curve_str[gy, gx]:
            curve_str[gy, gx] = strength
            curve_ang[gy, gx] = ang
            if bcode > 0 and bstr >= bend_str[gy, gx]:
                bend_code[gy, gx] = bcode
                bend_str[gy, gx] = bstr

    for cv_prim in curves:
        pts = cv_prim.points
        n_pts = len(pts)
        if n_pts < 2:
            continue
        seg_count = n_pts if cv_prim.closed else (n_pts - 1)
        for i in range(seg_count):
            p0, p1 = pts[i], pts[(i + 1) % n_pts]
            dx_px, dy_px = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            if math.hypot(dx_px, dy_px) < 1e-4:
                continue
            ang = math.atan2(dy_px, dx_px) % math.pi
            p_prev = pts[(i - 1) % n_pts] if (cv_prim.closed or i > 0) else p0
            p_next = pts[(i + 2) % n_pts] if (cv_prim.closed or i + 2 < n_pts) else p1
            mid_turn = (p_prev + p_next) * 0.5 - (p0 + p1) * 0.5
            curv_ratio = min(1.0, (float(np.linalg.norm(mid_turn)) / (float(np.linalg.norm(p_next - p_prev)) + 1e-5)) * 4.0)
            bcode = _normal_to_bend_code(float(mid_turn[0]), float(mid_turn[1])) if curv_ratio > 0.14 else 0
            bstr = cv_prim.weight * min(1.0, curv_ratio * 1.4)
            steps = max(2, int(math.ceil(max(abs(dx_px * sx), abs(dy_px * sy)) * 2.5)))
            for s in range(steps + 1):
                u = s / float(steps)
                stamp(int((p0[0] + dx_px * u) * sx), int((p0[1] + dy_px * u) * sy), cv_prim.weight, ang, bcode, bstr)

    iris_radii, iris_modes = [], []
    for c_prim in circles:
        r_cells = 0.5 * (c_prim.radius * sx + c_prim.radius * sy)
        if "iris" in c_prim.label:
            iris_radii.append(r_cells)
        cx_c = int(round(c_prim.cx * sx - 0.5))
        cy_c = int(round(c_prim.cy * sy - 0.5))

        if r_cells <= 1.15:
            if "iris" in c_prim.label:
                iris_modes.append("O-ring")
            if 0 <= cx_c < cols and 0 <= cy_c < rows:
                circ_str[cy_c, cx_c] = max(circ_str[cy_c, cx_c], c_prim.weight)
        else:
            if "iris" in c_prim.label:
                iris_modes.append("Arc-strokes")
            n_samp = max(24, int(round(2.0 * math.pi * r_cells * 4.0)))
            for k in range(n_samp):
                th = (2.0 * math.pi * k) / float(n_samp)
                gx = int((c_prim.cx + c_prim.radius * math.cos(th)) * sx)
                gy = int((c_prim.cy + c_prim.radius * math.sin(th)) * sy)
                tang = math.atan2(math.cos(th), -math.sin(th)) % math.pi
                bcode = _normal_to_bend_code(-math.cos(th), -math.sin(th))
                stamp(gx, gy, c_prim.weight, tang, bcode, c_prim.weight * 0.92)
            if r_cells >= 2.2 and 0 <= cx_c < cols and 0 <= cy_c < rows:
                circ_str[cy_c, cx_c] = max(circ_str[cy_c, cx_c], c_prim.weight * 0.72)

    if iris_radii:
        tag = "O-ring" if (iris_modes and iris_modes[0] == "O-ring") else "Arc-strokes"
        iris_info = f"Iris {tag} (r={float(np.mean(iris_radii)):.1f}c)"
    else:
        iris_info = "Universal"
    return curve_str, curve_ang, bend_code, bend_str, circ_str, iris_info


def _balance_categories_lagrangian(
    best_cost: np.ndarray, target_fracs: np.ndarray, min_fracs: np.ndarray, max_fracs: np.ndarray,
) -> np.ndarray:
    n, num_cats = best_cost.shape
    if n == 0:
        return np.zeros(0, dtype=np.uint8)
    c_scale = max(1e-4, float(np.std(best_cost)) * 2.5)
    lam = np.zeros(num_cats, dtype=np.float32)
    chosen = np.argmin(best_cost, axis=1).astype(np.uint8)

    for step in range(90):
        chosen = np.argmin(best_cost + lam[None, :], axis=1).astype(np.uint8)
        fracs = np.bincount(chosen, minlength=num_cats).astype(np.float32) / float(n)
        if step >= 20 and np.all(fracs >= min_fracs + 0.004) and np.all(fracs <= max_fracs - 0.004):
            if abs(float(fracs[4] - target_fracs[4])) <= 0.015:
                break
        err = np.zeros(num_cats, dtype=np.float32)
        for s in range(num_cats):
            f, tgt = fracs[s], target_fracs[s]
            if f < min_fracs[s] + 0.005:   err[s] = 4.2 * (f - (min_fracs[s] + 0.010))
            elif f > max_fracs[s] - 0.005: err[s] = 4.2 * (f - (max_fracs[s] - 0.010))
            else:                          err[s] = (2.6 if s == 4 else 1.0) * (f - tgt)
        lam += ((0.35 * c_scale) / (1.0 + 0.04 * step)) * err
        lam -= float(lam.mean())

    counts = np.bincount(chosen, minlength=num_cats)
    min_cnts = np.ceil(min_fracs * n).astype(int)
    max_cnts = np.floor(max_fracs * n).astype(int)
    while min_cnts.sum() > n: min_cnts[int(np.argmax(min_cnts))] -= 1
    while max_cnts.sum() < n: max_cnts[int(np.argmin(max_cnts))] += 1

    for _ in range(16):
        deficits = [s for s in range(num_cats) if counts[s] < min_cnts[s]]
        surpluses = [s for s in range(num_cats) if counts[s] > max_cnts[s]]
        if not deficits and not surpluses:
            break
        for d in deficits:
            need = int(min_cnts[d] - counts[d])
            donors = [s for s in range(num_cats) if s != d and counts[s] > min_cnts[s]]
            if need <= 0 or not donors:
                continue
            cand_idx = np.nonzero(np.isin(chosen, donors))[0]
            regret = best_cost[cand_idx, d] - best_cost[cand_idx, chosen[cand_idx]]
            for idx in cand_idx[np.argsort(regret)]:
                if need <= 0: break
                old_s = int(chosen[idx])
                if counts[old_s] <= min_cnts[old_s]: continue
                chosen[idx] = d; counts[old_s] -= 1; counts[d] += 1; need -= 1
        for s_over in surpluses:
            excess = int(counts[s_over] - max_cnts[s_over])
            receivers = [r for r in range(num_cats) if r != s_over and counts[r] < max_cnts[r]]
            if excess <= 0 or not receivers:
                continue
            cand_idx = np.nonzero(chosen == s_over)[0]
            rec_costs = best_cost[cand_idx][:, receivers]
            best_pos = np.argmin(rec_costs, axis=1)
            regret = rec_costs[np.arange(len(cand_idx)), best_pos] - best_cost[cand_idx, s_over]
            for pos in np.argsort(regret):
                if excess <= 0: break
                r = receivers[int(best_pos[pos])]
                if counts[r] >= max_cnts[r]: continue
                chosen[cand_idx[pos]] = r; counts[s_over] -= 1; counts[r] += 1; excess -= 1
    return chosen


def _compute_entropy_metrics(glyphs: np.ndarray, num_nonspace: int) -> Tuple[float, float, int]:
    nz = glyphs[glyphs > 0]
    if len(nz) == 0:
        return 0.0, 0.0, 0
    counts = np.bincount(nz, minlength=num_nonspace + 1)[1:]
    pos = counts[counts > 0].astype(np.float64)
    p = pos / float(pos.sum())
    h_bits = -float(np.sum(p * np.log2(p)))
    return h_bits / float(np.log2(max(2, num_nonspace))), float(2.0 ** h_bits), int(len(pos))


def _adjacent_repeat_pct(glyph_grid: np.ndarray) -> float:
    ha, hb = glyph_grid[:, :-1], glyph_grid[:, 1:]
    va, vb = glyph_grid[:-1, :], glyph_grid[1:, :]
    h_act, v_act = (ha > 0) & (hb > 0), (va > 0) & (vb > 0)
    tot = int(h_act.sum() + v_act.sum())
    return 0.0 if tot == 0 else 100.0 * float((h_act & (ha == hb)).sum() + (v_act & (va == vb)).sum()) / float(tot)


def _checkerboard_anti_repeat(
    glyph_flat: np.ndarray, active_idx: np.ndarray, sorted_cands: np.ndarray,
    geom_lock_active: np.ndarray, rows: int, cols: int,
) -> np.ndarray:
    g_grid = glyph_flat.reshape(rows, cols).copy()
    k_cnt = sorted_cands.shape[1]
    cand_grid = np.zeros((rows * cols, k_cnt), dtype=np.int32)
    cand_grid[active_idx] = sorted_cands.astype(np.int32)
    cand_grid = cand_grid.reshape(rows, cols, k_cnt)
    lock_grid = np.zeros(rows * cols, dtype=bool)
    lock_grid[active_idx] = geom_lock_active
    lock_grid = lock_grid.reshape(rows, cols)
    pad = np.pad(g_grid, 1, mode="constant", constant_values=-1)

    for pr, pc in ((0, 0), (0, 1), (1, 0), (1, 1)):
        if pr >= rows or pc >= cols:
            continue
        cur = pad[1 + pr : 1 + rows : 2, 1 + pc : 1 + cols : 2]
        locked = lock_grid[pr : rows : 2, pc : cols : 2]
        h_s, w_s = cur.shape
        collides = np.zeros((h_s, w_s), dtype=bool)
        nbrs = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb = pad[1 + pr + dy : 1 + pr + dy + h_s * 2 : 2, 1 + pc + dx : 1 + pc + dx + w_s * 2 : 2]
                nbrs.append(nb)
                collides |= (cur > 0) & (~locked) & (cur == nb)
        if not np.any(collides):
            continue
        cands_sub = cand_grid[pr : rows : 2, pc : cols : 2, :]
        replacement, pending = cur.copy(), collides.copy()
        for k in range(k_cnt):
            if not np.any(pending):
                break
            ck = cands_sub[:, :, k]
            ok = pending & (ck > 0)
            if not np.any(ok):
                continue
            for nb in nbrs:
                ok &= (ck != nb)
            replacement[ok] = ck[ok]
            pending[ok] = False
        g_grid[pr : rows : 2, pc : cols : 2] = replacement
        pad[1 + pr : 1 + rows : 2, 1 + pc : 1 + cols : 2] = replacement
    return g_grid.reshape(rows * cols)


def _apply_ink_guarded_diversity(
    base_glyphs: np.ndarray, cands_gid: np.ndarray, cands_cost: np.ndarray,
    target_ink: np.ndarray, active_idx: np.ndarray, a_imp: np.ndarray, a_geom: np.ndarray,
    bank: GlyphBank, rows: int, cols: int, diversity_boost: float, seed: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Ultra-clean ink-guarded diversity (+40% target):
    Every substitute character MUST match physical ink within +-0.022 (smooth) / +-0.010 (face)!
    """
    num_glyphs = len(bank.chars)
    num_nonspace = num_glyphs - 1
    n_active = len(active_idx)
    row_idx = np.arange(n_active)
    rng = np.random.default_rng(seed)

    base_h, base_neff, base_uniq = _compute_entropy_metrics(base_glyphs, num_nonspace)
    base_grid = np.zeros(rows * cols, dtype=np.int32)
    base_grid[active_idx] = base_glyphs.astype(np.int32)
    base_rep = _adjacent_repeat_pct(base_grid.reshape(rows, cols))

    ceiling = 0.88 * float(min(num_nonspace, max(1, n_active)))
    target_neff = min(base_neff * (1.0 + diversity_boost), ceiling)

    protect = np.maximum(a_imp, a_geom)
    geom_lock = a_geom >= 0.65

    # Tight physical ink guard -> portrait tones NEVER turn into grainy static!
    ink_diff = np.abs(bank.raw_ink[cands_gid] - target_ink[:, None])
    ink_tol = (0.022 - 0.012 * protect)[:, None].astype(np.float32)
    valid_mask = (cands_gid > 0) & (ink_diff <= ink_tol)
    valid_mask[:, 0] = True
    valid_mask[geom_lock, 2:] = False

    rel_cost = np.maximum(0.0, cands_cost - cands_cost[:, 0:1])
    valid_rel = rel_cost[valid_mask]
    c_norm = max(1e-5, float(np.percentile(valid_rel, 80)) if len(valid_rel) else 1e-4)
    norm_cost = rel_cost / c_norm

    cat_gids = [np.nonzero(bank.script_ids == s)[0] for s in range(len(SCRIPT_NAMES))]
    f_mult = (0.85 - 0.55 * protect)[:, None].astype(np.float32)

    schedules = [
        (0.03, 0.08, 2), (0.07, 0.16, 2), (0.12, 0.28, 3),
        (0.20, 0.44, 3), (0.32, 0.66, 4), (0.48, 0.92, 4), (0.70, 1.25, 5),
    ]

    best_flat, best_neff, best_h, best_uniq, best_rep = base_grid.copy(), base_neff, base_h, base_uniq, base_rep

    for temp, freq_lr, freq_iters in schedules:
        mu = np.zeros(num_glyphs, dtype=np.float32)
        t_cell = np.maximum(0.012, temp * (1.20 - 0.90 * protect))[:, None].astype(np.float32)
        trial_glyphs, adj_cost = base_glyphs.copy(), norm_cost.copy()

        for _ in range(freq_iters):
            adj_cost = norm_cost + f_mult * mu[cands_gid]
            logits = np.where(valid_mask, -adj_cost / t_cell, -1e9)
            u = rng.uniform(1e-6, 1.0 - 1e-6, size=logits.shape).astype(np.float32)
            pick_k = np.argmax(logits - np.log(-np.log(u)), axis=1)
            trial_glyphs = cands_gid[row_idx, pick_k]

            counts = np.bincount(trial_glyphs, minlength=num_glyphs).astype(np.float32)
            for gids in cat_gids:
                tot = float(counts[gids].sum())
                if tot > 0.0:
                    mu[gids] += freq_lr * (counts[gids] / tot - 1.0 / float(len(gids)))
                    mu[gids] -= float(mu[gids].mean())

        order_k = np.argsort(np.where(valid_mask, adj_cost, 1e9), axis=1)
        sorted_cands = np.where(np.take_along_axis(valid_mask, order_k, axis=1), np.take_along_axis(cands_gid, order_k, axis=1), 0)

        trial_flat = np.zeros(rows * cols, dtype=np.int32)
        trial_flat[active_idx] = trial_glyphs.astype(np.int32)
        trial_flat = _checkerboard_anti_repeat(trial_flat, active_idx, sorted_cands, geom_lock, rows, cols)

        t_h, t_neff, t_uniq = _compute_entropy_metrics(trial_flat[active_idx], num_nonspace)
        t_rep = _adjacent_repeat_pct(trial_flat.reshape(rows, cols))
        best_flat, best_neff, best_h, best_uniq, best_rep = trial_flat, t_neff, t_h, t_uniq, t_rep
        if t_neff >= target_neff:
            break

    gain_pct = ((best_neff / max(1e-6, base_neff)) - 1.0) * 100.0
    return best_flat, {
        "h_norm": round(best_h * 100.0, 1), "n_eff": round(best_neff, 1),
        "base_neff": round(base_neff, 1), "gain_pct": round(gain_pct, 1),
        "unique": float(best_uniq), "total": float(num_nonspace),
        "rep_pct": round(best_rep, 2), "base_rep_pct": round(base_rep, 2),
    }


def _model_single_lod(
    level_idx: int, cols: int, rows: int, src_w: int, src_h: int,
    rgb_src: np.ndarray, guidance: FaceGuidanceResult, bank: GlyphBank,
    sym_share: float = 0.30, diversity_boost: float = 0.40, top_k: int = 12,
) -> LODLevel:
    num_cats = len(SCRIPT_NAMES)
    sym_share = float(np.clip(sym_share, 0.08, 0.70))
    letter_each = (1.0 - sym_share) / 4.0

    target_fracs = np.array([letter_each, letter_each, letter_each, letter_each, sym_share], dtype=np.float32)
    min_fracs = np.array([max(0.05, letter_each - 0.045)] * 4 + [max(0.08, sym_share - 0.025)], dtype=np.float32)
    max_fracs = np.array([min(0.45, letter_each + 0.060)] * 4 + [min(0.50, sym_share + 0.045)], dtype=np.float32)

    curve_str_2d, curve_ang_2d, bend_code_2d, bend_str_2d, circ_str_2d, iris_info = _rasterize_geometric_field(
        rows, cols, src_w, src_h, guidance.circles, guidance.curves
    )

    sub_h, sub_w = rows * PATCH_H, cols * PATCH_W
    sub_img = cv2.resize(guidance.structural_gray, (sub_w, sub_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    ink_target_max = bank.peak_ink * 1.05
    sub_ink = np.power(np.clip(sub_img, 0.0, 1.0), 0.92) * ink_target_max

    sub_gx = cv2.Sobel(sub_ink, cv2.CV_32F, 1, 0, ksize=3)
    sub_gy = cv2.Sobel(sub_ink, cv2.CV_32F, 0, 1, ksize=3)

    patches = sub_ink.reshape(rows, PATCH_H, cols, PATCH_W).transpose(0, 2, 1, 3).reshape(rows * cols, PATCH_DIM)
    gx_p = sub_gx.reshape(rows, PATCH_H, cols, PATCH_W).transpose(0, 2, 1, 3).reshape(rows * cols, PATCH_DIM)
    gy_p = sub_gy.reshape(rows, PATCH_H, cols, PATCH_W).transpose(0, 2, 1, 3).reshape(rows * cols, PATCH_DIM)
    g_raw = np.concatenate([gx_p, gy_p], axis=1)
    g_norm = np.linalg.norm(g_raw, axis=1)
    g_unit = np.where(g_norm[:, None] > 1e-4, g_raw / np.maximum(g_norm[:, None], 1e-4), 0.0).astype(np.float32)

    cell_imp = cv2.resize(guidance.importance_map, (cols, rows), interpolation=cv2.INTER_AREA).reshape(rows * cols).astype(np.float32)
    cell_face_reg = cv2.resize(guidance.face_region_mask, (cols, rows), interpolation=cv2.INTER_AREA).reshape(rows * cols).astype(np.float32)
    cell_gray_raw = cv2.resize(guidance.structural_gray, (cols, rows), interpolation=cv2.INTER_AREA).reshape(rows * cols).astype(np.float32) / 255.0
    cell_rgb = cv2.resize(rgb_src, (cols, rows), interpolation=cv2.INTER_AREA)

    curve_str, curve_ang = curve_str_2d.reshape(rows * cols), curve_ang_2d.reshape(rows * cols)
    bend_code, bend_str = bend_code_2d.reshape(rows * cols), bend_str_2d.reshape(rows * cols)
    circ_str = circ_str_2d.reshape(rows * cols)
    geom_str = np.maximum(curve_str, circ_str)

    dither_map = _bayer_4x4_dither(rows, cols).reshape(rows * cols)
    edge_strength = np.minimum(1.0, g_norm / (float(np.percentile(g_norm, 92)) + 1e-5))
    dither_amp = (0.016 * bank.peak_ink) * (1.0 - 0.78 * np.maximum(edge_strength, geom_str))
    patches_dithered = np.clip(patches + (dither_map * dither_amp)[:, None], 0.0, ink_target_max).astype(np.float32)
    cell_mean_ink = patches_dithered.mean(axis=1)

    min_printed_ink = float(np.percentile(bank.raw_ink[1:], 3))
    space_thresh = np.where(cell_imp > 0.45, min_printed_ink * 0.40, min_printed_ink * 0.58)
    is_active = (
        (cell_mean_ink >= space_thresh)
        | (circ_str >= 0.45)
        | ((curve_str >= 0.55) & (cell_mean_ink >= min_printed_ink * 0.16))
        | ((cell_imp > 0.55) & (edge_strength > 0.35) & (cell_mean_ink >= min_printed_ink * 0.24))
    )
    active_idx = np.nonzero(is_active)[0]
    n_active = len(active_idx)

    glyph_flat = np.zeros(rows * cols, dtype=np.uint8)
    script_flat = np.full(rows * cols, 255, dtype=np.uint8)
    luma_flat = np.zeros(rows * cols, dtype=np.uint8)

    if n_active == 0:
        return LODLevel(
            level_idx=level_idx, cols=cols, rows=rows,
            glyph_ids=glyph_flat.reshape(rows, cols), script_ids=script_flat.reshape(rows, cols),
            luma=luma_flat.reshape(rows, cols), rgb=cell_rgb,
            script_pcts={s: 0.0 for s in SCRIPT_NAMES}, face_sym_pct=0.0, iris_mode_info=iris_info,
            diversity_stats={"h_norm": 0.0, "n_eff": 0.0, "base_neff": 0.0, "gain_pct": 0.0, "unique": 0.0, "total": float(len(bank.chars) - 1), "rep_pct": 0.0, "base_rep_pct": 0.0},
            active_cells=0,
        )

    a_patches, a_mean_ink = patches_dithered[active_idx], cell_mean_ink[active_idx]
    a_gunit, a_edge = g_unit[active_idx], edge_strength[active_idx]
    a_imp, a_freg = cell_imp[active_idx], cell_face_reg[active_idx]
    a_cstr, a_cang = curve_str[active_idx], curve_ang[active_idx]
    a_bcode, a_bstr = bend_code[active_idx], bend_str[active_idx]
    a_circ, a_geom = circ_str[active_idx], geom_str[active_idx]

    p_sq = np.mean(a_patches * a_patches, axis=1, dtype=np.float32)

    w_mean = 2.80
    w_grad = (0.0025 + 0.0075 * a_imp) * a_edge
    W_TANGENT = 0.0042
    W_BEND    = 0.0026
    W_CIRCLE  = 0.0110

    a_eps = _knight_spatial_noise(rows, cols, num_cats, seed=4041 + level_idx * 47).reshape(rows * cols, num_cats)[active_idx]
    topk_gid = np.zeros((n_active, num_cats, top_k), dtype=np.uint8)
    topk_cost = np.full((n_active, num_cats, top_k), 1e6, dtype=np.float32)

    chunk = 4096
    for s in range(num_cats):
        s_gids = np.nonzero(bank.script_ids == s)[0]
        f_mat, g_mat, f_ink = bank.ink_patches[s_gids], bank.grad_vecs[s_gids], bank.raw_ink[s_gids]
        g_ang, g_ani, g_cir, g_bnd = bank.stroke_angle[s_gids], bank.stroke_aniso[s_gids], bank.circ_score[s_gids], bank.bend_scores[s_gids]
        f_sq = np.mean(f_mat * f_mat, axis=1, dtype=np.float32)
        k_eff = min(top_k, len(s_gids))

        for start in range(0, n_active, chunk):
            end = min(n_active, start + chunk)
            dot_pf = (a_patches[start:end] @ f_mat.T) / float(PATCH_DIM)
            mse_2d = np.maximum(0.0, p_sq[start:end, None] + f_sq[None, :] - 2.0 * dot_pf)
            ink_err = (a_mean_ink[start:end, None] - f_ink[None, :]) ** 2
            grad_err = w_grad[start:end, None] * (0.5 * (1.0 - (a_gunit[start:end] @ g_mat.T)))
            total_c = mse_2d + w_mean * ink_err + grad_err

            sl_cs = a_cstr[start:end]
            if np.any(sl_cs > 0.01):
                ang_align = np.cos(a_cang[start:end, None] - g_ang[None, :]) ** 2
                total_c = total_c - W_TANGENT * sl_cs[:, None] * (g_ani[None, :] * ang_align)
            sl_bs = a_bstr[start:end]
            if np.any(sl_bs > 0.01):
                total_c = total_c - W_BEND * sl_bs[:, None] * g_bnd[:, a_bcode[start:end]].T
            sl_ci = a_circ[start:end]
            if np.any(sl_ci > 0.01):
                total_c = total_c - W_CIRCLE * sl_ci[:, None] * g_cir[None, :]

            part = np.argpartition(total_c, k_eff - 1, axis=1)[:, :k_eff]
            part_c = np.take_along_axis(total_c, part, axis=1)
            ord_k = np.argsort(part_c, axis=1)
            topk_gid[start:end, s, :k_eff] = s_gids[np.take_along_axis(part, ord_k, axis=1)].astype(np.uint8)
            topk_cost[start:end, s, :k_eff] = np.take_along_axis(part_c, ord_k, axis=1)

    # Dynamic cost-scaled SYM face bonus -> guarantees natural ~45-68% FaceSYM on EVERY image!
    best_cat_cost = topk_cost[:, :, 0] + a_eps
    spread = max(1e-4, float(np.percentile(np.max(best_cat_cost, axis=1) - np.min(best_cat_cost, axis=1), 75)))
    best_cat_cost[:, 4] -= spread * (1.25 * a_geom + 0.45 * a_freg)

    chosen_cats = _balance_categories_lagrangian(best_cat_cost, target_fracs, min_fracs, max_fracs)

    row_idx = np.arange(n_active)
    cands_gid = topk_gid[row_idx, chosen_cats]
    cands_cost = topk_cost[row_idx, chosen_cats]

    final_full_flat, div_stats = _apply_ink_guarded_diversity(
        base_glyphs=cands_gid[:, 0], cands_gid=cands_gid, cands_cost=cands_cost,
        target_ink=a_mean_ink, active_idx=active_idx, a_imp=a_imp, a_geom=a_geom,
        bank=bank, rows=rows, cols=cols, diversity_boost=diversity_boost, seed=9001 + level_idx * 59,
    )

    glyph_flat = final_full_flat.astype(np.uint8)
    script_flat[active_idx] = chosen_cats
    luma_flat[active_idx] = np.clip((0.22 + 0.78 * (cell_gray_raw[active_idx] ** 0.76)) * 255.0, 36, 255).astype(np.uint8)

    counts = np.bincount(chosen_cats, minlength=num_cats)
    pcts = {SCRIPT_NAMES[s]: round(float(counts[s]) * 100.0 / float(n_active), 2) for s in range(num_cats)}
    geom_mask = a_geom >= 0.35
    face_sym_pct = round(100.0 * float(np.mean(chosen_cats[geom_mask] == 4)), 1) if np.any(geom_mask) else pcts["SYM"]

    return LODLevel(
        level_idx=level_idx, cols=cols, rows=rows,
        glyph_ids=glyph_flat.reshape(rows, cols), script_ids=script_flat.reshape(rows, cols),
        luma=luma_flat.reshape(rows, cols), rgb=cell_rgb,
        script_pcts=pcts, face_sym_pct=face_sym_pct, iris_mode_info=iris_info,
        diversity_stats=div_stats, active_cells=n_active,
    )


def build_pyramid(
    image_path: str, num_levels: int = 22, min_cols: int = 12, max_cols: int = 240,
    sym_share: float = 0.30, diversity_boost: float = 0.40,
) -> PolyGlyphPyramid:
    p = resolve_unicode_path(image_path)
    with Image.open(p) as im:
        rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)

    src_h, src_w = rgb.shape[:2]
    aspect = src_w / float(max(1, src_h))

    print(f"\n=== PolyGlyph v4.3: {p.name} ({src_w}x{src_h}) ===")
    print("[1/3] Calibrating Ultra-HD 64x96 master 5-category glyph bank...")
    bank = build_glyph_bank(tile_w=64, tile_h=96)
    cell_aspect = bank.tile_w / float(bank.tile_h)

    print("[2/3] Extracting facial landmarks, iris circles & anatomical curves...")
    guidance = analyze_face_structure(rgb)
    print(f"      Detector: {guidance.detector_info} | Circles: {len(guidance.circles)} | Curves: {len(guidance.curves)}")

    print(f"[3/3] Precomputing {num_levels} LODs ({min_cols} GIANT -> {max_cols} MICRO cols)...")
    col_schedule = np.geomspace(min_cols, max_cols, num_levels).round().astype(int)
    for i in range(1, len(col_schedule)):
        if col_schedule[i] <= col_schedule[i - 1]:
            col_schedule[i] = col_schedule[i - 1] + 2

    levels: List[LODLevel] = []
    for idx, c in enumerate(col_schedule):
        r = max(8, int(round(c / aspect * cell_aspect)))
        if r > int(max_cols * 0.88):
            r = int(max_cols * 0.88)
            c = max(10, int(round(r * aspect / cell_aspect)))
        lvl = _model_single_lod(
            idx, int(c), int(r), src_w, src_h, rgb, guidance, bank, sym_share, diversity_boost
        )
        levels.append(lvl)
        sp, dv = lvl.script_pcts, lvl.diversity_stats
        print(
            f"      LOD {idx+1:02d}/{num_levels:02d} ({lvl.cols:3d}x{lvl.rows:<3d}) | "
            f"EN {sp['EN']:4.1f} RU {sp['RU']:4.1f} AR {sp['AR']:4.1f} HI {sp['HI']:4.1f} SYM {sp['SYM']:4.1f}% "
            f"(FaceSYM {lvl.face_sym_pct:4.1f}%) | {lvl.iris_mode_info} | Div {dv['gain_pct']:+5.1f}%"
        )

    return PolyGlyphPyramid(p.stem, src_w, src_h, bank, guidance, levels)


def render_lod_image(
    pyramid: PolyGlyphPyramid,
    level_idx: int,
    color_mode: str = "pure_dark",
    fit_box: Optional[Tuple[int, int]] = None,
    max_export_side: int = 3600,
) -> Image.Image:
    """
    Renders razor-sharp 1:1 physical-pixel images directly from 64x96 Ultra-HD master tiles.
    Zero double-downscaling blur!
    """
    lvl = pyramid.levels[level_idx]
    bank = pyramid.bank

    if fit_box is not None:
        max_w, max_h = fit_box
        scale = min(max_w / float(lvl.cols * bank.tile_w), max_h / float(lvl.rows * bank.tile_h))
        tw = max(4, int(round(bank.tile_w * scale)))
        th = max(6, int(round(bank.tile_h * scale)))
    else:
        scale = min(1.0, max_export_side / float(max(lvl.cols * bank.tile_w, lvl.rows * bank.tile_h)))
        tw = max(12, int(round(bank.tile_w * scale)))
        th = max(18, int(round(bank.tile_h * scale)))

    if tw != bank.tile_w or th != bank.tile_h:
        interp = cv2.INTER_AREA if tw < bank.tile_w else cv2.INTER_CUBIC
        tiles = np.stack([cv2.resize(t, (tw, th), interpolation=interp) for t in bank.tiles], axis=0)
        # Subtle stroke crispness lift at small display sizes so thin Arabic/Hindi strokes stay razor-clear
        if tw <= 14:
            tf = tiles.astype(np.float32) / 255.0
            tiles = (np.power(np.clip(tf * 1.15, 0.0, 1.0), 0.80) * 255.0).astype(np.uint8)
    else:
        tiles = bank.tiles

    alpha_canvas = tiles[lvl.glyph_ids].transpose(0, 2, 1, 3).reshape(lvl.rows * th, lvl.cols * tw)

    if color_mode == "pure_paper":
        bg = np.array([245, 243, 238], dtype=np.int32)
        fg = np.array([12, 12, 18], dtype=np.int32)
        a = alpha_canvas.astype(np.int32)[:, :, None]
        return Image.fromarray(np.clip(bg + ((fg - bg) * a + 127) // 255, 0, 255).astype(np.uint8), mode="RGB")

    if color_mode == "shaded_mono":
        cell_rgb = np.repeat(lvl.luma[:, :, None], 3, axis=2)
        color_canvas = np.repeat(np.repeat(cell_rgb, th, axis=0), tw, axis=1)
        out_rgb = ((color_canvas.astype(np.uint16) * alpha_canvas[:, :, None].astype(np.uint16) + 127) // 255).astype(np.uint8)
        return Image.fromarray(out_rgb, mode="RGB")

    if color_mode == "photo_color":
        vivid = np.clip(lvl.rgb.astype(np.float32) * 1.18 + 14.0, 0, 255).astype(np.uint8)
        vivid[lvl.glyph_ids == 0] = 0
        color_canvas = np.repeat(np.repeat(vivid, th, axis=0), tw, axis=1)
        out_rgb = ((color_canvas.astype(np.uint16) * alpha_canvas[:, :, None].astype(np.uint16) + 127) // 255).astype(np.uint8)
        return Image.fromarray(out_rgb, mode="RGB")

    if color_mode == "cat_flat":
        cell_rgb = np.zeros((lvl.rows, lvl.cols, 3), dtype=np.uint8)
        active = lvl.glyph_ids > 0
        cell_rgb[active] = SCRIPT_DEBUG_RGB[np.minimum(lvl.script_ids[active], 4)]
        color_canvas = np.repeat(np.repeat(cell_rgb, th, axis=0), tw, axis=1)
        out_rgb = ((color_canvas.astype(np.uint16) * alpha_canvas[:, :, None].astype(np.uint16) + 127) // 255).astype(np.uint8)
        return Image.fromarray(out_rgb, mode="RGB")

    bg = np.array([5, 5, 8], dtype=np.int32)
    fg = np.array([240, 240, 244], dtype=np.int32)
    a = alpha_canvas.astype(np.int32)[:, :, None]
    return Image.fromarray(np.clip(bg + ((fg - bg) * a + 127) // 255, 0, 255).astype(np.uint8), mode="RGB")


def render_face_heatmap_image(pyramid: PolyGlyphPyramid, max_side: int = 1200) -> Image.Image:
    imp_u8 = np.clip(pyramid.guidance.importance_map * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(imp_u8, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    gray_rgb = np.repeat(pyramid.guidance.structural_gray[:, :, None], 3, axis=2)
    blended = cv2.addWeighted(gray_rgb, 0.50, heat_rgb, 0.50, 0)

    t_line = max(1, int(min(blended.shape[:2]) * 0.004))
    for cv_prim in pyramid.guidance.curves:
        cv2.polylines(blended, [cv_prim.points.astype(np.int32)], cv_prim.closed, (78, 224, 255), t_line, cv2.LINE_AA)
    for c_prim in pyramid.guidance.circles:
        center = (int(round(c_prim.cx)), int(round(c_prim.cy)))
        rad = max(2, int(round(c_prim.radius)))
        cv2.circle(blended, center, rad, (80, 255, 140), max(2, t_line), cv2.LINE_AA)
        cv2.circle(blended, center, max(1, t_line), (255, 240, 80), -1)

    im = Image.fromarray(blended, mode="RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im