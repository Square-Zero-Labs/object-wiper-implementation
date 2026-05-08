#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict JSON in {path}")
    return data


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _extract_frame_masks(summary: dict[str, Any] | None) -> dict[str, np.ndarray]:
    if not isinstance(summary, dict):
        return {}
    frames = summary.get("all_frames") or summary.get("frames")
    if not isinstance(frames, dict):
        return {}
    out: dict[str, np.ndarray] = {}
    for label, values in frames.items():
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim != 2:
            continue
        out[str(label)] = arr > 0.5
    return out


def _extract_frame_arrays(summary: dict[str, Any] | None) -> dict[str, np.ndarray]:
    if not isinstance(summary, dict):
        return {}
    frames = summary.get("all_frames") or summary.get("frames")
    if not isinstance(frames, dict):
        return {}
    out: dict[str, np.ndarray] = {}
    for label, values in frames.items():
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim != 2:
            continue
        out[str(label)] = arr
    return out


def _adaptive_sequence_from_steps(
    adaptive_steps: list[dict[str, Any]],
    *,
    core_mask: dict[str, np.ndarray],
    frame_labels: list[str],
    threshold_scale: float = 1.0,
) -> dict[str, list[np.ndarray]]:
    seq = {label: [] for label in frame_labels}
    core_seq = {label: core_mask.get(label, np.zeros((12, 12), dtype=bool)) for label in frame_labels}
    for step in adaptive_steps:
        heatmaps = _extract_frame_arrays(step.get("self_response_heatmap"))
        fallback_mask = _extract_frame_masks(step.get("adaptive_token_mask"))
        for label in frame_labels:
            heat = heatmaps.get(label)
            if heat is None:
                seq[label].append(fallback_mask.get(label, core_seq[label]).astype(bool))
                continue
            core = core_seq[label].astype(bool)
            noncore = ~core
            noncore_scores = heat[noncore]
            threshold = _otsu_threshold_np(noncore_scores) * float(threshold_scale) if noncore_scores.size else 0.0
            candidate = np.zeros_like(core, dtype=bool)
            candidate[noncore] = noncore_scores >= float(threshold)
            seq[label].append(np.logical_or(core, candidate))
    return seq


def _frame_labels_from_sequence(seq: list[dict[str, Any]]) -> list[str]:
    if not seq:
        return []
    first_mask = seq[0].get("mask")
    labels = list(_extract_frame_masks(first_mask).keys())
    return sorted(labels)


def _sequence_from_saved(seq: list[dict[str, Any]], *, frame_labels: list[str]) -> dict[str, list[np.ndarray]]:
    out = {label: [] for label in frame_labels}
    for item in seq:
        frames = _extract_frame_masks(item.get("mask"))
        for label in frame_labels:
            arr = frames.get(label)
            if arr is None:
                arr = np.zeros_like(out[label][0]) if out[label] else np.zeros((12, 12), dtype=bool)
            out[label].append(arr.astype(bool))
    return out


def _constant_sequence(mask_by_label: dict[str, np.ndarray], *, steps: int, frame_labels: list[str]) -> dict[str, list[np.ndarray]]:
    out = {label: [] for label in frame_labels}
    for label in frame_labels:
        base = mask_by_label.get(label)
        if base is None:
            base = np.zeros((12, 12), dtype=bool)
        out[label] = [base.copy() for _ in range(steps)]
    return out


def _union_proposal_mask(vis: dict[str, Any], *, frame_labels: list[str]) -> dict[str, np.ndarray]:
    out = {label: None for label in frame_labels}
    for step_info in vis.get("cross_attention_steps") or []:
        masks = _extract_frame_masks(step_info.get("cross_attention_proposal_mask"))
        for label in frame_labels:
            arr = masks.get(label)
            if arr is None:
                continue
            if out[label] is None:
                out[label] = arr.astype(bool)
            else:
                out[label] = np.logical_or(out[label], arr.astype(bool))
    return {label: (out[label] if out[label] is not None else np.zeros((12, 12), dtype=bool)) for label in frame_labels}


def _union_mask_from_steps(vis: dict[str, Any], *, field: str, frame_labels: list[str]) -> dict[str, np.ndarray]:
    out = {label: None for label in frame_labels}
    for step_info in vis.get("cross_attention_steps") or []:
        masks = _extract_frame_masks(step_info.get(field))
        for label in frame_labels:
            arr = masks.get(label)
            if arr is None:
                continue
            if out[label] is None:
                out[label] = arr.astype(bool)
            else:
                out[label] = np.logical_or(out[label], arr.astype(bool))
    return {label: (out[label] if out[label] is not None else np.zeros((12, 12), dtype=bool)) for label in frame_labels}


def _avg_heatmap_steps(vis: dict[str, Any], *, field: str, frame_labels: list[str]) -> dict[str, np.ndarray]:
    sums: dict[str, np.ndarray | None] = {label: None for label in frame_labels}
    counts = {label: 0 for label in frame_labels}
    for step_info in vis.get("cross_attention_steps") or []:
        frames = _extract_frame_arrays(step_info.get(field))
        for label in frame_labels:
            arr = frames.get(label)
            if arr is None:
                continue
            if sums[label] is None:
                sums[label] = arr.astype(np.float32)
            else:
                sums[label] = sums[label] + arr.astype(np.float32)
            counts[label] += 1
    out: dict[str, np.ndarray] = {}
    for label in frame_labels:
        if sums[label] is None or counts[label] <= 0:
            out[label] = np.zeros((12, 12), dtype=np.float32)
        else:
            out[label] = sums[label] / float(counts[label])
    return out


def _otsu_threshold_np(arr: np.ndarray) -> float:
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return 0.0
    v_min = float(flat.min())
    v_max = float(flat.max())
    if v_max <= v_min:
        return v_max
    hist, edges = np.histogram(flat, bins=256, range=(v_min, v_max))
    hist = hist.astype(np.float64)
    prob = hist / max(1.0, hist.sum())
    omega = np.cumsum(prob)
    centers = (edges[:-1] + edges[1:]) / 2.0
    mu = np.cumsum(prob * centers)
    mu_total = mu[-1]
    denom = np.clip(omega * (1.0 - omega), 1e-12, None)
    sigma = ((mu_total * omega - mu) ** 2) / denom
    return float(centers[int(np.argmax(sigma))])


def _threshold_maps_otsu(frame_maps: dict[str, np.ndarray], *, frame_labels: list[str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for label in frame_labels:
        arr = frame_maps.get(label)
        if arr is None:
            out[label] = np.zeros((12, 12), dtype=bool)
            continue
        thr = _otsu_threshold_np(arr)
        out[label] = arr >= float(thr)
    return out


def _threshold_maps_otsu_noncore(
    frame_maps: dict[str, np.ndarray],
    *,
    core_mask: dict[str, np.ndarray],
    frame_labels: list[str],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for label in frame_labels:
        arr = frame_maps.get(label)
        core = core_mask.get(label)
        if arr is None or core is None:
            out[label] = np.zeros((12, 12), dtype=bool)
            continue
        core_bool = core.astype(bool)
        noncore = ~core_bool
        noncore_scores = arr[noncore]
        if noncore_scores.size <= 0:
            out[label] = core_bool.copy()
            continue
        thr = _otsu_threshold_np(noncore_scores)
        candidate = np.zeros_like(core_bool, dtype=bool)
        candidate[noncore] = noncore_scores >= float(thr)
        out[label] = np.logical_or(core_bool, candidate)
    return out


def _threshold_maps_global_otsu_noncore(
    frame_maps: dict[str, np.ndarray],
    *,
    core_mask: dict[str, np.ndarray],
    frame_labels: list[str],
) -> dict[str, np.ndarray]:
    """Single Otsu threshold computed from all non-core scores across all frames."""
    all_scores: list[float] = []
    for label in frame_labels:
        arr = frame_maps.get(label)
        core = core_mask.get(label)
        if arr is None or core is None:
            continue
        noncore = ~core.astype(bool)
        all_scores.extend(arr[noncore].tolist())
    if not all_scores:
        return {label: np.zeros((12, 12), dtype=bool) for label in frame_labels}
    thr = _otsu_threshold_np(np.array(all_scores, dtype=np.float32))
    out: dict[str, np.ndarray] = {}
    for label in frame_labels:
        arr = frame_maps.get(label)
        core = core_mask.get(label)
        if arr is None or core is None:
            out[label] = np.zeros((12, 12), dtype=bool)
            continue
        core_bool = core.astype(bool)
        noncore = ~core_bool
        candidate = np.zeros_like(core_bool, dtype=bool)
        candidate[noncore] = arr[noncore] >= float(thr)
        out[label] = np.logical_or(core_bool, candidate)
    return out


def _threshold_maps_min_otsu_noncore(
    frame_maps: dict[str, np.ndarray],
    *,
    core_mask: dict[str, np.ndarray],
    frame_labels: list[str],
) -> dict[str, np.ndarray]:
    """Use the minimum per-frame Otsu threshold across all frames."""
    thresholds: list[float] = []
    for label in frame_labels:
        arr = frame_maps.get(label)
        core = core_mask.get(label)
        if arr is None or core is None:
            continue
        noncore = ~core.astype(bool)
        noncore_scores = arr[noncore]
        if noncore_scores.size > 0:
            thresholds.append(_otsu_threshold_np(noncore_scores))
    if not thresholds:
        return {label: np.zeros((12, 12), dtype=bool) for label in frame_labels}
    thr = min(thresholds)
    out: dict[str, np.ndarray] = {}
    for label in frame_labels:
        arr = frame_maps.get(label)
        core = core_mask.get(label)
        if arr is None or core is None:
            out[label] = np.zeros((12, 12), dtype=bool)
            continue
        core_bool = core.astype(bool)
        noncore = ~core_bool
        candidate = np.zeros_like(core_bool, dtype=bool)
        candidate[noncore] = arr[noncore] >= float(thr)
        out[label] = np.logical_or(core_bool, candidate)
    return out


def _multi_step_consistency_mask(
    vis: dict[str, Any],
    *,
    field: str,
    core_mask: dict[str, np.ndarray],
    frame_labels: list[str],
    min_steps: int = 2,
) -> dict[str, np.ndarray]:
    """Keep tokens that pass per-step Otsu threshold in at least min_steps proposal steps."""
    step_count_map: dict[str, np.ndarray] = {
        label: np.zeros((12, 12), dtype=np.int32) for label in frame_labels
    }
    for step_info in vis.get("cross_attention_steps") or []:
        frames = _extract_frame_arrays(step_info.get(field))
        for label in frame_labels:
            arr = frames.get(label)
            core = core_mask.get(label)
            if arr is None or core is None:
                continue
            core_bool = core.astype(bool)
            noncore = ~core_bool
            noncore_scores = arr[noncore]
            if noncore_scores.size <= 0:
                continue
            thr = _otsu_threshold_np(noncore_scores)
            passing = np.zeros_like(core_bool, dtype=bool)
            passing[noncore] = noncore_scores >= float(thr)
            step_count_map[label] += passing.astype(np.int32)
    out: dict[str, np.ndarray] = {}
    for label in frame_labels:
        core = core_mask.get(label)
        core_bool = core.astype(bool) if core is not None else np.zeros((12, 12), dtype=bool)
        candidate = step_count_map[label] >= min_steps
        out[label] = np.logical_or(core_bool, candidate)
    return out


def _multi_step_fused_consistency_mask(
    vis: dict[str, Any],
    *,
    core_mask: dict[str, np.ndarray],
    frame_labels: list[str],
    min_steps: int = 2,
) -> dict[str, np.ndarray]:
    """Per-step self*cross_norm fusion, then keep tokens passing Otsu in min_steps steps."""
    step_count_map: dict[str, np.ndarray] = {
        label: np.zeros((12, 12), dtype=np.int32) for label in frame_labels
    }
    for step_info in vis.get("cross_attention_steps") or []:
        cross_frames = _extract_frame_arrays(step_info.get("cross_attention_heatmap"))
        self_frames = _extract_frame_arrays(step_info.get("self_attention_propagation_map"))
        for label in frame_labels:
            cross = cross_frames.get(label)
            self_h = self_frames.get(label)
            core = core_mask.get(label)
            if cross is None or self_h is None or core is None:
                continue
            cross_max = float(np.max(cross))
            cross_norm = cross / max(cross_max, 1e-8) if cross_max > 0 else np.zeros_like(cross)
            fused = self_h * cross_norm
            core_bool = core.astype(bool)
            noncore = ~core_bool
            noncore_scores = fused[noncore]
            if noncore_scores.size <= 0:
                continue
            thr = _otsu_threshold_np(noncore_scores)
            passing = np.zeros_like(core_bool, dtype=bool)
            passing[noncore] = noncore_scores >= float(thr)
            step_count_map[label] += passing.astype(np.int32)
    out: dict[str, np.ndarray] = {}
    for label in frame_labels:
        core = core_mask.get(label)
        core_bool = core.astype(bool) if core is not None else np.zeros((12, 12), dtype=bool)
        candidate = step_count_map[label] >= min_steps
        out[label] = np.logical_or(core_bool, candidate)
    return out


def _dilate_mask_dict(masks: dict[str, np.ndarray], *, iterations: int) -> dict[str, np.ndarray]:
    """Dilate each frame's mask by iterations."""
    return {label: _dilate(mask, iterations=iterations) for label, mask in masks.items()}


def _dilate(mask: np.ndarray, *, iterations: int) -> np.ndarray:
    if iterations <= 0:
        return mask.astype(bool)
    kernel = np.ones((3, 3), dtype=np.uint8)
    out = cv2.dilate(mask.astype(np.uint8) * 255, kernel, iterations=int(iterations))
    return out > 0


def _coverage_series(seq: dict[str, list[np.ndarray]]) -> list[float]:
    labels = list(seq.keys())
    if not labels:
        return []
    step_count = len(seq[labels[0]])
    values: list[float] = []
    for idx in range(step_count):
        masks = [seq[label][idx].astype(np.float32) for label in labels]
        stack = np.stack(masks, axis=0)
        values.append(float(stack.mean()))
    return values


def _line_chart(series_map: dict[str, list[float]], *, title: str, width: int = 1000, height: int = 320) -> np.ndarray:
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, title, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    x0, y0 = 70, 50
    x1, y1 = width - 24, height - 48
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (220, 220, 220), 1)
    colors = [
        (230, 80, 70),
        (60, 130, 230),
        (60, 170, 90),
        (170, 70, 180),
        (40, 40, 40),
        (200, 130, 40),
        (30, 160, 160),
    ]
    all_values = [float(v) for series in series_map.values() for v in series]
    if not all_values:
        return canvas
    lo = min(all_values)
    hi = max(all_values)
    if abs(hi - lo) < 1e-9:
        hi = lo + 1.0
    for idx, (label, series) in enumerate(series_map.items()):
        if not series:
            continue
        pts = []
        for step_idx, value in enumerate(series):
            x = x0 + int(round((x1 - x0) * step_idx / max(1, len(series) - 1)))
            y = y1 - int(round((y1 - y0) * ((float(value) - lo) / (hi - lo))))
            pts.append((x, y))
        color = colors[idx % len(colors)]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
        else:
            cv2.circle(canvas, pts[0], 3, color, -1)
        cv2.putText(canvas, label, (x0 + 10 + idx * 130, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{lo:.3f}", (16, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{hi:.3f}", (16, y0 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    return canvas


def _mask_to_rgb(mask: np.ndarray, *, scale: int = 18) -> np.ndarray:
    img = (mask.astype(np.uint8) * 255)
    img = cv2.resize(img, (mask.shape[1] * scale, mask.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def _read_video_frames_rgb(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    ok, frame = cap.read()
    while ok:
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ok, frame = cap.read()
    cap.release()
    return frames


def _latent_frame_to_video_index(frame_idx: int, latent_count: int, video_count: int) -> int:
    if video_count <= 1 or latent_count <= 1:
        return 0
    pos = float(frame_idx) / float(max(1, latent_count - 1))
    return int(round(pos * float(video_count - 1)))


def _overlay_mask_on_frame(frame_rgb: np.ndarray, mask: np.ndarray, *, alpha: float = 0.35) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    mask_u8 = (mask.astype(np.uint8) * 255)
    mask_big = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
    color = np.zeros((h, w, 3), dtype=np.uint8)
    color[..., 0] = 240
    color[..., 1] = 70
    color[..., 2] = 60
    overlay = frame_rgb.copy()
    overlay[mask_big > 0] = (
        overlay[mask_big > 0].astype(np.float32) * (1.0 - alpha)
        + color[mask_big > 0].astype(np.float32) * alpha
    ).astype(np.uint8)
    return overlay


def _grid(images: list[list[np.ndarray]], *, row_labels: list[str], col_labels: list[str], title: str) -> np.ndarray:
    cell_h = max(img.shape[0] for row in images for img in row)
    cell_w = max(img.shape[1] for row in images for img in row)
    pad = 14
    top = 56
    left = 180
    rows = len(images)
    cols = len(images[0]) if images else 0
    canvas = np.full(
        (top + rows * (cell_h + pad) + pad, left + cols * (cell_w + pad) + pad, 3),
        255,
        dtype=np.uint8,
    )
    cv2.putText(canvas, title, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2, cv2.LINE_AA)
    for col_idx, label in enumerate(col_labels):
        x = left + col_idx * (cell_w + pad)
        cv2.putText(canvas, label, (x, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 2, cv2.LINE_AA)
    for row_idx, row in enumerate(images):
        y = top + row_idx * (cell_h + pad)
        cv2.putText(canvas, row_labels[row_idx], (14, y + cell_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 40, 40), 2, cv2.LINE_AA)
        for col_idx, img in enumerate(row):
            x = left + col_idx * (cell_w + pad)
            canvas[y : y + img.shape[0], x : x + img.shape[1]] = img
    return canvas


def _selected_steps(step_count: int) -> list[int]:
    if step_count <= 1:
        return [0]
    if step_count == 2:
        return [0, 1]
    candidates = {0, step_count - 1, step_count // 2}
    if step_count >= 5:
        candidates.add(min(step_count - 1, 5))
    if step_count >= 15:
        candidates.add(min(step_count - 1, 14))
    return sorted(candidates)


def _hold_last_active(seq: dict[str, list[np.ndarray]], *, core_seq: dict[str, list[np.ndarray]]) -> dict[str, list[np.ndarray]]:
    out = {label: [] for label in seq.keys()}
    for label in seq.keys():
        last_active_mask: np.ndarray | None = None
        for idx, mask in enumerate(seq[label]):
            core = core_seq[label][idx]
            active = bool(np.any(mask != core))
            if active:
                last_active_mask = mask.copy()
                out[label].append(mask.copy())
            elif last_active_mask is not None:
                out[label].append(last_active_mask.copy())
            else:
                out[label].append(mask.copy())
    return out


def _union_sequences(
    a: dict[str, list[np.ndarray]],
    b: dict[str, list[np.ndarray]],
) -> dict[str, list[np.ndarray]]:
    out = {label: [] for label in a.keys()}
    for label in a.keys():
        for idx in range(len(a[label])):
            out[label].append(np.logical_or(a[label][idx], b[label][idx]))
    return out


def _touching_components(mask: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    if mask.size == 0:
        return mask.astype(bool)
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = np.zeros_like(mask, dtype=bool)
    for label in range(1, int(num_labels)):
        comp = labels == label
        if np.any(comp & anchor):
            out |= comp
    return out


def _touching_sequence(
    source: dict[str, list[np.ndarray]],
    *,
    anchor_seq: dict[str, list[np.ndarray]],
) -> dict[str, list[np.ndarray]]:
    out = {label: [] for label in source.keys()}
    for label in source.keys():
        for idx in range(len(source[label])):
            out[label].append(_touching_components(source[label][idx], anchor_seq[label][idx]))
    return out


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def build_local_proxy(run_json: Path, output_dir: Path, *, proposal_dilate: int) -> dict[str, Any]:
    data = _load_json(run_json)
    diag = data.get("diagnostics", {}).get("hunyuan", {})
    vis = diag.get("associated_effect_visual_diagnostics", {}) or {}
    adaptive_steps = vis.get("adaptive_mask_steps") or []

    pre_seq_raw = diag.get("adaptive_token_mask_steps_pre_ae") or []
    post_seq_raw = diag.get("adaptive_token_mask_steps_post_ae") or []
    denoise_seq_raw = diag.get("denoise_token_mask_steps") or []
    if not pre_seq_raw or not post_seq_raw or not denoise_seq_raw:
        raise ValueError("Run JSON is missing saved adaptive/denoise step masks.")

    frame_labels = _frame_labels_from_sequence(pre_seq_raw)
    step_count = len(pre_seq_raw)
    pre_seq = _sequence_from_saved(pre_seq_raw, frame_labels=frame_labels)
    post_seq = _sequence_from_saved(post_seq_raw, frame_labels=frame_labels)
    denoise_seq = _sequence_from_saved(denoise_seq_raw, frame_labels=frame_labels)

    core_mask = _extract_frame_masks(vis.get("core_token_mask"))
    proposal_union = _union_proposal_mask(vis, frame_labels=frame_labels)
    proposal_raw_union = _union_mask_from_steps(
        vis, field="cross_attention_raw_otsu_proposal_mask", frame_labels=frame_labels
    )
    proposal_dilated = {label: _dilate(mask, iterations=proposal_dilate) for label, mask in proposal_union.items()}
    paper_cross_heat = _avg_heatmap_steps(vis, field="cross_attention_heatmap", frame_labels=frame_labels)
    paper_self_heat = _avg_heatmap_steps(vis, field="self_attention_propagation_map", frame_labels=frame_labels)
    cross_norm_heat = {
        label: (
            paper_cross_heat[label] / max(1e-8, float(np.max(paper_cross_heat[label])))
            if float(np.max(paper_cross_heat[label])) > 0.0
            else np.zeros_like(paper_cross_heat[label], dtype=np.float32)
        )
        for label in frame_labels
    }
    self_weighted_cross_heat = {
        label: paper_self_heat[label] * cross_norm_heat[label]
        for label in frame_labels
    }
    paper_mpro = _threshold_maps_otsu(paper_cross_heat, frame_labels=frame_labels)
    paper_mae = _threshold_maps_otsu(paper_self_heat, frame_labels=frame_labels)
    self_weighted_cross_mask = _threshold_maps_otsu_noncore(
        self_weighted_cross_heat,
        core_mask=core_mask,
        frame_labels=frame_labels,
    )

    # New thresholding variants
    swc_global_otsu = _threshold_maps_global_otsu_noncore(
        self_weighted_cross_heat,
        core_mask=core_mask,
        frame_labels=frame_labels,
    )
    swc_min_otsu = _threshold_maps_min_otsu_noncore(
        self_weighted_cross_heat,
        core_mask=core_mask,
        frame_labels=frame_labels,
    )
    multi_step_self_2 = _multi_step_consistency_mask(
        vis,
        field="self_attention_propagation_map",
        core_mask=core_mask,
        frame_labels=frame_labels,
        min_steps=2,
    )
    multi_step_fused_2 = _multi_step_fused_consistency_mask(
        vis,
        core_mask=core_mask,
        frame_labels=frame_labels,
        min_steps=2,
    )
    # Dilated AE variants
    swc_global_dilate1 = _dilate_mask_dict(swc_global_otsu, iterations=1)
    swc_min_dilate1 = _dilate_mask_dict(swc_min_otsu, iterations=1)
    multi_step_self_dilate1 = _dilate_mask_dict(multi_step_self_2, iterations=1)

    # Threshold scale sweep on swc_min_otsu base
    # This simulates adjusting associated_effect_final_threshold_scale
    swc_min_scale_variants: dict[str, dict[str, np.ndarray]] = {}
    for scale in [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]:
        label_name = f"swc_min_s{scale:.1f}"
        thresholds: list[float] = []
        for fl in frame_labels:
            arr = self_weighted_cross_heat.get(fl)
            core = core_mask.get(fl)
            if arr is None or core is None:
                continue
            noncore = ~core.astype(bool)
            noncore_scores = arr[noncore]
            if noncore_scores.size > 0:
                thresholds.append(_otsu_threshold_np(noncore_scores))
        if not thresholds:
            continue
        thr = min(thresholds) * scale
        result: dict[str, np.ndarray] = {}
        for fl in frame_labels:
            arr = self_weighted_cross_heat.get(fl)
            core = core_mask.get(fl)
            if arr is None or core is None:
                result[fl] = np.zeros((12, 12), dtype=bool)
                continue
            core_bool = core.astype(bool)
            noncore = ~core_bool
            candidate = np.zeros_like(core_bool, dtype=bool)
            candidate[noncore] = arr[noncore] >= float(thr)
            result[fl] = np.logical_or(core_bool, candidate)
        swc_min_scale_variants[label_name] = result

    # Smooth radius sweep on swc_min_otsu (radius 0 is already swc_min_otsu)
    swc_min_smooth_variants: dict[str, dict[str, np.ndarray]] = {}
    for r in [1, 2]:
        smooth_name = f"swc_min_r{r}"
        swc_min_smooth_variants[smooth_name] = _dilate_mask_dict(swc_min_otsu, iterations=r)

    # Combined: scale + smooth sweep
    swc_combined_variants: dict[str, dict[str, np.ndarray]] = {}
    for scale_name, scale_mask in swc_min_scale_variants.items():
        for r in [0, 1]:
            combo_name = f"{scale_name}_r{r}" if r > 0 else scale_name
            if r == 0:
                swc_combined_variants[combo_name] = scale_mask
            else:
                swc_combined_variants[combo_name] = _dilate_mask_dict(scale_mask, iterations=r)

    mae_raw_otsu = _extract_frame_masks(vis.get("mae_raw_otsu_mask"))
    mae_after_support = _extract_frame_masks(vis.get("mae_after_support_mask"))
    mae_after_budget = _extract_frame_masks(vis.get("mae_after_budget_mask"))
    final_fused_ae = _extract_frame_masks(vis.get("final_fused_foreground_token_mask"))

    core_seq = _constant_sequence(core_mask, steps=step_count, frame_labels=frame_labels)
    proposal_raw_seq = _constant_sequence(proposal_raw_union, steps=step_count, frame_labels=frame_labels)
    proposal_seq = _constant_sequence(proposal_union, steps=step_count, frame_labels=frame_labels)
    proposal_dilated_seq = _constant_sequence(proposal_dilated, steps=step_count, frame_labels=frame_labels)
    paper_mpro_seq = _constant_sequence(paper_mpro, steps=step_count, frame_labels=frame_labels)
    paper_mae_seq = _constant_sequence(paper_mae, steps=step_count, frame_labels=frame_labels)
    self_weighted_cross_seq = _constant_sequence(self_weighted_cross_mask, steps=step_count, frame_labels=frame_labels)
    mae_raw_otsu_seq = _constant_sequence(mae_raw_otsu, steps=step_count, frame_labels=frame_labels)
    mae_after_support_seq = _constant_sequence(mae_after_support, steps=step_count, frame_labels=frame_labels)
    mae_after_budget_seq = _constant_sequence(mae_after_budget, steps=step_count, frame_labels=frame_labels)
    final_fused_ae_seq = _constant_sequence(final_fused_ae, steps=step_count, frame_labels=frame_labels)

    joint_support: dict[str, list[np.ndarray]] = {label: [] for label in frame_labels}
    joint_backbone: dict[str, list[np.ndarray]] = {label: [] for label in frame_labels}
    joint_plus_post: dict[str, list[np.ndarray]] = {label: [] for label in frame_labels}
    sticky_joint_denoise: dict[str, list[np.ndarray]] = {label: [] for label in frame_labels}
    paper_post: dict[str, list[np.ndarray]] = {label: [] for label in frame_labels}
    proposal_gate_pre: dict[str, list[np.ndarray]] = {label: [] for label in frame_labels}

    for label in frame_labels:
        for step_idx in range(step_count):
            base_pre = pre_seq[label][step_idx]
            base_post = post_seq[label][step_idx]
            base_denoise = denoise_seq[label][step_idx]
            core = core_seq[label][step_idx]
            proposal = proposal_dilated_seq[label][step_idx]
            joint = np.logical_and(proposal, base_pre)
            paper_ae = np.logical_or(paper_mae_seq[label][step_idx], core)
            joint_support[label].append(joint)
            joint_backbone[label].append(np.logical_or(core, joint))
            joint_plus_post[label].append(np.logical_or(base_post, joint))
            sticky_joint_denoise[label].append(np.logical_or(base_denoise, joint))
            paper_post[label].append(np.logical_or(base_pre, paper_ae))
            proposal_gate_pre[label].append(np.logical_or(final_fused_ae_seq[label][step_idx], joint))

    # New AE variant sequences: union with adaptive pre_ae, then hold late
    swc_global_seq = _constant_sequence(swc_global_otsu, steps=step_count, frame_labels=frame_labels)
    swc_min_seq = _constant_sequence(swc_min_otsu, steps=step_count, frame_labels=frame_labels)
    multi_step_self_seq = _constant_sequence(multi_step_self_2, steps=step_count, frame_labels=frame_labels)
    multi_step_fused_seq = _constant_sequence(multi_step_fused_2, steps=step_count, frame_labels=frame_labels)
    swc_global_d1_seq = _constant_sequence(swc_global_dilate1, steps=step_count, frame_labels=frame_labels)
    swc_min_d1_seq = _constant_sequence(swc_min_dilate1, steps=step_count, frame_labels=frame_labels)
    multi_step_self_d1_seq = _constant_sequence(multi_step_self_dilate1, steps=step_count, frame_labels=frame_labels)

    # Build full pipeline variants: AE union with adaptive pre, then hold late
    def _ae_pipeline(ae_seq: dict[str, list[np.ndarray]]) -> dict[str, list[np.ndarray]]:
        """Union AE mask with adaptive_pre_ae, then hold last active."""
        merged = _union_sequences(pre_seq, ae_seq)
        return _hold_last_active(merged, core_seq=core_seq)

    swc_global_pipeline = _ae_pipeline(swc_global_seq)
    swc_min_pipeline = _ae_pipeline(swc_min_seq)
    multi_step_self_pipeline = _ae_pipeline(multi_step_self_seq)
    multi_step_fused_pipeline = _ae_pipeline(multi_step_fused_seq)
    swc_global_d1_pipeline = _ae_pipeline(swc_global_d1_seq)
    swc_min_d1_pipeline = _ae_pipeline(swc_min_d1_seq)
    multi_step_self_d1_pipeline = _ae_pipeline(multi_step_self_d1_seq)

    paper_hold_late = _hold_last_active(paper_post, core_seq=core_seq)
    post_hold_late = _hold_last_active(post_seq, core_seq=core_seq)
    denoise_hold_late = _hold_last_active(denoise_seq, core_seq=core_seq)
    budget_plus_pre = _union_sequences(pre_seq, mae_after_budget_seq)
    budget_plus_pre_hold = _hold_last_active(budget_plus_pre, core_seq=core_seq)
    fused_plus_pre = _union_sequences(pre_seq, final_fused_ae_seq)
    fused_plus_pre_hold = _hold_last_active(fused_plus_pre, core_seq=core_seq)
    proposal_gate_pre_hold = _hold_last_active(proposal_gate_pre, core_seq=core_seq)
    connected_pre = _touching_sequence(pre_seq, anchor_seq=core_seq)
    connected_pre_plus_fused = _union_sequences(connected_pre, final_fused_ae_seq)
    connected_pre_plus_fused_hold = _hold_last_active(connected_pre_plus_fused, core_seq=core_seq)
    connected_post = _touching_sequence(post_seq, anchor_seq=core_seq)
    connected_post_hold = _hold_last_active(connected_post, core_seq=core_seq)

    exact_x1_05_pre: dict[str, list[np.ndarray]] | None = None
    exact_x1_10_pre: dict[str, list[np.ndarray]] | None = None
    exact_x1_05_post_hold: dict[str, list[np.ndarray]] | None = None
    exact_x1_10_post_hold: dict[str, list[np.ndarray]] | None = None
    if isinstance(adaptive_steps, list) and adaptive_steps:
        exact_x1_05_pre = _adaptive_sequence_from_steps(
            adaptive_steps,
            core_mask=core_mask,
            frame_labels=frame_labels,
            threshold_scale=1.05,
        )
        exact_x1_10_pre = _adaptive_sequence_from_steps(
            adaptive_steps,
            core_mask=core_mask,
            frame_labels=frame_labels,
            threshold_scale=1.10,
        )
        exact_x1_05_post_hold = _hold_last_active(
            _union_sequences(exact_x1_05_pre, final_fused_ae_seq),
            core_seq=core_seq,
        )
        exact_x1_10_post_hold = _hold_last_active(
            _union_sequences(exact_x1_10_pre, final_fused_ae_seq),
            core_seq=core_seq,
        )

    variants = {
        "core": core_seq,
        "proposal_raw_union": proposal_raw_seq,
        "proposal_union": proposal_seq,
        "proposal_dilated": proposal_dilated_seq,
        "paper_mpro": paper_mpro_seq,
        "paper_mae": paper_mae_seq,
        "self_weighted_cross": self_weighted_cross_seq,
        "mae_raw_otsu": mae_raw_otsu_seq,
        "mae_after_support": mae_after_support_seq,
        "mae_after_budget": mae_after_budget_seq,
        "final_fused_ae": final_fused_ae_seq,
        "adaptive_pre_ae": pre_seq,
        "adaptive_post_ae": post_seq,
        "paper_post": paper_post,
        "paper_hold_late": paper_hold_late,
        "post_hold_late": post_hold_late,
        "denoise": denoise_seq,
        "denoise_hold_late": denoise_hold_late,
        "joint_support": joint_support,
        "joint_backbone": joint_backbone,
        "joint_plus_post": joint_plus_post,
        "sticky_joint_denoise": sticky_joint_denoise,
        "proposal_gate_pre": proposal_gate_pre,
        "proposal_gate_pre_hold": proposal_gate_pre_hold,
        "budget_plus_pre": budget_plus_pre,
        "budget_plus_pre_hold": budget_plus_pre_hold,
        "fused_plus_pre": fused_plus_pre,
        "fused_plus_pre_hold": fused_plus_pre_hold,
        "connected_pre": connected_pre,
        "connected_pre_plus_fused": connected_pre_plus_fused,
        "connected_pre_plus_fused_hold": connected_pre_plus_fused_hold,
        "connected_post": connected_post,
        "connected_post_hold": connected_post_hold,
        # New thresholding variants (static AE masks)
        "swc_global_otsu": swc_global_seq,
        "swc_min_otsu": swc_min_seq,
        "multi_step_self_2": multi_step_self_seq,
        "multi_step_fused_2": multi_step_fused_seq,
        # Dilated AE variants
        "swc_global_d1": swc_global_d1_seq,
        "swc_min_d1": swc_min_d1_seq,
        "multi_step_self_d1": multi_step_self_d1_seq,
        # Full pipeline variants (AE + adaptive_pre + hold)
        "pipe_swc_global": swc_global_pipeline,
        "pipe_swc_min": swc_min_pipeline,
        "pipe_mstep_self": multi_step_self_pipeline,
        "pipe_mstep_fused": multi_step_fused_pipeline,
        "pipe_swc_global_d1": swc_global_d1_pipeline,
        "pipe_swc_min_d1": swc_min_d1_pipeline,
        "pipe_mstep_self_d1": multi_step_self_d1_pipeline,
    }
    if exact_x1_05_pre is not None and exact_x1_05_post_hold is not None:
        variants["exact_x1_05_pre"] = exact_x1_05_pre
        variants["exact_x1_05_post_hold"] = exact_x1_05_post_hold
    if exact_x1_10_pre is not None and exact_x1_10_post_hold is not None:
        variants["exact_x1_10_pre"] = exact_x1_10_pre
        variants["exact_x1_10_post_hold"] = exact_x1_10_post_hold
        proposal_gate_exact_x1_10_pre = {
            label: [
                np.logical_or(
                    final_fused_ae_seq[label][idx],
                    np.logical_and(exact_x1_10_pre[label][idx], proposal_dilated_seq[label][idx]),
                )
                for idx in range(step_count)
            ]
            for label in frame_labels
        }
        variants["proposal_gate_exact_x1_10_pre"] = proposal_gate_exact_x1_10_pre
        variants["proposal_gate_exact_x1_10_hold"] = _hold_last_active(
            proposal_gate_exact_x1_10_pre,
            core_seq=core_seq,
        )

    # Add threshold scale sweep variants
    for name, mask in swc_min_scale_variants.items():
        variants[name] = _constant_sequence(mask, steps=step_count, frame_labels=frame_labels)
    # Add smooth radius sweep variants
    for name, mask in swc_min_smooth_variants.items():
        variants[name] = _constant_sequence(mask, steps=step_count, frame_labels=frame_labels)
    # Add combined scale+smooth variants
    for name, mask in swc_combined_variants.items():
        if name not in variants:  # avoid duplicates with scale-only variants
            variants[name] = _constant_sequence(mask, steps=step_count, frame_labels=frame_labels)

    coverage_summary = {name: _coverage_series(seq) for name, seq in variants.items()}

    selected = _selected_steps(step_count)
    for label in frame_labels:
        rows = []
        row_labels = []
        for name, seq in variants.items():
            rows.append([_mask_to_rgb(seq[label][step_idx]) for step_idx in selected])
            row_labels.append(name)
        board = _grid(
            rows,
            row_labels=row_labels,
            col_labels=[f"s{step_idx:02d}" for step_idx in selected],
            title=f"Local Mask Replay ({label})",
        )
        cv2.imwrite(str(output_dir / f"variants_{label}_grid.png"), cv2.cvtColor(board, cv2.COLOR_RGB2BGR))

    chart = _line_chart(
        {
            "post_hold": coverage_summary["post_hold_late"],
            "den_hold": coverage_summary["denoise_hold_late"],
            "paper_post": coverage_summary["paper_post"],
            "paper_hold": coverage_summary["paper_hold_late"],
            "pre_ae": coverage_summary["adaptive_pre_ae"],
            "post_ae": coverage_summary["adaptive_post_ae"],
            "selfxcross": coverage_summary["self_weighted_cross"],
            "denoise": coverage_summary["denoise"],
            "budget+hold": coverage_summary["budget_plus_pre_hold"],
            "fused+hold": coverage_summary["fused_plus_pre_hold"],
            "prop+hold": coverage_summary["proposal_gate_pre_hold"],
            "conn+hold": coverage_summary["connected_pre_plus_fused_hold"],
            **(
                {"exact1.05+hold": coverage_summary["exact_x1_05_post_hold"]}
                if "exact_x1_05_post_hold" in coverage_summary
                else {}
            ),
            **(
                {"exact1.10+hold": coverage_summary["exact_x1_10_post_hold"]}
                if "exact_x1_10_post_hold" in coverage_summary
                else {}
            ),
            **(
                {"prop+exact1.10": coverage_summary["proposal_gate_exact_x1_10_hold"]}
                if "proposal_gate_exact_x1_10_hold" in coverage_summary
                else {}
            ),
            "p_swc_glob": coverage_summary["pipe_swc_global"],
            "p_swc_min": coverage_summary["pipe_swc_min"],
            "p_mstep_s": coverage_summary["pipe_mstep_self"],
            "p_mstep_f": coverage_summary["pipe_mstep_fused"],
            "p_glob_d1": coverage_summary["pipe_swc_global_d1"],
            "p_min_d1": coverage_summary["pipe_swc_min_d1"],
            "p_ms_s_d1": coverage_summary["pipe_mstep_self_d1"],
        },
        title="Local Proxy Coverage Comparison",
    )
    cv2.imwrite(str(output_dir / "coverage_chart.png"), cv2.cvtColor(chart, cv2.COLOR_RGB2BGR))

    summary = {
        "run_json": str(run_json),
        "frame_labels": frame_labels,
        "step_count": int(step_count),
        "proposal_dilate": int(proposal_dilate),
        "coverage": {
            name: {
                "first": float(values[0]) if values else 0.0,
                "mid": float(values[len(values) // 2]) if values else 0.0,
                "last": float(values[-1]) if values else 0.0,
                "mean": float(sum(values) / len(values)) if values else 0.0,
                "max": float(max(values)) if values else 0.0,
            }
            for name, values in coverage_summary.items()
        },
    }
    _write_json(output_dir / "summary.json", summary)

    input_filename = str(data.get("input_filename") or "")
    if input_filename:
        source_video = REPO_ROOT / "test-materials" / input_filename
        if source_video.exists():
            source_frames = _read_video_frames_rgb(source_video)
            if source_frames:
                key_variants = [
                    "core",
                    "self_weighted_cross",
                    "swc_global_otsu",
                    "swc_min_otsu",
                    "multi_step_self_2",
                    "multi_step_fused_2",
                    "final_fused_ae",
                    "adaptive_post_ae",
                    "pipe_swc_global",
                    "pipe_swc_min",
                    "pipe_mstep_self",
                    "pipe_mstep_fused",
                    "pipe_swc_global_d1",
                    "pipe_mstep_self_d1",
                ]
                latent_count = len(frame_labels)
                selected_step_ids = _selected_steps(step_count)
                for frame_label in frame_labels:
                    frame_idx = int(frame_label.split("_")[-1])
                    video_idx = _latent_frame_to_video_index(frame_idx, latent_count, len(source_frames))
                    source = source_frames[video_idx]
                    rows = []
                    row_labels = []
                    for variant in key_variants:
                        seq = variants.get(variant)
                        if not seq:
                            continue
                        rows.append(
                            [
                                _overlay_mask_on_frame(source, seq[frame_label][step_idx])
                                for step_idx in selected_step_ids
                            ]
                        )
                        row_labels.append(variant)
                    board = _grid(
                        rows,
                        row_labels=row_labels,
                        col_labels=[f"s{step_idx:02d}" for step_idx in selected_step_ids],
                        title=f"Local Overlay Replay ({frame_label})",
                    )
                    cv2.imwrite(str(output_dir / f"overlay_{frame_label}_grid.png"), cv2.cvtColor(board, cv2.COLOR_RGB2BGR))

    return summary


# ---------------------------------------------------------------------------
# Taper sweep: simulate late-edit-taper configs on saved step_target_latent_masks
# ---------------------------------------------------------------------------


def _reconstruct_full_res_mask(
    exact_data: dict[str, Any],
    *,
    rows: int,
    cols: int,
) -> np.ndarray:
    """Reconstruct a binary mask at full latent resolution from exact token coords."""
    mask = np.zeros((rows, cols), dtype=bool)
    for tok in exact_data.get("tokens", []):
        r, c = int(tok["row"]), int(tok["col"])
        if 0 <= r < rows and 0 <= c < cols:
            mask[r, c] = True
    return mask


def _erode_mask_np(mask: np.ndarray, *, radius: int) -> np.ndarray:
    """Spatial erosion matching the PyTorch max_pool3d-based erode in the runtime.

    Uses cv2.erode with a square kernel, treating pixels outside the boundary
    as foreground (border_value=True equivalent).
    """
    if radius <= 0:
        return mask.copy()
    ksize = 2 * radius + 1
    kernel = np.ones((ksize, ksize), dtype=np.uint8)
    # cv2.erode with BORDER_CONSTANT borderValue=255 treats out-of-bounds as foreground
    eroded = cv2.erode(
        mask.astype(np.uint8) * 255,
        kernel,
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return eroded > 0


def _taper_radius_for_step(
    step_idx: int,
    total_steps: int,
    start_step: int,
    final_radius: int,
) -> int:
    if start_step < 0 or final_radius <= 0 or total_steps <= 0:
        return 0
    start_step = min(max(0, start_step), max(0, total_steps - 1))
    if step_idx < start_step:
        return 0
    late_span = max(1, total_steps - start_step)
    progress = float(step_idx - start_step + 1) / float(late_span)
    radius = int(progress * float(final_radius) + 0.5)
    return min(final_radius, max(0, radius))


def taper_sweep(run_json: Path, output_dir: Path) -> dict[str, Any]:
    """Sweep taper configs on saved step_target_latent_masks at full resolution."""
    data = _load_json(run_json)
    diag = data.get("diagnostics", {}).get("hunyuan", {})

    steps_raw = diag.get("step_target_latent_mask_steps", [])
    if not steps_raw:
        raise ValueError("Run JSON has no step_target_latent_mask_steps")

    total_steps = len(steps_raw)

    # Infer full-res grid size from exact token coords in step 0
    s0_exact = steps_raw[0].get("mask_exact", {})
    s0_frames = s0_exact.get("all_frames") or s0_exact.get("frames") or {}
    frame_labels: list[str] = sorted(s0_frames.keys())
    # Infer grid size from the coverage field: total = count / coverage
    first_fl = frame_labels[0] if frame_labels else None
    first_fdata = s0_frames.get(first_fl, {}) if first_fl else {}
    exact_count = first_fdata.get("count", len(first_fdata.get("tokens", [])))
    exact_cov = first_fdata.get("coverage", 0.0)
    if exact_count > 0 and exact_cov > 0:
        grid_total = int(round(exact_count / exact_cov))
    else:
        # Fallback: infer from max coords
        all_rows: set[int] = set()
        all_cols: set[int] = set()
        for fl, fdata in s0_frames.items():
            for tok in fdata.get("tokens", []):
                all_rows.add(int(tok["row"]))
                all_cols.add(int(tok["col"]))
        if not all_rows or not all_cols:
            raise ValueError("Cannot infer latent grid size from exact masks")
        grid_total = (max(all_rows) + 1) * (max(all_cols) + 1)
    # Find max row to determine grid_rows, then derive grid_cols
    max_row = 0
    for fl, fdata in s0_frames.items():
        for tok in fdata.get("tokens", []):
            max_row = max(max_row, int(tok["row"]))
    grid_rows = max_row + 1
    grid_cols = grid_total // grid_rows if grid_rows > 0 else grid_total
    print(f"Latent grid: {grid_rows}x{grid_cols} ({grid_total} per frame), {len(frame_labels)} frames, {total_steps} steps")

    # Reconstruct per-step per-frame masks at full resolution.
    # Only some steps have mask_exact; for the rest, upscale the 12x12 summary
    # or reuse the nearest exact mask. Since late steps are often identical
    # (coverage plateaus), we carry forward the last exact mask.
    step_masks: list[dict[str, np.ndarray]] = []
    last_exact: dict[str, np.ndarray] | None = None
    for step_data in steps_raw:
        exact = step_data.get("mask_exact", {})
        exact_frames = exact.get("all_frames") or exact.get("frames") or {}
        if exact_frames and any(exact_frames[fl].get("tokens") for fl in frame_labels if fl in exact_frames):
            fm: dict[str, np.ndarray] = {}
            for fl in frame_labels:
                fdata = exact_frames.get(fl, {})
                fm[fl] = _reconstruct_full_res_mask(fdata, rows=grid_rows, cols=grid_cols)
            last_exact = fm
            step_masks.append(fm)
        elif last_exact is not None:
            step_masks.append(last_exact)
        else:
            # Fallback: upscale 12x12 mask via nearest-neighbor
            mask12 = step_data.get("mask", {})
            m12_frames = mask12.get("all_frames") or mask12.get("frames") or {}
            fm = {}
            for fl in frame_labels:
                arr12 = np.asarray(m12_frames.get(fl, np.zeros((12, 12))), dtype=np.float32)
                upscaled = cv2.resize(arr12, (grid_cols, grid_rows), interpolation=cv2.INTER_NEAREST)
                fm[fl] = upscaled > 0.5
            step_masks.append(fm)

    # Reconstruct anchor masks at full resolution for three taper floors:
    # 1. post-dilation associated (current code) = associated_latent_mask_exact
    # 2. pre-dilation associated = associated_latent_mask_pre_dilate_exact
    # 3. core only (most aggressive)
    def _load_anchor(diag_key: str) -> dict[str, np.ndarray]:
        exact = diag.get(diag_key, {})
        frames = exact.get("all_frames") or exact.get("frames") or {}
        return {
            fl: _reconstruct_full_res_mask(frames.get(fl, {}), rows=grid_rows, cols=grid_cols)
            for fl in frame_labels
        }

    anchor_variants: dict[str, dict[str, np.ndarray]] = {
        "post_dilate": _load_anchor("associated_latent_mask_exact"),
        "pre_dilate": _load_anchor("associated_latent_mask_pre_dilate_exact"),
    }
    # Core anchor: use union of pre-dilate with a very small mask
    # Core latent mask isn't saved as exact coords, so approximate from
    # pre-dilate by keeping only the high-confidence center tokens.
    # Actually, the core token mask is at 12x12. Upscale it.
    vis = diag.get("associated_effect_visual_diagnostics", {}) or {}
    core_token_12x12 = vis.get("core_token_mask", {})
    core_frames_12 = core_token_12x12.get("all_frames") or core_token_12x12.get("frames") or {}
    core_anchor: dict[str, np.ndarray] = {}
    for fl in frame_labels:
        arr12 = np.asarray(core_frames_12.get(fl, np.zeros((12, 12))), dtype=np.float32)
        upscaled = cv2.resize(arr12, (grid_cols, grid_rows), interpolation=cv2.INTER_NEAREST)
        core_anchor[fl] = upscaled > 0.5
    anchor_variants["core_only"] = core_anchor

    # Compute baseline (no taper) coverage per step
    baseline_covs: list[float] = []
    for step_idx in range(total_steps):
        vals = [float(step_masks[step_idx][fl].mean()) for fl in frame_labels]
        baseline_covs.append(float(np.mean(vals)))

    print(f"Baseline last-5 step coverage: {[f'{v:.4f}' for v in baseline_covs[-5:]]}")
    for anchor_name, anchor_masks in anchor_variants.items():
        cov = float(np.mean([float(anchor_masks[fl].mean()) for fl in frame_labels]))
        print(f"Anchor '{anchor_name}' mean coverage: {cov:.4f}")

    # Sweep configs
    start_steps = [8, 10, 12, 15, 18]
    erode_radii = [1, 2, 3, 4, 5, 6, 8]

    all_results: dict[str, list[dict[str, Any]]] = {}
    for anchor_name, anchor_masks in anchor_variants.items():
        results: list[dict[str, Any]] = []
        for start_step in start_steps:
            for final_radius in erode_radii:
                tapered_covs: list[float] = []
                for step_idx in range(total_steps):
                    radius = _taper_radius_for_step(step_idx, total_steps, start_step, final_radius)
                    if radius <= 0:
                        tapered_covs.append(baseline_covs[step_idx])
                        continue
                    frame_covs: list[float] = []
                    for fl in frame_labels:
                        eroded = _erode_mask_np(step_masks[step_idx][fl], radius=radius)
                        result = np.logical_or(eroded, anchor_masks[fl])
                        frame_covs.append(float(result.mean()))
                    tapered_covs.append(float(np.mean(frame_covs)))

                entry = {
                    "start_step": start_step,
                    "erode_radius": final_radius,
                    "last_5_coverage": [round(v, 5) for v in tapered_covs[-5:]],
                    "last_step_coverage": round(tapered_covs[-1], 5),
                    "min_late_coverage": round(min(tapered_covs[start_step:]), 5),
                    "mean_late_coverage": round(float(np.mean(tapered_covs[start_step:])), 5),
                }
                results.append(entry)

        results.sort(key=lambda r: r["last_step_coverage"])
        all_results[anchor_name] = results

    anchor_coverages = {
        name: round(float(np.mean([float(masks[fl].mean()) for fl in frame_labels])), 5)
        for name, masks in anchor_variants.items()
    }
    summary = {
        "run_json": str(run_json),
        "grid_size": [grid_rows, grid_cols],
        "frame_count": len(frame_labels),
        "total_steps": total_steps,
        "anchor_coverages": anchor_coverages,
        "baseline_last_5_coverage": [round(v, 5) for v in baseline_covs[-5:]],
        "baseline_last_step_coverage": round(baseline_covs[-1], 5),
        "anchor_results": all_results,
    }

    _ensure_dir(output_dir)
    _write_json(output_dir / "taper_sweep.json", summary)

    # Print tables
    for anchor_name, results in all_results.items():
        a_cov = anchor_coverages.get(anchor_name, 0)
        print(f"\n=== Anchor: {anchor_name} (coverage={a_cov:.4f}) ===")
        print(f"{'start':>5} {'radius':>6} {'last_step':>9} {'min_late':>8} {'mean_late':>9}  last_5")
        print("-" * 75)
        for r in results:
            last5 = " ".join(f"{v:.4f}" for v in r["last_5_coverage"])
            print(
                f"{r['start_step']:>5} {r['erode_radius']:>6} "
                f"{r['last_step_coverage']:>9.5f} {r['min_late_coverage']:>8.5f} "
                f"{r['mean_late_coverage']:>9.5f}  {last5}"
            )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay saved mask theories locally from a run JSON.")
    sub = parser.add_subparsers(dest="command")

    replay_parser = sub.add_parser("replay", help="Full mask theory replay")
    replay_parser.add_argument("run_json", type=Path)
    replay_parser.add_argument("--output-dir", type=Path, required=True)
    replay_parser.add_argument("--proposal-dilate", type=int, default=1)

    taper_parser = sub.add_parser("taper", help="Taper config sweep on step_target_latent_masks")
    taper_parser.add_argument("run_json", type=Path)
    taper_parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()

    if args.command == "taper":
        _ensure_dir(args.output_dir)
        taper_sweep(args.run_json, args.output_dir)
    elif args.command == "replay":
        _ensure_dir(args.output_dir)
        summary = build_local_proxy(args.run_json, args.output_dir, proposal_dilate=int(args.proposal_dilate))
        print(f"wrote local proxy replay to {args.output_dir}")
        print(json.dumps(summary["coverage"], indent=2))
    else:
        # Backward compat: no subcommand = replay
        parser2 = argparse.ArgumentParser()
        parser2.add_argument("run_json", type=Path)
        parser2.add_argument("--output-dir", type=Path, required=True)
        parser2.add_argument("--proposal-dilate", type=int, default=1)
        args2 = parser2.parse_args()
        _ensure_dir(args2.output_dir)
        summary = build_local_proxy(args2.run_json, args2.output_dir, proposal_dilate=int(args2.proposal_dilate))
        print(f"wrote local proxy replay to {args2.output_dir}")
        print(json.dumps(summary["coverage"], indent=2))


if __name__ == "__main__":
    main()
