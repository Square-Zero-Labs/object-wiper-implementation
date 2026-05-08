from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


PAPER_METRIC_NAME = "best_evidence_toksim"
PAPER_METRIC_PATCH_SIZE = 32
PAPER_METRIC_MASK_THRESHOLD = 0.2


def read_video_frames_bgr(video_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def load_mask_frames(mask_video_path: Path) -> list[np.ndarray]:
    frames = read_video_frames_bgr(mask_video_path)
    masks: list[np.ndarray] = []
    for frame in frames:
        g = frame[:, :, 1]
        masks.append((g > 127).astype(np.uint8))
    return masks


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _masked_psnr(src: np.ndarray, out: np.ndarray, region: np.ndarray) -> float:
    if int(np.count_nonzero(region)) <= 0:
        return 0.0
    diff = (out - src)[region]
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def _masked_ssim_global(src_gray: np.ndarray, out_gray: np.ndarray, region: np.ndarray) -> float:
    if int(np.count_nonzero(region)) <= 1:
        return 0.0
    x = src_gray[region].astype(np.float64)
    y = out_gray[region].astype(np.float64)
    mu_x = float(np.mean(x))
    mu_y = float(np.mean(y))
    var_x = float(np.var(x))
    var_y = float(np.var(y))
    cov_xy = float(np.mean((x - mu_x) * (y - mu_y)))
    c1 = 0.01**2
    c2 = 0.03**2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    if abs(den) <= 1e-12:
        return 0.0
    return float(num / den)


def _blockiness_ratio(gray: np.ndarray, region: np.ndarray, block: int) -> float:
    if gray.shape[1] < 2 or block <= 1:
        return 0.0
    diff_x = np.abs(np.diff(gray.astype(np.float32), axis=1))
    reg = region[:, :-1]
    if int(np.count_nonzero(reg)) <= 0:
        return 0.0

    width = gray.shape[1]
    boundary_cols = np.arange(block - 1, width - 1, block, dtype=np.int32)
    if boundary_cols.size == 0:
        return 0.0
    all_cols = np.arange(width - 1, dtype=np.int32)
    non_boundary_cols = np.setdiff1d(all_cols, boundary_cols, assume_unique=False)
    if non_boundary_cols.size == 0:
        return 0.0

    boundary_mask = reg[:, boundary_cols]
    non_boundary_mask = reg[:, non_boundary_cols]
    if int(np.count_nonzero(boundary_mask)) <= 0 or int(np.count_nonzero(non_boundary_mask)) <= 0:
        return 0.0
    boundary_mean = float(np.mean(diff_x[:, boundary_cols][boundary_mask]))
    non_boundary_mean = float(np.mean(diff_x[:, non_boundary_cols][non_boundary_mask]))
    if non_boundary_mean <= 1e-12:
        return 0.0
    return float(boundary_mean / non_boundary_mean)


def _legacy_removal_quality_score(q: dict[str, Any]) -> float:
    outside_ssim = float(q.get("outside_ssim", 0.0) or 0.0)
    outside_psnr = float(q.get("outside_psnr", 0.0) or 0.0)
    center_resemblance = float(q.get("inside_center_source_resemblance", 0.0) or 0.0)
    full_resemblance = float(q.get("inside_source_resemblance", 0.0) or 0.0)
    seam = float(q.get("boundary_seam_error", 0.0) or 0.0)
    center_block = float(q.get("inside_center_blockiness_16", 0.0) or 0.0)
    block = float(q.get("inside_blockiness_16", 0.0) or 0.0)
    flicker_center = float(q.get("temporal_flicker_inside_center", 0.0) or 0.0)
    flicker_inside = float(q.get("temporal_flicker_inside", 0.0) or 0.0)
    luma_error = float(q.get("inside_center_luma_abs_gap", 0.0) or 0.0)
    rgb_error = float(q.get("inside_center_rgb_abs_gap", 0.0) or 0.0)
    hf_ratio = max(1e-6, float(q.get("inside_center_hf_ratio", 0.0) or 0.0))
    hf_log_error = abs(float(np.log(hf_ratio)))
    return float(
        2.0 * outside_ssim
        + 0.1 * outside_psnr
        - 2.5 * center_resemblance
        - 0.75 * full_resemblance
        - 2.0 * seam
        - 0.25 * center_block
        - 0.10 * block
        - 3.0 * flicker_center
        - 1.5 * flicker_inside
        - 3.0 * luma_error
        - 1.5 * rgb_error
        - 0.75 * hf_log_error
    )


def _patch_grid_shape(height: int, width: int, patch_size: int) -> tuple[int, int]:
    return max(1, int(np.ceil(float(height) / float(patch_size)))), max(
        1, int(np.ceil(float(width) / float(patch_size)))
    )


def _patch_token_features(frame_bgr: np.ndarray, *, patch_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = frame_bgr.shape[:2]
    grid_h, grid_w = _patch_grid_shape(height, width, patch_size)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb_mean = cv2.resize(rgb, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    rgb_sq_mean = cv2.resize(rgb * rgb, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    rgb_std = np.sqrt(np.clip(rgb_sq_mean - rgb_mean * rgb_mean, 0.0, None))
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    lap_mean = cv2.resize(lap, (grid_w, grid_h), interpolation=cv2.INTER_AREA)[..., None]
    feat = np.concatenate([rgb_mean, rgb_std, lap_mean], axis=2).reshape(grid_h * grid_w, -1)
    norm = np.linalg.norm(feat, axis=1, keepdims=True)
    feat = feat / np.clip(norm, 1e-6, None)
    return feat.astype(np.float32), (grid_h, grid_w)


def _patch_mask(mask: np.ndarray, *, grid_shape: tuple[int, int]) -> np.ndarray:
    grid_h, grid_w = grid_shape
    patch_cov = cv2.resize(mask.astype(np.float32), (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    return (patch_cov >= PAPER_METRIC_MASK_THRESHOLD).astype(bool)


def _cosine_similarity_same_shape(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((0,), dtype=np.float32)
    return np.clip(np.sum(a * b, axis=1), -1.0, 1.0).astype(np.float32)


def _similarity01(values: np.ndarray) -> float:
    if values.size <= 0:
        return 0.0
    return float(np.mean((values + 1.0) * 0.5))


def _paper_metric_components(
    *,
    source_frames: list[np.ndarray],
    output_frames: list[np.ndarray],
    masks: list[np.ndarray],
    patch_size: int,
) -> dict[str, float | int | str]:
    frame_count = min(len(source_frames), len(output_frames), len(masks))
    if frame_count <= 0:
        return {
            "paper_metric_name": PAPER_METRIC_NAME,
            "paper_metric_patch_size": int(patch_size),
            "paper_metric_patch_tokens_per_frame": 0,
            "paper_metric_temporal_consistency": 0.0,
            "paper_metric_foreground_background_coherence": 0.0,
            "paper_metric_source_dissimilarity": 0.0,
            "paper_metric_score": 0.0,
        }

    src_feats: list[np.ndarray] = []
    out_feats: list[np.ndarray] = []
    patch_masks: list[np.ndarray] = []
    patch_shape: tuple[int, int] | None = None
    for idx in range(frame_count):
        out_f, patch_shape = _patch_token_features(output_frames[idx], patch_size=patch_size)
        src_f, _ = _patch_token_features(source_frames[idx], patch_size=patch_size)
        src_feats.append(src_f)
        out_feats.append(out_f)
        patch_masks.append(_patch_mask(masks[idx], grid_shape=patch_shape))

    temporal_vals: list[float] = []
    coherence_vals: list[float] = []
    dissimilarity_vals: list[float] = []
    kernel = np.ones((3, 3), dtype=np.uint8)

    for idx in range(frame_count):
        fg_mask_2d = patch_masks[idx]
        fg_flat = fg_mask_2d.reshape(-1)
        if int(np.count_nonzero(fg_flat)) > 0:
            source_fg = src_feats[idx][fg_flat]
            output_fg = out_feats[idx][fg_flat]
            src_out_sim = _similarity01(_cosine_similarity_same_shape(source_fg, output_fg))
            dissimilarity_vals.append(float(1.0 - src_out_sim))

            ring = cv2.dilate(fg_mask_2d.astype(np.uint8), kernel, iterations=1).astype(bool) & (~fg_mask_2d)
            if int(np.count_nonzero(ring)) <= 0:
                ring = ~fg_mask_2d
            ring_flat = ring.reshape(-1)
            if int(np.count_nonzero(ring_flat)) > 0:
                ring_mean = out_feats[idx][ring_flat].mean(axis=0, keepdims=True)
                ring_mean = ring_mean / np.clip(np.linalg.norm(ring_mean, axis=1, keepdims=True), 1e-6, None)
                ring_ref = np.repeat(ring_mean, int(np.count_nonzero(fg_flat)), axis=0)
                coherence_vals.append(
                    _similarity01(_cosine_similarity_same_shape(output_fg, ring_ref))
                )

        if idx > 0:
            temporal_mask = (patch_masks[idx - 1] | patch_masks[idx]).reshape(-1)
            if int(np.count_nonzero(temporal_mask)) > 0:
                temporal_vals.append(
                    _similarity01(
                        _cosine_similarity_same_shape(
                            out_feats[idx - 1][temporal_mask],
                            out_feats[idx][temporal_mask],
                        )
                    )
                )

    temporal = _mean(temporal_vals)
    coherence = _mean(coherence_vals)
    dissimilarity = _mean(dissimilarity_vals)
    product = max(0.0, temporal) * max(0.0, coherence) * max(0.0, dissimilarity)
    return {
        "paper_metric_name": PAPER_METRIC_NAME,
        "paper_metric_patch_size": int(patch_size),
        "paper_metric_patch_tokens_per_frame": int(
            0 if patch_shape is None else patch_shape[0] * patch_shape[1]
        ),
        "paper_metric_temporal_consistency": temporal,
        "paper_metric_foreground_background_coherence": coherence,
        "paper_metric_source_dissimilarity": dissimilarity,
        "paper_metric_product": float(product),
        "paper_metric_score": float(product ** (1.0 / 3.0)) if product > 0.0 else 0.0,
        "paper_metric_is_inferred": True,
    }


def compute_quality_from_frames(
    *,
    source_frames: list[np.ndarray],
    output_frames: list[np.ndarray],
    masks: list[np.ndarray],
) -> dict[str, float | int | str | bool]:
    frame_count = min(len(source_frames), len(output_frames), len(masks))
    if frame_count <= 0:
        return {}

    outside_psnr_vals: list[float] = []
    inside_psnr_vals: list[float] = []
    inside_center_psnr_vals: list[float] = []
    inside_edge_psnr_vals: list[float] = []
    outside_ssim_vals: list[float] = []
    inside_ssim_vals: list[float] = []
    inside_center_ssim_vals: list[float] = []
    inside_edge_ssim_vals: list[float] = []
    inside_center_block16_vals: list[float] = []
    inside_block16_vals: list[float] = []
    inside_block8_vals: list[float] = []
    boundary_l1_vals: list[float] = []
    inside_center_luma_gap_vals: list[float] = []
    inside_center_luma_abs_gap_vals: list[float] = []
    inside_center_rgb_gap_vals: list[float] = []
    inside_hf_ratio_vals: list[float] = []
    inside_center_hf_ratio_vals: list[float] = []
    flicker_inside_vals: list[float] = []
    flicker_inside_center_vals: list[float] = []
    flicker_inside_edge_vals: list[float] = []
    flicker_outside_vals: list[float] = []
    far_outside_psnr_vals: list[float] = []
    far_outside_ssim_vals: list[float] = []
    sky_far_psnr_vals: list[float] = []
    sky_far_ssim_vals: list[float] = []
    top_right_far_psnr_vals: list[float] = []
    top_right_far_ssim_vals: list[float] = []
    flicker_far_outside_vals: list[float] = []
    flicker_sky_far_vals: list[float] = []
    flicker_top_right_far_vals: list[float] = []

    prev_out: np.ndarray | None = None
    prev_mask: np.ndarray | None = None
    prev_center: np.ndarray | None = None
    prev_edge: np.ndarray | None = None
    prev_far_outside: np.ndarray | None = None
    prev_sky_far: np.ndarray | None = None
    prev_top_right_far: np.ndarray | None = None
    kernel4 = np.ones((9, 9), dtype=np.uint8)
    kernel16 = np.ones((33, 33), dtype=np.uint8)
    kernel_center = np.ones((15, 15), dtype=np.uint8)

    for idx in range(frame_count):
        src = source_frames[idx].astype(np.float32) / 255.0
        out = output_frames[idx].astype(np.float32) / 255.0
        mask = masks[idx] > 0
        outside = ~mask
        height, width = mask.shape
        far_distance_px = max(32, int(round(min(height, width) * 0.12)))
        far_distance = cv2.distanceTransform(outside.astype(np.uint8), cv2.DIST_L2, 5)
        far_outside = outside & (far_distance >= float(far_distance_px))
        sky_rows = max(1, int(round(height * 0.35)))
        right_cols = max(1, int(round(width * 0.35)))
        sky_far = far_outside.copy()
        sky_far[sky_rows:, :] = False
        top_right_far = sky_far.copy()
        top_right_far[:, : width - right_cols] = False

        gray_out = (0.114 * out[..., 0] + 0.587 * out[..., 1] + 0.299 * out[..., 2]).astype(np.float32)
        gray_src = (0.114 * src[..., 0] + 0.587 * src[..., 1] + 0.299 * src[..., 2]).astype(np.float32)

        if int(np.count_nonzero(outside)) > 0:
            outside_psnr_vals.append(_masked_psnr(src, out, outside))
            outside_ssim_vals.append(_masked_ssim_global(gray_src, gray_out, outside))
        if int(np.count_nonzero(far_outside)) > 0:
            far_outside_psnr_vals.append(_masked_psnr(src, out, far_outside))
            far_outside_ssim_vals.append(_masked_ssim_global(gray_src, gray_out, far_outside))
        if int(np.count_nonzero(sky_far)) > 0:
            sky_far_psnr_vals.append(_masked_psnr(src, out, sky_far))
            sky_far_ssim_vals.append(_masked_ssim_global(gray_src, gray_out, sky_far))
        if int(np.count_nonzero(top_right_far)) > 0:
            top_right_far_psnr_vals.append(_masked_psnr(src, out, top_right_far))
            top_right_far_ssim_vals.append(_masked_ssim_global(gray_src, gray_out, top_right_far))
        if int(np.count_nonzero(mask)) > 0:
            inside_psnr_vals.append(_masked_psnr(src, out, mask))
            inside_ssim_vals.append(_masked_ssim_global(gray_src, gray_out, mask))
            inside_block16_vals.append(_blockiness_ratio(gray_out, mask, block=16))
            inside_block8_vals.append(_blockiness_ratio(gray_out, mask, block=8))

        m_u8 = mask.astype(np.uint8)
        center_u8 = cv2.erode(m_u8, kernel_center, iterations=1)
        center = center_u8 > 0
        if int(np.count_nonzero(center)) > 0:
            inside_center_psnr_vals.append(_masked_psnr(src, out, center))
            inside_center_ssim_vals.append(_masked_ssim_global(gray_src, gray_out, center))
            inside_center_block16_vals.append(_blockiness_ratio(gray_out, center, block=16))
            center_luma = float(np.mean(gray_out[center]))
            edge_for_luma = mask & (~center)
            if int(np.count_nonzero(edge_for_luma)) > 0:
                near_luma = float(np.mean(gray_out[edge_for_luma]))
                near_rgb = np.mean(out[edge_for_luma], axis=0)
            elif int(np.count_nonzero(outside)) > 0:
                near_luma = float(np.mean(gray_out[outside]))
                near_rgb = np.mean(out[outside], axis=0)
            else:
                near_luma = center_luma
                near_rgb = np.mean(out[center], axis=0)
            center_rgb = np.mean(out[center], axis=0)
            inside_center_luma_gap_vals.append(float(center_luma - near_luma))
            inside_center_luma_abs_gap_vals.append(float(abs(center_luma - near_luma)))
            inside_center_rgb_gap_vals.append(float(np.mean(np.abs(center_rgb - near_rgb))))
        edge = mask & (~center)
        if int(np.count_nonzero(edge)) > 0:
            inside_edge_psnr_vals.append(_masked_psnr(src, out, edge))
            inside_edge_ssim_vals.append(_masked_ssim_global(gray_src, gray_out, edge))

        dil4 = cv2.dilate(m_u8, kernel4, iterations=1) > 0
        ero4 = cv2.erode(m_u8, kernel4, iterations=1) > 0
        seam_ring = dil4 & (~ero4)
        if int(np.count_nonzero(seam_ring)) > 0:
            seam_diff = np.abs(out - src).mean(axis=2)
            boundary_l1_vals.append(float(np.mean(seam_diff[seam_ring])))

        dil16 = cv2.dilate(m_u8, kernel16, iterations=1) > 0
        near_bg = dil16 & (~dil4)
        lap = np.abs(cv2.Laplacian((gray_out * 255.0).astype(np.uint8), cv2.CV_32F))
        near_hf = 0.0
        if int(np.count_nonzero(mask)) > 0:
            inside_hf = float(np.mean(lap[mask]))
            if int(np.count_nonzero(near_bg)) > 0:
                near_hf = float(np.mean(lap[near_bg]))
            elif int(np.count_nonzero(outside)) > 0:
                near_hf = float(np.mean(lap[outside]))
            if near_hf > 1e-6:
                inside_hf_ratio_vals.append(float(inside_hf / near_hf))
        if int(np.count_nonzero(center)) > 0 and near_hf > 1e-6:
            center_hf = float(np.mean(lap[center]))
            inside_center_hf_ratio_vals.append(float(center_hf / near_hf))

        if prev_out is not None and prev_mask is not None:
            prev = prev_out.astype(np.float32) / 255.0
            cur = out
            frame_diff = np.abs(cur - prev).mean(axis=2)
            inside_t = mask | prev_mask
            outside_t = ~inside_t
            if int(np.count_nonzero(inside_t)) > 0:
                flicker_inside_vals.append(float(np.mean(frame_diff[inside_t])))
            if prev_center is not None:
                inside_center_t = center | prev_center
                if int(np.count_nonzero(inside_center_t)) > 0:
                    flicker_inside_center_vals.append(float(np.mean(frame_diff[inside_center_t])))
            if prev_edge is not None:
                inside_edge_t = edge | prev_edge
                if int(np.count_nonzero(inside_edge_t)) > 0:
                    flicker_inside_edge_vals.append(float(np.mean(frame_diff[inside_edge_t])))
            if int(np.count_nonzero(outside_t)) > 0:
                flicker_outside_vals.append(float(np.mean(frame_diff[outside_t])))
            if prev_far_outside is not None:
                far_outside_t = far_outside | prev_far_outside
                if int(np.count_nonzero(far_outside_t)) > 0:
                    flicker_far_outside_vals.append(float(np.mean(frame_diff[far_outside_t])))
            if prev_sky_far is not None:
                sky_far_t = sky_far | prev_sky_far
                if int(np.count_nonzero(sky_far_t)) > 0:
                    flicker_sky_far_vals.append(float(np.mean(frame_diff[sky_far_t])))
            if prev_top_right_far is not None:
                top_right_far_t = top_right_far | prev_top_right_far
                if int(np.count_nonzero(top_right_far_t)) > 0:
                    flicker_top_right_far_vals.append(float(np.mean(frame_diff[top_right_far_t])))

        prev_out = output_frames[idx]
        prev_mask = mask
        prev_center = center
        prev_edge = edge
        prev_far_outside = far_outside
        prev_sky_far = sky_far
        prev_top_right_far = top_right_far

    quality: dict[str, float | int | str | bool] = {
        "evaluated_frames": int(frame_count),
        "outside_psnr": _mean(outside_psnr_vals),
        "outside_ssim": _mean(outside_ssim_vals),
        "far_outside_psnr": _mean(far_outside_psnr_vals),
        "far_outside_ssim": _mean(far_outside_ssim_vals),
        "sky_far_psnr": _mean(sky_far_psnr_vals),
        "sky_far_ssim": _mean(sky_far_ssim_vals),
        "top_right_far_psnr": _mean(top_right_far_psnr_vals),
        "top_right_far_ssim": _mean(top_right_far_ssim_vals),
        "inside_psnr": _mean(inside_psnr_vals),
        "inside_source_resemblance": _mean(inside_ssim_vals),
        "inside_source_ssim": _mean(inside_ssim_vals),
        "inside_center_psnr": _mean(inside_center_psnr_vals),
        "inside_center_source_resemblance": _mean(inside_center_ssim_vals),
        "inside_center_source_ssim": _mean(inside_center_ssim_vals),
        "inside_edge_psnr": _mean(inside_edge_psnr_vals),
        "inside_edge_source_resemblance": _mean(inside_edge_ssim_vals),
        "inside_edge_source_ssim": _mean(inside_edge_ssim_vals),
        "boundary_seam_error": _mean(boundary_l1_vals),
        "inside_blockiness_16": _mean(inside_block16_vals),
        "inside_blockiness_8": _mean(inside_block8_vals),
        "inside_center_blockiness_16": _mean(inside_center_block16_vals),
        "inside_center_luma_gap": _mean(inside_center_luma_gap_vals),
        "inside_center_luma_abs_gap": _mean(inside_center_luma_abs_gap_vals),
        "inside_center_rgb_abs_gap": _mean(inside_center_rgb_gap_vals),
        "inside_hf_ratio": _mean(inside_hf_ratio_vals),
        "inside_center_hf_ratio": _mean(inside_center_hf_ratio_vals),
        "temporal_flicker_inside": _mean(flicker_inside_vals),
        "temporal_flicker_inside_center": _mean(flicker_inside_center_vals),
        "temporal_flicker_inside_edge": _mean(flicker_inside_edge_vals),
        "temporal_flicker_outside": _mean(flicker_outside_vals),
        "temporal_flicker_far_outside": _mean(flicker_far_outside_vals),
        "temporal_flicker_sky_far": _mean(flicker_sky_far_vals),
        "temporal_flicker_top_right_far": _mean(flicker_top_right_far_vals),
    }
    quality["removal_quality_score"] = _legacy_removal_quality_score(quality)
    quality.update(
        _paper_metric_components(
            source_frames=source_frames,
            output_frames=output_frames,
            masks=masks,
            patch_size=PAPER_METRIC_PATCH_SIZE,
        )
    )
    return quality


def compute_quality_from_artifacts(
    *,
    source_video: Path,
    output_video: Path,
    mask_video: Path,
) -> dict[str, float | int | str | bool]:
    return compute_quality_from_frames(
        source_frames=read_video_frames_bgr(source_video),
        output_frames=read_video_frames_bgr(output_video),
        masks=load_mask_frames(mask_video),
    )
