from collections.abc import Callable, Sequence
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from hyvideo.object_wiper_masks import dilate_mask, ensure_binary_mask
from hyvideo.object_wiper_sam2 import Sam2VideoMaskPropagator
from hyvideo.object_wiper_types import ObjectWiperRunStats
from quality_metrics import compute_quality_from_frames


class ObjectWiperPipeline:
    """
    Primary object-removal pipeline:
    1) SAM2 point-prompt mask propagation.
    2) Per-frame mask filtering anchored by click-point priors and temporal overlap.
    3) Hunyuan paper-repro editing over filtered masks.
    """

    def __init__(self, sam2_predictor, hunyuan_editor=None):
        self.mask_propagator = Sam2VideoMaskPropagator(sam2_predictor)
        self.hunyuan_editor = hunyuan_editor
        self.last_diagnostics: dict[str, object] = {}

    def set_hunyuan_editor(self, hunyuan_editor) -> None:
        self.hunyuan_editor = hunyuan_editor

    def _dump_video_frames(self, input_video: Path, frames_dir: Path) -> tuple[float, int]:
        frames_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(input_video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        cap.release()

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_video),
            "-q:v",
            "2",
            "-start_number",
            "0",
            str(frames_dir / "%05d.jpg"),
        ]
        proc = cv2.subprocess.run(cmd, capture_output=True, text=True) if hasattr(cv2, "subprocess") else None
        if proc is None:
            import subprocess

            proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to dump frames for SAM2: {proc.stderr[-400:]}")

        frame_files = sorted(frames_dir.glob("*.jpg"))
        if not frame_files:
            raise ValueError("No decodable frames found in input video")
        return float(fps), len(frame_files)

    def _make_point_prior(self, points: Sequence[dict], width: int, height: int, radius: int = 36) -> np.ndarray:
        prior = np.zeros((height, width), dtype=np.uint8)
        for point in points:
            x = int(np.clip(int(point["x"]), 0, width - 1))
            y = int(np.clip(int(point["y"]), 0, height - 1))
            cv2.circle(prior, (x, y), radius, 1, thickness=-1)
        return prior

    def _filter_mask_components(
        self,
        raw_mask: np.ndarray,
        *,
        width: int,
        height: int,
        point_prior: np.ndarray,
        prev_mask: np.ndarray | None,
        min_component_pixels: int,
    ) -> np.ndarray:
        mask = ensure_binary_mask(raw_mask.astype(np.uint8), height, width)
        if int(mask.sum()) == 0:
            return mask

        # Remove speckles before component scoring.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8), iterations=1)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return mask

        temporal_prior = np.zeros_like(mask)
        if prev_mask is not None and int(prev_mask.sum()) > 0:
            temporal_prior = dilate_mask(prev_mask, 30)

        # Follow temporal track center when available; otherwise use click prior.
        if prev_mask is not None and int(prev_mask.sum()) > 0:
            prior_ys, prior_xs = np.where(prev_mask > 0)
        else:
            prior_ys, prior_xs = np.where(point_prior > 0)
        if len(prior_xs) > 0:
            cx = float(np.mean(prior_xs))
            cy = float(np.mean(prior_ys))
        else:
            cx, cy = float(width) / 2.0, float(height) / 2.0

        candidates: list[dict[str, float | int]] = []
        for comp_id in range(1, num_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            comp = (labels == comp_id).astype(np.uint8)
            point_overlap = int((comp * point_prior).sum())
            temporal_overlap = int((comp * temporal_prior).sum())
            # Keep temporally consistent small components to avoid one-frame dropouts.
            if area < int(min_component_pixels) and point_overlap == 0 and temporal_overlap == 0:
                continue
            bx = float(stats[comp_id, cv2.CC_STAT_LEFT] + (stats[comp_id, cv2.CC_STAT_WIDTH] / 2.0))
            by = float(stats[comp_id, cv2.CC_STAT_TOP] + (stats[comp_id, cv2.CC_STAT_HEIGHT] / 2.0))
            dist = hypot(bx - cx, by - cy)
            candidates.append(
                {
                    "id": comp_id,
                    "area": area,
                    "point_overlap": point_overlap,
                    "temporal_overlap": temporal_overlap,
                    "dist": dist,
                }
            )

        if not candidates:
            return np.zeros((height, width), dtype=np.uint8)

        point_candidates = [c for c in candidates if int(c["point_overlap"]) > 0]
        temporal_candidates = [c for c in candidates if int(c["temporal_overlap"]) > 0]

        if point_candidates:
            best = max(
                point_candidates,
                key=lambda c: (
                    int(c["point_overlap"]),
                    int(c["temporal_overlap"]),
                    int(c["area"]),
                ),
            )
        elif temporal_candidates:
            best = max(
                temporal_candidates,
                key=lambda c: (
                    int(c["temporal_overlap"]),
                    int(c["area"]),
                    -float(c["dist"]),
                ),
            )
        else:
            # Final tie-breaker: keep the largest nearby component.
            best = min(candidates, key=lambda c: (float(c["dist"]), -int(c["area"])))

        filtered = (labels == int(best["id"])).astype(np.uint8)
        if int(filtered.sum()) == 0:
            return filtered

        filtered = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8), iterations=1)
        filtered = cv2.morphologyEx(filtered, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
        return filtered

    def _collect_frames_and_masks(
        self,
        *,
        input_video: Path,
        masks: dict[int, np.ndarray],
        positive_points: Sequence[dict],
        mask_dilation: int,
        min_component_pixels: int,
        mask_persist_frames: int = 10,
    ) -> tuple[float, int, int, list[np.ndarray], list[np.ndarray], int]:
        cap = cv2.VideoCapture(str(input_video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        point_prior = self._make_point_prior(positive_points, width, height)
        prev_filtered_mask = None
        dropout_streak = 0

        frames: list[np.ndarray] = []
        filtered_masks: list[np.ndarray] = []
        frame_idx = 0
        frames_with_mask = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            raw = masks.get(frame_idx)
            if raw is None:
                raw_filtered = np.zeros((height, width), dtype=np.uint8)
            else:
                raw_filtered = self._filter_mask_components(
                    raw,
                    width=width,
                    height=height,
                    point_prior=point_prior,
                    prev_mask=prev_filtered_mask,
                    min_component_pixels=min_component_pixels,
                )

            if int(raw_filtered.sum()) > 0:
                filtered = dilate_mask(raw_filtered, mask_dilation)
                frames_with_mask += 1
                prev_filtered_mask = filtered
                dropout_streak = 0
            elif (
                prev_filtered_mask is not None
                and dropout_streak < int(max(0, mask_persist_frames))
            ):
                # Bridge short tracker gaps so the edit mask doesn't collapse immediately.
                # Safer default: hold previous mask shape (no growth) during persistence.
                filtered = prev_filtered_mask.copy()
                prev_filtered_mask = filtered
                frames_with_mask += 1
                dropout_streak += 1
            else:
                filtered = np.zeros((height, width), dtype=np.uint8)
                prev_filtered_mask = None

            frames.append(frame)
            filtered_masks.append(filtered)
            frame_idx += 1

        cap.release()
        return float(fps), width, height, frames, filtered_masks, frames_with_mask

    def _write_mask_debug_video(
        self,
        *,
        output_mask_video: Path | None,
        fps: float,
        width: int,
        height: int,
        filtered_masks: list[np.ndarray],
    ) -> None:
        if output_mask_video is None:
            return
        mask_writer = cv2.VideoWriter(
            str(output_mask_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        for mask in filtered_masks:
            debug = np.zeros((height, width, 3), dtype=np.uint8)
            debug[mask > 0] = (0, 255, 0)
            mask_writer.write(debug)
        mask_writer.release()

    def _inpaint_video_hunyuan(
        self,
        *,
        output_video_no_audio: Path,
        fps: float,
        frames: list[np.ndarray],
        filtered_masks: list[np.ndarray],
        inpaint_radius: int,
        target_prompt: str,
        source_prompt: str,
        seed: int,
        object_query_terms: list[str] | None = None,
        effect_query_terms: list[str] | None = None,
        detailed_diagnostics: bool = False,
    ) -> None:
        if self.hunyuan_editor is None:
            raise RuntimeError("Hunyuan editor is not initialized. Load Hunyuan components before running.")
        self.hunyuan_editor.inpaint_video(
            frames_bgr=frames,
            masks=filtered_masks,
            fps=fps,
            output_video_no_audio=output_video_no_audio,
            inpaint_radius=inpaint_radius,
            target_prompt=target_prompt,
            source_prompt=source_prompt,
            seed=seed,
            object_query_terms=object_query_terms,
            effect_query_terms=effect_query_terms,
            detailed_diagnostics=detailed_diagnostics,
        )

    def _build_stats(
        self,
        *,
        fps: float,
        width: int,
        height: int,
        frame_count: int,
        frames_with_mask: int,
        sam2_masks_returned: int,
        diagnostics: dict[str, object] | None = None,
    ) -> ObjectWiperRunStats:
        return ObjectWiperRunStats(
            fps=fps,
            width=width,
            height=height,
            frame_count=frame_count,
            frames_with_mask=frames_with_mask,
            sam2_masks_returned=sam2_masks_returned,
            diagnostics=diagnostics,
        )

    def _read_video_frames_bgr(self, video_path: Path) -> list[np.ndarray]:
        cap = cv2.VideoCapture(str(video_path))
        frames: list[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        return frames

    def _masked_psnr(self, src: np.ndarray, out: np.ndarray, region: np.ndarray) -> float:
        if int(np.count_nonzero(region)) <= 0:
            return 0.0
        diff = (out - src)[region]
        mse = float(np.mean(diff * diff))
        if mse <= 1e-12:
            return 99.0
        return float(10.0 * np.log10(1.0 / mse))

    def _masked_ssim_global(self, src_gray: np.ndarray, out_gray: np.ndarray, region: np.ndarray) -> float:
        if int(np.count_nonzero(region)) <= 1:
            return 0.0
        x = src_gray[region].astype(np.float64)
        y = out_gray[region].astype(np.float64)
        mu_x = float(np.mean(x))
        mu_y = float(np.mean(y))
        var_x = float(np.var(x))
        var_y = float(np.var(y))
        cov_xy = float(np.mean((x - mu_x) * (y - mu_y)))
        c1 = (0.01 ** 2)
        c2 = (0.03 ** 2)
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
        if abs(den) <= 1e-12:
            return 0.0
        return float(num / den)

    def _blockiness_ratio(self, gray: np.ndarray, region: np.ndarray, block: int) -> float:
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

    def _removal_quality_score(self, q: dict[str, float | int]) -> float:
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

    def _compute_quality_diagnostics(
        self,
        *,
        source_frames: list[np.ndarray],
        output_video_no_audio: Path,
        filtered_masks: list[np.ndarray],
    ) -> dict[str, object]:
        return compute_quality_from_frames(
            source_frames=source_frames,
            output_frames=self._read_video_frames_bgr(output_video_no_audio),
            masks=filtered_masks,
        )

    def _compute_mask_diagnostics(
        self,
        *,
        filtered_masks: list[np.ndarray],
        width: int,
        height: int,
    ) -> dict[str, float | int]:
        if not filtered_masks or width <= 0 or height <= 0:
            return {
                "frame_count": 0,
                "nonzero_frames": 0,
                "mean_area_ratio": 0.0,
                "min_area_ratio": 0.0,
                "max_area_ratio": 0.0,
                "mean_temporal_iou": 0.0,
            }
        area = float(width * height)
        ratios = [float(np.count_nonzero(mask)) / area for mask in filtered_masks]
        nonzero = [mask for mask in filtered_masks if np.count_nonzero(mask) > 0]

        ious: list[float] = []
        for idx in range(1, len(filtered_masks)):
            prev = filtered_masks[idx - 1] > 0
            cur = filtered_masks[idx] > 0
            union = np.count_nonzero(prev | cur)
            if union <= 0:
                continue
            inter = np.count_nonzero(prev & cur)
            ious.append(float(inter) / float(union))

        return {
            "frame_count": int(len(filtered_masks)),
            "nonzero_frames": int(sum(1 for r in ratios if r > 0.0)),
            "mean_area_ratio": float(sum(ratios) / len(ratios)),
            "min_area_ratio": float(min(ratios)),
            "max_area_ratio": float(max(ratios)),
            "mean_temporal_iou": float(sum(ious) / len(ious)) if ious else 0.0,
            "nonzero_area_ratio_mean": (
                float(sum(float(np.count_nonzero(mask)) / area for mask in nonzero) / len(nonzero))
                if nonzero
                else 0.0
            ),
        }

    def run(
        self,
        *,
        input_video: Path,
        output_video_no_audio: Path,
        output_mask_video: Path | None = None,
        positive_points: list[dict],
        mask_dilation: int = 9,
        mask_persist_frames: int = 10,
        inpaint_radius: int = 3,
        score_threshold: float = 0.25,
        min_component_pixels: int = 1200,
        source_prompt: str = "",
        target_prompt: str = "",
        seed: int = 42,
        object_query_terms: list[str] | None = None,
        effect_query_terms: list[str] | None = None,
        after_mask_debug_ready: Callable[[], None] | None = None,
        detailed_diagnostics: bool = False,
    ) -> ObjectWiperRunStats:
        self.last_diagnostics = {}
        with TemporaryDirectory() as tmp_dir:
            frames_dir = Path(tmp_dir) / "sam2_frames"
            self._dump_video_frames(input_video, frames_dir)
            masks = self.mask_propagator.propagate(
                frames_dir=str(frames_dir),
                positive_points=positive_points,
                score_threshold=score_threshold,
            )

        fps, width, height, frames, filtered_masks, frames_with_mask = self._collect_frames_and_masks(
            input_video=input_video,
            masks=masks,
            positive_points=positive_points,
            mask_dilation=mask_dilation,
            min_component_pixels=min_component_pixels,
            mask_persist_frames=mask_persist_frames,
        )
        self._write_mask_debug_video(
            output_mask_video=output_mask_video,
            fps=fps,
            width=width,
            height=height,
            filtered_masks=filtered_masks,
        )
        if after_mask_debug_ready is not None:
            after_mask_debug_ready()

        diagnostics: dict[str, object] = {
            "mask": self._compute_mask_diagnostics(
                filtered_masks=filtered_masks,
                width=width,
                height=height,
            )
        }
        self._inpaint_video_hunyuan(
            output_video_no_audio=output_video_no_audio,
            fps=fps,
            frames=frames,
            filtered_masks=filtered_masks,
            inpaint_radius=inpaint_radius,
            target_prompt=target_prompt,
            source_prompt=source_prompt,
            seed=seed,
            object_query_terms=object_query_terms,
            effect_query_terms=effect_query_terms,
            detailed_diagnostics=detailed_diagnostics,
        )
        if self.hunyuan_editor is not None and hasattr(self.hunyuan_editor, "get_last_diagnostics"):
            diagnostics["hunyuan"] = self.hunyuan_editor.get_last_diagnostics()
        if detailed_diagnostics:
            diagnostics["quality"] = self._compute_quality_diagnostics(
                source_frames=frames,
                output_video_no_audio=output_video_no_audio,
                filtered_masks=filtered_masks,
            )
        if isinstance(diagnostics.get("hunyuan"), dict):
            hun = diagnostics["hunyuan"]
            if isinstance(hun, dict):
                core_cov = float(hun.get("core_latent_mask_coverage", 0.0) or 0.0)
                schedule = hun.get("step_target_latent_mask_schedule", {})
                mean_cov = float(schedule.get("mean", 0.0) or 0.0) if isinstance(schedule, dict) else 0.0
                hun["adaptive_mask_gain"] = float(mean_cov - core_cov)
                apply_stats = hun.get("value_copy_apply_stats", {})
                if isinstance(apply_stats, dict):
                    apply_calls = float(apply_stats.get("apply_calls", 0.0) or 0.0)
                    apply_hits = float(apply_stats.get("apply_ref_hit", 0.0) or 0.0)
                    keep_sum = float(apply_stats.get("apply_keep_tokens_sum", 0.0) or 0.0)
                    tok_sum = float(apply_stats.get("apply_tokens_total_sum", 0.0) or 0.0)
                    hun["value_copy_effective_rate"] = float(apply_hits / apply_calls) if apply_calls > 0 else 0.0
                    hun["value_copy_keep_token_ratio"] = float(keep_sum / tok_sum) if tok_sum > 0 else 0.0
        self.last_diagnostics = diagnostics

        return self._build_stats(
            fps=fps,
            width=width,
            height=height,
            frame_count=len(frames),
            frames_with_mask=frames_with_mask,
            sam2_masks_returned=len(masks),
            diagnostics=diagnostics,
        )
